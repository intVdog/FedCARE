# -*- coding: utf-8 -*-
"""单方法训练入口：按配置跑一次联邦训练并保存完整结果。

用法
----
::

    # 论文主实验：FedCARE，种子 0
    python code/scripts/train.py --method fedcare --seed 0

    # 五个方法各跑一遍（等价于 run_all.py --experiments main）
    python code/scripts/train.py --method fedavg --seeds 0,1,2,3,4

    # 快速验证（3 轮、N=10）
    python code/scripts/train.py --method fedcare --set train.rounds=3 --set sim.n_clients=10

    # 覆盖任意超参数
    python code/scripts/train.py --method fedcare \
        --set compression.rho_base=0.15 --set selection.w_coverage=0.3

产物（``<output_dir>/<name>_<时间戳>/``）
---------------------------------------
``config.json``        本次运行使用的完整配置（可直接 --config 复现）
``runinfo.json``       环境信息 + 配置（可复现性凭证）
``run.log``            完整日志
``per_round_seed<k>.csv``  逐轮指标（准确率/通信量/能耗/压缩率/覆盖增益…）
``summary.json``       汇总指标（全轮均值 / 收敛后均值 / 达到目标准确率的轮数）
``report_seed<k>.json``    最终测试集的分类报告（含每类 P/R/F1）
``confusion_seed<k>.csv``  混淆矩阵
``participation_seed<k>.json``  参与次数分布（公平性指标）
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from _cli import (
    add_common_args,
    banner,
    build_config,
    dump_config,
    seeds_from_args,
    setup_from_args,
    write_runinfo,
)

from fedcare.config import ExperimentConfig
from fedcare.federated.methods import METHODS, PARTICIPATION_OVERRIDE, resolve_method
from fedcare.federated.server import TrainResult, build_server
from fedcare.utils.common import get_logger, save_json

logger = get_logger(__name__)

#: 论文表 5 使用的目标准确率阈值
ACCURACY_THRESHOLDS = (0.90, 0.95, 0.96)


# --------------------------------------------------------------------------- #
# 结果保存
# --------------------------------------------------------------------------- #
def save_per_round(result: TrainResult, path: Path) -> None:
    """把逐轮指标写为 CSV。"""
    rows = [r.to_dict() for r in result.per_round]
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_report(result: TrainResult, path: Path, prefix: str = "report") -> None:
    """把分类报告写为 JSON。"""
    report = result.test_report
    if report is None:
        return
    payload = {
        "accuracy": report.accuracy,
        "macro_f1": report.macro_f1,
        "weighted_f1": report.weighted_f1,
        "loss": report.loss,
        "num_samples": report.num_samples,
        "per_class": report.per_class,
    }
    save_json(payload, path.with_name(f"{prefix}_{path.stem}.json"))


def save_confusion(result: TrainResult, path: Path, label: str) -> None:
    """把混淆矩阵写为 CSV（带表头）。"""
    if result.test_report is None or result.test_report.confusion is None:
        return
    cm = result.test_report.confusion
    names = _class_names(result)
    with path.with_name(f"confusion_{label}.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true\\pred", *names])
        for i, name in enumerate(names):
            writer.writerow([name, *[int(v) for v in cm[i]]])


def _class_names(result: TrainResult) -> List[str]:
    """从结果配置里取类别名。"""
    cfg = result.config
    data = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    return [str(c) for c in data.get("target_classes", [])]


def build_summary(result: TrainResult, cfg: ExperimentConfig) -> Dict[str, object]:
    """构造汇总字典（均值 / 收敛后均值 / 收敛轮数 / 通信 / 能耗 / 公平性）。"""
    mean_all = result.mean_over_rounds()
    steady = result.steady_state(last_k=min(10, result.rounds))
    return {
        "method": result.method,
        "n_clients": result.n_clients,
        "seed": result.seed,
        "rounds": result.rounds,
        "seconds_total": result.total_seconds,
        "seconds_per_round": result.seconds_per_round,
        "mean_over_rounds": mean_all,
        "steady_state_last10": steady,
        "rounds_to_reach": result.rounds_to_reach(ACCURACY_THRESHOLDS, metric="val_accuracy"),
        "final_val_accuracy": (
            result.val_report.accuracy if result.val_report is not None else float("nan")
        ),
        "final_test_accuracy": (
            result.test_report.accuracy if result.test_report is not None else float("nan")
        ),
        "final_test_macro_f1": (
            result.test_report.macro_f1 if result.test_report is not None else float("nan")
        ),
        "energy_breakdown_per_round": result.final_energy,
        "comm_summary_per_round": result.comm_summary,
        "config": cfg.to_json_dict(),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_single(cfg: ExperimentConfig, method: str, seed: int, out_dir: Path, *,
               log_every: int = 1) -> TrainResult:
    """跑一次训练并把结果写入 ``out_dir``。

    ``cfg`` 必须已经由 :meth:`MethodSpec.apply` 处理好（见 :func:`main`），
    因此这里用 ``apply_method_defaults=False`` 交给服务器，
    避免方法默认值覆盖用户通过 ``--set`` 指定的消融开关。
    """
    server = build_server(cfg, method=method, seed=seed)
    result = server.run(log_every=log_every)

    label = f"seed{seed}"
    save_per_round(result, out_dir / f"per_round_{label}.csv")
    save_report(result, out_dir / f"report_{label}.json")
    save_confusion(result, out_dir / "confusion", label)
    save_json(server.participation_report(), out_dir / f"participation_{label}.json")
    if result.test_report is not None:
        from fedcare.evaluation.metrics import format_confusion

        logger.info(
            "测试集分类报告（%s, seed=%d）:\n%s",
            method, seed,
            "\n".join(
                f"  {name:10s} P={s['precision']:.4f} R={s['recall']:.4f} "
                f"F1={s['f1']:.4f} n={int(s['support'])}"
                for name, s in result.test_report.per_class.items()
            ),
        )
        if result.test_report.confusion is not None and cfg.log_level.upper() == "DEBUG":
            logger.debug("混淆矩阵:\n%s", format_confusion(result.test_report.confusion, server.class_names))
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="FedCARE 单方法联邦训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common_args(parser)
    parser.add_argument("--method", default="fedcare",
                        help=f"方法名，可选: {', '.join(METHODS)}")
    parser.add_argument("--rounds", type=int, default=None, help="覆盖联邦轮数")
    parser.add_argument("--log-every", type=int, default=1, help="每多少轮打印一次日志")
    parser.add_argument(
        "--uniform-participation", action="store_true",
        help="等预算口径：不施加方法的「全员参与」覆盖，所有方法统一每轮 "
             "clients_per_round 台（默认关闭，即各方法按自身部署口径运行）",
    )
    parser.add_argument("--list-methods", action="store_true", help="列出所有方法后退出")
    args = parser.parse_args(argv)

    if args.list_methods:
        for name, spec in METHODS.items():
            print(f"{name:10s} {spec.display_name:10s} {spec.description}")
        return 0

    cfg = build_config(args)
    if args.rounds is not None:
        cfg.train.rounds = int(args.rounds)
    spec = resolve_method(args.method)
    cfg.name = cfg.name if cfg.name != "fedcare" else spec.name
    # 关键：把方法的「客户端选择策略 + 压缩方案」写入配置。
    # 与 run_all.py 一致——若不这样做，所有方法都会沿用配置里的默认
    # （fedcare + coverage），导致基线方法的数字完全相同。
    #
    # --uniform-participation 时跳过「全员参与」覆盖，使 FedAvg / FedProx
    # 也回到 clients_per_round 台，得到与其余方法同预算的对照结果。
    skip = (PARTICIPATION_OVERRIDE,) if args.uniform_participation else ()
    cfg = spec.apply(cfg, skip_overrides=skip)

    from _cli import run_dir

    out_dir = run_dir(cfg.output_dir, f"{spec.name}_N{cfg.sim.n_clients}")
    participation_mode = "full" if cfg.train.full_participation else "uniform"
    setup_from_args(args, cfg, out_dir)
    dump_config(out_dir, cfg)
    write_runinfo(out_dir, cfg, extra={"stage": "train", "method": spec.name,
                                       "seeds": seeds_from_args(args),
                                       "participation_mode": participation_mode})

    effective_n_sel = (
        cfg.sim.n_clients if cfg.train.full_participation else cfg.train.clients_per_round
    )
    banner(f"训练 {spec.display_name}（{spec.description}）")
    print(f"输出目录 : {out_dir}")
    print(f"随机种子 : {seeds_from_args(args)}")
    print(f"联邦轮数 : {cfg.train.rounds} | 本地 epoch: {cfg.train.local_epochs} | "
          f"N={cfg.sim.n_clients} | 每轮实际参与={effective_n_sel}")
    print(f"参与口径 : {participation_mode}"
          + ("（全员参与；等预算对照请加 --uniform-participation）"
             if cfg.train.full_participation else "（每轮 clients_per_round 台）"))
    print(f"压缩方案 : {cfg.compression.scheme} | 选择策略: {cfg.selection.strategy}"
          + (" | FedProx 近端项: 开" if spec.use_prox else ""))
    print()

    summaries: List[Dict[str, object]] = []
    for seed in seeds_from_args(args):
        logger.info("========== seed=%d 开始 ==========", seed)
        result = run_single(cfg, spec.name, seed, out_dir, log_every=args.log_every)
        summary = build_summary(result, cfg)
        summaries.append(summary)
        _print_run_summary(summary)

    save_json(summaries, out_dir / "summary.json")
    if len(summaries) > 1:
        _print_multi_seed(summaries)

    print(f"\n[完成] 结果已保存到: {out_dir}")
    return 0


def _print_run_summary(summary: Dict[str, object]) -> None:
    """打印单次运行的汇总。"""
    steady = summary["steady_state_last10"]  # type: ignore[index]
    mean_all = summary["mean_over_rounds"]   # type: ignore[index]
    print("-" * 78)
    print(f"seed={summary['seed']}  用时 {summary['seconds_total']:.1f} s "
          f"({summary['seconds_per_round']:.2f} s/轮)")
    print(f"  收敛后(最后10轮) : 验证acc={steady['val_accuracy']:.4f} "
          f"宏F1={steady['val_macro_f1']:.4f} | 测试acc={steady['test_accuracy']:.4f}")
    print(f"  全轮平均         : 验证acc={mean_all['val_accuracy']:.4f} "
          f"上行={mean_all['uplink_mb']:.4f} MB/轮 能耗={mean_all['energy_j']:.2f} J/轮")
    r2r = summary["rounds_to_reach"]  # type: ignore[index]
    print(f"  达标准确率轮数   : 90% -> {r2r.get('0.9000')} | "
          f"95% -> {r2r.get('0.9500')} | 96% -> {r2r.get('0.9600')}")


def _print_multi_seed(summaries: List[Dict[str, object]]) -> None:
    """打印多种子均值 ± 标准差（论文表格口径）。"""
    def _stat(key: str, sub: str = "steady_state_last10"):
        vals = []
        for s in summaries:
            v = s.get(sub, {}).get(key)  # type: ignore[union-attr]
            if v is not None and np.isfinite(v):
                vals.append(float(v))
        if not vals:
            return float("nan"), float("nan")
        return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

    print("\n" + "=" * 78)
    print(f"多种子汇总（{len(summaries)} 次运行，均值 ± 标准差）")
    print("=" * 78)
    for key, name, unit in (
        ("val_accuracy", "验证准确率", "%"),
        ("val_macro_f1", "验证宏F1", "%"),
        ("test_accuracy", "测试准确率", "%"),
        ("test_macro_f1", "测试宏F1", "%"),
        ("rare_f1", "稀有类F1", "%"),
        ("uplink_mb", "上行通信量", "MB/轮"),
        ("energy_j", "能耗", "J/轮"),
        ("compression_ratio", "压缩比", ""),
    ):
        mean, std = _stat(key)
        scale = 100.0 if unit == "%" else 1.0
        print(f"  {name:12s} {mean * scale:9.4f} ± {std * scale:.4f} {unit}")


if __name__ == "__main__":
    raise SystemExit(main())
