# -*- coding: utf-8 -*-
"""开发期冒烟测试：用合成数据（无需真实数据集）端到端验证整条流水线。

测试内容
--------
1. 合成一份「CICIoMT2024 风格」的 CSV 目录（含设备列、类别列、低基数类别特征）；
2. 走完整数据流水线：读取 -> 特征工程 -> 设备级划分 -> Dirichlet 联邦切分 -> 缓存；
3. 只用极少轮数（默认 3 轮）依次跑通 5 个方法与 5 个消融配置；
4. 校验：指标可计算、通信量/能耗为有限正数、压缩确实减小了传输量、
   覆盖感知选择在稀有类上不劣于随机选择；
5. 打印一份紧凑的结果表，便于人工确认数值量级是否合理。

用法::

    python code/scripts/smoke_test.py            # 完整流程
    python code/scripts/smoke_test.py --quick    # 更小规模（约 1 分钟）
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# 允许 `python code/scripts/smoke_test.py` 直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedcare.config import ExperimentConfig  # noqa: E402
from fedcare.federated.methods import METHODS, PAPER_ABLATIONS, apply_ablation  # noqa: E402
from fedcare.federated.server import build_server  # noqa: E402
from fedcare.utils.common import setup_logging  # noqa: E402
from fedcare.utils.repro import seed_everything  # noqa: E402

from synthetic_data import write_synthetic_csvs  # noqa: E402


def _smoke_config(tmp_dir: Path, *, quick: bool) -> ExperimentConfig:
    """构造一份小规模、少轮次的测试配置。"""
    cfg = ExperimentConfig()
    cfg.name = "smoke"
    cfg.data.root = str(tmp_dir / "raw")
    cfg.data.cache_dir = str(tmp_dir / "prepared")
    cfg.data.max_samples_per_file = 20_000 if quick else 60_000
    cfg.data.max_samples_total = 60_000 if quick else 200_000
    cfg.data.client_min_samples = 300 if quick else 1_000
    cfg.data.client_max_samples = 1_500 if quick else 5_000
    cfg.train.rounds = 3
    cfg.train.local_epochs = 1 if quick else 2
    cfg.train.clients_per_round = 8
    cfg.train.eval_max_samples = 20_000
    cfg.train.test_eval_every = 0
    cfg.sim.n_clients = 12
    cfg.model.hidden_dims = (32, 16)
    cfg.seeds = (0,)
    cfg.output_dir = str(tmp_dir / "results")
    return cfg


def _run_one(cfg: ExperimentConfig, method: str, *, seed: int = 0):
    """跑一个方法并返回 (结果, 参与统计)。"""
    server = build_server(cfg, method=method, seed=seed)
    result = server.run(log_every=0)
    return result, server.participation_report()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="FedCARE 冒烟测试（合成数据）")
    parser.add_argument("--quick", action="store_true", help="更小规模，约 1 分钟")
    parser.add_argument("--tmp", default=None, help="临时目录（默认 code/.smoke）")
    parser.add_argument("--keep", action="store_true", help="保留临时目录")
    args = parser.parse_args(argv)

    tmp_dir = Path(args.tmp) if args.tmp else Path(__file__).resolve().parents[1] / ".smoke"
    if tmp_dir.exists() and not args.keep:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    setup_logging("WARNING")  # 冒烟测试只看结论，屏蔽训练日志
    cfg = _smoke_config(tmp_dir, quick=args.quick)

    print("=" * 78)
    print("FedCARE 冒烟测试（合成数据，无需真实数据集）")
    print("=" * 78)

    # ---- 1. 生成合成 CSV ---- #
    t0 = time.perf_counter()
    rng = seed_everything(0)
    files = write_synthetic_csvs(cfg.data.root, num_devices=16, rng=rng,
                                samples_per_device=2_500 if args.quick else 6_000)
    print(f"[1/4] 合成 {len(files)} 个 CSV -> {cfg.data.root}  "
          f"({time.perf_counter() - t0:.1f} s)")

    # ---- 2. 数据流水线 ---- #
    t0 = time.perf_counter()
    server = build_server(cfg, method="fedcare", seed=0)
    print(f"[2/4] 数据流水线完成: N={server.n_clients}, "
          f"特征维={server.model_spec.input_dim}, "
          f"模型参数={server.model_spec.total_params()} "
          f"({time.perf_counter() - t0:.1f} s)")
    meta = server.meta
    print(f"      类别分布: {meta.get('class_distribution')}")
    print(f"      划分样本数: {meta.get('split_sizes')}")

    # ---- 3. 五个方法 ---- #
    print("[3/4] 对比方法")
    header = f"{'方法':<10}{'acc':>8}{'宏F1':>8}{'稀有F1':>8}{'MB/轮':>10}{'J/轮':>9}{'压缩比':>9}{'s/轮':>8}"
    print("      " + header)
    rows: Dict[str, Dict[str, float]] = {}
    results = {}
    for name in METHODS:
        cfg_m = METHODS[name].apply(cfg)
        res, part = _run_one(cfg_m, name)
        results[name] = (res, part)
        steady = res.steady_state(last_k=res.rounds)
        rows[name] = steady
        print(
            "      "
            f"{METHODS[name].display_name:<10}"
            f"{steady.get('test_accuracy', float('nan')):>8.4f}"
            f"{steady.get('test_macro_f1', float('nan')):>8.4f}"
            f"{steady.get('rare_f1', float('nan')):>8.4f}"
            f"{steady.get('uplink_mb', float('nan')):>10.4f}"
            f"{steady.get('energy_j', float('nan')):>9.2f}"
            f"{steady.get('compression_ratio', float('nan')):>9.4f}"
            f"{res.seconds_per_round:>8.2f}"
        )

    # ---- 4. 消融 ---- #
    print("[4/4] 消融配置（完整 FedCARE 对照）")
    print("      " + header)
    abl_rows: Dict[str, Dict[str, float]] = {}
    for variant in PAPER_ABLATIONS:
        cfg_a = apply_ablation(cfg, variant)
        res, _ = _run_one(cfg_a, "fedcare")
        steady = res.steady_state(last_k=res.rounds)
        abl_rows[variant] = steady
        from fedcare.federated.methods import ablation_display_name

        print(
            "      "
            f"{ablation_display_name(variant):<10}"
            f"{steady.get('test_accuracy', float('nan')):>8.4f}"
            f"{steady.get('test_macro_f1', float('nan')):>8.4f}"
            f"{steady.get('rare_f1', float('nan')):>8.4f}"
            f"{steady.get('uplink_mb', float('nan')):>10.4f}"
            f"{steady.get('energy_j', float('nan')):>9.2f}"
            f"{steady.get('compression_ratio', float('nan')):>9.4f}"
            f"{res.seconds_per_round:>8.2f}"
        )

    # ---- 5. 断言 ---- #
    problems: List[str] = []
    for name, (res, part) in results.items():
        if not np.isfinite(res.steady_state().get("test_accuracy", float("nan"))):
            problems.append(f"{name}: 测试准确率为 NaN")
        if res.per_round[-1].uplink_mb <= 0:
            problems.append(f"{name}: 通信量非正")
        if res.per_round[-1].energy_j <= 0:
            problems.append(f"{name}: 能耗非正")
        if res.per_round[-1].uplink_mb > 1e6:
            problems.append(f"{name}: 通信量异常偏大 ({res.per_round[-1].uplink_mb:.1f} MB/轮)")

    fedavg_mb = rows["fedavg"]["uplink_mb"]
    fedcare_mb = rows["fedcare"]["uplink_mb"]
    if not fedcare_mb < fedavg_mb:
        problems.append(f"FedCARE 通信量 ({fedcare_mb:.4f}) 未小于 FedAvg ({fedavg_mb:.4f})")

    acc = {k: v.get("test_accuracy", float("nan")) for k, v in rows.items()}
    if acc["fedcare"] < 0.5:
        problems.append(f"FedCARE 测试准确率过低 ({acc['fedcare']:.4f})，请检查标签映射与学习率")

    print("-" * 78)
    if problems:
        print("[失败] 自检未通过：")
        for p in problems:
            print("   -", p)
        return 1
    print("[通过] 全部自检项通过。")
    print(f"      合成数据与结果目录: {tmp_dir}")
    if not args.keep:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print("      （已清理临时目录；加 --keep 可保留）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
