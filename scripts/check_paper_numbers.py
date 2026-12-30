# -*- coding: utf-8 -*-
"""论文数值对照检查：把真实实验结果与论文中报告的数字逐项比对。

用途
----
论文的所有数值来自「模拟值」，需要逐项替换为真实实验数据。
本脚本把论文里出现的每个数字登记为「参考值」，再与
``run_all.py`` 产出的真实结果对照，输出：

* **一致**：真实值与论文参考值差异在容差内；
* **偏离**：差异超出容差（需要修改论文，或调整配置）；
* **缺失**：缺少对应的实验（需要补跑）。

注意
----
本脚本**不修改**任何结果，也不判定「哪个数字对」——
它只是把差异摊开，帮助决定是改论文还是改实验配置。

用法
----
::

    python code/scripts/check_paper_numbers.py --results results/runall_xxx
    python code/scripts/check_paper_numbers.py --results results/runall_xxx --tolerance 0.05
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from _cli import banner

from fedcare.reporting import RunSummary, export_figures, group_by, load_runs
from fedcare.utils.common import setup_logging

# --------------------------------------------------------------------------- #
# 论文参考值登记表
# --------------------------------------------------------------------------- #
@dataclass
class Reference:
    """论文中某个数字的登记项。"""

    table: str          # 所在表/图
    item: str           # 项目名
    paper_value: float  # 论文报告值
    unit: str           # 单位
    #: 从运行摘要中取值的函数
    extract: Callable[[Sequence[RunSummary]], float]
    tolerance: float = 0.05   # 相对容差（5%）


def _pick(runs: Sequence[RunSummary], experiment: str, method: Optional[str] = None,
          variant: Optional[str] = None) -> List[RunSummary]:
    """从全部运行里筛出指定实验/方法/消融配置的子集。"""
    out = [r for r in runs if r.experiment == experiment]
    if method is not None:
        out = [r for r in out if r.method == method]
    if variant is not None:
        out = [r for r in out if r.variant == variant]
    return out


def _mean(values: Sequence[float]) -> float:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(float(v))], dtype=np.float64)
    return float(arr.mean()) if arr.size else float("nan")


def _fallback(primary: Sequence[RunSummary], secondary: Sequence[RunSummary]) -> Sequence[RunSummary]:
    """主实验缺失时退回使用 energy 实验的结果（两者配置一致）。"""
    return primary if primary else secondary


# --------------------------------------------------------------------------- #
# 登记：论文表 2（主要结果，N=50）
# --------------------------------------------------------------------------- #
def build_references() -> List[Reference]:
    """构造论文全部数字的登记表（默认口径：验证集收敛后均值 / 全轮平均）。"""
    refs: List[Reference] = []

    # ---------------- 表 2：主要结果（N=50，100 轮） ---------------- #
    main = lambda m: (lambda runs: _mean([r.steady("val_accuracy") for r in _pick(runs, "main", m)]))
    main_f1 = lambda m: (lambda runs: _mean([r.steady("val_macro_f1") for r in _pick(runs, "main", m)]))
    main_mb = lambda m: (lambda runs: _mean([r.mean_all("uplink_mb") for r in _pick(runs, "main", m)]))
    main_j = lambda m: (lambda runs: _mean([r.mean_all("energy_j") for r in _pick(runs, "main", m)]))

    for method, name, acc, f1, mb, joule, tol_mb in (
        ("fedavg", "FedAvg", 0.952, 0.931, 13.80, 245.7, 0.10),
        ("fedprox", "FedProx", 0.956, 0.937, 13.80, 245.7, 0.10),
        ("topk", "Top-k", 0.961, 0.944, 1.45, 238.4, 0.15),
        ("powersgd", "PowerSGD", 0.964, 0.947, 1.62, 241.2, 0.15),
        ("fedcare", "FedCARE", 0.972, 0.958, 0.79, 95.6, 0.15),
    ):
        refs.append(Reference("表2", f"{name} 准确率", acc, "", main(method)))
        refs.append(Reference("表2", f"{name} 宏F1", f1, "", main_f1(method)))
        refs.append(Reference("表2", f"{name} 通信量", mb, "MB/轮", main_mb(method), tol_mb))
        refs.append(Reference("表2", f"{name} 能耗", joule, "J/轮", main_j(method), 0.10))

    # ---------------- 表 3：集群规模（FedAvg / FedCARE 准确率） ---------------- #
    def swarm_acc(method: str, n: int) -> Callable[[Sequence[RunSummary]], float]:
        def _f(runs: Sequence[RunSummary]) -> float:
            sub = [r for r in _pick(runs, "swarm", method) if int(r.n_clients) == int(n)]
            return _mean([r.steady("val_accuracy") for r in sub])
        return _f

    for n, avg_acc, care_acc, care_mb, care_j in (
        (10, 0.938, 0.964, 0.76, 92.1),
        (20, 0.943, 0.967, 0.77, 93.5),
        (30, 0.947, 0.969, 0.78, 94.3),
        (40, 0.949, 0.971, 0.78, 95.0),
        (50, 0.952, 0.972, 0.79, 95.6),
    ):
        refs.append(Reference("表3", f"N={n} FedAvg 准确率", avg_acc, "", swarm_acc("fedavg", n)))
        refs.append(Reference("表3", f"N={n} FedCARE 准确率", care_acc, "", swarm_acc("fedcare", n)))

        def _care_mb(nn: int = n) -> Callable[[Sequence[RunSummary]], float]:
            return lambda runs: _mean([
                r.mean_all("uplink_mb")
                for r in _pick(runs, "swarm", "fedcare") if int(r.n_clients) == int(nn)
            ])

        def _care_j(nn: int = n) -> Callable[[Sequence[RunSummary]], float]:
            return lambda runs: _mean([
                r.mean_all("energy_j")
                for r in _pick(runs, "swarm", "fedcare") if int(r.n_clients) == int(nn)
            ])

        refs.append(Reference("表3", f"N={n} FedCARE 通信量", care_mb, "MB/轮", _care_mb(), 0.15))
        refs.append(Reference("表3", f"N={n} FedCARE 能耗", care_j, "J/轮", _care_j(), 0.10))

    # ---------------- 表 4：消融 ---------------- #
    def abl(key: str, variant: str) -> Callable[[Sequence[RunSummary]], float]:
        return lambda runs: _mean([r.steady(key) for r in _pick(runs, "ablation", variant=variant)])

    def abl_rare(variant: str) -> Callable[[Sequence[RunSummary]], float]:
        def _f(runs: Sequence[RunSummary]) -> float:
            vals = []
            for r in _pick(runs, "ablation", variant=variant):
                classes = r.raw.get("rare_classes") or ["Spoofing", "MQTT"]
                per = [r.per_class_f1(str(c)) for c in classes]
                per = [v for v in per if np.isfinite(v)]
                if per:
                    vals.append(float(np.mean(per)))
            return _mean(vals)
        return _f

    def abl_mb(variant: str) -> Callable[[Sequence[RunSummary]], float]:
        return lambda runs: _mean([
            r.mean_all("uplink_mb") for r in _pick(runs, "ablation", variant=variant)
        ])

    for variant, name, acc, f1, mb, rare in (
        ("full", "完整 FedCARE", 0.972, 0.958, 0.79, 0.894),
        ("no_compression", "移除自适应压缩", 0.968, 0.952, 5.92, 0.881),
        ("no_coverage", "移除覆盖感知选择", 0.954, 0.916, 0.82, 0.771),
        ("no_fairness", "移除公平性调整", 0.970, 0.955, 0.79, 0.889),
        ("no_error_feedback", "移除误差反馈", 0.965, 0.947, 0.79, 0.873),
    ):
        refs.append(Reference("表4", f"{name} 准确率", acc, "", abl("val_accuracy", variant)))
        refs.append(Reference("表4", f"{name} 宏F1", f1, "", abl("val_macro_f1", variant)))
        refs.append(Reference("表4", f"{name} 通信量", mb, "MB/轮", abl_mb(variant), 0.15))
        refs.append(Reference("表4", f"{name} 稀有类F1", rare, "", abl_rare(variant)))

    # ---------------- 表 5：收敛轮数 ---------------- #
    def conv(method: str, threshold: str) -> Callable[[Sequence[RunSummary]], float]:
        def _f(runs: Sequence[RunSummary]) -> float:
            vals: List[float] = []
            for r in _pick(runs, "converge", method):
                v = r.rounds_to_reach(threshold)
                vals.append(float(r.rounds if v is None else v))
            return _mean(vals)
        return _f

    for method, name, r90, r95 in (
        ("fedavg", "FedAvg", 12.0, 38.0),
        ("fedprox", "FedProx", 11.0, 34.0),
        ("fedcare", "FedCARE", 8.0, 24.0),
    ):
        refs.append(Reference("表5", f"{name} 达到90%轮数", r90, "轮", conv(method, "0.9000"), 0.30))
        refs.append(Reference("表5", f"{name} 达到95%轮数", r95, "轮", conv(method, "0.9500"), 0.30))

    # ---------------- 表 6：能耗分解 ---------------- #
    def energy_item(key: str, method: str) -> Callable[[Sequence[RunSummary]], float]:
        def _f(runs: Sequence[RunSummary]) -> float:
            sub = _pick(runs, "energy", method) or _pick(runs, "main", method)
            return _mean([r.energy(key) for r in sub])
        return _f

    refs += [
        Reference("表6", "FedAvg 参与设备数", 50.0, "台", energy_item("n_participants", "fedavg"), 0.05),
        Reference("表6", "FedCARE 参与设备数", 20.0, "台", energy_item("n_participants", "fedcare"), 0.05),
        Reference("表6", "FedAvg 本地计算能耗", 172.4, "J/轮", energy_item("compute_j", "fedavg"), 0.10),
        Reference("表6", "FedCARE 本地计算能耗", 68.2, "J/轮", energy_item("compute_j", "fedcare"), 0.15),
        Reference("表6", "FedAvg 通信能耗", 73.3, "J/轮", energy_item("comm_j", "fedavg"), 0.15),
        Reference("表6", "FedCARE 通信能耗", 27.4, "J/轮", energy_item("comm_j", "fedcare"), 0.20),
        Reference("表6", "FedAvg 总能耗", 245.7, "J/轮", energy_item("total_j", "fedavg"), 0.10),
        Reference("表6", "FedCARE 总能耗", 95.6, "J/轮", energy_item("total_j", "fedcare"), 0.10),
    ]

    # ---------------- 正文关键数字 ---------------- #
    def ratio_drop() -> Callable[[Sequence[RunSummary]], float]:
        def _f(runs: Sequence[RunSummary]) -> float:
            a = _mean([r.mean_all("uplink_mb") for r in _pick(runs, "main", "fedavg")])
            b = _mean([r.mean_all("uplink_mb") for r in _pick(runs, "main", "fedcare")])
            return float("nan") if not (a and np.isfinite(a) and np.isfinite(b)) else (1.0 - b / a) * 100.0
        return _f

    def energy_drop() -> Callable[[Sequence[RunSummary]], float]:
        def _f(runs: Sequence[RunSummary]) -> float:
            a = _mean([r.mean_all("energy_j") for r in _pick(runs, "main", "fedavg")])
            b = _mean([r.mean_all("energy_j") for r in _pick(runs, "main", "fedcare")])
            return float("nan") if not (a and np.isfinite(a) and np.isfinite(b)) else (1.0 - b / a) * 100.0
        return _f

    def acc_gain() -> Callable[[Sequence[RunSummary]], float]:
        def _f(runs: Sequence[RunSummary]) -> float:
            a = _mean([r.steady("val_accuracy") for r in _pick(runs, "main", "fedavg")])
            b = _mean([r.steady("val_accuracy") for r in _pick(runs, "main", "fedcare")])
            return float("nan") if not (np.isfinite(a) and np.isfinite(b)) else (b - a) * 100.0
        return _f

    refs += [
        Reference("正文", "通信量降幅", 94.3, "%", ratio_drop(), 0.15),
        Reference("正文", "能耗降幅", 61.1, "%", energy_drop(), 0.15),
        Reference("正文", "准确率提升", 2.0, "百分点", acc_gain(), 1.00),
    ]
    return refs


# --------------------------------------------------------------------------- #
# 检查
# --------------------------------------------------------------------------- #
def check(runs: Sequence[RunSummary], tolerance_scale: float = 1.0) -> Tuple[List[str], List[str], List[str]]:
    """执行对照检查，返回 ``(ok, deviate, missing)`` 三组文本行。"""
    ok: List[str] = []
    deviate: List[str] = []
    missing: List[str] = []

    for ref in build_references():
        try:
            actual = float(ref.extract(runs))
        except Exception as exc:  # 数据缺失/结构不符
            missing.append(f"{ref.table:4s} {ref.item:26s} 论文={ref.paper_value:>8.3f} {ref.unit}"
                           f"   （取值失败: {type(exc).__name__}）")
            continue
        if not np.isfinite(actual):
            missing.append(f"{ref.table:4s} {ref.item:26s} 论文={ref.paper_value:>8.3f} {ref.unit}"
                           f"   实测=---（缺少对应实验）")
            continue
        tol = ref.tolerance * float(tolerance_scale)
        denom = abs(ref.paper_value) if abs(ref.paper_value) > 1e-12 else 1.0
        rel = abs(actual - ref.paper_value) / denom
        line = (f"{ref.table:4s} {ref.item:26s} 论文={ref.paper_value:>8.3f} "
                f"实测={actual:>8.3f} {ref.unit:5s} 相对偏差={rel * 100:6.2f}%")
        (ok if rel <= tol else deviate).append(line)
    return ok, deviate, missing


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="论文数值对照检查")
    parser.add_argument("--results", required=True, help="run_all.py 的输出目录")
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="容差缩放系数（1.0 = 使用登记表内置容差）")
    parser.add_argument("--show-ok", action="store_true", help="同时列出一致的项")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)

    setup_logging(args.log_level)
    runs = load_runs(Path(args.results))
    if not runs:
        print("[错误] 结果目录为空")
        return 2

    banner("论文数值对照检查")
    print(f"结果目录 : {args.results}")
    print(f"运行摘要 : {len(runs)} 条")
    by_exp = group_by(runs, "experiment")
    print("实验覆盖 : " + ", ".join(f"{k[0]}({len(v)})" for k, v in sorted(by_exp.items())))
    print(f"容差系数 : {args.tolerance}")
    print()

    ok, deviate, missing = check(runs, args.tolerance)

    print(f"【需要修改论文或配置】共 {len(deviate)} 项超出容差")
    print("-" * 100)
    for line in deviate:
        print("  " + line)
    print()
    print(f"【缺少实验数据】共 {len(missing)} 项")
    print("-" * 100)
    for line in missing:
        print("  " + line)
    print()
    print(f"【在容差内】共 {len(ok)} 项")
    print("-" * 100)
    if args.show_ok:
        for line in ok:
            print("  " + line)
    else:
        print("  （加 --show-ok 查看明细）")

    print()
    print("=" * 100)
    print("说明：论文中的数值为投稿前的模拟值，必须逐一替换为真实实验结果。")
    print("      本报告只呈现差异；请据此决定「修改论文数值」还是「调整实验配置重跑」。")
    print("      能耗/通信量的口径差异见 docs/ENERGY_MODEL.md。")
    return 0 if not deviate and not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
