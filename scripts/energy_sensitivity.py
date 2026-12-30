#!/usr/bin/env python
"""通信能耗占比对每样本周期数 C_i 的敏感性分析（回应审稿意见 2.3）。

论文 Table 7 给出 C_i = 1e6 下两种口径的「通信能耗 / 总能耗」。由于
计算能耗与 C_i 成正比、通信能耗与之无关，占比可以直接解析重算：

    share(C) = comm / (comm + (total - comm) * C / C_base)

因此本脚本不需要重跑任何实验。

用法:
    python code/scripts/energy_sensitivity.py
    python code/scripts/energy_sensitivity.py --out results/energy_sensitivity.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

#: 论文所用假设：每样本 1e6 周期。
C_BASE = 1e6
#: 1.08e4 = [64,32,16] MLP 的纯 MAC 数（43*64+64*32+32*16+16*6 = 5408 MAC，
#: 按每 MAC 2 周期计），作为「完全不计特征抽取开销」的下界参照。
C_GRID = (1.08e4, 1e5, 1e6, 1e7)

#: 论文 Table 7（\label{tab:energy}）的「通信能耗, 总能耗」，单位 J，五种子均值。
TABLE7 = {
    "deployment": {"FedAvg": (1.86, 57.62), "FedCARE": (0.52, 20.99)},
    "equal_budget": {"FedAvg": (0.74, 22.91), "FedCARE": (0.52, 20.99)},
}


def share(comm: float, total: float, C: float) -> float:
    """通信能耗在给定 C_i 下占学习能耗的比例。"""
    compute = total - comm
    return comm / (comm + compute * C / C_BASE)


def reduction_limits(ca: float, ta: float, cb: float, tb: float):
    """FedCARE 相对 FedAvg 的总能耗降幅在 C->0 与 C->inf 的极限。

    降幅随 C_i 单调递减，故实际降幅落在这两个端点之间。
    """
    at_zero = 1.0 - cb / ca                       # 计算项消失，只剩通信项
    at_inf = 1.0 - (tb - cb) / (ta - ca)          # 通信项可忽略，只剩计算项
    return at_zero, at_inf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="可选：把结果写入 JSON")
    args = ap.parse_args()

    report = {"C_base": C_BASE, "C_grid": list(C_GRID), "protocols": {}}

    for proto, rows in TABLE7.items():
        print(f"\n=== {proto}  (C_i = {C_BASE:.0e}) ===")
        print(f"{'method':<9}" + "".join(f"{c:>12.3g}" for c in C_GRID))
        for name, (comm, total) in rows.items():
            print(f"{name:<9}" + "".join(f"{100*share(comm, total, c):>11.2f}%" for c in C_GRID))
        report["protocols"][proto] = {
            name: {
                "comm_j": comm,
                "compute_j": total - comm,
                "total_j": total,
                "share_pct": {f"{c:.3g}": 100 * share(comm, total, c) for c in C_GRID},
            }
            for name, (comm, total) in rows.items()
        }

    print("\n=== 与 C_i 无关的量 ===")
    for proto, rows in TABLE7.items():
        (ca, ta), (cb, tb) = rows["FedAvg"], rows["FedCARE"]
        at_zero, at_inf = reduction_limits(ca, ta, cb, tb)
        print(f"{proto}: 通信能耗 {cb:.2f} J vs {ca:.2f} J，低 {100*(1-cb/ca):.1f}%（不随 C_i 变）")
        print(f"{proto}: 总能耗降幅在任意 C_i>0 上落于 "
              f"[{100*min(at_zero, at_inf):.1f}%, {100*max(at_zero, at_inf):.1f}%]，"
              f"C_i={C_BASE:.0e} 时为 {100*(1-tb/ta):.1f}%")
        report["protocols"][proto]["reduction_bound_pct"] = sorted(
            [100 * at_zero, 100 * at_inf]
        )

    if args.out:
        dest = Path(args.out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n已写入 {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
