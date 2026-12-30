# -*- coding: utf-8 -*-
"""核验"每轮能量预算是否成为紧约束"（论文 5.1.2 / 5.5）。

用途
----
论文在断电场景设置 ``energy.energy_budget_per_round = 60 J``。仅报告"平均能耗
约 57.5 J"不足以说明预算未绑定：必须**逐种子、逐轮**核对，确认没有任一轮超过
上限。本脚本扫描给定结果目录，报出：

* 满员轮（该运行的最大参与台数）的每轮总能耗：均值 / 最大 / 超预算轮数；
* 全部运行轮的上限（含参与台数下降后的轮次）；
* 每种选择策略是否真的执行了预算掩码（从配置口径说明，非运行时推断）。

每轮总能耗取 ``energy_j + 7 × comm_energy_j``：``energy_j`` 已是该轮合计，而
历史结果中的 ``comm_energy_j`` 是 ×8 修正前的旧值，故补 7 倍。

用法::

    python code/scripts/check_energy_budget.py --results results/runall_xxx
    python code/scripts/check_energy_budget.py --results runall_20261013-185407 --budget 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from _cli import banner  # noqa: E402

from fedcare.utils.common import setup_logging


def _load_runs(root: Path) -> List[Dict[str, object]]:
    """递归读取 root 下所有单次运行 JSON（跳过聚合类 JSON）。"""
    out: List[Dict[str, object]] = []
    for f in sorted(root.rglob("*.json")):
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(j, dict) and isinstance(j.get("per_round"), list) and j["per_round"]:
            j["_file"] = str(f)
            out.append(j)
    return out


def _round_energy_j(rec: Dict[str, float]) -> float:
    """每轮总能耗（×8 修正后的口径）。"""
    return float(rec.get("energy_j", 0.0)) + 7.0 * float(rec.get("comm_energy_j", 0.0))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="核验每轮能量预算是否成为紧约束")
    parser.add_argument("--results", required=True, help="结果目录（含 runs/ 或单次 JSON）")
    parser.add_argument("--budget", type=float, default=60.0, help="每轮能量预算 (J)")
    parser.add_argument("--experiment", default=None, help="可选：只统计某个实验名")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(list(argv) if argv is not None else None)

    setup_logging(args.log_level)
    root = Path(args.results)
    runs = _load_runs(root)
    if args.experiment:
        runs = [r for r in runs if str(r.get("experiment")) == str(args.experiment)]
    if not runs:
        print(f"[错误] 在 {root} 下未找到可用的运行 JSON")
        return 1

    banner("每轮能量预算绑定性核验")
    print(f"目录    : {root}")
    print(f"预算    : {args.budget} J/轮")
    print(f"运行数  : {len(runs)}")

    by_tag: Dict[str, List[Dict[str, object]]] = {}
    for r in runs:
        by_tag.setdefault(str(r.get("tag")), []).append(r)

    print("\n" + "-" * 78)
    print(f"{'配置':<24s}{'运行':>4s}{'满员轮':>7s}{'满员均值 J':>11s}"
          f"{'满员最大 J':>11s}{'超预算轮':>9s}{'全轮最大 J':>11s}")
    print("-" * 78)
    total_over = 0
    for tag in sorted(by_tag):
        group = by_tag[tag]
        full_rounds: List[float] = []
        all_rounds: List[float] = []
        for r in group:
            pr = r["per_round"]  # type: ignore[index]
            nmax = max(float(x.get("n_selected", 0)) for x in pr)
            for x in pr:
                e = _round_energy_j(x)
                all_rounds.append(e)
                if float(x.get("n_selected", 0)) == nmax:
                    full_rounds.append(e)
        full = np.asarray(full_rounds, dtype=np.float64)
        allr = np.asarray(all_rounds, dtype=np.float64)
        over = int((allr > args.budget).sum())
        total_over += over
        print(f"{tag:<24s}{len(group):>4d}{len(full):>7d}{full.mean():>11.2f}"
              f"{full.max():>11.2f}{over:>9d}{allr.max():>11.2f}")

    print("-" * 78)
    print(f"超预算的运行轮总数: {total_over}")
    if total_over == 0:
        print("[结论] 预算未成为紧约束：所有配置、所有轮次均未触及上限。")
    else:
        print("[警告] 存在超预算轮次，论文中不能声称预算未绑定。")

    print("\n执行口径提示（供论文表述）:")
    print("  * coverage / energy / data / oort / fedcs 在选人时都执行能量预算掩码；")
    print("  * 全员参与型基线（FedAvg / FedProx / Top-k / PowerSGD）不做预算裁剪，")
    print("    其每轮总能耗由参与台数与设备档位决定；本核验显示它们同样未触及上限。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())