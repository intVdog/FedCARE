# -*- coding: utf-8 -*-
"""紧急模式（断电场景）参数标定探针。

**只读标定，不产生论文数据。** 用途：在写死紧急模式的电量档位之前，
先量出真实数据下每台监护仪每轮的实际能耗与枯竭规律，据此反推
``sim.tier_battery_kj`` 与 ``energy.energy_budget_per_round``。

用法::

    python code/scripts/calibrate_emergency.py --rounds 10 --seed 0

输出：每轮参与台数、能耗、可行台数，以及两档口径的每台每轮能耗：

* **表 A**：全体 50 台设备的解析能耗（只由 (f_i, |D_i|) 决定，与选择无关）；
* **表 B**：实际参与子集的实测能耗（含覆盖选择带来的选择偏差）。

以及由此反推的电池容量需求（20 台策略 vs 全员参与两种口径分开给出）。
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from _cli import banner  # noqa: E402

from fedcare.config import ExperimentConfig

from fedcare.federated.methods import METHODS
from fedcare.federated.server import build_server
from fedcare.utils.common import setup_logging
from fedcare.utils.repro import seed_everything


def _client_round_energy(server) -> float:
    """本批运行中每台设备每轮的平均能耗（J）。"""
    per = []
    for rnd in server.energy_accountant.per_round:
        for b in rnd.values():
            per.append(float(b.total_j))
    return float(statistics.mean(per)) if per else float("nan")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="紧急模式参数标定探针（不产论文数据）")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", default="fedcare")
    parser.add_argument("--target-rounds", type=int, default=100,
                        help="正式训练的轮数，用于反推档位（默认 100）")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)

    setup_logging(args.log_level)
    cfg = ExperimentConfig()
    if args.data_root:
        cfg.data.root = str(args.data_root)
    if args.cache_dir:
        cfg.data.cache_dir = str(args.cache_dir)

    banner("紧急模式参数标定探针")
    print(f"方法      : {args.method}")
    print(f"轮数      : {args.rounds}（正式训练按 {args.target_rounds} 轮反推档位）")
    print(f"缓存      : {cfg.data.cache_dir}")

    # 标定阶段使用"电量充足 + 预算充足"，只测量真实能耗，不触发任何截断。
    cfg.sim.tier_battery_kj = [1e9, 1e9, 1e9]
    cfg.energy.energy_budget_per_round = 1e12
    mcfg = METHODS[args.method].apply(cfg)
    mcfg.train.rounds = int(args.rounds)
    mcfg.train.parallel_clients = 0

    seed_everything(int(args.seed))
    server = build_server(mcfg, method=args.method, seed=int(args.seed))
    result = server.run(log_every=0)

    #: 档位归属必须取自服务器内部建池的结果。
    #:
    #: 2026-10-26 修正：此前这里用 ``np.random.default_rng(seed)`` 重新建一次
    #: 设备档位，而服务器建池用的是**已经推进过**的 ``self.rng``
    #: （``server.py:255``），两者随机流不同 —— 实测 50 台里有 33 台档位被标错，
    #: 于是"按档位分解"把三档混匀，任何一组的均值都趋近全体均值，
    #: 造成了"三档几乎持平"的假象。修正后直接复用 ``server.profiles``。
    profs = server.profiles
    tiers = [int(p.tier) for p in profs]

    per_client = _client_round_energy(server)
    print("\n" + "-" * 78)
    print("实测结果")
    print("-" * 78)
    print(f"  每台每轮平均能耗            : {per_client:.4f} J")
    print(f"  每轮参与台数（均值）        : "
          f"{statistics.mean([len(r) for r in server.energy_accountant.per_round]):.1f}")
    print(f"  每轮总能耗（均值）          : "
          f"{statistics.mean([sum(b.total_j for b in r.values()) for r in server.energy_accountant.per_round]):.4f} J")
    print(f"  各轮 val_acc                : "
          f"{[round(m.val_accuracy, 4) for m in result.per_round][:6]} ...")

    # ------------------------------------------------------------------ #
    # 表 A：全体设备（50 台）的解析能耗
    # ------------------------------------------------------------------ #
    # 每台设备的能耗只由 (f_i, |D_i|, 载荷字节) 决定，属于设备属性，
    # 与"本轮恰好选了谁"无关。用它作为电池标定的基准，可以避免
    # "只统计被选中设备"带来的选择偏差（覆盖选择会偏向低频/小样本设备）。
    last_round = server.comm_accountant.rounds[-1] if server.comm_accountant.rounds else None
    rec_by_client = {int(r.client_id): r for r in last_round.records} if last_round else {}
    ups = [int(r.model_true_bytes) for r in rec_by_client.values()] or [0]
    downs = [int(r.downlink_bytes) for r in rec_by_client.values()] or [0]
    med_up = int(statistics.median(ups))
    med_down = int(statistics.median(downs))

    pop_total: Dict[int, List[float]] = {}
    pop_compute: Dict[int, List[float]] = {}

    for i, prof in enumerate(profs):
        rec = rec_by_client.get(i)
        up = int(rec.model_true_bytes) if rec is not None else med_up
        down = int(rec.downlink_bytes) if rec is not None else med_down
        b = server.energy_accountant.local_energy(
            prof,
            n_samples=int(server.states[i].n_samples),
            uplink_bytes=up,
            downlink_bytes=down,
        )
        t = int(prof.tier)
        pop_total.setdefault(t, []).append(float(b.total_j))
        pop_compute.setdefault(t, []).append(float(b.compute_j))


    print("\n" + "-" * 78)
    print("表 A｜全体 50 台设备的解析能耗（电池标定基准，与选择无关）")
    print("-" * 78)
    print(f"{'档位':<6s}{'f(GHz)':>8s}{'台数':>6s}{'计算(J)':>10s}{'合计(J)':>10s}{'相对高档':>10s}")
    base_mean = statistics.mean(pop_total[sorted(pop_total)[0]]) if pop_total else 0.0
    for t in sorted(pop_total):
        f = float(cfg.sim.tier_freq_ghz[t])
        e = statistics.mean(pop_total[t])
        c = statistics.mean(pop_compute[t])
        print(f"{t:<6d}{f:>8.1f}{len(pop_total[t]):>6d}{c:>10.3f}{e:>10.3f}"
              f"{(e / base_mean if base_mean else float('nan')):>9.2f}×")

    all_totals = [x for t in pop_total for x in pop_total[t]]
    total_full = float(sum(all_totals))
    print(f"\n  全员参与（50 台）每轮总能耗（解析）: {total_full:.2f} J")
    print(f"  计算项占 {100.0 * sum(x for t in pop_compute for x in pop_compute[t]) / max(total_full, 1e-9):.1f}%"
          f"，通信项占 {100.0 - 100.0 * sum(x for t in pop_compute for x in pop_compute[t]) / max(total_full, 1e-9):.1f}%")
    print(f"  60 J/轮预算在全员参与时{'会' if total_full > 60.0 else '不会'}成为紧约束")

    # ------------------------------------------------------------------ #
    # 表 B：实际参与子集（本轮被选中的设备，含选择偏差）
    # ------------------------------------------------------------------ #
    print("\n  表 B｜实际参与子集的实测能耗（FedCARE 每轮选 20 台，含选择偏差）:")
    freq_by_tier = {int(t): float(f) for t, f in enumerate(cfg.sim.tier_freq_ghz)}
    sums: Dict[int, List[float]] = {}
    for rnd in server.energy_accountant.per_round:
        for cid, b in rnd.items():
            sums.setdefault(int(profs[cid].tier), []).append(float(b.total_j))
    for tier in sorted(sums):
        vals = sums[tier]
        print(f"    档位 {tier}（f={freq_by_tier.get(tier, float('nan'))} GHz）: "
              f"{tiers.count(tier)} 台在册 / 参与 {len(vals)} 人次，"
              f"均值 {statistics.mean(vals):.4f} J/轮，最大 {max(vals):.4f} J/轮")

    # ------------------------------------------------------------------ #
    # 电池容量需求
    # ------------------------------------------------------------------ #
    print("\n" + "-" * 78)
    print("电池容量需求（按表 A 的解析能耗反推）")
    print("-" * 78)
    print("  说明：正式实验为 100 轮、每轮 20/50 台参与 → 每台设备平均参与约 40 轮；")
    print("        全员参与（50 台）时每台每轮都要耗电，约 50 轮即耗尽 —— 两条口径要分开看。\n")
    for t in sorted(pop_total):
        e = statistics.mean(pop_total[t])
        print(f"  档位{t}（每轮 {e:.3f} J）:")
        print(f"    20 台策略（每台约 40 轮）需电量 {40.0 * e:6.1f} J；"
              f"若容量取 60/52/45 J 分别可支撑 {60.0 / e:5.0f}/{52.0 / e:5.0f}/{45.0 / e:5.0f} 个参与轮")
        print(f"    全员参与：容量 60 J 可支撑 {60.0 / e:5.0f} 轮后耗尽")

    total_per_round = statistics.mean(
        [sum(b.total_j for b in r.values()) for r in server.energy_accountant.per_round]
    )
    print(f"\n  参考：当前配置（FedCARE 20 台）每轮实测总能耗 {total_per_round:.3f} J")
    print("\n[提示] 电池与预算的取值口径见 code/configs/emergency.json 的注释；"
          "重标定时按上面的「表 A」填 sim.tier_battery_kj。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
