# -*- coding: utf-8 -*-
"""全体设备每轮能耗的解析标定（论文 5.5 的三档能耗来源）。

**为什么需要这个脚本**
``calibrate_emergency.py`` 的「表 B」统计的是**实际被选中的设备**，含选择偏差
（覆盖选择会偏向低频、小样本设备）。论文 §5.5 需要的是**设备属性**层面的每档
能耗，应当对全体 50 台逐台解析计算，与"本轮选了谁"无关。

本脚本只做三件事：

1. 用 ``build_server`` 建池（**复用服务器自己的 RNG**，因此档位与运行时一致）；
2. 按 ``E_comp = κ·f²·C·E_local·|D_i|`` + ``E_comm`` 逐台计算每轮能耗；
3. 输出三档均值±标准差、全员参与时的每轮总能耗、以及电池可支撑轮数。

**不写任何结果目录**，只打印（可选 ``--json`` 落盘一份供论文核对）。

用法::

    python code/scripts/calibrate_population.py --seeds 0,1,2,3,4
    python code/scripts/calibrate_population.py --json _paper/calib_population.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from _cli import banner  # noqa: E402

from fedcare.config import ExperimentConfig
from fedcare.federated.energy import comm_energy_j, compute_energy_j
from fedcare.federated.methods import METHODS
from fedcare.federated.server import build_server
from fedcare.utils.common import setup_logging
from fedcare.utils.repro import seed_everything

#: 典型上行载荷（FedCARE 压缩后，字节）。仅用于通信能耗，占总能耗约 2%。
DEFAULT_UPLINK_BYTES = 10_400
#: 下行广播为完整模型（773 个参数组的稠密更新 21.6 KB，按 [64,32,16] MLP 计）。
DEFAULT_DOWNLINK_BYTES = 22_104


def _per_device_energy(srv, *, uplink_bytes: int, downlink_bytes: int,
                       local_epochs: int) -> np.ndarray:
    """全体设备本轮能耗（J），顺序与 ``srv.profiles`` 一致。"""
    ec = srv.energy_accountant
    out = []
    for i, prof in enumerate(srv.profiles):
        comp = compute_energy_j(
            freq_ghz=float(prof.freq_ghz),
            cycles=ec.cycles,
            local_epochs=int(local_epochs),
            n_samples=int(srv.states[i].n_samples),
            kappa=float(ec.cfg.kappa),
        )
        comm = comm_energy_j(
            uplink_bytes=int(uplink_bytes),
            downlink_bytes=int(downlink_bytes),
            uplink_mbps=float(prof.uplink_mbps),
            downlink_mbps=float(prof.downlink_mbps),
            p_tx=float(ec.cfg.p_tx),
            p_rx=float(ec.cfg.p_rx),
        )
        out.append(float(comp + comm))
    return np.asarray(out, dtype=np.float64)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="全体设备每轮能耗的解析标定")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="种子列表，逗号分隔")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--uplink-bytes", type=int, default=DEFAULT_UPLINK_BYTES)
    parser.add_argument("--downlink-bytes", type=int, default=DEFAULT_DOWNLINK_BYTES)
    parser.add_argument("--json", default=None, help="可选：把结果写入该 JSON 文件")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(list(argv) if argv is not None else None)

    setup_logging(args.log_level)
    seeds: List[int] = [int(s) for s in str(args.seeds).split(",") if str(s).strip()]

    banner("全体设备每轮能耗（解析标定）")
    print(f"种子      : {seeds}")
    print(f"载荷      : 上行 {args.uplink_bytes} B / 下行 {args.downlink_bytes} B")

    per_seed = []
    for seed in seeds:
        cfg = ExperimentConfig()
        if args.data_root:
            cfg.data.root = str(args.data_root)
        if args.cache_dir:
            cfg.data.cache_dir = str(args.cache_dir)
        mcfg = METHODS["fedavg"].apply(cfg)
        mcfg.train.rounds = 1
        mcfg.train.parallel_clients = 0
        seed_everything(int(seed))
        srv = build_server(mcfg, method="fedavg", seed=int(seed))
        tiers = np.asarray([int(p.tier) for p in srv.profiles])
        energy = _per_device_energy(
            srv,
            uplink_bytes=int(args.uplink_bytes),
            downlink_bytes=int(args.downlink_bytes),
            local_epochs=int(mcfg.train.local_epochs),
        )
        row = {
            "seed": int(seed),
            "counts": {int(t): int((tiers == t).sum()) for t in (0, 1, 2)},
            "tier_mean_j": {int(t): float(energy[tiers == t].mean()) for t in (0, 1, 2)},
            "total_full_j": float(energy.sum()),
        }
        per_seed.append(row)
        print(f"  seed {seed}: 台数 {row['counts']} | "
              f"档位0 {row['tier_mean_j'][0]:.3f} 档位1 {row['tier_mean_j'][1]:.3f} "
              f"档位2 {row['tier_mean_j'][2]:.3f} J | 全员合计 {row['total_full_j']:.2f} J")

    print("\n" + "-" * 74)
    print("三档每轮能耗（全体设备，与选择无关）")
    print("-" * 74)
    tier_mean, tier_std = {}, {}
    for t in (0, 1, 2):
        vals = np.asarray([r["tier_mean_j"][t] for r in per_seed], dtype=np.float64)
        tier_mean[t], tier_std[t] = float(vals.mean()), float(vals.std(ddof=1) if len(vals) > 1 else 0.0)
        print(f"  档位 {t}: {tier_mean[t]:.3f} ± {tier_std[t]:.3f} J/轮")
    tot = np.asarray([r["total_full_j"] for r in per_seed], dtype=np.float64)
    print(f"\n  全员参与 50 台每轮总能耗: {tot.mean():.2f} ± "
          f"{tot.std(ddof=1) if len(tot) > 1 else 0.0:.2f} J")
    print(f"  高频/低频 能耗倍数: {tier_mean[0] / tier_mean[2]:.2f}×")

    print("\n  电池可支撑的参与轮数（按各档均值）:")
    for t in (0, 1, 2):
        e = tier_mean[t]
        print(f"    档位 {t}: 60 J→{60 / e:5.0f} 轮 | 52 J→{52 / e:5.0f} 轮 | 45 J→{45 / e:5.0f} 轮")

    out = {
        "note": "全体 50 台设备每轮能耗（解析）；档位取自 server.profiles，与运行时一致",
        "seeds": seeds,
        "payload_bytes": {"uplink": int(args.uplink_bytes), "downlink": int(args.downlink_bytes)},
        "per_seed": per_seed,
        "tier_mean_j": {str(k): tier_mean[k] for k in tier_mean},
        "tier_std_j": {str(k): tier_std[k] for k in tier_std},
        "total_full_j": float(tot.mean()),
        "total_full_std_j": float(tot.std(ddof=1) if len(tot) > 1 else 0.0),
        "high_over_low": float(tier_mean[0] / tier_mean[2]),
    }
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[完成] 已写出 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())