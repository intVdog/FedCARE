# -*- coding: utf-8 -*-
"""Oort 对齐（补 ①兜底+清零 ③归一化 ④探索权重/窗口 ⑤pacer 节奏）后重跑全部实验。

分组（便于并行）::

    main      : main(5) + converge(5)              = 10 次
    poison    : 投毒 10%/20%                        = 10 次
    inflate   : 膨胀 k=2/5/10（恶意比例 20%）        = 15 次
    emergency : 断电应急(5) + 供电恢复(5)            = 10 次

等预算口径与主实验对 Oort 逐位相同（无 full_participation 覆盖），故不重复运行。

用法::

    python code/scripts/rerun_oort_aligned.py --group main --workers 6 --tag oortalign
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence


def _setup():
    sys.path.insert(0, r"E:\Code_data\MLearning\FedCARE\code")
    sys.path.insert(0, r"E:\Code_data\MLearning\FedCARE\code\scripts")
    sys.stdout.reconfigure(encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    _setup()
    from fedcare.config import load_config
    from fedcare.federated.methods import METHODS
    from fedcare.utils.common import get_logger
    from fedcare.utils.repro import seed_everything
    from scripts.run_all import (
        CONVERGE_EVAL_EVERY, INFLATION_FACTORS, POISON_FRACTIONS,
        _selection_method_config, execute, run_dir,
    )

    ap = argparse.ArgumentParser(description="Oort 对齐后重跑")
    ap.add_argument("--group", choices=("main", "poison", "inflate", "emergency"), required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="oortalign")
    args = ap.parse_args(list(argv) if argv is not None else None)

    WD = Path(r"E:\Code_data\MLearning\FedCARE")
    seeds = [int(s) for s in str(args.seeds).split(",") if str(s).strip()]

    def base_cfg(path=None):
        cfg = load_config(str(path) if path else None, None)
        cfg.data.root = str(WD / "data")
        cfg.data.cache_dir = ""
        cfg.train.rounds = 100
        cfg.train.parallel_clients = int(args.workers)
        cfg.log_level = "WARNING"
        return cfg

    cfg = base_cfg()
    cfg_em = base_cfg(WD / "code" / "configs" / "emergency.json")

    logger = get_logger(f"oortalign_{args.group}")
    out_root = run_dir(str(WD / "results"), f"{args.tag}_{args.group}")
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    done = 0

    def run(mcfg, *, experiment: str, tag: str) -> None:
        nonlocal done
        for seed in seeds:
            rec = execute(mcfg, method="oort", seed=seed, display="Oort",
                          experiment=experiment, tag=tag, runs_dir=runs_dir)
            if rec is not None:
                done += 1
                print(f"[{args.group}] {experiment}/{tag} seed={seed} done", flush=True)

    spec = METHODS["oort"]
    if args.group == "main":
        run(spec.apply(cfg), experiment="main", tag="oort")
        ccfg = spec.apply(cfg)
        ccfg.train.test_eval_every = int(CONVERGE_EVAL_EVERY)
        run(ccfg, experiment="converge", tag="oort")
    elif args.group == "poison":
        for frac in POISON_FRACTIONS:
            pcfg = _selection_method_config(cfg, "oort")
            pcfg.attack.malicious_fraction = float(frac)
            pcfg.attack.label_flip_fraction = 1.0
            run(pcfg, experiment="poison", tag=f"poison{int(round(frac * 100)):02d}_oort")
    elif args.group == "inflate":
        for k in INFLATION_FACTORS:
            icfg = _selection_method_config(cfg, "oort")
            icfg.attack.malicious_fraction = 0.2
            icfg.attack.inflation_factor = float(k)
            run(icfg, experiment="inflate", tag=f"inflate{k:02.0f}_oort")
    else:
        run(spec.apply(cfg_em), experiment="emergency", tag="oort")
        rcfg = spec.apply(cfg_em)
        rcfg.robust.recharge_start_round = 40
        rcfg.robust.recharge_j_per_round = float(cfg_em.energy.energy_budget_per_round) * 0.25
        run(rcfg, experiment="recovery", tag="oort")

    logger.info("[%s] 完成 %d 次运行", args.group, done)
    print(f"\n[完成] group={args.group} 共 {done} 次运行，目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())