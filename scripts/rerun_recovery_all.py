# -*- coding: utf-8 -*-
"""按当前代码重跑复电实验（FedAvg/FedProx/FedCS/FedCARE/去覆盖），与 Oort 同口径。

复电设置与 ``run_all.exp_recovery`` 一致：第 40 轮恢复市电，每轮回充 0.25×60 = 15 J。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _setup():
    sys.path.insert(0, r"E:\Code_data\MLearning\FedCARE\code")
    sys.path.insert(0, r"E:\Code_data\MLearning\FedCARE\code\scripts")
    sys.stdout.reconfigure(encoding="utf-8")


def main(argv=None) -> int:
    _setup()
    from fedcare.config import load_config
    from fedcare.federated.methods import METHODS, apply_ablation
    from fedcare.utils.repro import seed_everything
    from scripts.run_all import execute, run_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="fedavg,fedprox,fedcs,fedcare,no_coverage")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="recblind")
    ap.add_argument("--restore-round", type=int, default=40)
    args = ap.parse_args(list(argv) if argv is not None else None)

    WD = Path(r"E:\Code_data\MLearning\FedCARE")
    cfg = load_config(str(WD / "code" / "configs" / "emergency.json"), None)
    cfg.data.root = str(WD / "data")
    cfg.data.cache_dir = ""
    cfg.train.rounds = 100
    cfg.train.parallel_clients = int(args.workers)
    cfg.log_level = "WARNING"
    cfg.robust.recharge_start_round = int(args.restore_round)
    cfg.robust.recharge_j_per_round = float(cfg.energy.energy_budget_per_round) * 0.25

    out_root = run_dir(str(WD / "results"), args.tag)
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    done = 0
    for name in [x.strip() for x in args.configs.split(",") if x.strip()]:
        if name == "no_coverage":
            mcfg = apply_ablation(METHODS["fedcare"].apply(cfg), "no_coverage")
            method, tag, variant = "fedcare", "fedcare_no_coverage", "no_coverage"
            display = "FedCARE-去覆盖"
        else:
            spec = METHODS[name]
            mcfg = spec.apply(cfg)
            method, tag, variant, display = name, name, None, spec.display_name
        for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
            rec = execute(mcfg, method=method, seed=seed, display=display,
                          experiment="recovery", tag=tag, variant=variant, runs_dir=runs_dir)
            if rec is not None:
                done += 1
                print(f"[recovery] {tag} seed={seed} done", flush=True)
    print(f"\n[完成] {done} 次，目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())