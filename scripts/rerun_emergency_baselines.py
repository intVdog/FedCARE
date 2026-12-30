# -*- coding: utf-8 -*-
"""补跑断电场景的 FedAvg / FedProx（审计第 1 条：原表两行无源数据）。"""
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
    from fedcare.federated.methods import METHODS
    from fedcare.utils.common import get_logger
    from fedcare.utils.repro import seed_everything
    from scripts.run_all import execute, run_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="fedavg,fedprox")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="emgbase")
    args = ap.parse_args(list(argv) if argv is not None else None)

    WD = Path(r"E:\Code_data\MLearning\FedCARE")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfg = load_config(str(WD / "code" / "configs" / "emergency.json"), None)
    cfg.data.root = str(WD / "data")
    cfg.data.cache_dir = ""
    cfg.train.rounds = 100
    cfg.train.parallel_clients = int(args.workers)
    cfg.log_level = "WARNING"

    logger = get_logger("emgbase")
    out_root = run_dir(str(WD / "results"), args.tag)
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    done = 0
    for name in [m.strip() for m in args.methods.split(",") if m.strip()]:
        spec = METHODS[name]
        mcfg = spec.apply(cfg)
        for seed in seeds:
            rec = execute(mcfg, method=name, seed=seed, display=spec.display_name,
                          experiment="emergency", tag=name, runs_dir=runs_dir)
            if rec is not None:
                done += 1
                print(f"[{name}] seed={seed} done", flush=True)
    logger.info("完成 %d 次", done)
    print(f"\n[完成] {done} 次，目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())