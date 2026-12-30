# -*- coding: utf-8 -*-
"""只调 FedCARE：EMA/SWA（Polyak 权重平均）的重跑脚本。

基线方法一律不启用（`polyak_mode` 默认 "none"）。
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
    from scripts.run_all import execute, run_dir

    ap = argparse.ArgumentParser(description="FedCARE EMA/SWA 调优")
    ap.add_argument("--mode", default="ema", choices=("none", "ema", "swa"))
    ap.add_argument("--beta", type=float, default=0.9)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="polyak")
    args = ap.parse_args(list(argv) if argv is not None else None)

    WD = Path(r"E:\Code_data\MLearning\FedCARE")
    seeds = [int(s) for s in str(args.seeds).split(",") if str(s).strip()]

    cfg = load_config(None, None)
    cfg.data.root = str(WD / "data")
    cfg.data.cache_dir = ""
    cfg.train.rounds = int(args.rounds)
    cfg.train.parallel_clients = int(args.workers)
    cfg.log_level = "WARNING"

    logger = get_logger(f"polyak_{args.mode}")
    desc = args.mode if args.mode != "ema" else f"ema{args.beta:g}"
    out_root = run_dir(str(WD / "results"), f"{args.tag}_{desc}")
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(0)

    mcfg = METHODS["fedcare"].apply(cfg)
    mcfg.train.polyak_mode = str(args.mode)
    mcfg.train.polyak_beta = float(args.beta)
    mcfg.train.polyak_window = int(args.window)

    done = 0
    for seed in seeds:
        rec = execute(mcfg, method="fedcare", seed=seed, display="FedCARE",
                      experiment="main", tag="fedcare", runs_dir=runs_dir)
        if rec is not None:
            done += 1
            print(f"[{desc}] seed={seed} done", flush=True)
    logger.info("[%s] 完成 %d 次运行", desc, done)
    print(f"\n[完成] mode={desc} 共 {done} 次，目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())