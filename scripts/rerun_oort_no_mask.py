# -*- coding: utf-8 -*-
"""按原文行为跑 Oort 断电实验：选择阶段不读电量，选后设备已关机则名额作废（当前默认口径）。"""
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
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="oortnomask")
    args = ap.parse_args(list(argv) if argv is not None else None)

    WD = Path(r"E:\Code_data\MLearning\FedCARE")
    cfg = load_config(str(WD / "code" / "configs" / "emergency.json"), None)
    cfg.data.root = str(WD / "data")
    cfg.data.cache_dir = ""
    cfg.train.rounds = 100
    cfg.train.parallel_clients = int(args.workers)
    cfg.log_level = "WARNING"
    spec = METHODS["oort"]
    mcfg = spec.apply(cfg)

    out_root = run_dir(str(WD / "results"), args.tag)
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    done = 0
    for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
        rec = execute(mcfg, method="oort", seed=seed, display=spec.display_name,
                      experiment="emergency", tag="oort", runs_dir=runs_dir)
        if rec is not None:
            done += 1
            print(f"[oort-no-mask] seed={seed} done", flush=True)
    print(f"\n[完成] {done} 次，目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())