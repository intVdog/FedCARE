# -*- coding: utf-8 -*-
"""按当前代码重跑断电场景（含 no_coverage 消融），使断电表各行同一口径。"""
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
    from fedcare.utils.common import get_logger
    from fedcare.utils.repro import seed_everything
    from scripts.run_all import execute, run_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="fedcare,fedcs,no_coverage")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="emgall")
    args = ap.parse_args(list(argv) if argv is not None else None)

    WD = Path(r"E:\Code_data\MLearning\FedCARE")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfg = load_config(str(WD / "code" / "configs" / "emergency.json"), None)
    cfg.data.root = str(WD / "data")
    cfg.data.cache_dir = ""
    cfg.train.rounds = 100
    cfg.train.parallel_clients = int(args.workers)
    cfg.log_level = "WARNING"

    logger = get_logger("emgall")
    out_root = run_dir(str(WD / "results"), args.tag)
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    done = 0
    for name in [x.strip() for x in args.configs.split(",") if x.strip()]:
        if name == "no_coverage":
            mcfg = apply_ablation(METHODS["fedcare"].apply(cfg), "no_coverage")
            method, tag, display, variant = "fedcare", "fedcare_no_coverage", "FedCARE-去覆盖", "no_coverage"
        else:
            spec = METHODS[name]
            mcfg = spec.apply(cfg)
            method, tag, display, variant = name, name, spec.display_name, None
        for seed in seeds:
            rec = execute(mcfg, method=method, seed=seed, display=display,
                          experiment="emergency", tag=tag, runs_dir=runs_dir, variant=variant)
            if rec is not None:
                done += 1
                print(f"[{tag}] seed={seed} done", flush=True)
    logger.info("完成 %d 次", done)
    print(f"\n[完成] {done} 次，目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())