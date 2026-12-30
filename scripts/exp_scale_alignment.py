# -*- coding: utf-8 -*-
"""规模对齐实验：N=500、K=20（K/N=4%，接近 Oort 原文 Speech 的 3.82%）。

- 口径：**统一 K=20**（等预算口径），使 N=50 与 N=500 两组可直接对照；
- 分区：Dirichlet(0.5)，500 台，取消每台 [5000,20000] 的样本量约束（500 台时每台约 670 条）；
- 缓存：独立目录 `data/prepared_scale500`，不覆盖现有 N=50 缓存；
- 实验：main_uniform（7 方法×5 种子）+ converge_uniform（同 7 方法，每 5 轮测一次测试集）。

用法::

    python code/scripts/exp_scale_alignment.py --stage prepare
    python code/scripts/exp_scale_alignment.py --stage run --methods fedavg,fedprox --tag scale500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

WD = Path(r"E:\Code_data\MLearning\FedCARE")
CACHE = WD / "data" / "prepared_scale500"


def _setup():
    sys.path.insert(0, str(WD / "code"))
    sys.path.insert(0, str(WD / "code" / "scripts"))
    sys.stdout.reconfigure(encoding="utf-8")


RAW_ROOT = Path(r"E:\Code_data\MLearning\FedCARE\code\fedcare\data\Dataset")


def build_cfg(n_clients: int, workers: int, rounds: int, *, raw: bool = False):
    from fedcare.config import load_config

    cfg = load_config(None, None)
    cfg.data.root = str(RAW_ROOT if raw else (WD / "data"))
    cfg.data.cache_dir = str(CACHE)
    cfg.data.client_min_samples = 0          # 500 台时每台约 670 条，需放宽下界
    cfg.data.client_max_samples = 200_000     # 实际不设上界（int 字段，需给大值）
    cfg.sim.n_clients = int(n_clients)
    cfg.train.rounds = int(rounds)
    cfg.train.parallel_clients = int(workers)
    cfg.log_level = "WARNING"
    return cfg


def stage_prepare(n_clients: int) -> None:
    from fedcare.data.prepare import resplit_from_cache, save_prepared
    from fedcare.utils.repro import seed_everything

    cfg = build_cfg(n_clients, 1, 1)
    print(f"准备分区：N={n_clients}, Dirichlet({cfg.data.dirichlet_alpha})，复用现有缓存重新切分 -> {CACHE}")
    rng = seed_everything(0)
    base = WD / "data" / "prepared"          # 现有 N=50 缓存
    shards, val, test, meta = resplit_from_cache(
        base, num_clients=int(n_clients), cfg=cfg.data, rng=rng,
        num_classes=len(cfg.data.target_classes),
    )
    from fedcare.data.partition import PartitionResult
    import numpy as _np
    partition = PartitionResult(
        shards=shards, global_val=val, global_test=test,
        client_class_counts=_np.asarray(meta["client_class_counts"], dtype=_np.int64),
        alpha=float(cfg.data.dirichlet_alpha), partition=str(cfg.data.partition),
    )
    save_prepared(partition, meta, CACHE)
    import numpy as np
    sizes = [int(len(s.train)) for s in partition.shards]
    cls = [int(np.unique(np.asarray(s.train.y)).size) for s in partition.shards]
    print(f"完成：{len(partition.shards)} 台 | 每台样本 {np.mean(sizes):.0f}"
          f"（{min(sizes)}–{max(sizes)}）| 平均持有类别 {np.mean(cls):.2f}")


def stage_run(methods: Sequence[str], seeds: Sequence[int], *, tag: str,
              workers: int, rounds: int, n_clients: int, exp: str = "both") -> None:
    from fedcare.federated.server import build_server
    from fedcare.utils.common import get_logger
    from fedcare.utils.repro import seed_everything
    from scripts.run_all import (
        CONVERGE_EVAL_EVERY, _selection_method_config, execute, run_dir,
    )

    cfg = build_cfg(n_clients, workers, rounds)
    logger = get_logger(f"scale_{tag}")
    out_root = run_dir(str(WD / "results"), f"{tag}_{n_clients}")
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(0)

    # 首次运行时构建/校验缓存
    build_server(cfg, method="fedcare", seed=0)

    todo = []
    if exp in ("both", "main"):
        for name in methods:
            todo.append(("main_uniform", name, _selection_method_config(cfg, name), None))
    if exp in ("both", "converge"):
        for name in methods:
            mcfg = _selection_method_config(cfg, name)
            mcfg.train.test_eval_every = int(CONVERGE_EVAL_EVERY)
            todo.append(("converge", name, mcfg, None))

    done = 0
    for experiment, name, mcfg, _ in todo:
        display = {"fedavg": "FedAvg", "fedprox": "FedProx", "topk": "Top-k",
                   "powersgd": "PowerSGD", "oort": "Oort", "fedcs": "FedCS",
                   "fedcare": "FedCARE"}[name]
        for seed in seeds:
            rec = execute(mcfg, method=name, seed=seed, display=display,
                          experiment=experiment, tag=name, runs_dir=runs_dir)
            if rec is not None:
                done += 1
                print(f"[{tag}] {experiment}/{name} seed={seed} done", flush=True)
    logger.info("[%s] 完成 %d 次运行", tag, done)
    print(f"\n[完成] {tag} 共 {done} 次，目录: {out_root}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    _setup()
    ap = argparse.ArgumentParser(description="N=500 规模对齐实验")
    ap.add_argument("--stage", choices=("prepare", "run"), default="run")
    ap.add_argument("--n-clients", type=int, default=500)
    ap.add_argument("--methods", default="fedavg,fedprox,topk,powersgd,oort,fedcs,fedcare")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="scale500")
    ap.add_argument("--exp", choices=("both", "main", "converge"), default="both")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.stage == "prepare":
        stage_prepare(int(args.n_clients))
        return 0

    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    seeds = [int(s) for s in str(args.seeds).split(",") if str(s).strip()]
    stage_run(methods, seeds, tag=str(args.tag), workers=int(args.workers),
              rounds=int(args.rounds), n_clients=int(args.n_clients), exp=str(args.exp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())