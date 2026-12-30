# -*- coding: utf-8 -*-
"""PowerSGD 口径改为 r=10 后的重跑（2026-10-26）。

背景
----
论文原写 PowerSGD 秩 r=8，但 ``_compress_powersgd`` 用的是全局
``compression.rank``；2026-10-25 把默认值从 8 改成 10 后 PowerSGD 被连带改成
r=10。经确认采用"论文改为 r=10 并重跑"方案（不单独给 PowerSGD 固定秩）。

本脚本只重跑受影响的实验，不触碰其他方法：

* ``main``      ：5 种子（表 2/表 3 的 PowerSGD 行、逐类别表、效率图坐标）；
* ``poison``    ：10%/20% × 5 种子（表 8 的 PowerSGD 行）。

等预算表（main_uniform）中 PowerSGD 与部署口径等价：``METHODS['powersgd']``
没有任何方法级 override，``skip_overrides`` 对它是空操作，因此两份配置逐位相同
（论文对 Oort/FedCS 也是这么处理的），不需要重复跑。

用法::

    python _tmp_rerun_powersgd.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List


def main() -> int:
    sys.path.insert(0, r"E:\Code_data\MLearning\FedCARE\code")
    sys.path.insert(0, r"E:\Code_data\MLearning\FedCARE\code\scripts")
    sys.stdout.reconfigure(encoding="utf-8")

    from fedcare.config import ExperimentConfig
    from fedcare.federated.methods import METHODS
    from fedcare.utils.common import get_logger
    from fedcare.utils.repro import seed_everything
    from scripts.run_all import (
        POISON_FRACTIONS, _selection_method_config, execute, run_dir,
    )

    WD = Path(r"E:\Code_data\MLearning\FedCARE")
    cfg = ExperimentConfig()
    cfg.data.root = str(WD / "data")
    cfg.data.cache_dir = ""
    cfg.train.rounds = 100
    cfg.train.parallel_clients = 8
    cfg.log_level = "WARNING"

    logger = get_logger("rerun_powersgd")
    out_root = run_dir(str(WD / "results"), "powergd_r10")
    runs_dir = out_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    seeds = (0, 1, 2, 3, 4)
    n = 0

    # ---------- 主实验 ----------
    spec = METHODS["powersgd"]
    mcfg = spec.apply(cfg)
    assert int(mcfg.compression.rank) == 10, f"预期 rank=10，实际 {mcfg.compression.rank}"
    for seed in seeds:
        logger.info("[main] PowerSGD seed=%d", seed)
        rec = execute(mcfg, method="powersgd", seed=seed, display=spec.display_name,
                      experiment="main", tag="powersgd", runs_dir=runs_dir)
        if rec is not None:
            n += 1
            print(f"[main]   seed={seed} done", flush=True)

    # ---------- 投毒（保持与 exp_poison 完全一致的口径）----------
    for frac in POISON_FRACTIONS:
        pcfg = _selection_method_config(cfg, "powersgd")
        pcfg.attack.malicious_fraction = float(frac)
        pcfg.attack.label_flip_fraction = 1.0
        tag = f"poison{int(round(frac * 100)):02d}_powersgd"
        for seed in seeds:
            logger.info("[poison] %.0f%% seed=%d", frac * 100, seed)
            rec = execute(pcfg, method="powersgd", seed=seed, display=spec.display_name,
                          experiment="poison", tag=tag, runs_dir=runs_dir)
            if rec is not None:
                n += 1
                print(f"[poison {int(frac * 100)}%] seed={seed} done", flush=True)

    print(f"\n[完成] 共 {n} 次运行，目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())