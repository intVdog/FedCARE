# -*- coding: utf-8 -*-
"""通用工具子包（日志、计时、JSON、数值、随机种子）。"""

from __future__ import annotations

from .common import (  # noqa: F401
    Timer,
    as_list,
    bytes_to_mb,
    clip01,
    device_tier_indices,
    ensure_dir,
    flatten_dict,
    fmt_float,
    get_logger,
    human_bytes,
    load_json,
    merge_nested,
    minmax_normalize,
    percentile_report,
    safe_div,
    save_json,
    setup_logging,
    simulate_channel_quality,
)
from .repro import (  # noqa: F401
    PAPER_SEEDS,
    child_seed,
    numpy_seed,
    resolve_seeds,
    seed_everything,
)

__all__ = [
    # common
    "Timer",
    "as_list",
    "bytes_to_mb",
    "clip01",
    "device_tier_indices",
    "ensure_dir",
    "flatten_dict",
    "fmt_float",
    "get_logger",
    "human_bytes",
    "load_json",
    "merge_nested",
    "minmax_normalize",
    "percentile_report",
    "safe_div",
    "save_json",
    "setup_logging",
    "simulate_channel_quality",
    # repro
    "PAPER_SEEDS",
    "child_seed",
    "numpy_seed",
    "resolve_seeds",
    "seed_everything",
]
