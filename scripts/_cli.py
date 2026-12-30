# -*- coding: utf-8 -*-
"""公共命令行工具：配置加载、随机种子解析、结果目录管理。

所有入口脚本共用这些工具，保证「同一条命令 + 同一配置 -> 同一结果」。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 允许 `python code/scripts/xxx.py` 直接运行（无需安装包）
_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from fedcare.config import ExperimentConfig, config_from_dict, load_config  # noqa: E402
from fedcare.utils.common import ensure_dir, save_json, setup_logging  # noqa: E402
from fedcare.utils.repro import resolve_seeds, seed_everything  # noqa: E402


def parse_override(value: str) -> Tuple[str, Any]:
    """解析 ``key=value`` 形式的覆盖项，自动推断 ``value`` 的类型。

    支持的写法::

        train.rounds=50
        compression.rho_base=0.15
        selection.use_fairness=false
        sim.tier_ratios=0.2,0.3,0.5
        model.hidden_dims=[64,32,16]
    """
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"覆盖项必须形如 key=value，收到: {value!r}")
    key, raw = value.split("=", 1)
    key = key.strip()
    raw = raw.strip()
    if not key:
        raise argparse.ArgumentTypeError(f"覆盖项的键为空: {value!r}")
    return key, _parse_scalar(raw)


def _parse_scalar(raw: str) -> Any:
    """把字符串转成 bool / int / float / list / str。"""
    low = raw.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null"):
        return None
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(v.strip()) for v in inner.split(",")]
    if "," in raw:
        return [_parse_scalar(v.strip()) for v in raw.split(",")]
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def overrides_to_dict(items: Optional[Sequence[str]]) -> Dict[str, Any]:
    """把 ``["a.b=1", "c.d=2"]`` 转成字典。"""
    out: Dict[str, Any] = {}
    for item in items or []:
        key, value = parse_override(item)
        out[key] = value
    return out


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """给解析器加上所有脚本共用的参数。"""
    parser.add_argument("--config", default=None, help="JSON 配置文件路径（可选）")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        metavar="KEY=VALUE",
        help="覆盖配置项，可重复，如 --set train.rounds=20 --set sim.n_clients=20",
    )
    parser.add_argument("--seed", type=int, default=0, help="单个随机种子（默认 0）")
    parser.add_argument(
        "--seeds", default=None,
        help="多个随机种子，逗号分隔，如 0,1,2,3,4（优先级高于 --seed）",
    )
    parser.add_argument("--data-root", default=None, help="CICIoMT2024 数据根目录")
    parser.add_argument("--cache-dir", default=None, help="预处理缓存目录")
    parser.add_argument("--output-dir", default=None, help="结果输出目录")
    parser.add_argument("--name", default=None, help="实验名称（用于结果目录命名）")
    parser.add_argument(
        "--parallel-clients", type=int, default=None, metavar="N",
        help="客户端级并行 worker 进程数（默认沿用配置，0=串行）。"
             "结果应与串行逐位一致，可用 tests/test_parallel_equivalence.py 验证",
    )
    parser.add_argument(
        "--log-level", default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="日志级别",
    )


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    """按命令行参数构造 :class:`ExperimentConfig`。"""
    overrides = overrides_to_dict(getattr(args, "overrides", None))
    cfg = load_config(getattr(args, "config", None), overrides)

    if getattr(args, "data_root", None):
        cfg.data.root = str(args.data_root)
    if getattr(args, "cache_dir", None):
        cfg.data.cache_dir = str(args.cache_dir)
    if getattr(args, "output_dir", None):
        cfg.output_dir = str(args.output_dir)
    if getattr(args, "name", None):
        cfg.name = str(args.name)
    if getattr(args, "log_level", None):
        cfg.log_level = str(args.log_level)
    if getattr(args, "parallel_clients", None) is not None:
        cfg.train.parallel_clients = int(args.parallel_clients)

    cfg.seeds = tuple(seeds_from_args(args))
    return cfg


def seeds_from_args(args: argparse.Namespace) -> List[int]:
    """由 ``--seeds`` / ``--seed`` 解析出种子列表。"""
    raw = getattr(args, "seeds", None)
    if raw:
        return [int(v.strip()) for v in str(raw).split(",") if v.strip()]
    return [int(getattr(args, "seed", 0) or 0)]


def run_dir(base: str, name: str, *, tag: Optional[str] = None) -> Path:
    """创建并返回一次实验的输出目录 ``<base>/<name>[_<tag>]``。"""
    stamp = tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    return ensure_dir(Path(base) / f"{name}_{stamp}")


def write_runinfo(path: Path, cfg: ExperimentConfig, *, extra: Optional[Dict[str, Any]] = None) -> None:
    """把环境与配置信息写入 ``runinfo.json``（可复现性凭证）。"""
    import numpy as np
    from fedcare import __version__

    info: Dict[str, Any] = {
        "fedcare_version": __version__,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "config": cfg.to_json_dict(),
    }
    if extra:
        info.update(extra)
    save_json(info, Path(path) / "runinfo.json")


def dump_config(path: Path, cfg: ExperimentConfig) -> None:
    """把配置写入 ``config.json``（便于用 ``--config`` 复现）。"""
    save_json(cfg.to_json_dict(), Path(path) / "config.json")


def setup_from_args(args: argparse.Namespace, cfg: ExperimentConfig, out_dir: Optional[Path] = None) -> None:
    """按配置初始化日志（可选写入文件）。"""
    log_file = (Path(out_dir) / "run.log") if out_dir is not None else None
    setup_logging(cfg.log_level, log_file)


def banner(title: str) -> None:
    """在终端打印醒目的分隔标题。"""
    line = "=" * 78
    print(line)
    print(title)
    print(line)
