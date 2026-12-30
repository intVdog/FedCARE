# -*- coding: utf-8 -*-
"""轻量工具函数：日志、计时、文件 IO、JSON 编码、设备档位与信道模拟。

这里的函数被所有模块共用，保持「零副作用、可单独测试」。
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Union

import numpy as np

PathLike = Union[str, os.PathLike]


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
_LOG_FORMAT = "[%(asctime)s] %(levelname)-7s %(name)s | %(message)s"
_CONFIGURED = False


def setup_logging(level: str = "INFO", log_file: Optional[PathLike] = None) -> None:
    """配置根 logger；重复调用是幂等的。"""
    global _CONFIGURED
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_file), encoding="utf-8"))

    root = logging.getLogger()
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    if not _CONFIGURED:
        for h in handlers:
            h.setFormatter(logging.Formatter(_LOG_FORMAT))
            root.addHandler(h)
        _CONFIGURED = True
    else:
        # 已配置过：只补充文件 handler
        for h in handlers[1:]:
            h.setFormatter(logging.Formatter(_LOG_FORMAT))
            root.addHandler(h)


def get_logger(name: str) -> logging.Logger:
    """获取模块级 logger。"""
    return logging.getLogger(name)


# --------------------------------------------------------------------------- #
# 计时
# --------------------------------------------------------------------------- #
class Timer:
    """上下文管理器式计时器，累计耗时并以秒返回。"""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._t0

    def stop(self) -> float:
        """显式停止并返回耗时（秒）。"""
        self.elapsed = time.perf_counter() - self._t0
        return self.elapsed


# --------------------------------------------------------------------------- #
# JSON / 文件
# --------------------------------------------------------------------------- #
def _json_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"对象类型不可 JSON 序列化: {type(obj)!r}")


def save_json(obj: Any, path: PathLike, *, indent: int = 2) -> None:
    """把对象写为 UTF-8 JSON（支持 dataclass / numpy 类型）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=indent, default=_json_default)
        fh.write("\n")


def load_json(path: PathLike) -> Any:
    """读取 UTF-8 JSON。"""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def ensure_dir(path: PathLike) -> Path:
    """创建目录（含父目录）并返回 ``Path``。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# 数值
# --------------------------------------------------------------------------- #
def safe_div(a: float, b: float, default: float = 0.0) -> float:
    """安全除法：``b == 0`` 时返回 ``default``。"""
    return float(a) / float(b) if b else float(default)


def clip01(x: np.ndarray) -> np.ndarray:
    """把数组裁剪到 ``[0, 1]``。"""
    return np.clip(x, 0.0, 1.0)


def minmax_normalize(x: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """按列/整体做 min-max 归一化到 ``[0, 1]``；常量输入返回全 1。

    论文中 :math:`E_{norm}(i)` 与 :math:`D_{norm}(i)` 均定义在 ``[0, 1]``，
    此函数即该归一化算子。常量列（例如所有设备电量相同）返回全 1，
    表示「无区分度但不惩罚」。
    """
    x = np.asarray(x, dtype=np.float64)
    lo = np.min(x)
    hi = np.max(x)
    if hi - lo < eps:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


def fmt_float(x: float, ndigits: int = 4) -> str:
    """固定小数位格式化，兼容 NaN。"""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    return f"{x:.{ndigits}f}"


def human_bytes(n: float) -> str:
    """把字节数转为可读字符串（B / KB / MB / GB）。"""
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0 or unit == "TB":
            return f"{n:.3f} {unit}"
        n /= 1024.0
    return f"{n:.3f} TB"


def bytes_to_mb(n: float) -> float:
    """字节 -> MB（SI 口径：1 MB = 10^6 字节）。

    与 :func:edcare.federated.energy.comm_energy_j 使用的长度单位一致：
    传输速率以 Mbps 计（1 Mbps = 10^6 bit/s），因此传输时长
    `t = 8·M_byte / (R_mbps·10^6)` 中的 `M` 必须按十进制 MB 换算，
    否则能耗会被系统性低估 4.6%。2026-10-27 起统一为 SI 口径，
    论文中全部 MB 数值按 ×0.953674 重算（方法间比例不变）。
    """
    return float(n) / 1e6


# --------------------------------------------------------------------------- #
# 设备档位 / 信道模型
# --------------------------------------------------------------------------- #
def device_tier_indices(
    n_clients: int,
    ratios: Sequence[float],
    *,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """按给定比例把 ``n_clients`` 台监护仪分配到各能力档位。

    Parameters
    ----------
    n_clients:
        监护仪总数 ``N``。
    ratios:
        各档位占比（论文取值 ``(0.18, 0.26, 0.56)``，对应高/中/低能力）。
    rng:
        随机生成器；为 ``None`` 时使用确定性分配（先按比例取整再补齐）。

    Returns
    -------
    numpy.ndarray
        形状 ``(n_clients,)`` 的 ``int32`` 数组，元素为档位下标。
    """
    ratios = np.asarray(ratios, dtype=np.float64)
    if ratios.ndim != 1 or ratios.size == 0:
        raise ValueError("ratios 必须是非空一维序列")
    if np.any(ratios < 0):
        raise ValueError("ratios 不能为负")
    ratios = ratios / ratios.sum()

    raw = ratios * n_clients
    counts = np.floor(raw).astype(int)
    # 用最大余数法补齐到 n_clients，避免 0.18*50=9.0 这类边界抖动
    remainder = n_clients - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        for idx in order[:remainder]:
            counts[idx] += 1
    elif remainder < 0:
        order = np.argsort(-counts)
        for idx in order:
            if remainder == 0:
                break
            if counts[idx] > 0:
                counts[idx] -= 1
                remainder += 1

    tier = np.concatenate([np.full(int(c), k, dtype=np.int32) for k, c in enumerate(counts)])
    if rng is not None:
        rng.shuffle(tier)
    return tier


def simulate_channel_quality(
    n_clients: int,
    low_dbm: float,
    high_dbm: float,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    """模拟每台监护仪的信道质量 :math:`h_i` (dBm)，取值 ``[low, high]`` 均匀分布。"""
    if high_dbm < low_dbm:
        raise ValueError("high_dbm 必须 >= low_dbm")
    return rng.uniform(low_dbm, high_dbm, size=int(n_clients)).astype(np.float64)


def percentile_report(values: Sequence[float], name: str = "value") -> Dict[str, float]:
    """返回一组数值的基本统计量（min/median/mean/max），用于日志与自检。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {f"{name}_min": float("nan")}
    return {
        f"{name}_min": float(np.min(arr)),
        f"{name}_p25": float(np.percentile(arr, 25)),
        f"{name}_median": float(np.median(arr)),
        f"{name}_p75": float(np.percentile(arr, 75)),
        f"{name}_max": float(np.max(arr)),
        f"{name}_mean": float(np.mean(arr)),
    }


def merge_nested(base: MutableMapping[str, Any], override: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """递归合并嵌套字典（``override`` 优先），就地修改 ``base`` 并返回。"""
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), MutableMapping):
            merge_nested(base[key], value)  # type: ignore[index]
        else:
            base[key] = value  # type: ignore[index]
    return base


def flatten_dict(d: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """把嵌套字典展平为 ``a.b.c -> value``，便于写入 CSV/日志。"""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(flatten_dict(v, prefix=f"{key}."))
        else:
            out[key] = v
    return out


def as_list(x: Optional[Union[Iterable[Any], Any]]) -> List[Any]:
    """把 ``None``/标量/可迭代对象统一成 ``list``。"""
    if x is None:
        return []
    if isinstance(x, (str, bytes)):
        return [x]
    try:
        return list(x)
    except TypeError:
        return [x]
