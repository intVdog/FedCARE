# -*- coding: utf-8 -*-
"""结果聚合：读取 ``run_all.py`` 产生的运行摘要，生成论文表格所需的统计量。

设计目标
--------
1. **均值 ± 标准差**：论文所有表格都报告 5 次运行的均值与标准差，
   因此聚合层统一提供 ``mean_std`` 计算；
2. **两种口径**：论文表 2 的说明是「100 轮平均」，
   但收敛后均值更能反映最终性能——两者都算，由报告层选择；
3. **可追溯**：每个聚合结果都保留 ``n_runs``（参与统计的运行次数），
   避免「用 3 次运行却宣称 5 次」这类错误。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..utils.common import get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #
def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """返回 ``(均值, 标准差)``；样本数 < 2 时标准差为 0。

    使用**样本标准差**（``ddof=1``），与论文「均值 ± 标准差」的惯例一致。
    """
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def format_mean_std(values: Sequence[float], *, scale: float = 1.0, ndigits: int = 4) -> str:
    """格式化为 ``"mean ± std"``（``scale`` 用于百分数换算）。"""
    mean, std = mean_std(values)
    if not np.isfinite(mean):
        return "---"
    if not np.isfinite(std):
        std = 0.0
    return f"{mean * scale:.{ndigits}f} ± {std * scale:.{ndigits}f}"


# --------------------------------------------------------------------------- #
# 运行摘要容器
# --------------------------------------------------------------------------- #
@dataclass
class RunSummary:
    """一次运行的摘要（对应 ``runs/<experiment>/*.json``）。"""

    path: Path
    experiment: str
    tag: str
    method: str
    display: str
    n_clients: int
    seed: int
    rounds: int
    variant: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    # ---- 便捷访问器 ---------------------------------------------------- #
    def steady(self, key: str, default: float = float("nan")) -> float:
        """收敛后（最后 10 轮）指标。"""
        return float(self.raw.get("steady_state_last10", {}).get(key, default))

    def mean_all(self, key: str, default: float = float("nan")) -> float:
        """全轮平均指标（论文表 2「100 轮平均」口径）。"""
        return float(self.raw.get("mean_over_rounds", {}).get(key, default))

    def final(self, key: str, default: float = float("nan")) -> float:
        """最终测试集指标。"""
        return float(self.raw.get(key, default))

    def per_class_f1(self, class_name: str, default: float = float("nan")) -> float:
        """某个类别的 F1。"""
        entry = self.raw.get("per_class", {}).get(class_name)
        if not entry:
            return default
        return float(entry.get("f1", default))

    def rare_f1(self, default: float = float("nan")) -> float:
        """稀有类宏 F1（``_build_summary`` 里未直接存储，这里按 rare_classes 现算）。"""
        classes = self.raw.get("rare_classes") or []
        vals = [self.per_class_f1(str(c)) for c in classes]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else default

    def energy(self, key: str, default: float = float("nan")) -> float:
        """能耗分解项：``compute_j`` / ``comm_j`` / ``idle_j`` / ``total_j``。"""
        return float(self.raw.get("energy_breakdown_per_round", {}).get(key, default))

    def comm(self, key: str, default: float = float("nan")) -> float:
        """通信量项：``uplink_transport_mb`` / ``uplink_true_mb`` / ``compression_ratio``。"""
        return float(self.raw.get("comm_summary_per_round", {}).get(key, default))

    def per_round(self) -> List[Dict[str, float]]:
        """逐轮指标序列。"""
        return list(self.raw.get("per_round", []))

    def rounds_to_reach(self, threshold: str) -> Optional[int]:
        """达到某准确率阈值的轮数（``threshold`` 形如 ``"0.9500"``）。"""
        value = self.raw.get("rounds_to_reach", {}).get(threshold)
        return None if value is None else int(value)


def load_runs(runs_dir: Path, experiment: Optional[str] = None) -> List[RunSummary]:
    """从 ``runs/`` 目录读取全部运行摘要。

    Parameters
    ----------
    runs_dir:
        ``run_all.py`` 的输出目录（包含 ``runs/<experiment>/`` 子目录）。
    experiment:
        只读取指定实验（``main``/``swarm``/...）；``None`` 表示全部。
    """
    runs_dir = Path(runs_dir)
    root = runs_dir / "runs" if (runs_dir / "runs").is_dir() else runs_dir
    if not root.is_dir():
        raise FileNotFoundError(f"未找到结果目录: {root}")

    patterns = [f"{experiment}/*.json"] if experiment else ["*/*.json"]
    out: List[RunSummary] = []
    for pat in patterns:
        for path in sorted(root.glob(pat)):
            if path.name in ("all_summaries.json",):
                continue
            try:
                with path.open("r", encoding="utf-8") as fh:
                    raw = json.load(fh)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("跳过无法读取的结果文件 %s: %s", path.name, exc)
                continue
            out.append(
                RunSummary(
                    path=path,
                    experiment=str(raw.get("experiment", path.parent.name)),
                    tag=str(raw.get("tag", "")),
                    method=str(raw.get("method", "")),
                    display=str(raw.get("display", raw.get("method", ""))),
                    n_clients=int(raw.get("n_clients", 0)),
                    seed=int(raw.get("seed", 0)),
                    rounds=int(raw.get("rounds", 0)),
                    variant=(None if raw.get("variant") is None else str(raw.get("variant"))),
                    raw=raw,
                )
            )
    logger.info("从 %s 读取到 %d 条运行摘要", root, len(out))
    return out


# --------------------------------------------------------------------------- #
# 分组与聚合
# --------------------------------------------------------------------------- #
def group_by(runs: Iterable[RunSummary], *keys: str) -> Dict[Tuple[Any, ...], List[RunSummary]]:
    """按给定属性分组（属性名对应 :class:`RunSummary` 的字段）。"""
    out: Dict[Tuple[Any, ...], List[RunSummary]] = {}
    for r in runs:
        key = tuple(getattr(r, k) for k in keys)
        out.setdefault(key, []).append(r)
    return out


@dataclass
class MetricStats:
    """一个指标的统计结果。"""

    key: str
    mean: float
    std: float
    n_runs: int
    values: List[float] = field(default_factory=list)

    def formatted(self, *, scale: float = 1.0, ndigits: int = 4) -> str:
        """``"mean ± std"`` 字符串。"""
        if not np.isfinite(self.mean):
            return "---"
        return f"{self.mean * scale:.{ndigits}f} ± {self.std * scale:.{ndigits}f}"

    def to_dict(self) -> Dict[str, Any]:
        """转为字典（写入 JSON）。"""
        return {
            "key": self.key,
            "mean": self.mean,
            "std": self.std,
            "n_runs": self.n_runs,
            "values": self.values,
        }


def aggregate(
    runs: Sequence[RunSummary],
    metrics: Dict[str, Any],
    *,
    source: str = "steady",
) -> Dict[str, MetricStats]:
    """对一组运行按多个指标做均值±标准差聚合。

    Parameters
    ----------
    metrics:
        ``{输出名: 取值函数}``。取值函数接收 :class:`RunSummary` 并返回 float。
    source:
        仅用于文档说明（``steady`` / ``mean_all`` / ``final`` / ``comm`` / ``energy``）。
    """
    out: Dict[str, MetricStats] = {}
    for name, fn in metrics.items():
        values: List[float] = []
        for r in runs:
            try:
                v = float(fn(r))
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(v):
                values.append(v)
        mean, std = mean_std(values)
        out[name] = MetricStats(key=name, mean=mean, std=std, n_runs=len(values), values=values)
    return out


def collect_seeds(runs: Sequence[RunSummary]) -> List[int]:
    """返回该组运行覆盖的种子列表（升序）。"""
    return sorted({int(r.seed) for r in runs})


def check_seed_coverage(groups: Dict[Any, Sequence[RunSummary]], expected: int) -> List[str]:
    """检查每组运行的种子数是否达到 ``expected``，返回告警列表。

    论文要求「所有实验重复 5 次，报告均值与标准差」，
    该检查避免在种子数不足时静默产出不可用表格。
    """
    warnings: List[str] = []
    for key, runs in groups.items():
        seeds = collect_seeds(runs)
        if len(seeds) < int(expected):
            warnings.append(
                f"{key}: 只有 {len(seeds)} 个种子（{seeds}），少于预期的 {expected} 个"
            )
    return warnings
