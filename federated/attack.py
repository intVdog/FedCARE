# -*- coding: utf-8 -*-
"""对抗攻击模块：恶意客户端集合、覆盖膨胀与标签翻转。

本模块只负责**生成攻击行为**，判定谁参与、以及如何防御，分别由
:mod:`fedcare.federated.selection` 与 :mod:`fedcare.federated.server` 负责。

两个攻击面彼此独立，可单独启用也可叠加：

* **覆盖膨胀**（``inflation_factor > 1``）：放大自报的类别样本数 ``n_{i,c}``。
  它只作用于选择环节，本地训练保持诚实。
* **标签翻转**（``label_flip_fraction > 0``）：把本地训练集中目标类的标签翻到
  另一类。它只作用于训练环节，不改变上报统计。

设计上刻意保持「只读原数据」：投毒在每次调用时生成标签副本，
不修改缓存中的 ``ClientShard``，因此同一进程内多方法串跑不会互相污染。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..utils.common import get_logger

logger = get_logger(__name__)


def select_malicious(
    *,
    num_clients: int,
    seed: int,
    fraction: float,
) -> List[int]:
    """按比例抽样恶意客户端编号（确定性，与运行次数无关）。

    Parameters
    ----------
    num_clients:
        客户端总数。
    seed:
        抽样种子。取运行种子，使同一配置可复现。
    fraction:
        恶意比例 ``[0, 1]``。小于等于 0 时返回空列表；大于 1 时截断为 1。
    """
    frac = float(max(0.0, min(1.0, fraction)))
    n_bad = int(round(frac * int(num_clients)))
    if n_bad <= 0:
        return []
    rng = np.random.default_rng(int(seed) * 7919 + 17)
    chosen = rng.choice(int(num_clients), size=n_bad, replace=False)
    return sorted(int(v) for v in chosen)


def resolve_target_class(
    class_names: Sequence[str],
    counts_per_class: np.ndarray,
    requested: str,
) -> int:
    """确定攻击目标类。

    显式给出 ``requested`` 时按名称查找；为空时取样本数最少的类，
    因为覆盖率最低的类别最容易被「膨胀」撬动。
    """
    names = [str(x) for x in class_names]
    if requested:
        if requested not in names:
            raise ValueError(f"目标类 '{requested}' 不在类别表 {names} 中")
        return int(names.index(requested))
    return int(np.argmin(np.asarray(counts_per_class, dtype=np.float64)))


def inflate_class_counts(
    counts: np.ndarray,
    *,
    target: int,
    factor: float,
) -> np.ndarray:
    """把 ``counts[target]`` 放大 ``factor`` 倍，其余类别不变。

    ``factor <= 1`` 时原样返回副本，便于诚实/恶意两条路径共用同一段代码。
    """
    out = np.asarray(counts, dtype=np.float64).copy()
    f = float(factor)
    if f <= 1.0 or out.size == 0:
        return out
    idx = int(target)
    # 目标类样本为 0 时给一个与总样本同量级的基数，否则放大倍数没有意义
    base = out[idx] if out[idx] > 0 else max(out.sum(), 1.0)
    out[idx] = base * f
    return out


def flip_labels(
    y: np.ndarray,
    *,
    target: int,
    flip_to: int,
    fraction: float,
) -> Tuple[np.ndarray, int]:
    """把 ``target`` 类中比例为 ``fraction`` 的样本标签改为 ``flip_to``。

    Returns
    -------
    (y_new, n_flipped)
        新的标签数组与被翻转的样本数。``fraction <= 0`` 或
        ``target == flip_to`` 时返回原数组的副本与 0。
    """
    out = np.asarray(y).copy()
    frac = float(fraction)
    if frac <= 0.0 or int(target) == int(flip_to):
        return out, 0
    mask = out == int(target)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return out, 0
    n_flip = int(round(frac * idx.size))
    if n_flip <= 0:
        return out, 0
    rng = np.random.default_rng(int(target) * 104729 + int(flip_to))
    pick = rng.choice(idx, size=n_flip, replace=False)
    out[pick] = int(flip_to)
    return out, n_flip


def resolve_flip_target(
    class_names: Sequence[str],
    counts_per_class: np.ndarray,
    target: int,
    requested: str,
) -> int:
    """确定标签翻转的目标类别。

    显式给出 ``requested`` 时按名称查找；为空时取样本最多的非目标类——
    翻到最大类会最大程度拉低目标类的召回。
    """
    names = [str(x) for x in class_names]
    if requested:
        if requested not in names:
            raise ValueError(f"翻转目标类 '{requested}' 不在类别表 {names} 中")
        return int(names.index(requested))
    counts = np.asarray(counts_per_class, dtype=np.float64).copy()
    counts[int(target)] = -1.0
    return int(np.argmax(counts))


def describe(attack_cfg, *, target_name: str, flip_name: str, n_malicious: int) -> Dict[str, object]:
    """把生效的攻击配置整理成可写入结果 JSON 的摘要。"""
    return {
        "malicious_fraction": float(attack_cfg.malicious_fraction),
        "n_malicious": int(n_malicious),
        "target_class": str(target_name),
        "inflation_factor": float(attack_cfg.inflation_factor),
        "label_flip_fraction": float(attack_cfg.label_flip_fraction),
        "flip_to": str(flip_name),
    }
