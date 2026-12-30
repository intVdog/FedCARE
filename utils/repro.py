# -*- coding: utf-8 -*-
"""全局随机种子与可复现性工具。

本模块集中管理所有随机源（numpy 全局 RNG、各模块私有 RNG），
保证「相同 seed + 相同配置 -> 相同结果」。论文要求所有实验重复 5 次
并报告均值 ± 标准差，因此可复现性是硬性要求。
"""

from __future__ import annotations

import contextlib
import os
import random
from typing import Iterator, Optional, Sequence

import numpy as np

#: 论文默认使用的 5 个随机种子（对应正文「所有实验重复 5 次」）
PAPER_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


def seed_everything(seed: int, *, deterministic: bool = True) -> np.random.Generator:
    """设置全局随机种子，并返回一个独立的 ``numpy`` 随机数生成器。

    Parameters
    ----------
    seed:
        随机种子。
    deterministic:
        是否额外设置环境变量以抑制第三方库的非确定性行为
        （纯 numpy 实现下影响有限，保留以便将来接入 torch 后端）。

    Returns
    -------
    numpy.random.Generator
        以 ``seed`` 初始化的 ``PCG64`` 生成器，供调用方显式传递使用，
        避免依赖隐式全局状态。
    """
    if deterministic:
        os.environ.setdefault("PYTHONHASHSEED", str(seed))

    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


@contextlib.contextmanager
def numpy_seed(seed: int) -> Iterator[np.random.Generator]:
    """临时切换 numpy 全局随机状态的上下文管理器。

    用于「某个子过程必须可复现、但不应污染主流程随机流」的场景，
    例如压缩器内部的幂迭代随机初始化。
    """
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        yield np.random.default_rng(seed)
    finally:
        np.random.set_state(state)


def child_seed(base_seed: int, *tags: object) -> int:
    """由基准种子与若干标签派生出稳定的子种子。

    ``child_seed(0, "compress", 3)`` 与调用顺序无关，只与标签内容有关，
    因此可以安全地用于「每个客户端 / 每一轮 / 每个模块」的独立随机流。
    """
    payload = "|".join([str(base_seed)] + [str(t) for t in tags])
    # 使用 blake2b 而非内置 hash()，因为后者受 PYTHONHASHSEED 影响
    import hashlib

    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def resolve_seeds(seeds: Optional[Sequence[int]]) -> list[int]:
    """把命令行/配置里的 seed 列表规整为 ``list[int]``（空则用论文默认值）。"""
    if seeds is None:
        return list(PAPER_SEEDS)
    out = [int(s) for s in seeds]
    if not out:
        return list(PAPER_SEEDS)
    return out
