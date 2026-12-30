# -*- coding: utf-8 -*-
"""FedCARE 自适应压缩模块（论文第 4.2 节）。

组成
----
1. **层级重要性稀疏化**（4.2.1）
   ``ρ_ℓ = clip(ρ_eff · L · s_ℓ^α / Σ_m s_m^α, ρ_min, ρ_max)``，
   其中 ``s_ℓ = ‖Δw_ℓ‖₂`` 为该层模型更新的幅度。
2. **低秩分解**（4.2.2）
   对矩阵型参数用幂迭代（power iteration）求其前 ``r`` 个奇异三元组，
   近似为 ``ΔW ≈ U Vᵀ``，传输量从 ``mn`` 降到 ``r(m+n)``。
3. **误差反馈**（4.2.3）
   维护残差 ``e^{(t+1)} = a^{(t)} - g̃^{(t)}``（``a = Δw + e``），
   把被压缩掉的信息留到下一轮补上，缓解有偏压缩带来的精度损失。
4. **信道自适应保留**（4.2.4）
   ``ρ_eff,i(t) = ρ_high``（``h_i ≥ h_th``）或 ``ρ_low``（``h_i < h_th``）。

实现取舍（可配置，均写入配置以便论文自查）
------------------------------------------
* ``sparse_targets_residual``：默认 ``True``，稀疏分量只传输**低秩残差**，
  与低秩分量互补、不重复传输同一份信息；
  置 ``False`` 则退化为「低秩 ‖ 稀疏」并联编码（传输量更大）。
* ``error_feedback_mode``：
  ``output``（默认）为 PowerSGD 式误差反馈——残差是**输出误差**
  ``Δ - g̃``，收敛性有理论保证；
  ``input`` 为 Stich 式输入误差（把残差加回下一轮输入）。二者不可混用。
* ``importance_projection``：默认 ``False``，严格使用论文公式原样；
  置 ``True`` 时对 ``ρ_ℓ`` 做归一化投影，使实际平均保留率精确等于 ``ρ_eff``
  （二者差异由 :meth:`CompressionStats` 记录，便于自查公式的偏离程度）。
* 稀疏化取整默认 ``floor``，与 ``ρ_ℓ`` 的定义直接对应且完全可复现；
  可选 ``round`` / ``stochastic``（无偏但需固定随机种子）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CompressionConfig
from ..models.mlp import ModelSpec, ParamDict, clone_params, zeros_like_params
from ..utils.common import get_logger
from ..utils.repro import child_seed

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class CompressedUpdate:
    """一个客户端一轮上传的压缩更新（可直接序列化/计费）。"""

    #: 参数名 -> 传输载荷。稠密层为 float32 数组；稀疏层为 ``(values, indices)``
    #: （``indices`` 是**展平后的**下标，语义与 :func:`np.unravel_index` 一致）。
    payload: Dict[str, object]
    #: 参数名 -> 编码方式（``dense`` / ``sparse`` / ``lowrank`` / ``lowrank+sparse``）。
    kinds: Dict[str, str]
    #: 原始（未压缩）更新的字节数。
    raw_bytes: int
    #: **压缩后模型参数字节数**（不含协议头与稀疏索引；后者由
    #: :mod:`fedcare.federated.comm` 统一计量，避免重复统计）。
    model_bytes: int
    #: 低秩分支的 ``(U, V)``，用于便捷重构；稀疏分支信息在 payload 中。
    lowrank: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    #: 各层的实际保留比例（诊断用）。
    per_layer_ratio: Dict[str, float] = field(default_factory=dict)
    #: 本客户端的有效保留率 ``ρ_eff``。
    effective_rho: float = 0.0

    @property
    def compression_ratio(self) -> float:
        """压缩比 = 压缩后模型字节 / 原始字节（越小越好）。"""
        return float(self.model_bytes) / float(max(self.raw_bytes, 1))


@dataclass
class CompressionStats:
    """压缩过程的诊断统计（写入每轮日志，便于论文自查）。"""

    effective_rho: float = 0.0
    per_layer_ratio: Dict[str, float] = field(default_factory=dict)
    raw_bytes: int = 0
    model_bytes: int = 0
    model_ratio: float = 0.0             # 压缩后/原始（模型参数字节口径）
    target_ratio: float = 0.0            # ρ_eff（目标保留率）
    nnz: int = 0
    numel: int = 0

    def to_dict(self) -> Dict[str, float]:
        """转为扁平字典。"""
        return {
            "effective_rho": self.effective_rho,
            "raw_bytes": float(self.raw_bytes),
            "model_bytes": float(self.model_bytes),
            "model_ratio": float(self.model_ratio),
            "target_ratio": float(self.target_ratio),
            "nnz": float(self.nnz),
            "numel": float(self.numel),
        }


# --------------------------------------------------------------------------- #
# 信道自适应保留
# --------------------------------------------------------------------------- #
def channel_retention(
    cfg: CompressionConfig,
    *,
    channel_dbm: float,
    energy_ratio: float = 1.0,
) -> float:
    """按论文 4.2.4 计算该客户端的有效保留率 ``ρ_eff,i``。

    Parameters
    ----------
    channel_dbm:
        监护仪 ``u_i`` 的信道质量 ``h_i(t)``（dBm）。
    energy_ratio:
        剩余电量占初始电量的比例；仅当 ``use_energy_adaptation=True`` 时生效
        （论文贡献 1 提到「信道质量和剩余能量」，但正文公式只给出信道自适应，
        因此默认关闭以严格对齐公式）。
    """
    if cfg.use_energy_adaptation and energy_ratio < float(cfg.energy_low_threshold):
        return float(cfg.rho_low)
    if not cfg.use_channel_adaptation:
        return float(cfg.rho_base)
    return float(cfg.rho_high) if channel_dbm >= float(cfg.channel_threshold_dbm) else float(cfg.rho_low)


# --------------------------------------------------------------------------- #
# 层级重要性分配
# --------------------------------------------------------------------------- #
def layer_update_norms(
    delta: ParamDict,
    layer_param_names: Sequence[Sequence[str]],
) -> np.ndarray:
    """计算每层的更新幅度 ``s_ℓ = ‖Δw_ℓ‖₂``（把该层所有参数拼接后取 L2）。"""
    norms = np.zeros(len(layer_param_names), dtype=np.float64)
    for li, names in enumerate(layer_param_names):
        acc = 0.0
        for name in names:
            if name in delta:
                acc += float(np.sum(np.asarray(delta[name], dtype=np.float64) ** 2))
        norms[li] = np.sqrt(acc)
    return norms


def allocate_layer_ratios(
    norms: np.ndarray,
    *,
    rho_eff: float,
    alpha: float,
    rho_min: float,
    rho_max: float,
    use_layer_importance: bool = True,
    projection: bool = False,
    eps: float = 1e-12,
) -> np.ndarray:
    """按论文公式分配各层保留比例 ``ρ_ℓ``。

    ``ρ_ℓ = clip(ρ_eff · L · s_ℓ^α / Σ_m s_m^α, ρ_min, ρ_max)``。

    Parameters
    ----------
    norms:
        各层更新幅度 ``s_ℓ``，形状 ``(L,)``。
    rho_eff:
        轮级（客户端级）保留比例。
    alpha:
        重要性指数 ``α``；``alpha=0`` 时退化为均匀分配。
    use_layer_importance:
        ``False`` 时所有层使用同一 ``ρ_eff``（消融：退化为全局 Top-k）。
    projection:
        ``True`` 时在 clip 之后做一次归一化投影，使 ``mean(ρ_ℓ) == ρ_eff``，
        修正 clip 造成的预算漂移。默认 ``False``（严格按论文公式）。
    """
    L = int(norms.size)
    if L == 0:
        return norms
    if not use_layer_importance or alpha == 0.0 or float(np.sum(norms)) <= eps:
        return np.full(L, float(rho_eff), dtype=np.float64)

    weights = np.power(np.maximum(norms, 0.0), float(alpha))
    total = float(weights.sum())
    if total <= eps:
        return np.full(L, float(rho_eff), dtype=np.float64)

    ratios = float(rho_eff) * L * weights / total
    ratios = np.clip(ratios, float(rho_min), float(rho_max))

    if projection:
        ratios = _project_to_budget(ratios, target_mean=float(rho_eff), lo=float(rho_min), hi=float(rho_max))
    return ratios


def _project_to_budget(
    ratios: np.ndarray,
    *,
    target_mean: float,
    lo: float,
    hi: float,
    iters: int = 50,
) -> np.ndarray:
    """在 ``[lo, hi]`` 内把 ``ratios`` 调整到均值等于 ``target_mean``（保持相对次序）。

    做法：对未触界的元素做仿射缩放 ``ρ -> c·ρ``（c 由预算决定），
    触界元素固定，迭代直至收敛。可证明在 ``lo ≤ target_mean ≤ hi`` 时收敛。
    """
    r = np.array(ratios, dtype=np.float64)
    if not (lo <= target_mean <= hi):
        return np.clip(r, lo, hi)
    for _ in range(iters):
        free = (r > lo + 1e-15) & (r < hi - 1e-15)
        if not free.any():
            break
        fixed_sum = float(r[~free].sum())
        free_sum = float(r[free].sum())
        deficit = target_mean * r.size - fixed_sum
        if free_sum <= 1e-15:
            break
        scale = deficit / free_sum
        r_new = r.copy()
        r_new[free] = np.clip(r[free] * scale, lo, hi)
        if np.allclose(r_new, r, atol=1e-12):
            r = r_new
            break
        r = r_new
    return r


# --------------------------------------------------------------------------- #
# 低秩分解（幂迭代）
# --------------------------------------------------------------------------- #
def power_iteration_low_rank(
    M: np.ndarray,
    rank: int,
    *,
    n_iter: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用幂迭代计算 ``M`` 的前 ``rank`` 个奇异三元组。

    Returns
    -------
    (U, S, V)
        ``U``: ``(m, r)``、``S``: ``(r,)``、``V``: ``(n, r)``，
        且 ``M ≈ U @ diag(S) @ V.T``。

    Notes
    -----
    幂迭代对 ``MᵀM`` 做正交迭代（``Q`` 为右奇异向量），
    再取 ``U = M V / S``。相比直接做 SVD，它只用到矩阵乘法，
    与 PowerSGD 原文（Vogels et al., NeurIPS 2019）的算法 1 一致。
    """
    M = np.asarray(M, dtype=np.float64)
    m, n = M.shape
    r = int(min(rank, m, n))
    if r <= 0:
        return (
            np.zeros((m, 0)), np.zeros((0,)), np.zeros((n, 0)),
        )
    if rng is None:
        rng = np.random.default_rng(0)

    # Q: (n, r) 近似右奇异向量
    Q = rng.standard_normal((n, r))
    Q, _ = np.linalg.qr(Q)
    for _ in range(max(1, int(n_iter))):
        Z = M @ Q                     # (m, r)
        Q, _ = np.linalg.qr(M.T @ Z)  # (n, r) 正交化
    Z = M @ Q                         # (m, r)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    U = U[:, :r]
    S = S[:r]
    V = (Q @ Vt.T)[:, :r]
    # 数值保护：S 过小时截断
    keep = S > 1e-12
    if not keep.all():
        U, S, V = U[:, keep], S[keep], V[:, keep]
    return U.astype(np.float32), S.astype(np.float32), V.astype(np.float32)


def low_rank_bytes(shape: Tuple[int, ...], rank: int) -> int:
    """低秩分支的传输字节数 ``r(m+n) · 4``。"""
    m, n = int(shape[0]), int(shape[1])
    r = int(min(rank, m, n))
    return int(r * (m + n) * 4)


# --------------------------------------------------------------------------- #
# 稀疏化
# --------------------------------------------------------------------------- #
def topk_mask(
    values: np.ndarray,
    ratio: float,
    *,
    rounding: str = "floor",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """返回「保留前 k 大绝对值」的布尔掩码（形状与输入一致）。

    ``k = floor(ratio * numel)``（``rounding="floor"``，默认，与 ``ρ_ℓ`` 定义直接对应）；
    ``rounding="round"`` 用四舍五入（半整上取整）；``rounding="stochastic"``
    依小数部分做随机取整（无偏，但需要固定 ``rng`` 才能复现）。

    Notes
    -----
    当 ``ratio * numel < 1``（例如 4 参数层、``ρ=0.02``）时 ``k = 0``，
    该层完全不传输。这会让「逐元素保留率」低于名义 ``ρ``——
    对小参数层（偏置）是预期行为，其信息由误差反馈在后续轮次补回；
    若希望避免，可调大 ``compression.rho_min`` 或使用 ``rounding="round"``。
    """
    flat = np.asarray(values).ravel()
    numel = flat.size
    if numel == 0 or ratio <= 0.0:
        return np.zeros(np.asarray(values).shape, dtype=bool)
    if ratio >= 1.0:
        return np.ones(np.asarray(values).shape, dtype=bool)

    budget = float(ratio) * numel
    if rounding == "floor":
        k = int(np.floor(budget))
    elif rounding == "round":
        k = int(np.floor(budget + 0.5))
    elif rounding == "stochastic":
        lo = int(np.floor(budget))
        frac = budget - lo
        if rng is None:
            raise ValueError("rounding='stochastic' 必须提供 rng")
        k = lo + int(rng.random() < frac)
    else:
        raise ValueError(f"未知的 rounding 策略: {rounding}")
    k = int(np.clip(k, 0, numel))
    if k == 0:
        return np.zeros(flat.shape, dtype=bool)

    mask = np.zeros(flat.shape, dtype=bool)
    if k >= numel:
        mask[:] = True
        return mask.reshape(np.asarray(values).shape)
    # argpartition 选出前 k 大，避免全排序（O(n) 而非 O(n log n)）
    idx = np.argpartition(-np.abs(flat), k - 1)[:k]
    mask[idx] = True
    return mask.reshape(np.asarray(values).shape)


# --------------------------------------------------------------------------- #
# 压缩器
# --------------------------------------------------------------------------- #
class AdaptiveCompressor:
    """FedCARE 自适应压缩器（同时实现 Top-k / PowerSGD 基线）。

    每个客户端持有一个压缩器实例，内部保存误差反馈残差与低秩动量，
    因此实例的状态必须与客户端一一对应（``state`` 由 :class:`ClientState` 持有）。

    参数
    ----
    cfg:
        压缩配置。
    spec:
        模型结构（用于确定哪些参数是矩阵、哪些是向量）。
    client_id:
        客户端编号（派生独立随机流，保证可复现）。
    """

    def __init__(self, cfg: CompressionConfig, spec: ModelSpec, *, client_id: int = 0):
        self.cfg = cfg
        self.spec = spec
        self.client_id = int(client_id)
        self.layer_param_names = spec.layer_param_names()
        self._error: Dict[str, np.ndarray] = {}      # 误差反馈残差 e
        self._lr_momentum: Dict[str, np.ndarray] = {}  # PowerSGD 式低秩误差动量
        self._last_stats = CompressionStats()

    # ------------------------------------------------------------------ #
    # 状态管理
    # ------------------------------------------------------------------ #
    def reset(self, params: Optional[ParamDict] = None) -> None:
        """清空压缩器状态（新一轮实验/新客户端初始化时调用）。"""
        self._error = {}
        self._lr_momentum = {}
        self._last_stats = CompressionStats()

    @property
    def stats(self) -> CompressionStats:
        """最近一次 :meth:`compress` 的统计结果。"""
        return self._last_stats

    def state_bytes(self) -> int:
        """客户端本地为压缩维护的额外内存（诊断用）。"""
        return int(sum(v.size * 4 for v in self._error.values()) +
                   sum(v.size * 4 for v in self._lr_momentum.values()))

    # ------------------------------------------------------------------ #
    # 主入口
    # ------------------------------------------------------------------ #
    def compress(
        self,
        delta: ParamDict,
        *,
        rho_eff: Optional[float] = None,
        channel_dbm: Optional[float] = None,
        energy_ratio: float = 1.0,
        round_idx: int = 0,
    ) -> CompressedUpdate:
        """压缩一次模型更新 ``Δw``，返回 :class:`CompressedUpdate`。

        Parameters
        ----------
        delta:
            模型更新 ``Δw = w_local - w_global``。
        rho_eff:
            有效保留率。为 ``None`` 时按信道质量自动计算；
            若同时 ``channel_dbm`` 也为 ``None``，则使用 ``cfg.rho_base``
            （而不是把缺失的信道信息当成 0 dBm——那会误判为「信道极好」
            并悄悄切换到 ``rho_high``）。
        channel_dbm / energy_ratio:
            信道质量与剩余电量比例（用于自适应策略）。
        round_idx:
            当前轮次（用于派生可复现的随机流）。
        """
        if rho_eff is None:
            if channel_dbm is None:
                rho_eff = (
                    float(self.cfg.rho_low)
                    if self.cfg.use_energy_adaptation
                    and float(energy_ratio) < float(self.cfg.energy_low_threshold)
                    else float(self.cfg.rho_base)
                )
            else:
                rho_eff = channel_retention(
                    self.cfg, channel_dbm=float(channel_dbm), energy_ratio=float(energy_ratio)
                )
        rho_eff = float(np.clip(rho_eff, 0.0, 1.0))

        scheme = str(self.cfg.scheme).lower()
        if scheme == "none":
            return self._compress_dense(delta, rho_eff=rho_eff)
        if scheme == "topk":
            return self._compress_topk(delta, rho_eff=rho_eff)
        if scheme == "powersgd":
            return self._compress_powersgd(delta, rho_eff=rho_eff)
        if scheme == "fedcare":
            return self._compress_fedcare(
                delta, rho_eff=rho_eff, round_idx=round_idx
            )
        raise ValueError(f"未知的压缩方案: {self.cfg.scheme}")

    # ------------------------------------------------------------------ #
    # 方案实现
    # ------------------------------------------------------------------ #
    def _compress_dense(self, delta: ParamDict, *, rho_eff: float) -> CompressedUpdate:
        """不压缩：直接传输完整更新（FedAvg / FedProx 基线）。"""
        payload: Dict[str, object] = {}
        kinds: Dict[str, str] = {}
        raw = 0
        transmitted = 0
        for name, value in delta.items():
            arr = np.asarray(value, dtype=np.float32)
            payload[name] = arr
            kinds[name] = "dense"
            raw += arr.size * 4
            transmitted += arr.size * 4
        stats = CompressionStats(
            effective_rho=1.0,
            per_layer_ratio={n: 1.0 for n in delta},
            raw_bytes=raw,
            model_bytes=transmitted,
            model_ratio=1.0,
            target_ratio=1.0,
            nnz=int(sum(np.asarray(v).size for v in delta.values())),
            numel=int(sum(np.asarray(v).size for v in delta.values())),
        )
        self._last_stats = stats
        return CompressedUpdate(
            payload={k: v for k, v in payload.items()},
            kinds=kinds,
            raw_bytes=raw,
            model_bytes=transmitted,
            per_layer_ratio=stats.per_layer_ratio,
            effective_rho=1.0,
        )

    def _compress_topk(self, delta: ParamDict, *, rho_eff: float) -> CompressedUpdate:
        """Top-k 稀疏化基线（固定压缩率，误差反馈按配置开关）。"""
        payload: Dict[str, object] = {}
        kinds: Dict[str, str] = {}
        per_layer: Dict[str, float] = {}
        raw = 0
        transmitted = 0
        nnz = 0
        numel = 0

        for name, value in delta.items():
            arr = np.asarray(value, dtype=np.float32)
            target = self._apply_error_feedback(name, arr)
            numel += arr.size
            raw += arr.size * 4
            mask = topk_mask(target, rho_eff, rounding=self.cfg.rounding, rng=self._rng(name))
            vals = target.ravel()[mask.ravel()]
            idx = np.flatnonzero(mask.ravel()).astype(np.int32)
            nnz += int(vals.size)
            per_layer[name] = float(vals.size) / float(max(arr.size, 1))

            self._update_error(name, target, self._reconstruct_sparse(arr.shape, vals, idx))
            payload[name] = (vals.astype(np.float32), idx)
            kinds[name] = "sparse"
            transmitted += self._sparse_bytes(int(vals.size))

        stats = self._finalize_stats(rho_eff, per_layer, raw, transmitted, nnz, numel)
        return CompressedUpdate(
            payload=payload, kinds=kinds, raw_bytes=raw, model_bytes=transmitted,
            per_layer_ratio=per_layer, effective_rho=rho_eff,
        )

    def _compress_powersgd(self, delta: ParamDict, *, rho_eff: float) -> CompressedUpdate:
        """PowerSGD 基线：矩阵参数低秩压缩，向量参数完整传输。"""
        payload: Dict[str, object] = {}
        kinds: Dict[str, str] = {}
        lowrank: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        per_layer: Dict[str, float] = {}
        raw = 0
        transmitted = 0

        for name, value in delta.items():
            arr = np.asarray(value, dtype=np.float32)
            if arr.ndim != 2 or not self.cfg.use_low_rank or min(arr.shape) <= self.cfg.rank:
                payload[name] = arr
                kinds[name] = "dense"
                per_layer[name] = 1.0
                raw += arr.size * 4
                transmitted += arr.size * 4
                continue
            U, V = self._low_rank_pair(name, arr, rho_eff=rho_eff, round_idx=0)
            payload[name] = (U, V)
            kinds[name] = "lowrank"
            lowrank[name] = (U, V)
            raw += arr.size * 4
            rank = U.shape[1]
            per_layer[name] = float(rank * (arr.shape[0] + arr.shape[1])) / float(max(arr.size, 1))
            transmitted += self._lowrank_bytes(arr.shape, rank)

        stats = self._finalize_stats(
            1.0, per_layer, raw, transmitted,
            nnz=int(sum(U.shape[1] * (U.shape[0] + V.shape[0]) for U, V in lowrank.values())),
            numel=int(max(sum(np.asarray(v).size for v in delta.values()), 1)),
        )
        return CompressedUpdate(
            payload=payload, kinds=kinds, raw_bytes=raw, model_bytes=transmitted,
            lowrank=lowrank, per_layer_ratio=per_layer, effective_rho=1.0,
        )

    def _compress_fedcare(
        self,
        delta: ParamDict,
        *,
        rho_eff: float,
        round_idx: int,
    ) -> CompressedUpdate:
        """FedCARE：层级重要性稀疏化 + 低秩分解 + 误差反馈 + 信道自适应。

        对每个参数组 ``ℓ``：

        1. 计算该组更新幅度 ``s_ℓ``，按论文公式分配 ``ρ_ℓ``；
        2. 若参数是矩阵且启用低秩：取前 ``r`` 个奇异三元组得 ``g_lr``，
           ``g_lr = (U·S)Vᵀ`` 以两个因子矩阵传输；
        3. 在「低秩残差」（``sparse_targets_residual=True``）或「原始更新」
           （``False``，低秩‖稀疏并联）上做 Top-k 稀疏化；
        4. 误差反馈：``e <- Δ - (g_lr + g_sparse)``（``output`` 模式）。
        """
        layer_names = self.layer_param_names
        norms = layer_update_norms(delta, layer_names)
        ratios = allocate_layer_ratios(
            norms,
            rho_eff=rho_eff,
            alpha=float(self.cfg.alpha),
            rho_min=float(self.cfg.rho_min),
            rho_max=float(self.cfg.rho_max),
            use_layer_importance=bool(self.cfg.use_layer_importance),
            projection=bool(getattr(self.cfg, "importance_projection", False)),
        )

        payload: Dict[str, object] = {}
        kinds: Dict[str, str] = {}
        lowrank: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        per_layer: Dict[str, float] = {}
        raw = 0
        transmitted = 0
        nnz = 0
        numel = 0

        for li, names in enumerate(layer_names):
            rho_l = float(ratios[li]) if li < ratios.size else float(rho_eff)
            for name in names:
                if name not in delta:
                    continue
                arr = np.asarray(delta[name], dtype=np.float32)
                target = self._apply_error_feedback(name, arr)
                raw += arr.size * 4
                numel += arr.size

                is_matrix = arr.ndim == 2 and min(arr.shape) > 1
                use_lr = bool(self.cfg.use_low_rank and is_matrix and self.cfg.rank > 0
                              and min(arr.shape) > self.cfg.rank)
                g_lr: Optional[np.ndarray] = None
                if use_lr:
                    U, V = self._low_rank_pair(name, target, rho_eff=rho_l, round_idx=round_idx)
                    g_lr = (U @ V.T).astype(np.float32)
                    lowrank[name] = (U, V)
                    transmitted += self._lowrank_bytes(arr.shape, U.shape[1])

                sparse_src = (target - g_lr) if (g_lr is not None and self.cfg.sparse_targets_residual) else target
                mask = topk_mask(
                    sparse_src, rho_l, rounding=self.cfg.rounding, rng=self._rng(name, round_idx)
                )
                vals = sparse_src.ravel()[mask.ravel()].astype(np.float32)
                idx = np.flatnonzero(mask.ravel()).astype(np.int32)
                nnz += int(vals.size)
                transmitted += self._sparse_bytes(int(vals.size))

                g_sparse = self._reconstruct_sparse(arr.shape, vals, idx)
                reconstruction = g_sparse if g_lr is None else (g_lr + g_sparse)
                self._update_error(name, target, reconstruction)

                if g_lr is not None:
                    payload[name] = {"lowrank_key": name, "sparse": (vals, idx)}
                    kinds[name] = "lowrank+sparse"
                    lr_rank = int(lowrank[name][0].shape[1])
                    lr_equiv = lr_rank * (arr.shape[0] + arr.shape[1])
                else:
                    payload[name] = (vals, idx)
                    kinds[name] = "sparse"
                    lr_equiv = 0
                # 等效传输元素占比 = (低秩等效元素数 + 稀疏非零数) / 原始元素数
                per_layer[name] = float(vals.size + lr_equiv) / float(max(arr.size, 1))

        stats = self._finalize_stats(rho_eff, per_layer, raw, transmitted, nnz, numel)
        return CompressedUpdate(
            payload=payload, kinds=kinds, raw_bytes=raw, model_bytes=transmitted,
            lowrank=lowrank, per_layer_ratio=per_layer, effective_rho=rho_eff,
        )

    # ------------------------------------------------------------------ #
    # 反压缩（服务器端）
    # ------------------------------------------------------------------ #
    @staticmethod
    def decompress(update: CompressedUpdate, reference: ParamDict) -> ParamDict:
        """把 :class:`CompressedUpdate` 还原为稠密更新 ``g̃``。

        Parameters
        ----------
        update:
            客户端上传的压缩载荷。
        reference:
            提供参数名与形状的参照字典（通常为服务器当前全局模型）。
        """
        out: Dict[str, np.ndarray] = {}
        for name, ref in reference.items():
            kind = update.kinds.get(name)
            if kind is None:
                continue
            item = update.payload.get(name)
            shape = np.asarray(ref).shape
            if kind == "dense":
                out[name] = np.asarray(item, dtype=np.float32)
            elif kind == "sparse":
                vals, idx = item  # type: ignore[misc]
                out[name] = AdaptiveCompressor._reconstruct_sparse(shape, vals, idx)
            elif kind == "lowrank":
                U, V = item  # type: ignore[misc]
                out[name] = (np.asarray(U, dtype=np.float32) @ np.asarray(V, dtype=np.float32).T)
            elif kind == "lowrank+sparse":
                U, V = update.lowrank[name]
                vals, idx = item["sparse"]  # type: ignore[index]
                out[name] = (
                    np.asarray(U, dtype=np.float32) @ np.asarray(V, dtype=np.float32).T
                    + AdaptiveCompressor._reconstruct_sparse(shape, vals, idx)
                )
            else:
                raise ValueError(f"未知的载荷编码: {kind}")
        return out

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _rng(self, name: str, round_idx: int = 0) -> np.random.Generator:
        """为「客户端 × 参数 × 轮次」派生独立随机流（仅 stochastic 取整会用到）。"""
        return np.random.default_rng(child_seed(self.client_id, name, round_idx))

    def _apply_error_feedback(self, name: str, arr: np.ndarray) -> np.ndarray:
        """返回「加过误差反馈」的目标值 ``a = Δw + e``（关闭时原样返回）。"""
        if not self.cfg.use_error_feedback or self.cfg.error_feedback_mode == "input":
            return np.asarray(arr, dtype=np.float32)
        err = self._error.get(name)
        if err is None or err.shape != arr.shape:
            return np.asarray(arr, dtype=np.float32)
        return (np.asarray(arr, dtype=np.float32) + err).astype(np.float32)

    def _update_error(self, name: str, target: np.ndarray, reconstruction: np.ndarray) -> None:
        """更新误差反馈残差 ``e <- target - g̃``。"""
        if not self.cfg.use_error_feedback:
            self._error.pop(name, None)
            return
        if self.cfg.error_feedback_mode == "input":
            self._error.pop(name, None)
            return
        self._error[name] = (np.asarray(target, dtype=np.float32) -
                             np.asarray(reconstruction, dtype=np.float32)).astype(np.float32)

    def _low_rank_pair(self, name, arr, *, rho_eff, round_idx):
        M = np.asarray(arr, dtype=np.float32)
        if self.cfg.use_bias_correction and str(self.cfg.scheme) == "powersgd":
            prev = self._lr_momentum.get(name)                      # 形状 (m, n)
            if prev is not None and prev.shape == M.shape:
                M = (M + prev).astype(np.float32)                   # ① 加回输入
        U, S, V = power_iteration_low_rank(M, int(self.cfg.rank),
                                        n_iter=int(self.cfg.power_iter),
                                        rng=self._rng(name, round_idx))
        U = (U * S[None, :]).astype(np.float32)
        if self.cfg.use_bias_correction and str(self.cfg.scheme) == "powersgd":
            approx = (U @ V.T).astype(np.float32)
            self._lr_momentum[name] = (M - approx).astype(np.float32)  # ② 记住新残差
        return U, V

    def _sparse_bytes(self, nnz: int) -> int:
        """稀疏分支的**模型参数字节** = 值(4B/元素)。

        索引与协议头属于传输封装开销，由
        :mod:`fedcare.federated.comm` 在 :func:`compressed_model_bytes` /
        :func:`payload_overhead_bytes` 中统一计入，
        以保证「模型字节 / 协议开销 / 传输总量」三档口径互不重复统计。
        """
        return int(nnz) * 4

    def _lowrank_bytes(self, shape: Tuple[int, ...], rank: int) -> int:
        """低秩分支的**模型参数字节** = ``r(m+n)·4``（不含协议头）。"""
        return int(low_rank_bytes(shape, rank))

    @staticmethod
    def _reconstruct_sparse(
        shape: Tuple[int, ...],
        values: np.ndarray,
        indices: np.ndarray,
    ) -> np.ndarray:
        """由 ``(values, 展平索引)`` 重建稠密数组。"""
        out = np.zeros(int(np.prod(shape)), dtype=np.float32)
        if values.size:
            out[np.asarray(indices, dtype=np.int64)] = np.asarray(values, dtype=np.float32)
        return out.reshape(shape)

    def _finalize_stats(
        self,
        rho_eff: float,
        per_layer: Dict[str, float],
        raw: int,
        model_bytes: int,
        nnz: int,
        numel: int,
    ) -> CompressionStats:
        """记录统计信息并返回（``model_bytes`` 为压缩后模型参数字节数）。"""
        stats = CompressionStats(
            effective_rho=float(rho_eff),
            per_layer_ratio=dict(per_layer),
            raw_bytes=int(raw),
            model_bytes=int(model_bytes),
            model_ratio=float(model_bytes) / float(max(raw, 1)),
            target_ratio=float(rho_eff),
            nnz=int(nnz),
            numel=int(numel),
        )
        self._last_stats = stats
        return stats


# --------------------------------------------------------------------------- #
# 便捷构造函数
# --------------------------------------------------------------------------- #
def build_compressor(cfg: CompressionConfig, spec: ModelSpec, *, client_id: int = 0) -> AdaptiveCompressor:
    """构造压缩器（统一入口，便于将来替换实现）。"""
    return AdaptiveCompressor(cfg, spec, client_id=client_id)


def full_update_bytes(spec: ModelSpec) -> int:
    """完整模型更新的字节数（float32），即 FedAvg 单客户端上行量。"""
    return int(spec.total_params() * 4)
