# -*- coding: utf-8 -*-
"""联邦客户端：本地训练、压缩上传、能耗计量。

一次客户端更新的完整流程
------------------------
1. 接收服务器广播的全局模型 ``w^{(t)}`` 与本轮学习率 ``η_t``；
2. 保存 ``w0 = w^{(t)}`` 作为计算模型更新 ``Δw`` 的基准，
   同时作为 FedProx 近端项 ``μ/2·‖w − w0‖²`` 的锚点；
3. 在本地数据上执行 ``E_local`` 个 epoch 的 mini-batch SGD
   （优化器每轮新建，即动量不跨轮累积——这是 FedAvg 的标准设置）；
4. 计算模型更新 ``Δw = w_local − w0``，按压缩配置压缩后上传；
5. 记录本地计算能耗，返回 :class:`ClientUpdate`。

设计说明
--------
* **随机性隔离**：dropout 掩码、数据打乱、压缩器内部随机流都由
  ``child_seed(base_seed, round, client, ...)`` 派生，
  因此「单独重跑某个客户端某一轮」可精确复现。
* **客户端状态**：压缩器的误差反馈残差、参与次数、电量等跨轮状态保存在
  :class:`ClientState` 中，与 :class:`ClientUpdate`（单轮结果）分离。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CompressionConfig, EnergyConfig, SimConfig, TrainConfig
from ..data.dataset import ClientShard
from ..models.mlp import (
    MLP,
    SGD,
    ModelSpec,
    ParamDict,
    clone_params,
    iterate_minibatches,
    lr_schedule,
    param_dict_delta,
)
from ..utils.common import Timer, get_logger
from ..utils.repro import child_seed
from .attack import flip_labels
from .comm import CommConfig, CommRecord
from .compression import AdaptiveCompressor, CompressedUpdate
from .energy import DeviceProfile, EnergyAccountant, EnergyBreakdown, channel_at, compute_energy_j

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class ClientState:
    """一台监护仪的跨轮状态。"""

    client_id: int
    profile: DeviceProfile
    shard: ClientShard
    compressor: AdaptiveCompressor
    #: 全局类别数 ``C``。必须在构造时显式给出：
    #: 某台监护仪可能恰好不含第 ``C-1`` 类样本，
    #: 若按 ``max(y)+1`` 推断会得到不一致的类别维度。
    num_classes: int = 0
    participations: int = 0
    cumulative_energy_j: float = 0.0
    last_round: int = -1
    local_loss: float = float("nan")
    #: 是否为恶意客户端（对抗实验）。为 ``True`` 时按攻击配置放大自报统计、
    #: 并在本地训练时翻转标签；诚实客户端的收入不受影响。
    malicious: bool = False

    def __post_init__(self) -> None:
        if self.num_classes <= 0:
            self.num_classes = int(self.shard.train.num_classes)

    @property
    def class_counts(self) -> np.ndarray:
        """本地类别计数 ``n_{i,c}``（形状 ``(C,)``，覆盖效用函数用）。"""
        return np.bincount(self.shard.train.y, minlength=self.num_classes)[: self.num_classes].astype(np.int64)

    def reported_class_counts(
        self,
        *,
        inflation_factor: float = 1.0,
        target: int = 0,
    ) -> np.ndarray:
        """**上报给服务器**的类别计数。

        诚实客户端返回真实计数；恶意客户端按 ``inflation_factor`` 放大目标类。
        攻击只在「上报」这一步发生，服务器无法从原始数据核验——这正是
        覆盖膨胀攻击的入口，对应论文威胁模型中的自报统计不可信假设。
        """
        counts = self.class_counts.astype(np.float64)
        if not self.malicious or float(inflation_factor) <= 1.0:
            return counts
        base = counts[int(target)] if counts[int(target)] > 0 else max(float(counts.sum()), 1.0)
        counts = counts.copy()
        counts[int(target)] = float(base) * float(inflation_factor)
        return counts

    @property
    def n_samples(self) -> int:
        """本地训练样本数 ``|D_i|``。"""
        return len(self.shard.train)

    @property
    def battery_j(self) -> float:
        """剩余电量 ``e_i(t)``。"""
        return float(self.profile.battery_j)

    @property
    def energy_ratio(self) -> float:
        """剩余电量占初始电量的比例。"""
        return float(self.profile.energy_ratio)


@dataclass
class ClientUpdate:
    """一次客户端本地训练 + 压缩的完整结果。"""

    client_id: int
    n_samples: int
    loss: float
    compressed: CompressedUpdate
    energy: EnergyBreakdown
    comm: Optional[CommRecord] = None
    train_seconds: float = 0.0
    local_epochs: int = 0
    learning_rate: float = 0.0
    #: 诊断信息（保留比例、是否触发信道自适应等）
    diagnostics: Dict[str, float] = field(default_factory=dict)

    @property
    def payload_bytes(self) -> int:
        """压缩后**模型参数字节数**（不含协议开销；总传输量由 CommAccountant 给出）。"""
        return int(self.compressed.model_bytes)


# --------------------------------------------------------------------------- #
# 本地训练
# --------------------------------------------------------------------------- #
def train_local(
    model: MLP,
    params: ParamDict,
    X: np.ndarray,
    y: np.ndarray,
    *,
    train_cfg: TrainConfig,
    local_epochs: int,
    lr: float,
    rng: np.random.Generator,
    prox_anchor: Optional[ParamDict] = None,
) -> Tuple[ParamDict, float]:
    """在本地数据上执行 ``local_epochs`` 轮 mini-batch SGD。

    Parameters
    ----------
    params:
        就地更新的参数字典（调用方负责先深拷贝）。
    prox_anchor:
        FedProx 近端锚点 ``w0``；为 ``None`` 时退化为标准 FedAvg 本地训练。
    rng:
        该客户端本轮专用随机源（打乱顺序与 dropout 掩码）。

    Returns
    -------
    (params, mean_loss)
        ``params`` 为更新后的参数（与输入同一对象），``mean_loss`` 为
        所有 mini-batch 的平均损失（按批大小加权）。
    """
    n = int(X.shape[0])
    if n == 0:
        return params, float("nan")

    optimizer = SGD(lr=float(lr), momentum=float(train_cfg.momentum), nesterov=False)
    total_loss = 0.0
    total_seen = 0

    for _ in range(int(max(1, local_epochs))):
        for idx in iterate_minibatches(n, int(train_cfg.batch_size), rng):
            xb = X[idx]
            yb = y[idx]
            loss, grads = model.loss_and_grads(
                params, xb, yb,
                weight_decay=float(train_cfg.weight_decay),
                rng=rng,
                prox_anchor=prox_anchor,
                prox_mu=float(train_cfg.fedprox_mu) if prox_anchor is not None else 0.0,
            )
            optimizer.step(params, grads)
            total_loss += float(loss) * idx.size
            total_seen += int(idx.size)
    mean_loss = float(total_loss / total_seen) if total_seen else float("nan")
    return params, mean_loss


# --------------------------------------------------------------------------- #
# 单客户端一轮
# --------------------------------------------------------------------------- #
def client_round(
    *,
    state: ClientState,
    model: MLP,
    global_params: ParamDict,
    model_spec: ModelSpec,
    round_idx: int,
    local_epochs: int,
    train_cfg: TrainConfig,
    compression_cfg: CompressionConfig,
    energy_cfg: EnergyConfig,
    sim_cfg: SimConfig,
    energy_accountant: EnergyAccountant,
    base_seed: int,
    downlink_bytes: int = 0,
    use_prox: bool = False,
    label_flip: Optional[Tuple[int, int, float]] = None,
) -> ClientUpdate:
    """执行一台监护仪一轮的「本地训练 -> 压缩上传 -> 能耗计量」。

    Parameters
    ----------
    state:
        客户端跨轮状态。
    global_params:
        服务器广播的全局模型（本函数不会修改它）。
    round_idx:
        当前联邦轮次（0-based）。
    downlink_bytes:
        服务器 -> 客户端广播的字节数（计入通信能耗）。
    use_prox:
        是否启用 FedProx 近端项（由方法配置显式给出，避免隐式耦合）。
    label_flip:
        可选的标签翻转设定 ``(target, flip_to, fraction)``。仅对恶意客户端
        生效，翻转发生在**标签副本**上，不修改缓存中的数据分片。

    Returns
    -------
    ClientUpdate
        含压缩载荷、能耗明细与诊断信息。
    """
    timer = Timer()
    cid = int(state.client_id)
    rng = np.random.default_rng(child_seed(base_seed, "client", cid, round_idx))

    # 1. 轮初基准（同时作为 FedProx 锚点）
    w0 = clone_params(global_params)
    local_params = clone_params(global_params)

    # 2. 学习率
    lr = lr_schedule(
        round_idx,
        base_lr=float(train_cfg.lr),
        warmup_rounds=int(train_cfg.warmup_rounds),
        cosine_end_round=int(train_cfg.cosine_end_round),
        min_lr=float(train_cfg.lr_min),
        total_rounds=int(train_cfg.rounds),
    )

    # 3. 本地训练（恶意客户端在此翻转标签，只在副本上操作）
    prox_anchor = w0 if (use_prox and float(train_cfg.fedprox_mu) > 0.0) else None
    train_y = state.shard.train.y
    n_flipped = 0
    if label_flip is not None and state.malicious:
        target, flip_to, frac = label_flip
        train_y, n_flipped = flip_labels(
            state.shard.train.y, target=int(target), flip_to=int(flip_to), fraction=float(frac)
        )
    _, loss = train_local(
        model, local_params, state.shard.train.X, train_y,
        train_cfg=train_cfg, local_epochs=int(local_epochs), lr=lr, rng=rng,
        prox_anchor=prox_anchor,
    )

    # 4. 模型更新 + 压缩
    delta = param_dict_delta(local_params, w0)
    # 本轮有效信道：纯函数（种子 × 客户端 × 轮次），服务器侧算出的值与本处相同。
    channel_dbm = channel_at(
        state.profile, seed=int(base_seed), round_idx=int(round_idx), sim=sim_cfg
    )
    update = state.compressor.compress(
        delta,
        channel_dbm=float(channel_dbm),
        energy_ratio=float(state.profile.energy_ratio),
        round_idx=int(round_idx),
    )

    # 5. 能耗（计算 + 通信）
    # M_up 只计模型参数字节（不含稀疏索引/协议头），与结果的 uplink_mb
    # （comm.paper_uplink_bytes）保持同一口径。
    breakdown = energy_accountant.local_energy(
        state.profile,
        n_samples=int(state.n_samples),
        uplink_bytes=int(update.model_bytes),
        downlink_bytes=int(downlink_bytes) if energy_cfg else 0,
    )

    state.participations += 1
    state.last_round = int(round_idx)
    state.local_loss = float(loss)
    state.cumulative_energy_j += float(breakdown.total_j)

    stats = state.compressor.stats
    return ClientUpdate(
        client_id=cid,
        n_samples=int(state.n_samples),
        loss=float(loss),
        compressed=update,
        energy=breakdown,
        train_seconds=timer.stop(),
        local_epochs=int(local_epochs),
        learning_rate=float(lr),
        diagnostics={
            "effective_rho": float(stats.effective_rho),
            "target_ratio": float(stats.target_ratio),
            "compression_ratio": float(stats.model_ratio),
            "channel_dbm": float(channel_dbm),
            "energy_ratio": float(state.profile.energy_ratio),
            "error_feedback_bytes": float(state.compressor.state_bytes()),
            "malicious": float(1.0 if state.malicious else 0.0),
            "label_flipped": float(n_flipped),
        },
    )


# --------------------------------------------------------------------------- #
# 估算接口（供选择模块使用，不执行真实训练）
# --------------------------------------------------------------------------- #
def estimate_learn_energy(
    state: ClientState,
    *,
    energy_cfg: EnergyConfig,
    cycles: float,
    local_epochs: int,
    expected_uplink_bytes: float,
    downlink_bytes: float,
) -> float:
    """估算某客户端本轮的学习能耗（用于能量预算约束）。

    与 :meth:`EnergyAccountant.local_energy` 使用**完全相同的解析式**，
    区别只在于通信量用**预期**上行字节数近似
    （选择阶段还不知道压缩后的真实大小，该值由最近一轮实测或解析上界给出）。

    三项均为解析计算，不含任何标定参数：

    1. 计算能耗 ``κ·f²·C·E_local·|D_i|``
    2. 通信能耗 ``P_tx·M_up/R_up + P_rx·M_down/R_down``
    3. 静态能耗 ``P_static·t``（``static_power_w`` 默认为 0）
    """
    from .energy import comm_energy_j, static_energy_j

    comp = compute_energy_j(
        freq_ghz=state.profile.freq_ghz,
        cycles=float(cycles),
        local_epochs=int(local_epochs),
        n_samples=int(state.n_samples),
        kappa=float(energy_cfg.kappa),
    )
    comm = comm_energy_j(
        uplink_bytes=int(expected_uplink_bytes),
        downlink_bytes=int(downlink_bytes),
        uplink_mbps=state.profile.uplink_mbps,
        downlink_mbps=state.profile.downlink_mbps,
        p_tx=float(energy_cfg.p_tx),
        p_rx=float(energy_cfg.p_rx),
    )
    static = static_energy_j(
        energy_cfg,
        n_samples=int(state.n_samples),
        freq_ghz=float(state.profile.freq_ghz),
        cycles=float(cycles),
        local_epochs=int(local_epochs),
    )
    return float(comp + comm + static)
