# -*- coding: utf-8 -*-
"""通信量计量模块（论文 5.1.4、5.6）。

计量口径（三档，全部输出，便于论文自查）
--------------------------------------
1. **真实模型字节** ``model_true_bytes``
   浮点参数本身的字节数：稠密层 ``numel × 4``；稀疏层 ``nnz × 4``；
   低秩层 ``r(m+n) × 4``。这是最严格、可被任何审稿人复核的口径。
2. **真实传输字节（含协议开销）** ``true_bytes``
   在 (1) 基础上加：每客户端固定头、每参数组协议头、
   稀疏元素的索引（int32）、稀疏层固定头。即「本项目实现的编码格式」实际会发出的字节数。
3. **缩放诊断档** ``transport_bytes``
   ``payload_scale × model_true_bytes + 协议开销``，仅用于诊断对照；
   结果中的 ``uplink_mb`` 与能耗模型的 ``M_up`` 都取口径 (1)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CommConfig
from ..models.mlp import ModelSpec, ParamDict
from ..utils.common import bytes_to_mb, get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 单条通信记录
# --------------------------------------------------------------------------- #
@dataclass
class CommRecord:
    """一个客户端一轮的通信明细。"""

    client_id: int
    scheme: str
    model_true_bytes: int          # 压缩后模型参数本身
    raw_model_bytes: int           # 未压缩模型更新（Δw 完整大小）
    overhead_bytes: int            # 协议头 + 索引 + 固定开销
    payload_scale: float
    downlink_bytes: int = 0

    @property
    def true_uplink_bytes(self) -> int:
        """真实上行字节（模型 + 协议开销，未缩放）。"""
        return int(self.model_true_bytes + self.overhead_bytes)

    @property
    def paper_uplink_bytes(self) -> int:
        return int(self.model_true_bytes)

    @property
    def transport_uplink_bytes(self) -> float:
        """缩放诊断档上行字节（模型部分按 ``payload_scale`` 折算，仅用于诊断）。"""
        return float(self.payload_scale * self.model_true_bytes + self.overhead_bytes)

    @property
    def model_ratio(self) -> float:
        """压缩后模型字节 / 未压缩模型字节（真实压缩率）。"""
        return float(self.model_true_bytes) / float(max(self.raw_model_bytes, 1))

    def to_dict(self, prefix: str = "") -> Dict[str, float]:
        """转为扁平字典（用于 CSV 记录）。"""
        return {
            f"{prefix}uplink_paper_bytes": float(self.paper_uplink_bytes),
            f"{prefix}uplink_true_bytes": float(self.true_uplink_bytes),
            f"{prefix}uplink_model_bytes": float(self.model_true_bytes),
            f"{prefix}uplink_raw_bytes": float(self.raw_model_bytes),
            f"{prefix}uplink_overhead_bytes": float(self.overhead_bytes),
            f"{prefix}uplink_transport_bytes": float(self.transport_uplink_bytes),
            f"{prefix}downlink_bytes": float(self.downlink_bytes),
            f"{prefix}model_ratio": self.model_ratio,
        }


# --------------------------------------------------------------------------- #
# 字节模型
# --------------------------------------------------------------------------- #
def compressed_model_bytes(update, ref: ParamDict) -> int:
    """由 :class:`~fedcare.federated.compression.CompressedUpdate` 计算模型参数字节数。

    稠密 ``numel×4``；稀疏 ``nnz×4``；低秩 ``r(m+n)×4``；
    「低秩+稀疏」为二者之和。**不含**索引与协议头（那部分由
    :func:`payload_overhead_bytes` 计算）。
    """
    total = 0
    for name, ref_arr in ref.items():
        kind = update.kinds.get(name)
        if kind is None:
            continue
        shape = np.asarray(ref_arr).shape
        if kind == "dense":
            total += int(np.prod(shape)) * 4
        elif kind == "sparse":
            vals, _ = update.payload[name]  # type: ignore[misc]
            total += int(np.asarray(vals).size) * 4
        elif kind == "lowrank":
            U, V = update.lowrank[name]
            total += int(U.size + V.size) * 4
        elif kind == "lowrank+sparse":
            U, V = update.lowrank[name]
            vals, _ = update.payload[name]["sparse"]  # type: ignore[index]
            total += int(U.size + V.size + np.asarray(vals).size) * 4
        else:
            raise ValueError(f"未知编码: {kind}")
    return total


def paper_uplink_bytes(update, ref: ParamDict) -> int:
    """上行载荷字节数：只计模型参数本身（不含稀疏索引与协议头）。

    结果中的 ``uplink_mb`` 与能耗模型的 ``M_up`` 都使用本函数，
    以保证「通信量」与「能耗」两处引用同一个量。
    """
    return compressed_model_bytes(update, ref)


def payload_overhead_bytes(update, cfg: CommConfig) -> int:
    """计算协议开销：每客户端固定头 + 每参数组头 + 稀疏索引 + 稀疏层头。"""
    overhead = int(cfg.per_client_overhead_bytes)
    for name, kind in update.kinds.items():
        if kind == "dense":
            overhead += int(cfg.per_layer_header_bytes)
        elif kind == "sparse":
            vals, _ = update.payload[name]  # type: ignore[misc]
            overhead += int(cfg.per_layer_header_bytes) + int(cfg.sparse_header_bytes)
            overhead += int(np.asarray(vals).size) * int(cfg.sparse_index_bytes)
        elif kind == "lowrank":
            overhead += int(cfg.per_layer_header_bytes)
        elif kind == "lowrank+sparse":
            vals, _ = update.payload[name]["sparse"]  # type: ignore[index]
            overhead += 2 * int(cfg.per_layer_header_bytes) + int(cfg.sparse_header_bytes)
            overhead += int(np.asarray(vals).size) * int(cfg.sparse_index_bytes)
    return int(overhead)


def downlink_bytes_per_client(spec: ModelSpec, cfg: CommConfig) -> int:
    """服务器广播全局模型的字节数（float32 完整模型，与上行同口径，不含协议头）。"""
    return int(spec.total_params() * 4)


# --------------------------------------------------------------------------- #
# 轮级 / 实验级记账
# --------------------------------------------------------------------------- #
@dataclass
class RoundComm:
    """一轮通信汇总。"""

    round_idx: int
    records: List[CommRecord] = field(default_factory=list)

    @property
    def n_clients(self) -> int:
        return len(self.records)

    @property
    def true_uplink_bytes(self) -> int:
        """全部参与客户端的真实上行字节。"""
        return int(sum(r.true_uplink_bytes for r in self.records))

    @property
    def transport_uplink_bytes(self) -> float:
        """全部参与客户端的缩放诊断档上行字节（仅诊断）。"""
        return float(sum(r.transport_uplink_bytes for r in self.records))

    @property
    def model_true_bytes(self) -> int:
        return int(sum(r.model_true_bytes for r in self.records))

    @property
    def paper_uplink_bytes(self) -> int:
        """全部参与客户端的上行载荷字节（只计模型参数）。"""
        return int(sum(r.paper_uplink_bytes for r in self.records))

    @property
    def overhead_bytes(self) -> int:
        """全部参与客户端的封装开销（稀疏索引 + 协议头 + 固定开销）。"""
        return int(sum(r.overhead_bytes for r in self.records))

    @property
    def raw_model_bytes(self) -> int:
        return int(sum(r.raw_model_bytes for r in self.records))

    @property
    def downlink_bytes(self) -> int:
        return int(sum(r.downlink_bytes for r in self.records))

    @property
    def compression_ratio(self) -> float:
        """压缩后 / 未压缩（真实字节口径）。"""
        return float(self.model_true_bytes) / float(max(self.raw_model_bytes, 1))

    def to_dict(self) -> Dict[str, float]:
        """转为扁平字典。"""
        return {
            "n_clients_comm": float(self.n_clients),
            "uplink_true_bytes": float(self.true_uplink_bytes),
            "uplink_true_mb": bytes_to_mb(self.true_uplink_bytes),
            "uplink_transport_bytes": self.transport_uplink_bytes,
            "uplink_transport_mb": bytes_to_mb(self.transport_uplink_bytes),
            "uplink_model_bytes": float(self.model_true_bytes),
            "uplink_paper_bytes": float(self.paper_uplink_bytes),
            "uplink_paper_mb": bytes_to_mb(self.paper_uplink_bytes),
            "uplink_overhead_bytes": float(self.overhead_bytes),
            "uplink_raw_bytes": float(self.raw_model_bytes),
            "downlink_bytes": float(self.downlink_bytes),
            "compression_ratio": self.compression_ratio,
        }


class CommAccountant:
    """逐轮累计通信量。"""

    def __init__(self, cfg: CommConfig):
        self.cfg = cfg
        self.rounds: List[RoundComm] = []

    def begin_round(self, round_idx: int) -> RoundComm:
        """开始记录一轮，返回该轮的记录容器。"""
        rnd = RoundComm(round_idx=int(round_idx))
        self.rounds.append(rnd)
        return rnd

    def add_client(
        self,
        rnd: RoundComm,
        *,
        client_id: int,
        scheme: str,
        update,
        ref: ParamDict,
    ) -> CommRecord:
        """记录一个客户端的上行通信量。"""
        model_bytes = compressed_model_bytes(update, ref)
        overhead = payload_overhead_bytes(update, self.cfg)
        down = downlink_bytes_per_client_from_ref(ref, self.cfg) if self.cfg.count_downlink else 0
        record = CommRecord(
            client_id=int(client_id),
            scheme=str(scheme),
            model_true_bytes=int(model_bytes),
            raw_model_bytes=int(update.raw_bytes),
            overhead_bytes=int(overhead),
            payload_scale=float(self.cfg.payload_scale),
            downlink_bytes=int(down),
        )
        rnd.records.append(record)
        return record

    # ------------------------------------------------------------------ #
    # 汇总
    # ------------------------------------------------------------------ #
    def mean_per_round(self) -> Dict[str, float]:
        """每轮平均通信量（对应论文表 2 的「通信量 (MB/轮)」）。"""
        if not self.rounds:
            return {"uplink_transport_mb": 0.0, "uplink_true_mb": 0.0}
        n = len(self.rounds)
        transport = float(sum(r.transport_uplink_bytes for r in self.rounds) / n)
        true_bytes = float(sum(r.true_uplink_bytes for r in self.rounds) / n)
        return {
            "uplink_transport_bytes": transport,
            "uplink_transport_mb": bytes_to_mb(transport),
            "uplink_true_bytes": true_bytes,
            "uplink_true_mb": bytes_to_mb(true_bytes),
            "uplink_model_mb": bytes_to_mb(float(sum(r.model_true_bytes for r in self.rounds) / n)),
            "uplink_raw_mb": bytes_to_mb(float(sum(r.raw_model_bytes for r in self.rounds) / n)),
            "downlink_mb": bytes_to_mb(float(sum(r.downlink_bytes for r in self.rounds) / n)),
            "compression_ratio": float(
                sum(r.model_true_bytes for r in self.rounds)
                / max(sum(r.raw_model_bytes for r in self.rounds), 1)
            ),
        }

    def per_round_series(self) -> List[Dict[str, float]]:
        """逐轮通信量序列（用于画图）。"""
        out: List[Dict[str, float]] = []
        for r in self.rounds:
            d = r.to_dict()
            d["round"] = float(r.round_idx)
            out.append(d)
        return out


def downlink_bytes_per_client_from_ref(ref: ParamDict, cfg: CommConfig) -> int:
    """由参数字典计算下行广播字节数（避免依赖 :class:`ModelSpec`；不含协议头）。"""
    numel = int(sum(np.asarray(v).size for v in ref.values()))
    return int(numel * 4)
