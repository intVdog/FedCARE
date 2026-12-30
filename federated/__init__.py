# -*- coding: utf-8 -*-
"""联邦学习子包：压缩、选择、客户端、服务器与对比方法。

模块职责
--------
* :mod:`compression` — FedCARE 自适应压缩（层级稀疏 + 低秩 + 误差反馈 + 信道自适应）
  以及 Top-k / PowerSGD 基线；
* :mod:`selection`   — 覆盖感知客户端选择（子模贪心）与随机/电量/数据量基线；
* :mod:`energy`      — 设备档位、信道仿真、学习能耗解析模型与标定；
* :mod:`comm`        — 通信量三档计量口径（真实模型 / 真实传输 / 论文口径）；
* :mod:`client`      — 单客户端本地训练、压缩上传与状态管理；
* :mod:`server`      — 轮次编排、聚合、评估与记账；
* :mod:`methods`     — 五个对比方法与消融变体的统一定义。
"""

from __future__ import annotations

from .client import ClientState, ClientUpdate, client_round, train_local  # noqa: F401
from .comm import CommAccountant, CommRecord, RoundComm  # noqa: F401
from .compression import (  # noqa: F401
    AdaptiveCompressor,
    CompressedUpdate,
    CompressionStats,
    allocate_layer_ratios,
    build_compressor,
    channel_retention,
    power_iteration_low_rank,
    topk_mask,
)
from .energy import (  # noqa: F401
    DeviceProfile,
    EnergyAccountant,
    EnergyBreakdown,
    build_device_profiles,
    comm_energy_j,
    compare_with_paper,
    compute_energy_j,
    cycles_per_sample,
    static_energy_j,
)
from .methods import (  # noqa: F401
    ABLATION_VARIANTS,
    METHODS,
    PAPER_ABLATIONS,
    MethodSpec,
    ablation_display_name,
    apply_ablation,
    available_methods,
    resolve_method,
)
from .selection import (  # noqa: F401
    ClientCandidate,
    SelectionDiagnostics,
    coverage_aware_select,
    fairness_boost,
    select_clients,
)
from .server import RoundMetrics, Server, TrainResult, build_server  # noqa: F401

__all__ = [
    "ClientState",
    "ClientUpdate",
    "client_round",
    "train_local",
    "CommAccountant",
    "CommRecord",
    "RoundComm",
    "AdaptiveCompressor",
    "CompressedUpdate",
    "CompressionStats",
    "allocate_layer_ratios",
    "build_compressor",
    "channel_retention",
    "power_iteration_low_rank",
    "topk_mask",
    "DeviceProfile",
    "EnergyAccountant",
    "EnergyBreakdown",
    "build_device_profiles",
    "comm_energy_j",
    "compare_with_paper",
    "compute_energy_j",
    "cycles_per_sample",
    "static_energy_j",
    "ABLATION_VARIANTS",
    "METHODS",
    "PAPER_ABLATIONS",
    "MethodSpec",
    "ablation_display_name",
    "apply_ablation",
    "available_methods",
    "resolve_method",
    "ClientCandidate",
    "SelectionDiagnostics",
    "coverage_aware_select",
    "fairness_boost",
    "select_clients",
    "RoundMetrics",
    "Server",
    "TrainResult",
    "build_server",
]
