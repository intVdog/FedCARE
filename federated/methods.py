# -*- coding: utf-8 -*-
"""对比方法定义与配置一致性校验（论文 5.1.4「基线方法」）。

五个方法使用**完全相同的**模型结构、本地训练轮数、批大小、学习率调度
与客户端采样比例（每轮 20 台），差异只在「客户端选择策略」与「更新压缩方案」：

======================  ==================  ====================  ============
方法                    客户端选择          模型更新压缩          FedProx 近端项
======================  ==================  ====================  ============
``fedavg``              random              none（完整更新）      否
``fedprox``             random              none（完整更新）      是 (μ=0.01)
``topk``                random              top-k 稀疏 (0.1)      否
``powersgd``            random              low-rank (r=8)        否
``fedcare``             coverage            adaptive (稀疏+低秩)  否
======================  ==================  ====================  ============

消融实验通过 :data:`ABLATION_VARIANTS` 定义：在 FedCARE 基础上逐项关闭
自适应压缩、覆盖感知选择、公平性调整、误差反馈。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import ExperimentConfig
from ..utils.common import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class MethodSpec:
    """一个对比方法的完整定义。"""

    name: str
    display_name: str
    selection: str                 # random | coverage | energy | data
    compression: str               # none | topk | powersgd | fedcare
    use_prox: bool = False
    #: 用于论文「稀有类 F1」指标的类别（消融实验报告 ARP Spoofing / MQTT 注入等）。
    rare_classes: Tuple[str, ...] = ()
    description: str = ""
    #: 额外配置覆盖（点号路径 -> 值）。
    overrides: Dict[str, object] = field(default_factory=dict)

    def apply(
        self,
        cfg: ExperimentConfig,
        *,
        skip_overrides: Sequence[str] = (),
    ) -> ExperimentConfig:
        """把该方法的设置写入配置，返回**新的**配置对象（不修改入参）。

        注意：``MethodSpec`` 是 ``frozen=True`` 的共享常量，
        因此这里**必须**先拷贝 ``overrides`` 再交给 ``apply_overrides``——
        后者会就地修改传入的字典。

        Parameters
        ----------
        skip_overrides:
            本方法**不施加**的覆盖项（点号路径）。用于「统一每轮参与台数」的
            对照实验：传入 ``(PARTICIPATION_OVERRIDE,)`` 时，FedAvg / FedProx
            不再强制全员参与，而是回到 ``train.clients_per_round``
            （默认 20 台），与其余三个方法口径一致。
            默认为空，即完全按 :data:`METHODS` 的定义施加全部覆盖，
            此时行为与改动前完全一致。
        """
        new_cfg = cfg.clone()
        new_cfg.selection.strategy = self.selection
        new_cfg.compression.scheme = self.compression
        skipped = {str(k) for k in skip_overrides}
        for key, value in dict(self.overrides).items():
            if key in skipped:
                continue
            new_cfg.apply_overrides({key: value})
        # 方法级校验
        if self.compression == "fedcare" and self.selection != "coverage":
            logger.warning(
                "方法 %s 使用了 FedCARE 压缩但非覆盖感知选择，"
                "这通常对应消融实验配置。", self.name,
            )
        return new_cfg


#: 「全员参与」覆盖项的键名（对应 :class:`~fedcare.config.TrainConfig` 的
#: ``full_participation`` 字段）。
#:
#: 对照实验用 ``spec.apply(cfg, skip_overrides=(PARTICIPATION_OVERRIDE,))``
#: 把它关掉，使 FedAvg / FedProx 也回到 ``train.clients_per_round`` 台，
#: 从而与其余方法在同一「每轮参与台数」预算下比较。
PARTICIPATION_OVERRIDE = "train.full_participation"


#: 论文表 2 的五个方法（顺序与论文一致）
#:
#: .. note::
#:    FedAvg / FedProx 被显式设为**全员参与**（:data:`PARTICIPATION_OVERRIDE`）。
#:    这属于「各方案按自身形态运行」的部署口径：不做选择的基线用满全部设备，
#:    FedCARE 则由其覆盖感知选择模块决定实际动用的设备数。
#:    若要改为「所有方法统一每轮 :data:`~fedcare.config.TrainConfig.clients_per_round`
#:    台」的等预算口径，请使用 ``--uniform-participation``（单方法入口）或
#:    ``run_all.py --experiments main_uniform``（批量入口），二者都会把
#:    :data:`PARTICIPATION_OVERRIDE` 传入 ``skip_overrides``。
#:    **不要**用 ``--set train.full_participation=false``——该覆盖在
#:    ``train.py`` 中先于 ``spec.apply()`` 执行，会被这里的覆盖项改回去。
METHODS: Dict[str, MethodSpec] = {
    "fedavg": MethodSpec(
        name="fedavg",
        display_name="FedAvg",
        selection="random",
        compression="none",
        overrides={PARTICIPATION_OVERRIDE: True},
        description="标准联邦平均：无压缩、全员参与（论文表 2 口径）",
    ),
    "fedprox": MethodSpec(
        name="fedprox",
        display_name="FedProx",
        selection="random",
        compression="none",
        use_prox=True,
        overrides={PARTICIPATION_OVERRIDE: True},
        description="近端正则化（μ=0.01）、无压缩、全员参与",
    ),
    "topk": MethodSpec(
        name="topk",
        display_name="Top-k",
        selection="random",
        compression="topk",
        overrides={
            # 基线口径：固定 ρ=0.1，不继承 FedCARE 的信道自适应；
            # 且每轮独立压缩（不做跨轮误差记忆），与 test_core 中的意图一致。
            "compression.use_channel_adaptation": False,
            "compression.use_error_feedback": False,
        },
        description="每轮 Top-k 稀疏化（保留率 0.1）、随机选择",
    ),
    "powersgd": MethodSpec(
        name="powersgd",
        display_name="PowerSGD",
        selection="random",
        compression="powersgd",
        description="低秩压缩（r=8）矩阵更新、随机选择",
    ),
    "fedcare": MethodSpec(
        name="fedcare",
        display_name="FedCARE",
        selection="coverage",
        compression="fedcare",
        description="本文方法：自适应压缩（层级稀疏+低秩+误差反馈+信道自适应）+ 覆盖感知选择",
    ),
    # ---- 第二类基线：**做客户端选择**的方法（对抗实验的同类对照） ---- #
    "oort": MethodSpec(
        name="oort",
        display_name="Oort",
        selection="oort",
        compression="none",
        description="Oort：统计效用×系统效用选择，无压缩（与本文方法同为选择式联邦学习）",
    ),
    "fedcs": MethodSpec(
        name="fedcs",
        display_name="FedCS",
        selection="fedcs",
        compression="none",
        description="FedCS：资源预算内贪心装包选择，无压缩（对应本文的能量预算约束）",
    ),
}

#: 论文表 4 的消融配置（名称 -> 配置覆盖与说明）
ABLATION_VARIANTS: Dict[str, Dict[str, object]] = {
    "full": {
        "display": "完整 FedCARE",
        "overrides": {},
        "description": "全部模块开启",
    },
    "no_compression": {
        "display": "移除自适应压缩",
        "overrides": {"compression.scheme": "none"},
        "description": "只保留覆盖感知选择，客户端上传完整模型更新",
    },
    "no_coverage": {
        "display": "移除覆盖感知选择",
        "overrides": {"selection.strategy": "random"},
        "description": "保留自适应压缩，客户端随机选择（不感知攻击类别覆盖）",
    },
    "no_fairness": {
        "display": "移除公平性调整",
        "overrides": {"selection.use_fairness": False},
        "description": "保留覆盖感知选择但取消周期性公平性调整",
    },
    "no_error_feedback": {
        "display": "移除误差反馈",
        "overrides": {"compression.use_error_feedback": False},
        "description": "关闭压缩误差累积残差，压缩变为纯有偏算子",
    },
    "no_channel_adaptation": {
        "display": "移除信道自适应",
        "overrides": {"compression.use_channel_adaptation": False},
        "description": "所有设备统一使用 ρ_base=0.1，不按信道质量区分",
    },
    "no_low_rank": {
        "display": "移除低秩分解",
        "overrides": {"compression.use_low_rank": False},
        "description": "仅保留层级重要性稀疏化，取消低秩分支",
    },
    "no_layer_importance": {
        "display": "移除层级重要性",
        "overrides": {"compression.use_layer_importance": False},
        "description": "所有层使用相同保留率 ρ_eff，退化为全局 Top-k",
    },
}

#: 论文消融表主表使用的 5 个配置（其余 3 个作为补充实验）
PAPER_ABLATIONS: Tuple[str, ...] = (
    "full", "no_compression", "no_coverage", "no_fairness", "no_error_feedback",
)


def resolve_method(name: str) -> MethodSpec:
    """按名称解析方法定义（宽松匹配，支持别名）。"""
    key = str(name).strip().lower()
    aliases = {
        "fed_avg": "fedavg",
        "avg": "fedavg",
        "fed_prox": "fedprox",
        "prox": "fedprox",
        "top_k": "topk",
        "top-k": "topk",
        "sgd": "powersgd",
        "power_sgd": "powersgd",
        "fedcare": "fedcare",
        "care": "fedcare",
        "ours": "fedcare",
    }
    key = aliases.get(key, key)
    if key not in METHODS:
        raise KeyError(
            f"未知方法 '{name}'。可选: {sorted(METHODS)}"
        )
    return METHODS[key]


def available_methods() -> List[str]:
    """返回全部方法名（按论文表 2 顺序）。"""
    return list(METHODS.keys())


def apply_ablation(
    cfg: ExperimentConfig,
    variant: str,
    *,
    skip_overrides: Sequence[str] = (),
) -> ExperimentConfig:
    """在 FedCARE 配置基础上应用一个消融变体，返回新配置。

    ``skip_overrides`` 透传给 :meth:`MethodSpec.apply`，用于等预算口径实验
    （跳过 ``train.full_participation`` 覆盖）。
    """
    if variant not in ABLATION_VARIANTS:
        raise KeyError(f"未知消融配置 '{variant}'。可选: {sorted(ABLATION_VARIANTS)}")
    new_cfg = METHODS["fedcare"].apply(cfg, skip_overrides=skip_overrides)
    overrides = ABLATION_VARIANTS[variant]["overrides"]
    for key, value in dict(overrides).items():  # type: ignore[arg-type]
        new_cfg.apply_overrides({str(key): value})
    return new_cfg


def ablation_display_name(variant: str) -> str:
    """消融变体的中文显示名（用于论文表格）。"""
    if variant not in ABLATION_VARIANTS:
        raise KeyError(f"未知消融配置 '{variant}'")
    return str(ABLATION_VARIANTS[variant]["display"])
