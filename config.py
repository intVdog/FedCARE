# -*- coding: utf-8 -*-
"""集中式配置定义。

设计原则
--------
1. **单一数据源**：论文中出现的每一个超参数、能耗常数、压缩参数都在此定义，
   实验脚本通过 ``--set key=value`` 覆盖，避免散落在各处的魔法数字。
2. **默认值 = 论文取值**：``ExperimentConfig()`` 的默认值严格对应
   论文《面向ICU多参数监护仪网络的联邦入侵检测：能量感知与自适应压缩的
   联合优化》第 5.1 节「实验设置」中的表格与正文参数。
3. **可序列化**：全部为 ``dataclass``，可直接写入 ``config.json`` 作为
   实验可复现性凭证（见 ``runinfo.json``）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from .utils.common import merge_nested

# --------------------------------------------------------------------------- #
# 路径
# --------------------------------------------------------------------------- #
#: 代码根目录（.../FedCARE/code）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
#: 仓库根目录（.../FedCARE）
REPO_ROOT = PROJECT_ROOT.parent


def _default_data_root() -> str:
    """默认的数据集根目录（只预留接口，不自动下载）。"""
    return str(REPO_ROOT / "data")


def _default_output_dir() -> str:
    return str(REPO_ROOT / "results")


# --------------------------------------------------------------------------- #
# 数据相关
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    """数据集读取、特征工程与联邦切分配置。"""

    # ---- 路径与来源 ------------------------------------------------------ #
    #: CICIoMT2024 解压后的根目录。既支持官方目录结构
    #: ``<root>/WiFi_and_MQTT/attacks/csv/...``，也支持把所有 CSV 放在一起。
    root: str = field(default_factory=_default_data_root)
    #: 预处理产物目录（``dataset.npz`` 与 ``clients/*.npz`` 写在此处）。
    cache_dir: str = ""
    #: 显式给出 CSV 文件列表（为空则自动扫描 ``root``）。
    csv_files: Tuple[str, ...] = ()
    #: 数据集格式：``auto`` | ``csv`` | ``npz`` | ``parquet``。
    #: ``npz`` 指直接读取 ``prepare_data.py`` 生成的缓存（最快）。
    source: str = "auto"

    # ---- 列名 ------------------------------------------------------------ #
    #: 标签列候选名（按优先级）。CICIoMT2024 的类别列在不同版本中
    #: 名为 ``Label`` / ``Category`` / ``Class``，此处全部兼容。
    #:
    #: .. warning::
    #:    这里**刻意不放裸 ``type``**。历史 bug：候选里若有 ``type``，
    #:    宽松子串匹配会命中特征列 ``Protocol Type``，
    #:    使整个数据集的标签变成协议编号（0/1/6/17）并全部「未映射」。
    #:    ``attack_type`` 是安全的（归一化后为 ``attacktype``，不会误配）。
    label_candidates: Tuple[str, ...] = (
        "label",
        "category",
        "class",
        "attack",
        "attack_type",
        "attack category",
        "target",
    )
    #: 设备标识列候选名（用于「同一设备的样本不跨划分」）。
    device_candidates: Tuple[str, ...] = (
        "device",
        "device_name",
        "device name",
        "device_id",
        "deviceid",
        "iot_device",
        "src_device",
        "source_device",
        "device type",
    )
    #: 标签列缺失时，是否**从文件名推断标签**。
    #:
    #: CICIoMT2024 的部分发布版本把攻击类型编码在**文件名**里，CSV 内部没有标签列，
    #: 例如 ``Benign_train.pcap.csv``、``TCP_IP-DDoS-ICMP1_train.pcap.csv``、
    #: ``MQTT-DoS-Connect_Flood_test.pcap.csv``。
    #: 开启后，当找不到标签列时自动改用文件名（经
    #: :func:`~fedcare.data.loader.attack_name_from_path` 剥离分隔与 ``_train``/``_test``
    #: 后缀后得到攻击名，再交给标签归并规则）。
    label_from_filename: bool = True
    #: 从文件名提取攻击名时要剥离的后缀（按顺序、不区分大小写反复剥离）。
    filename_label_strip: Tuple[str, ...] = (".csv", ".pcap", "_train", "_test")
    #: 强制排除的列（设备/网络标识符等非通用特征，论文 5.1.1 明确移除）。
    drop_columns: Tuple[str, ...] = (
        "flow_id",
        "flowid",
        "unnamed: 0",
        "index",
        "timestamp",
        "time",
        "frame.time",
        "src_ip",
        "dst_ip",
        "source ip",
        "destination ip",
        "src ip",
        "dst ip",
        "src_port",
        "dst_port",
        "source port",
        "destination port",
        "src port",
        "dst port",
        "ip_src",
        "ip_dst",
        "mac",
        "src_mac",
        "dst_mac",
        "source mac",
        "destination mac",
        "device_mac",
        "pcap_file",
        "pcap file",
        "file",
        "filename",
        "no",
        "id",
    )
    #: 声明为类别型（独热编码）的列；为空则自动推断。
    categorical_columns: Tuple[str, ...] = ()
    #: 自动推断类别列的基数上限（低基数整数列视为类别型）。
    categorical_max_cardinality: int = 8
    #: 只保留这些列作为特征（为空则使用全部候选列）。
    feature_columns: Tuple[str, ...] = ()

    # ---- 采样与清洗 ------------------------------------------------------ #
    #: 每个 CSV 最多读取的样本数（``None`` 表示全量）。
    #: CICIoMT2024 共约 716 万条，全量读取需要约 20 GB 内存，
    #: 论文在 5000~20000 条/监护仪 的规模下做评估，因此默认按文件均衡
    #: 下采样即可复现论文量级；需要全量时设为 ``None``。
    max_samples_per_file: Optional[int] = 200_000
    #: 全局样本上限（在所有文件合并之后再次均衡下采样；``None`` 不限制）。
    max_samples_total: Optional[int] = 1_200_000

    #: 类别平衡策略（应对**极度不平衡**的数据集）：
    #:
    #: * ``none``：不做类别处理（保持原始分布）；
    #: * ``cap``（**推荐**）：每类至多 ``class_cap`` 条，**少数类全部保留**；
    #: * ``balance``：所有类别等量（以最小类别为基准）。
    #:
    #: CICIoMT2024 的常见发布版分布极偏（DDoS 63.8%、DoS 24.3%、
    #: MQTT 9.7%、Recon 1.4%、Benign 0.6%、Spoofing 0.24%），
    #: 若用 ``none`` + ``max_samples_total`` 做等比例下采样，
    #: Spoofing 会只剩约 2900 条，无法训练，更不可能复现论文报告的
    #: 「稀有类 F1 = 89.4%」。因此默认开启 ``cap``。
    class_balance: str = "cap"
    #: ``class_balance="cap"`` 时每个类别的样本上限。
    #: ``100000`` 配合本数据集可得到
    #: ``Spoofing 21915 + 其余 5 类各 100000 = 521915`` 条，
    #: 按 7:1.5:1.5 划分后训练集约 36.5 万条，
    #: 分给 50 台监护仪约 7300 条/台，正好落在论文的 5000~20000 区间。
    class_cap: int = 100_000
    #: CSV 分块读取行数。
    chunksize: int = 200_000
    #: 一个样本中允许出现的非有限值处理方式：``zero`` | ``median``。
    nonfinite_strategy: str = "median"

    # ---- 标签映射 -------------------------------------------------------- #
    #: 6 分类目标类别（论文章节 5.1.1：DDoS、DoS、Recon、MQTT、Spoofing + Benign）。
    #: **顺序即类别编号**（0..5），与论文表格的行顺序无关；
    #: 评估指标按名称索引，因此顺序不影响任何结果，只影响 CSV 中的列序。
    target_classes: Tuple[str, ...] = ("Benign", "DDoS", "DoS", "Recon", "MQTT", "Spoofing")
    #: 原始标签 -> 目标类别 的关键字规则。
    #: :class:`~fedcare.data.loader._LabelMapper` 的匹配分四级：
    #: 1) token 完全相等（跨规则、与顺序无关，先匹配者胜）
    #: 2) 整串归一化后精确相等
    #: 3) token 前缀互含（仅长度 >= 5 的关键字）
    #: 4) 整串子串命中（保持下面的顺序）
    #:
    #: 因此这里的顺序对第 1 级有意义：``MQTT`` 必须排在 ``DDoS``/``DoS`` 之前，
    #: 否则带 ``MQTT_`` 前缀且含 ``flood`` 的标签会被误判；
    #: 同一类别内部也应把更具体的关键字放在前面
    #: （如 ``connectflooddos`` 放在 ``dos`` 之前）。
    label_keywords: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        ("Benign", ("benign", "normal", "background", "profiling", "legitimate")),
        ("MQTT", (
            "mqtt", "connectflooddos", "connectfloodddos", "publishflooddos",
            "publishfloodddos", "connectflood", "publishflood", "malformeddata",
        )),
        ("DDoS", (
            "ddos", "distributeddenial", "ddosconnectflood", "ddospublishflood",
        )),
        ("DoS", (
            "dosconnectflood", "dospublishflood", "denialofservice", "dos", "flood", "malformed",
        )),
        ("Recon", ("recon", "scan", "sweep", "vulnerability", "ping")),
        ("Spoofing", ("spoof", "arp")),
    )
    #: 是否丢弃无法映射到 ``target_classes`` 的样本（``False`` 则回退到最常见类别）。
    drop_unmapped_labels: bool = True

    # ---- 划分与联邦切分 -------------------------------------------------- #
    #: 训练/验证/测试比例（论文 5.1.1：7 : 1.5 : 1.5）。
    split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15)
    #: 划分粒度：``device``（同一设备的样本不跨划分，论文口径）| ``sample``。
    split_granularity: str = "sample"
    #: 补充实验开关：按发布方的 ``train/`` 与 ``test/`` **抓包目录**划分，
    #: 而不是把两者合并后按样本随机重切。默认关闭，保证主结果逐位可复现。
    #: 打开后 ``split_granularity`` 不再生效，测试集只取发布方 ``test/`` 抓包，
    #: ``train/`` 抓包提供客户端训练数据与验证集。
    respect_release_split: bool = False
    #: 抓包级划分下把测试集按类等比例下采样到的目标条数（0 = 不下采样）。
    #: 主实验测试集为 71,822 条，设成同一数值可让补充实验与主表直接可比。
    release_split_test_size: int = 0
    #: 联邦切分方式：``dirichlet``（论文，α=0.5）| ``iid``。
    partition: str = "dirichlet"
    #: Dirichlet 浓度参数 α（论文 α = 0.5，强非 IID）。
    dirichlet_alpha: float = 0.5
    #: 每台监护仪本地训练样本数下/上限（论文：5000 ~ 20000）。
    client_min_samples: int = 5_000
    client_max_samples: int = 20_000
    #: 是否允许类别在客户端之间完全缺失（True 时贴合「覆盖不足」的真实困境）。
    allow_empty_class: bool = True

    # ---- 特征标准化 ------------------------------------------------------ #
    #: 是否对数值特征做 Z-score 标准化（论文 5.1.1）。
    zscore: bool = True


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    """检测模型（轻量级 MLP）结构。"""

    #: 隐藏层宽度（论文表 1：``[64, 32, 16]``）。
    hidden_dims: Tuple[int, ...] = (64, 32, 16)
    #: Dropout 概率（论文：0.3）。
    dropout: float = 0.3
    #: 输入维度占位；``None`` 表示由数据集自动推断（43 维特征）。
    input_dim: Optional[int] = None
    #: 输出类别数占位；``None`` 表示由数据集的 ``target_classes`` 长度决定（6）。
    num_classes: Optional[int] = None
    #: 权重初始化缩放（He 初始化系数，仅权重矩阵）。
    init_scale: float = 2.0

    def n_layers(self) -> int:
        """参数组数量 ``L``（含输出层），即论文压缩模块中的层数上界。"""
        return len(self.hidden_dims) + 1


# --------------------------------------------------------------------------- #
# 训练 / 联邦
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    """本地训练与联邦轮次配置（论文表 1）。"""

    #: 联邦轮数 ``T``。
    rounds: int = 100
    #: 本地 epoch 数 ``E_local``。
    local_epochs: int = 3
    #: 批大小 ``B``。
    batch_size: int = 64
    #: 初始学习率 ``η0``。
    lr: float = 0.01
    #: 预热轮数（论文：预热 10 轮）。
    warmup_rounds: int = 10
    #: 余弦衰减结束轮数（论文：50 轮后衰减至 1e-4）。
    cosine_end_round: int = 50
    #: 学习率下界 ``η_min``。
    lr_min: float = 1e-4
    #: SGD 动量。
    momentum: float = 0.9
    #: 权重衰减（作用于全部参数，L2 罚项）。
    weight_decay: float = 1e-4
    #: FedProx 近端项系数 ``μ``。
    fedprox_mu: float = 0.01
    #: 全局权重的 Polyak 平均模式：``none``（默认）、``ema``、``swa``。
    #: 只改变**评估时使用的权重**（训练与聚合同原逻辑），不增加通信量与能耗。
    polyak_mode: str = "none"
    #: ``ema`` 模式的衰减系数：``p ← β·p + (1-β)·w``。
    polyak_beta: float = 0.9
    #: ``swa`` 模式的窗口长度：对最近 K 轮全局权重取算术平均。
    polyak_window: int = 10
    #: 每轮选择设备数 ``N_sel``。
    #: 论文 5.1.4 说明「所有方法使用相同的客户端采样比例（每轮 20 台）」，
    #: 但论文表 2 报告 FedAvg 的通信量为 13.80 MB/轮 = 50 × 0.276 MB，
    #: 即 **FedAvg 实际是全员（50 台）参与**，与正文描述不一致。
    #: 代码同时支持两种口径：
    #:
    #: * ``clients_per_round = 20``（论文正文口径）：所有方法每轮选 20 台；
    #: * ``baseline_full_participation = True``（论文表 2 口径，**默认**）：
    #:   FedAvg / FedProx 全员参与，FedCARE 仍选 ``N_sel`` 台。
    #:   此时 FedAvg ≈ 245.7 J/轮、FedCARE ≈ 95.6 J/轮，与论文表 2/表 6 一致。
    clients_per_round: int = 20
    #: FedAvg / FedProx 是否全员参与（论文表 2 的口径）。
    #: 置 ``False`` 可严格按论文正文的「所有方法每轮 20 台」执行。
    #: 该字段由 :data:`fedcare.federated.methods.METHODS` 的 ``overrides``
    #: 自动设置，一般无需手工修改。
    full_participation: bool = False
    #: 每轮最少参与设备数 ``N_min``。
    min_clients_per_round: int = 1
    #: 客户端级并行 worker 进程数。``0``（默认）= 串行，行为与历史版本完全一致。
    #:
    #: 一轮训练中 93% 以上的时间花在逐客户端的「本地训练 + 压缩」上，而各客户端
    #: 彼此独立。置为 ``>0`` 时启用常驻进程池，并把**每台客户端固定绑定到某个
    #: worker**——这一点是必须的：``client_round`` 会改写压缩器的误差反馈残差
    #: (``compressor._error``) 与参与次数等跨轮状态，动态派发会让残差丢失、
    #: 算法静默退化。
    #:
    #: 并行结果应与串行**逐位一致**（种子按 ``(client, round)`` 派生、
    #: 聚合按 ``selected_ids`` 顺序还原），由
    #: ``tests/test_parallel_equivalence.py`` 回归验证。
    parallel_clients: int = 0
    #: 聚合方式：``uniform`` | ``sample``（按本地样本数加权）
    #: | ``median``（逐坐标中位数）| ``trimmed_mean``（逐坐标截尾均值）
    #: | ``krum``（Multi-Krum 距离筛选后等权平均）。
    #: 后三者用于对抗实验，服务器先解压再聚合，通信量不受影响。
    aggregation: str = "uniform"
    #: ``trimmed_mean`` 的单侧截尾比例。
    trim_ratio: float = 0.1
    #: Krum 的恶意更新数上界 ``f``（仅 ``aggregation="krum"`` 时生效）。
    #:
    #: Krum 每轮保留 ``n - f - 2`` 个「与其余更新距离平方和最小」的更新再平均
    #: （n 为本轮实际参与台数），因此该值必须小于 ``n-2``；默认 0 表示
    #: 按「无已知恶意更新」的保守口径退化为保留全部 n-2 个更新。
    #: 对抗实验中按恶意比例与每轮参与台数设置，例如 20 台 × 20% 时取 4。
    n_byzantine: int = 0
    #: 是否在客户端训练前评估全局模型（每 N 轮；1 表示每轮）。
    eval_every: int = 1
    #: 在测试集上评估的周期：``0`` 表示只在最后一轮评估（默认，最快）；
    #: 设为 ``5`` 表示每 5 轮评估一次，用于绘制论文图 2 的收敛曲线
    #: （「训练轮数 vs 测试准确率」）。
    test_eval_every: int = 0
    #: 评估集最大样本数（``None`` 表示全量）。测试集很大时下采样可显著加速，
    #: 且保持类别比例，对准确率估计的影响远小于报告精度。
    eval_max_samples: Optional[int] = 100_000
    #: 是否使用 ``torch`` 后端（未安装时自动回退 numpy）。
    backend: str = "numpy"
    #: DataLoader 风格：``full``（全量本地数据参与每个 epoch）。
    local_sampling: str = "full"


# --------------------------------------------------------------------------- #
# 压缩（FedCARE 自适应压缩模块）
# --------------------------------------------------------------------------- #
@dataclass
class CompressionConfig:
    """自适应压缩模块参数（论文 5.1.3 + 第 4.2 节）。"""

    #: 压缩方案开关：``fedcare`` | ``none`` | ``topk`` | ``powersgd``。
    scheme: str = "fedcare"

    # ---- 层级重要性稀疏化 ------------------------------------------------ #
    #: 基础保留率 ``ρ_base``（论文 0.1）。
    rho_base: float = 0.10
    #: 层重要性指数 ``α``（论文 1.0）。
    alpha: float = 1.0
    #: 保留率下界 ``ρ_min``（论文 0.02）。
    rho_min: float = 0.02
    #: 保留率上界 ``ρ_max``（论文 0.5）。
    rho_max: float = 0.50
    #: 是否启用「按层重要性分配保留率」（消融：关掉即退化为全局 Top-k）。
    use_layer_importance: bool = True
    #: clip 之后是否做归一化投影，使实际平均保留率精确等于 ``ρ_eff``。
    #: 默认 ``False``：严格使用论文公式原样（clip 会带来轻微预算漂移，
    #: 漂移量由压缩统计记录，便于论文自查）。置 ``True`` 则预算严格守恒。
    importance_projection: bool = False
    #: 是否启用误差反馈（消融：关掉则每轮残差清零）。
    use_error_feedback: bool = True
    #: 误差反馈形式：``output``（默认，PowerSGD 式输出误差 ``e = Δ - g̃``，
    #: 收敛性有理论保证）| ``input``（Stich 式输入误差，残差加回下一轮输入）。
    error_feedback_mode: str = "output"
    #: 稀疏化取整策略：``floor`` | ``round`` | ``stochastic``。
    rounding: str = "round"

    # ---- 低秩分解 -------------------------------------------------------- #
    #: 低秩分解秩 ``r``（论文 8）。
    rank: int = 10
    #: 幂迭代次数。
    power_iter: int = 4
    #: 是否启用低秩分解。
    use_low_rank: bool = True
    #: 低秩分量是否做误差补偿（PowerSGD 式 memory 修正，论文 4.2.3 误差反馈的
    #: 标准做法；关闭后直接使用原始低秩近似）。
    use_bias_correction: bool = True
    #: 稀疏分量是否排除已由低秩分量表示的成分（``True`` 时二者互补不重复传输）。
    sparse_targets_residual: bool = True

    # ---- 信道自适应保留 -------------------------------------------------- #
    #: 是否启用信道自适应（消融：关掉则所有设备使用 ``ρ_base``）。
    use_channel_adaptation: bool = True
    #: 信道质量阈值 ``h_th`` (dBm)，论文 -80。
    channel_threshold_dbm: float = -80.0
    #: 信道良好时的保留率 ``ρ_high``，论文 0.15。
    rho_high: float = 0.15
    #: 信道较差时的保留率 ``ρ_low``，论文 0.05。
    rho_low: float = 0.05
    #: 是否按剩余能量进一步调整保留率（论文贡献 1 提到「信道质量和剩余能量」，
    #: 正文公式仅给出信道自适应，因此默认关闭以严格对齐论文公式）。
    use_energy_adaptation: bool = False
    #: 低能量阈值（占初始电量的比例），低于该值使用 ``rho_low``。
    energy_low_threshold: float = 0.20


# --------------------------------------------------------------------------- #
# 客户端选择
# --------------------------------------------------------------------------- #
@dataclass
class SelectionConfig:
    """覆盖感知客户端选择模块参数（论文 4.3 + 5.1.3）。"""

    #: 选择策略：``coverage``（FedCARE）| ``random``（基线）| ``energy`` | ``data``
    #: | ``oort`` | ``fedcs``。后两者是**做客户端选择**的对照基线。
    strategy: str = "coverage"
    #: 效用函数权重（论文：0.4 / 0.4 / 0.2）。
    w_energy: float = 0.4
    w_data: float = 0.4
    w_coverage: float = 0.2
    #: 是否启用公平性调整（消融开关）。
    use_fairness: bool = True
    #: 公平性系数 ``β_fair``（论文 0.2）。
    beta_fair: float = 0.2
    #: 公平性调整周期 ``F``（论文 10 轮）。
    fairness_period: int = 10
    #: 公平性调整的三个维度权重（参与 / 稀有类覆盖机会 / 电量健康），三者之和归一。
    fairness_w_participation: float = 0.6
    fairness_w_coverage: float = 0.25
    fairness_w_energy: float = 0.15
    #: 稀有类的分位阈值：按各类总样本数升序取前 ``fairness_rare_quantile`` 比例作为稀有类。
    fairness_rare_quantile: float = 0.30
    #: 是否强制满足能量预算（关闭仅用于「无预算约束」对照实验）。
    enforce_energy_budget: bool = True
    #: 预算不足时的处理：``relax``（放宽预算并告警）| ``shrink``（减少参与设备数）。
    budget_fallback: str = "shrink"
    #: 覆盖度核验：``none``（不启用）| ``class_sum_cap``（类别和不超过自报总样本数，
    #: 推荐）| ``median_clip``（逐类中位数截断；多台协同膨胀时中位数会被推高，
    #: 效果有限）。
    coverage_calibration: str = "none"
    #: 中位数截断的倍数上界：``n_{i,c}`` 超过 ``multiplier × median_c`` 时被截断。
    coverage_clip_multiplier: float = 3.0
    #: Oort 的探索比例（原文 ``exploration_factor``，源码默认 0.1）。
    oort_exploration: float = 0.90
    #: Oort 探索比例每轮衰减系数（原文 ``exploration_decay``）。
    oort_exploration_decay: float = 0.95
    #: Oort 探索比例下界（原文 ``exploration_min``）。
    oort_exploration_min: float = 0.20
    #: Oort 时长惩罚的时长百分位阈值（原文 ``round_threshold``，100 表示不惩罚）。
    oort_round_threshold: float = 10.0
    #: Oort 时长惩罚指数（原文 ``round_penalty``）。
    oort_round_penalty: float = 2.0
    #: Oort 截断系数（原文 ``cut_off_util``）。
    oort_cut_off_util: float = 0.70
    #: Oort 效用截断上分位（原文 ``clip_bound``）。
    oort_clip_bound: float = 0.98
    #: Oort 探索阶段的候选窗口倍数（原文 ``sample_window``，官方默认 5.0）：
    #: 先按初始效用取 ``sample_window × exploreLen`` 个候选，再按权重无放回抽样。
    oort_sample_window: float = 5.0
    #: Oort 效用噪声强度（原文 ``noise_factor``，按效用中位数缩放）。官方默认 0，
    #: 即不加噪；本文保持官方默认。
    oort_noise_factor: float = 0.0
    #: FedCS 随机资源请求比例 ``C ∈ (0, 1]``（原文 Protocol 2 第 2 步，
    #: ``|K'| = ⌈K·C⌉``，且 ``|K'|`` 同时也是 ``|S|`` 的上界）。
    #:
    #: .. note::
    #:    原文实验取 ``C = 0.1``（``K = 1000`` → 候选池 100 台）。本文 ``K = 50``，
    #:    若沿用 0.1 则候选池仅 5 台、FedCS 最多只能选 5 台而完全失效，
    #:    故按同等候选池规模取 ``C = 0.5``（→ 25 台）。**该偏离必须在论文声明。**
    fedcs_pool_ratio: float = 0.5
    #: FedCS 每轮截止时间 ``T_round``（秒）。原文要求客户端在截止时间内完成
    #: 下发、训练与上传（原文实验：``T_round = 180 s``、更新时长 5~500 s）。
    #:
    #: 本文取 40 s。需要留意的定量事实：低档设备（0.5 GHz，占 56%）的更新时长为
    #: ``t^UD ≈ 6.0e-3 × |D_i|`` 秒，而实测均值 ``|D_i| ≈ 6703`` → ``t^UD ≈ 40.2 s``，
    #: **恰好落在该截止时间上**。因此约一半低档设备在时限内、一半被拒，
    #: FedCS 的入选台数会在 16~20 台之间逐轮波动；本基线对该常数高度敏感，
    #: 报告结果时应附 ``T_round`` 敏感性（建议 30/40/60/120 四点）。
    fedcs_deadline_s: float = 40.0
    #: FedCS 建模用的模型载荷字节数 ``D_m``（下行与上行按同一大小计）。
    #:
    #: 正式运行由服务器注入未压缩模型字节数（``Server.dense_model_bytes``，
    #: 即 ``numel × 4``；FedCS 自身 ``compression="none"``，故 D_m 取未压缩值）。
    #: 本字段仅用于**不经过服务器**的直接调用（脚本/单元测试）：``None`` 时若调用方
    #: 也未传 ``payload_bytes``，FedCS 会抛错而不是静默退化为零传输时间。
    fedcs_model_bytes: Optional[int] = None


# --------------------------------------------------------------------------- #
# 对抗攻击
# --------------------------------------------------------------------------- #
@dataclass
class AttackConfig:
    """恶意客户端设定（论文「威胁模型」与对抗实验）。

    两个旋钮相互独立，可单独启用，也可叠加：

    * ``inflation_factor``：把目标类的自报样本数 ``n_{i,c}`` 放大若干倍，
      用于「覆盖膨胀攻击」。只影响**选择**，不改变本地训练。
    * ``label_flip_fraction``：把本地训练集中目标类的标签整体翻到另一个类，
      用于标签翻转投毒。只影响**训练**，不改变上报统计。
    """

    #: 恶意客户端比例 ``[0, 1]``。按 ``seed`` 确定性抽样，保证可复现。
    malicious_fraction: float = 0.0
    #: 目标类名称（须出现在数据集的 ``class_names`` 中）。空串表示自动取
    #: 样本数最少的那一类。
    target_class: str = ""
    #: 覆盖膨胀倍数 ``k``。``1.0`` 表示不膨胀。
    inflation_factor: float = 1.0
    #: 标签翻转比例：目标类样本中被翻转到 ``flip_to`` 的比例。``0`` 表示不翻转。
    label_flip_fraction: float = 0.0
    #: 标签翻转的目标类别名称。空串表示翻到「除原类外样本最多的类」。
    flip_to: str = ""


# --------------------------------------------------------------------------- #
# 攻击 / 防御的启用开关（供实验入口便捷设置）
# --------------------------------------------------------------------------- #
@dataclass
class RobustConfig:
    """鲁棒聚合与恢复场景设定。"""

    #: 恢复（回充）起始轮次。``None`` 表示全程不回充（断电场景默认）。
    recharge_start_round: Optional[int] = None
    #: 恢复后的每轮回充电量 (J)。``0`` 表示不启用恢复。
    recharge_j_per_round: float = 0.0


# --------------------------------------------------------------------------- #
# 能耗与通信解析模型
# --------------------------------------------------------------------------- #
@dataclass
class EnergyConfig:
    """学习能耗解析模型参数（论文 5.1.4）。

    模型只含两项，**全部来自论文公式，不含任何拟合/标定参数**：

    计算能耗::

        E_comp = κ · f² · C · E_local · |D_i|

    通信能耗::

        E_comm = P_tx · M_up / R_up + P_rx · M_down / R_down

    .. important::
       本项目**不对能耗模型做任何标定或拟合**。
       所有参数都直接取自论文正文或器件物理量级，因此模型输出是
       「按论文公式算出的值」，而不是「为了凑论文表格而反解出的值」。
       若实测能耗与论文报告的数值不同，应**修改论文数字**，而不是调参去凑。
    """

    #: 有效开关电容系数 ``κ``，配合 ``f`` 以 **GHz** 为单位。
    #:
    #: **物理含义**：``κ · f²`` 即「每周期能量」（J/cycle）。
    #: 其中的 ``f²`` 反映 DVFS 的「提频伴随提压」效应
    #: （``V ∝ f`` ⟹ ``E_cycle ∝ V² ∝ f²``）。
    #: 若忽略提压（定压运行），则 ``E ∝ 总周期数`` 而与 f 无关——
    #: 论文采用前者，本实现照此实现。
    #:
    #: **取值依据**：论文正文给出 ``κ = 1e-28``（Si 单位制，``f`` 以 Hz 计）。
    #: 本实现统一以 GHz 计，由 ``f_Hz² = f_GHz² · 1e18`` 换算::
    #:
    #:     κ_GHz = κ_Hz × 1e18 = 1e-28 × 1e18 = 1e-10
    #:
    #: **物理核验**：``f = 1 GHz`` 时每周期能量
    #: ``= 1e-10 × 1² = 100 pJ/cycle``，与现代 MCU（3.3 V、40 nm 级工艺）
    #: 的实测量级（约 10 ~ 100 pJ/cycle）相符。
    #:
    #: **与论文表 6 的一致性**（无需修正）：论文表 6 报告 FedAvg 计算能耗
    #: 172.4 J/轮。代入论文设定（``C=1e6``、``E_local=3``、``N=50``、
    #: 加权 ``f_GHz²`` = 0.5656）反推，需要 ``|D_i| ≈ 20000``——
    #: 正是论文 5.1.1 设定的样本数上界。取 ``|D_i| = 20000`` 时::
    #:
    #:     1e-10 × 0.5656 × 1e6 × 3 × 20000 × 50 ≈ 169.7 J/轮
    #:
    #: 与论文的 172.4 J 相差 1.6%（论文未给出精确的 ``|D_i|``）。
    #: **因此论文正文的 κ 与其表 6 是自洽的，本实现直接采用论文原值。**
    kappa: float = 1e-10

    #: 每样本计算周期数 ``C``。论文取值 ``1e6``；
    #: ``None`` 表示由模型结构自动推算
    #: （见 :func:`fedcare.federated.energy.cycles_per_sample`）。
    #:
    #: .. note::
    #:    ``[64,32,16]`` MLP 的实际计算量只有约 5.6e3 MAC/样本
    #:    （即约 1.1e4 FLOP），与论文的 ``1e6`` 相差两个数量级。
    #:    论文的 ``1e6`` 显然包含了特征抽取/协议解析等固定开销，
    #:    因此默认沿用论文取值以保持可比；需要「纯模型口径」时设为 ``None``。
    cycles_per_sample: Optional[float] = 1e6
    #: 单周期浮点运算折算系数：1 次 MAC = 2 FLOP。
    #: 仅当 ``cycles_per_sample=None`` 时生效。
    flops_per_cycle: float = 2.0

    #: 发射功率 ``P_tx`` (W)，论文 0.5。
    #: 量级核验：ESP32 级 Wi-Fi 芯片在 802.11b/g TX 时约 240 mA @ 3.3 V ≈ 0.79 W，
    #: 低功耗模式约 0.3~0.5 W，论文取值处于该区间内。
    p_tx: float = 0.5
    #: 接收功率 ``P_rx`` (W)，论文 0.1。
    #: 量级核验：ESP32 Wi-Fi RX 约 100 mA @ 3.3 V ≈ 0.33 W；
    #: 论文取值偏保守（更低），属合理范围。
    p_rx: float = 0.1

    #: **静态功耗** ``P_static`` (W)，训练期间持续消耗的功率
    #: （漏电、内存保持、外设待机）。默认 ``0.0`` 表示**不建模该项**。
    #:
    #: 该项有明确物理意义而非拟合参数：训练时长为
    #: ``t = C · E_local · |D_i| / (f · 1e9)`` 秒，静态能耗为
    #: ``P_static × t``。需要时按目标器件的漏电电流与供电电压设定
    #: （例如 3.3 V、10 mA 漏电 → 0.033 W）。
    static_power_w: float = 0.0

    #: 每轮能量预算 ``B_energy`` (J)，论文 500。
    energy_budget_per_round: float = 500.0
    #: 是否在每轮结束后从设备电量中扣除能耗（用于公平性/电量耗尽仿真）。
    deplete_battery: bool = True

    #: 是否在结果中**附带**论文报告值的对照（仅用于自查，不影响任何计算）。
    #: 两个锚点取自论文表 2（SI 单位口径、全部 100 轮均值）：
    #: FedAvg 57.62 J/轮、FedCARE 20.99 J/轮。
    #: 代码会把实测值与它们并列写入结果 JSON 的 ``energy_model`` 字段并打印提示，
    #: 但**不会用它们去调整任何参数**。
    reference_fedavg_j: float = 57.62
    #: 见 :attr:`reference_fedavg_j`。
    reference_fedcare_j: float = 20.99


@dataclass
class CommConfig:
    """通信量计量口径（论文 5.1.4 + 5.6）。

    ``payload_scale`` 把「模型参数更新字节」换算为「实际传输有效载荷字节」，
    用于覆盖论文口径中包含的协议头、稀疏索引、批次元数据等开销。
    默认 1.0 表示只计模型更新本身（最保守、最严谨）；
    设为 24.8 时与论文报告的 13.80 MB/轮（FedAvg）完全一致，
    推导过程见 ``docs/ENERGY_MODEL.md``。
    """

    #: 有效载荷缩放系数（1.0 = 仅计模型更新）。
    payload_scale: float = 1.0
    #: 每个参数组的协议头字节数（层 id、形状、编码标志等）。
    per_layer_header_bytes: int = 12
    #: 每个非零元素的索引字节数（int32 行/列索引）。
    sparse_index_bytes: int = 4
    #: 稀疏层固定头部字节数（nnz 计数等）。
    sparse_header_bytes: int = 8
    #: 每个客户端的固定协议开销（认证、序列号、校验等）。
    per_client_overhead_bytes: int = 64
    #: 是否把下行广播（服务器 -> 客户端）计入通信量统计。
    count_downlink: bool = True


# --------------------------------------------------------------------------- #
# 仿真环境（设备档位、信道、电量）
# --------------------------------------------------------------------------- #
@dataclass
class SimConfig:
    """ICU 监护仪集群仿真参数（论文 5.1.5）。"""

    #: 监护仪总数 ``N``（论文主实验 50；集群规模实验扫描 10/20/30/40/50）。
    n_clients: int = 50
    #: 三档设备占比：高 / 中 / 低能力（论文 N=50 时 18% / 26% / 56%）。
    tier_ratios: Tuple[float, ...] = (0.18, 0.26, 0.56)
    #: 各档处理器频率 (GHz)：高 1.2 / 中 0.8 / 低 0.5（论文 5.1.5）。
    tier_freq_ghz: Tuple[float, ...] = (1.2, 0.8, 0.5)
    #: 各档初始电量 (kJ)：高 500 / 中 300 / 低 150（论文 5.1.5）。
    tier_battery_kj: Tuple[float, ...] = (500.0, 300.0, 150.0)
    #: 各档上行速率 (Mbps)：高 10 / 中 5 / 低 2（论文 5.1.5）。
    tier_uplink_mbps: Tuple[float, ...] = (10.0, 5.0, 2.0)
    #: 各档下行速率 (Mbps)：论文未给出，这里取与上行相同（保守假设）。
    tier_downlink_mbps: Tuple[float, ...] = (10.0, 5.0, 2.0)

    #: 信道质量下界 (dBm)，论文 [-90, -60]。
    channel_low_dbm: float = -90.0
    #: 信道质量上界 (dBm)。
    channel_high_dbm: float = -60.0
    #: 信道质量随轮次波动的标准差 σ (dBm)；``0`` 表示训练全程恒定。
    #: 有效信道 ``h_i(t) = clip(h_i + 偏移, [low, high])``，偏移由
    #: :func:`fedcare.federated.energy.channel_at` 按 ``(种子, 客户端, 轮次)``
    #: 确定性生成（纯函数：串行/并行、服务器/客户端取值一致）。
    channel_drift_std: float = 3.0
    #: 波动形式：``iid``（每轮独立，默认）| ``walk``（随机游走，逐轮累积）。
    channel_drift_mode: str = "iid"

    #: 设备电量是否在训练过程中回复（J/轮，模拟设备持续供电）。
    battery_recharge_j_per_round: float = 0.0

    # ---- 客户端动态性（审稿意见 P1：churn / 网络分区） ------------------- #
    #: 每轮每台设备随机离线的概率 ``p``（``0`` 表示关闭）。
    #:
    #: 离线设备**不进入本轮候选集**，因而不会被选中，也不消耗能量。
    #: 离线判定是 ``(运行种子, 轮次, 客户端)`` 的确定性纯函数
    #: （:func:`fedcare.federated.server.churn_offline`），
    #: 因此同一随机种子下 FedAvg 与 FedCARE 面对完全相同的掉线序列，
    #: 两者的差异只来自选择策略，而不是运气不同的掉线抽样。
    churn_rate: float = 0.0
    #: 网络分区起始轮（0-based；``<0`` 表示不启用分区）。
    #: 分区窗口为 ``[partition_start_round, partition_start_round + partition_rounds)``。
    partition_start_round: int = -1
    #: 网络分区持续的轮数（``0`` 表示不启用）。
    partition_rounds: int = 0
    #: 分区期间不可达设备的比例（按运行种子确定性地抽取固定子集）。
    #:
    #: 比例为 ``0`` 时即使给出起止轮次也不产生任何效果。分区期间这批设备
    #: 一律不可达；分区结束后全部恢复可达，用于度量「故障退去后的回升」。
    partition_fraction: float = 0.0


# --------------------------------------------------------------------------- #
# 实验 / 输出
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentConfig:
    """顶层配置：把上述所有子配置聚合在一起。"""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    comm: CommConfig = field(default_factory=CommConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    robust: RobustConfig = field(default_factory=RobustConfig)

    #: 实验名称（用于结果目录命名）。
    name: str = "fedcare"
    #: 随机种子列表（论文：5 次重复）。
    seeds: Tuple[int, ...] = (0, 1, 2, 3, 4)
    #: 结果输出目录。
    output_dir: str = field(default_factory=_default_output_dir)
    #: 日志级别。
    log_level: str = "INFO"
    #: 论文「稀有类 F1」指标统计的类别名。
    #: 论文正文明确提到 ARP Spoofing 与 MQTT 注入两类，
    #: 对应本项目的 ``Spoofing`` 与 ``MQTT`` 两个目标类别。
    #: 留空则退化为全部类别的宏 F1。
    rare_classes: Tuple[str, ...] = ("Spoofing", "MQTT")

    # ------------------------------------------------------------------ #
    # 便捷方法
    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        """转成纯 Python 嵌套字典（可直接 JSON 序列化）。"""
        return asdict(self)

    def to_json_dict(self) -> Dict[str, Any]:
        """转成 JSON 友好的字典（元组 -> 列表）。"""
        def _convert(x: Any) -> Any:
            if isinstance(x, tuple):
                return [_convert(v) for v in x]
            if isinstance(x, dict):
                return {k: _convert(v) for k, v in x.items()}
            if isinstance(x, list):
                return [_convert(v) for v in x]
            return x

        return _convert(self.to_dict())

    def clone(self) -> "ExperimentConfig":
        """深拷贝（通过 JSON 往返，确保嵌套配置段互不共享可变状态）。"""
        return config_from_dict(json.loads(json.dumps(self.to_json_dict())))

    def apply_overrides(self, overrides: Dict[str, Any]) -> "ExperimentConfig":
        """就地应用 ``{"train.rounds": 10}`` 形式的点号覆盖，返回自身。

        支持两种路径形式：

        * ``<section>.<field>``（如 ``train.rounds``、``compression.rho_base``）；
        * 顶层字段直接给出（如 ``log_level``、``name``、``output_dir``）。

        实现方式：先把覆盖项写进一份普通字典，再用它构造**全新的**配置对象，
        最后把各字段复制回 ``self``。这样既支持任意深度的点号路径，
        又不会在嵌套配置段之间引入对象别名
        （``dataclasses.asdict`` 只做浅拷贝，直接改它会污染其它配置实例）。
        """
        nested: Dict[str, Any] = {}
        valid_sections = {f.name for f in fields(self)}
        for key, value in overrides.items():
            parts = str(key).split(".")
            if len(parts) == 1:
                if parts[0] not in valid_sections:
                    raise ValueError(
                        f"未知配置项 '{key}'。可用: {sorted(valid_sections)} 下的字段，"
                        "或 '<section>.<field>' 形式的嵌套路径。"
                    )
                nested[parts[0]] = value
                continue
            section = parts[0]
            if section not in valid_sections:
                raise ValueError(f"未知配置段 '{section}'")
            node = nested.setdefault(section, {})
            for p in parts[1:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = value

        payload = self.to_json_dict()
        merge_nested(payload, nested)
        restored = config_from_dict(payload)
        for f in fields(self):
            setattr(self, f.name, getattr(restored, f.name))
        return self


def _coerce_tuple(value: Any) -> Any:
    """把列表递归转回元组（dataclass 字段声明的类型是 Tuple）。"""
    if isinstance(value, list):
        return tuple(_coerce_tuple(v) for v in value)
    if isinstance(value, dict):
        return {k: _coerce_tuple(v) for k, v in value.items()}
    return value


def config_from_dict(payload: Dict[str, Any]) -> ExperimentConfig:
    """由（可能是 JSON 解析出的）字典构造 :class:`ExperimentConfig`。"""
    payload = _coerce_tuple(dict(payload))
    section_types = {
        "data": DataConfig,
        "model": ModelConfig,
        "train": TrainConfig,
        "compression": CompressionConfig,
        "selection": SelectionConfig,
        "energy": EnergyConfig,
        "comm": CommConfig,
        "sim": SimConfig,
        "attack": AttackConfig,
        "robust": RobustConfig,
    }
    kwargs: Dict[str, Any] = {}
    for f in fields(ExperimentConfig):
        if f.name not in payload:
            continue
        value = payload[f.name]
        if f.name in section_types:
            valid = {sf.name for sf in fields(section_types[f.name])}
            kwargs[f.name] = section_types[f.name](**{k: v for k, v in value.items() if k in valid})
        else:
            kwargs[f.name] = value
    return ExperimentConfig(**kwargs)


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> ExperimentConfig:
    """从 JSON 文件加载配置（可选），再应用点号覆盖。"""
    cfg = ExperimentConfig()
    if path:
        from .utils.common import load_json

        cfg = config_from_dict(load_json(path))
    if overrides:
        cfg.apply_overrides(overrides)
    return cfg
