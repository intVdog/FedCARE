# -*- coding: utf-8 -*-
"""设备档位、信道仿真与学习能耗解析模型（论文 5.1.4、5.1.5）。

模型只含两位小数都取自论文或器件物理量级的参数，**不含任何标定/拟合参数**。

计算能耗（论文原式）::

    E_comp = κ · f² · C · E_local · |D_i|

通信能耗（论文原式）::

    E_comm = P_tx · M_up / R_i + P_rx · M_down / R_i

静态能耗（可选，默认不建模）::

    E_static = P_static · t,    t = (C · E_local · |D_i|) / (f · 1e9)

单位与取值
----------
``f`` 一律以 **GHz** 计。``κ`` 的物理含义是「``κ·f²`` = 每周期能量」，
其中的 ``f²`` 反映 DVFS 的「提频伴随提压」效应（``V ∝ f ⟹ E_cycle ∝ V² ∝ f²``）。

论文正文给出 ``κ = 1e-28``（Si 单位制、``f`` 以 Hz 计）。
由 ``f_Hz² = f_GHz² · 1e18`` 换算得本实现使用的 ``κ_GHz = 1e-10``::

    1e-28 × 1e18 = 1e-10

物理核验：``f = 1 GHz`` 时每周期能量 ``= 1e-10 × 1² = 100 pJ/cycle``，
与现代 MCU（3.3 V、40 nm 级）的实测量级（10~100 pJ/cycle）相符。
与论文表 6 的一致性核验见 :class:`~fedcare.config.EnergyConfig` 的文档。

关于「实测值 ≠ 论文报告值」
---------------------------
论文 5.2.1 / 表 2 报告 FedAvg 245.7 J/轮、FedCARE 95.6 J/轮，但
**这些是投稿前的估算值**（见 ``ReadmeFirst.docx`` 第 1 条），并非实测。
本模块如实输出解析式的计算结果，并额外提供 :func:`compare_with_paper`
把两者并列展示（**只读，不调整任何参数**），由使用者决定修改论文数字
还是修改物理参数（如 ``P_static``、``cycles_per_sample``）。

详见 ``docs/ENERGY_MODEL.md``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CommConfig, EnergyConfig, SimConfig
from ..models.mlp import ModelSpec
from ..utils.common import get_logger, simulate_channel_quality
from ..utils.repro import child_seed

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 设备档位
# --------------------------------------------------------------------------- #
@dataclass
class DeviceProfile:
    """一台 ICU 多参数监护仪的仿真属性。"""

    client_id: int
    tier: int                       # 0=高能力, 1=中能力, 2=低能力
    tier_name: str
    freq_ghz: float                 # 处理器频率 (GHz)
    battery_j: float                # 初始电量 (J)
    battery_init_j: float           # 初始电量备份（用于计算剩余比例）
    uplink_mbps: float              # 上行速率 (Mbps)
    downlink_mbps: float            # 下行速率 (Mbps)
    channel_dbm: float = -75.0      # 当前信道质量 (dBm)

    @property
    def energy_ratio(self) -> float:
        """剩余电量占初始电量的比例 ``e_i(t)/e_i(0)``。"""
        return float(max(0.0, self.battery_j) / max(self.battery_init_j, 1e-9))

    def to_dict(self) -> Dict[str, float]:
        """转为扁平字典（写入 meta/日志）。"""
        return {
            "client_id": self.client_id,
            "tier": self.tier,
            "tier_name": self.tier_name,
            "freq_ghz": self.freq_ghz,
            "battery_j": self.battery_j,
            "battery_init_j": self.battery_init_j,
            "uplink_mbps": self.uplink_mbps,
            "downlink_mbps": self.downlink_mbps,
            "channel_dbm": self.channel_dbm,
        }


_TIER_NAMES = ("high", "medium", "low")


def build_device_profiles(
    sim: SimConfig,
    *,
    num_clients: int,
    rng: np.random.Generator,
) -> List[DeviceProfile]:
    """按论文 5.1.5 的三档设备配置生成 ``num_clients`` 台监护仪。

    高能力：``f=1.2 GHz``、电量 500 kJ、带宽 10 Mbps；
    中能力：``f=0.8 GHz``、电量 300 kJ、带宽 5 Mbps；
    低能力：``f=0.5 GHz``、电量 150 kJ、带宽 2 Mbps。
    信道质量在 ``[-90, -60] dBm`` 上均匀分布。
    """
    from ..utils.common import device_tier_indices  # 局部导入避免循环

    tiers = device_tier_indices(int(num_clients), sim.tier_ratios, rng=rng)
    channels = simulate_channel_quality(
        int(num_clients), sim.channel_low_dbm, sim.channel_high_dbm, rng=rng
    )

    profiles: List[DeviceProfile] = []
    for i, tier in enumerate(tiers):
        t = int(tier)
        battery = float(sim.tier_battery_kj[t]) * 1000.0  # kJ -> J
        profiles.append(
            DeviceProfile(
                client_id=i,
                tier=t,
                tier_name=_TIER_NAMES[t] if t < len(_TIER_NAMES) else f"tier{t}",
                freq_ghz=float(sim.tier_freq_ghz[t]),
                battery_j=battery,
                battery_init_j=battery,
                uplink_mbps=float(sim.tier_uplink_mbps[t]),
                downlink_mbps=float(sim.tier_downlink_mbps[t]),
                channel_dbm=float(channels[i]),
            )
        )
    return profiles


def channel_at(
    profile: DeviceProfile,
    *,
    seed: int,
    round_idx: int,
    sim: SimConfig,
) -> float:
    """返回监护仪在第 ``round_idx`` 轮的有效信道质量 :math:`h_i(t)` (dBm)。

    **纯函数**：只依赖 ``(seed, client_id, round_idx, sim)``，不修改任何状态。
    因此服务器与客户端、串行与并行算出的值必然相同，也不受调用顺序影响。
    （此前的 ``drift_channels`` 是就地修改 profile：客户端并行时 worker 持有的是
    建池那一刻的副本，会一直读到过期信道，导致并行与串行结果静默不一致。）

    ``sim.channel_drift_std <= 0`` 时返回基准值（训练全程恒定）；否则按
    ``sim.channel_drift_mode`` 叠加确定性偏移：

    * ``"iid"``（默认）：每轮独立 ``h = h_base + N(0, σ)``；
    * ``"walk"``：随机游走 ``h = h_base + Σ_{k<=t} N_k(0, σ)``。

    结果裁剪到 ``[sim.channel_low_dbm, sim.channel_high_dbm]``。
    """
    base = float(profile.channel_dbm)
    sigma = float(getattr(sim, "channel_drift_std", 0.0) or 0.0)
    if sigma <= 0.0:
        return base

    mode = str(getattr(sim, "channel_drift_mode", "iid")).lower()
    cid = int(profile.client_id)
    if mode == "walk":
        rng = np.random.default_rng(child_seed(int(seed), "channel", cid))
        offset = float(np.sum(rng.normal(0.0, sigma, size=int(round_idx) + 1)))
    else:
        rng = np.random.default_rng(child_seed(int(seed), "channel", cid, int(round_idx)))
        offset = float(rng.normal(0.0, sigma))
    return float(np.clip(base + offset, sim.channel_low_dbm, sim.channel_high_dbm))


# --------------------------------------------------------------------------- #
# 计算量 / 能耗
# --------------------------------------------------------------------------- #
def cycles_per_sample(model_spec: ModelSpec, energy_cfg: EnergyConfig) -> float:
    """每样本的计算周期数 ``C``。

    * ``energy.cycles_per_sample`` 非空：直接使用该常数（论文取 ``1e6``）；
    * 为空：由模型结构自动推算 ``C = MACs × flops_per_cycle``（更严谨，
      因为 MLP 的实际计算量只有约 8.6e3 MAC/样本，与 1e6 相差两个数量级，
      论文的 1e6 显然包含了特征抽取/协议解析等固定开销）。
    """
    if energy_cfg.cycles_per_sample is not None:
        return float(energy_cfg.cycles_per_sample)
    return float(model_spec.macs_per_sample()) * float(energy_cfg.flops_per_cycle)


def compute_energy_j(
    *,
    freq_ghz: float,
    cycles: float,
    local_epochs: int,
    n_samples: int,
    kappa: float,
) -> float:
    """本地计算能耗 ``E_comp = κ · f² · C · E_local · |D_i|`` (J)。"""
    return float(
        float(kappa) * (float(freq_ghz) ** 2) * float(cycles)
        * float(local_epochs) * float(n_samples)
    )


def comm_energy_j(
    *,
    uplink_bytes: int,
    downlink_bytes: int,
    uplink_mbps: float,
    downlink_mbps: float,
    p_tx: float,
    p_rx: float,
) -> float:
    """通信能耗 ``8·(P_tx·M_up/R_up + P_rx·M_down/R_down)`` (J)。

    此式取自论文 5.1.4。其中 ``M`` 以字节计、``R`` 以 Mbps（10^6 bit/s 量级）
    计，二者相差一个字节到比特的换算因子 8：``M_bit = 8·M_byte``。
    因此功率乘以「字节/速率」得到的秒数里必须保留这个 8，否则通信能耗会被低估 8 倍。

    .. note::
       2026-10-25 修正：在此之前本函数漏掉了字节→比特的因子 8，
       历史结果目录中的 ``comm_energy_j`` 因此偏小 8 倍。
       通信能耗只占总学习能耗的 2%--3%，对总量的影响约 2%；
       论文中报告的每轮能耗与累计能耗均已按含 8 的口径重算。
    """
    mb = 1e6 
    up = float(uplink_bytes) / mb
    down = float(downlink_bytes) / mb
    up_rate = max(float(uplink_mbps), 1e-9)
    down_rate = max(float(downlink_mbps), 1e-9)
    # 字节 → 比特：1 byte = 8 bit
    return float(8.0 * (float(p_tx) * up / up_rate + float(p_rx) * down / down_rate))


@dataclass
class EnergyBreakdown:
    """一轮中某个客户端的能耗分解。"""

    client_id: int
    compute_j: float
    comm_j: float
    idle_j: float
    total_j: float
    uplink_bytes: int
    downlink_bytes: int

    def to_dict(self, prefix: str = "") -> Dict[str, float]:
        """转为扁平字典。"""
        return {
            f"{prefix}compute_j": self.compute_j,
            f"{prefix}comm_j": self.comm_j,
            f"{prefix}idle_j": self.idle_j,
            f"{prefix}total_j": self.total_j,
            f"{prefix}uplink_bytes": float(self.uplink_bytes),
            f"{prefix}downlink_bytes": float(self.downlink_bytes),
        }


def static_energy_j(
    cfg: EnergyConfig,
    *,
    n_samples: int,
    freq_ghz: float,
    cycles: float,
    local_epochs: int,
) -> float:
    """训练期间的**静态能耗** ``E_static = P_static × t`` (J)。

    静态功耗（漏电、内存保持、外设待机）不随负载变化，而是**按时间**消耗。
    训练时长由总周期数与频率决定::

        t = (C · E_local · |D_i|) / (f · 1e9)    [秒]
        E_static = P_static × t

    .. note::
       ``energy.static_power_w`` **默认为 0**，即默认不建模该项。
       本函数**不含任何拟合参数**：需要时按目标器件的漏电电流与供电电压
       设定即可（例如 3.3 V、10 mA 漏电 → 0.033 W）。
       设为 0 时恒返回 0。

    Returns
    -------
    float
        静态能耗 (J)。
    """
    p_static = float(getattr(cfg, "static_power_w", 0.0) or 0.0)
    if p_static <= 0.0 or freq_ghz <= 0.0 or cycles <= 0.0:
        return 0.0
    total_cycles = float(cycles) * float(local_epochs) * float(max(int(n_samples), 0))
    seconds = total_cycles / (float(freq_ghz) * 1e9)
    return p_static * seconds


class EnergyAccountant:
    """按轮累计各客户端的学习能耗与通信量。

    与 :class:`~fedcare.federated.comm.CommAccountant` 的分工：
    本类负责「能耗」与电量扣减；通信量（字节）由 CommAccountant 负责，
    避免两处口径不一致。
    """

    def __init__(
        self,
        energy_cfg: EnergyConfig,
        sim_cfg: SimConfig,
        *,
        cycles: float,
    ) -> None:
        self.cfg = energy_cfg
        self.sim = sim_cfg
        self.cycles = float(cycles)
        self.per_round: List[Dict[int, EnergyBreakdown]] = []

    def local_energy(
        self,
        profile: DeviceProfile,
        *,
        n_samples: int,
        uplink_bytes: int,
        downlink_bytes: int,
    ) -> EnergyBreakdown:
        """计算某个客户端本轮的学习能耗。

        三项均为**解析计算**，不含任何拟合参数：

        1. **计算能耗** ``κ·f²·C·E_local·|D_i|``
        2. **通信能耗** ``P_tx·M_up/R_up + P_rx·M_down/R_down``
        3. **静态能耗** ``P_static·t``（``static_power_w`` 默认为 0，即不建模）
        """
        local_epochs = int(getattr(self, "local_epochs", 1))
        comp = compute_energy_j(
            freq_ghz=profile.freq_ghz,
            cycles=self.cycles,
            local_epochs=local_epochs,
            n_samples=int(n_samples),
            kappa=float(self.cfg.kappa),
        )
        comm = comm_energy_j(
            uplink_bytes=int(uplink_bytes),
            downlink_bytes=int(downlink_bytes),
            uplink_mbps=profile.uplink_mbps,
            downlink_mbps=profile.downlink_mbps,
            p_tx=float(self.cfg.p_tx),
            p_rx=float(self.cfg.p_rx),
        )
        idle = static_energy_j(
            self.cfg,
            n_samples=int(n_samples),
            freq_ghz=float(profile.freq_ghz),
            cycles=self.cycles,
            local_epochs=local_epochs,
        )
        return EnergyBreakdown(
            client_id=profile.client_id,
            compute_j=comp,
            comm_j=comm,
            idle_j=idle,
            total_j=comp + comm + idle,
            uplink_bytes=int(uplink_bytes),
            downlink_bytes=int(downlink_bytes),
        )

    # ------------------------------------------------------------------ #
    # 轮级接口
    # ------------------------------------------------------------------ #
    def begin_round(self, *, local_epochs: int) -> None:
        """记录本轮客户端本地 epoch 数（能耗模型需要 ``E_local``）。"""
        self.local_epochs = int(local_epochs)

    def record(self, breakdowns: Sequence[EnergyBreakdown]) -> Dict[str, float]:
        """记录一轮的能耗明细，返回汇总字典。"""
        summary = {
            "compute_j": float(sum(b.compute_j for b in breakdowns)),
            "comm_j": float(sum(b.comm_j for b in breakdowns)),
            "idle_j": float(sum(b.idle_j for b in breakdowns)),
            "total_j": float(sum(b.total_j for b in breakdowns)),
            "n_participants": float(len(breakdowns)),
        }
        self.per_round.append({b.client_id: b for b in breakdowns})
        return summary

    def apply_to_batteries(
        self,
        profiles: Sequence[DeviceProfile],
        breakdowns: Sequence[EnergyBreakdown],
        *,
        recharge_j_per_round: float = 0.0,
    ) -> None:
        """从设备电量中扣除本轮能耗（可选回充），用于电量约束与公平性仿真。"""
        if not self.cfg.deplete_battery:
            return
        by_id = {b.client_id: b for b in breakdowns}
        for p in profiles:
            b = by_id.get(p.client_id)
            if b is not None:
                p.battery_j = max(0.0, p.battery_j - b.total_j)
            if recharge_j_per_round:
                p.battery_j = min(p.battery_init_j, p.battery_j + float(recharge_j_per_round))

    def total_energy_j(self) -> float:
        """累计总能耗（所有轮、所有参与设备）。"""
        return float(sum(b.total_j for rnd in self.per_round for b in rnd.values()))

    def mean_per_round(self) -> Dict[str, float]:
        """每轮平均能耗分解与参与设备数（对应论文表 6）。"""
        if not self.per_round:
            return {
                "compute_j": 0.0, "comm_j": 0.0, "idle_j": 0.0, "total_j": 0.0,
                "n_participants": 0.0,
            }
        n = len(self.per_round)
        return {
            "compute_j": float(sum(b.compute_j for r in self.per_round for b in r.values()) / n),
            "comm_j": float(sum(b.comm_j for r in self.per_round for b in r.values()) / n),
            "idle_j": float(sum(b.idle_j for r in self.per_round for b in r.values()) / n),
            "total_j": float(sum(b.total_j for r in self.per_round for b in r.values()) / n),
            "n_participants": float(sum(len(r) for r in self.per_round) / n),
        }


# --------------------------------------------------------------------------- #
# 与论文报告值的对照（只读，绝不调整任何参数）
# --------------------------------------------------------------------------- #
def compare_with_paper(
    *,
    measured_fedavg_j: float,
    measured_fedcare_j: float,
    cfg: EnergyConfig,
    n_clients: int = 0,
    n_selected: int = 0,
) -> Dict[str, float]:
    """把实测能耗与论文报告的锚点并列，供论文写作时自查。

    .. important::
       本函数**只读**：不修改 ``cfg``，也不影响后续任何计算。
       唯一用途是把「论文写的数」与「代码算出的数」摆在一起，
       方便决定论文里该改哪个数字。

    论文报告的锚点（5.2.1 / 表 2）：

    * FedAvg **245.7 J/轮**
    * FedCARE **95.6 J/轮**

    两者的比值（0.389）主要反映「50 台全员 vs 20 台选择」的设备数比
    以及压缩带来的通信量差异。

    .. warning::
       论文的这些数值是**投稿前的估算值**（见 ``ReadmeFirst.docx`` 第 1 条）。
       代码输出的实测值若与之不同，**应修改论文数字**，
       而不是反过来调参去凑——本项目**不对能耗模型做任何标定**。

    Returns
    -------
    dict
        含实测值、论文值、比值与相对偏差，可直接写入结果 JSON。
    """
    ref_avg = float(getattr(cfg, "reference_fedavg_j", 245.7))
    ref_care = float(getattr(cfg, "reference_fedcare_j", 95.6))

    def _rel(x: float, ref: float) -> float:
        if not np.isfinite(x) or ref == 0:
            return float("nan")
        return (x - ref) / ref

    return {
        "measured_fedavg_j": float(measured_fedavg_j),
        "measured_fedcare_j": float(measured_fedcare_j),
        "paper_fedavg_j": ref_avg,
        "paper_fedcare_j": ref_care,
        "measured_ratio": (
            float(measured_fedcare_j) / float(measured_fedavg_j)
            if measured_fedavg_j else float("nan")
        ),
        "paper_ratio": ref_care / ref_avg if ref_avg else float("nan"),
        "fedavg_rel_dev": _rel(float(measured_fedavg_j), ref_avg),
        "fedcare_rel_dev": _rel(float(measured_fedcare_j), ref_care),
        "n_clients": float(n_clients),
        "n_selected": float(n_selected),
        "note": (
            "模型不含任何标定参数；与论文报告值的差异应通过修改论文数字解决。"
        ),
    }
