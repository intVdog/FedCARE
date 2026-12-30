# -*- coding: utf-8 -*-
"""联邦服务器：轮次编排、客户端装配、聚合、评估与记账。

一轮的完整时序
--------------
1. **（可选）信道抖动**：``sim.channel_drift_std > 0`` 时更新各设备信道质量；
2. **构造候选集**：对每台监护仪计算剩余电量、本地数据量、本地类别分布，
   并按解析模型估算本轮学习能耗（用于能量预算约束）；
3. **客户端选择**：按 ``selection.strategy`` 选出 ``S^{(t)}``
   （FedCARE 为覆盖感知贪心；基线为随机选择）；
4. **广播全局模型**：计入下行字节（可选）；
5. **本地训练 + 压缩**：每台选中设备执行 ``E_local`` 轮 SGD，
   压缩模型更新并上传；
6. **解压聚合**：``w^{(t+1)} = w^{(t)} + Σ_i p_i · g̃_i``（``p_i`` 为聚合权重）；
7. **评估与记账**：在全局验证/测试集上计算指标，记录通信量与能耗，
   扣除设备电量并更新参与次数。

设计说明
--------
* 服务器不持有任何客户端原始数据，只持有分片引用（仿真需要）与全局模型；
* 所有随机性来自 ``seed_everything`` 的基准种子，逐轮/逐客户端派生，
  因此「同一 seed -> 同一结果」；
* 详细诊断（覆盖增量、压缩比例、预算是否受限、参与次数分布）
  逐轮记录到 :class:`RoundMetrics`，便于论文写作与自查。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import ExperimentConfig
from ..data.dataset import ClientShard, Dataset
from ..data.prepare import load_cached_partition, prepare_dataset, resolve_cache_dir, save_prepared
from ..evaluation.metrics import (
    ClassificationReport,
    evaluate_predictions,
    macro_f1_over_classes,
)
from ..models.mlp import MLP, ModelSpec, ParamDict, clone_params, init_params, lr_schedule
from ..utils.common import Timer, bytes_to_mb, get_logger
from ..utils.repro import child_seed, seed_everything
from .attack import describe, resolve_flip_target, resolve_target_class, select_malicious
from .client import ClientState, ClientUpdate, client_round, estimate_learn_energy
from .comm import CommAccountant, downlink_bytes_per_client
from .compression import AdaptiveCompressor, build_compressor
from .energy import (
    DeviceProfile,
    EnergyAccountant,
    build_device_profiles,
    channel_at,
    cycles_per_sample,
)
from .parallel import ClientWorkerPool, apply_state_patches
from .selection import ClientCandidate, select_clients

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 轮次记录
# --------------------------------------------------------------------------- #
@dataclass
class RoundMetrics:
    """一轮的全部指标与诊断信息。"""

    round_idx: int
    n_selected: int
    selected: List[int]
    train_loss: float
    #: 本轮**计划**选择的设备数 ``N_offered``（= 选择策略的目标台数）。
    #: ``n_selected - n_offered`` 即因电量不足出局且未补位的台数。
    n_offered: int = 0
    #: 本轮进入候选集的设备数（总台数 − 因随机退出 / 网络分区而不可达的台数）。
    n_available: int = 0
    #: 本轮因客户端随机退出（churn）或网络分区而**不可达**的台数。
    n_unavailable: int = 0
    #: 本轮是否处于网络分区窗口内（诊断用）。
    partition_active: bool = False
    #: 本轮**剩余电量大于 0** 的设备台数（“存活设备”，断电曲线用）。
    n_alive: int = 0
    #: 本轮**剩余电量足以完成本轮训练**的设备台数（与选择器的可行判定同口径）。
    n_feasible: int = 0
    #: 本轮被选中的**恶意客户端台数**（对抗实验诊断用）。
    #:
    #: 恶意集合按运行种子确定性抽样，实际每轮被选中的台数随选择策略波动；
    #: Krum 等鲁棒聚合的 ``f`` 需要覆盖该台数的保守上界，故逐轮记录以便复核。
    n_malicious_selected: int = 0
    val_accuracy: float = float("nan")
    val_macro_f1: float = float("nan")
    val_weighted_f1: float = float("nan")
    test_accuracy: float = float("nan")
    test_macro_f1: float = float("nan")
    rare_f1: float = float("nan")
    uplink_mb: float = 0.0
    uplink_true_mb: float = 0.0
    uplink_overhead_mb: float = 0.0
    downlink_mb: float = 0.0
    energy_j: float = 0.0
    compute_j: float = 0.0
    comm_energy_j: float = 0.0
    idle_j: float = 0.0
    compression_ratio: float = 1.0
    effective_rho: float = 1.0
    coverage_gain: float = 0.0
    budget_binding: bool = False
    fairness_applied: bool = False
    seconds: float = 0.0
    learning_rate: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """转为扁平字典（写入 CSV）。"""
        return {
            "round": float(self.round_idx),
            "n_selected": float(self.n_selected),
            "n_offered": float(self.n_offered),
            "n_available": float(self.n_available),
            "n_unavailable": float(self.n_unavailable),
            "partition_active": float(self.partition_active),
            "n_alive": float(self.n_alive),
            "n_feasible": float(self.n_feasible),
            "n_malicious_selected": float(self.n_malicious_selected),
            "train_loss": float(self.train_loss),
            "val_accuracy": float(self.val_accuracy),
            "val_macro_f1": float(self.val_macro_f1),
            "val_weighted_f1": float(self.val_weighted_f1),
            "test_accuracy": float(self.test_accuracy),
            "test_macro_f1": float(self.test_macro_f1),
            "rare_f1": float(self.rare_f1),
            "uplink_mb": float(self.uplink_mb),
            "uplink_true_mb": float(self.uplink_true_mb),
            "uplink_overhead_mb": float(self.uplink_overhead_mb),
            "downlink_mb": float(self.downlink_mb),
            "energy_j": float(self.energy_j),
            "compute_j": float(self.compute_j),
            "comm_energy_j": float(self.comm_energy_j),
            "idle_j": float(self.idle_j),
            "compression_ratio": float(self.compression_ratio),
            "effective_rho": float(self.effective_rho),
            "coverage_gain": float(self.coverage_gain),
            "budget_binding": float(self.budget_binding),
            "fairness_applied": float(self.fairness_applied),
            "seconds": float(self.seconds),
            "learning_rate": float(self.learning_rate),
        }


@dataclass
class TrainResult:
    """一次完整联邦训练的结果。"""

    method: str
    n_clients: int
    seed: int
    rounds: int
    per_round: List[RoundMetrics] = field(default_factory=list)
    test_report: Optional[ClassificationReport] = None
    val_report: Optional[ClassificationReport] = None
    total_seconds: float = 0.0
    seconds_per_round: float = 0.0
    participations: Optional[np.ndarray] = None
    final_energy: Dict[str, float] = field(default_factory=dict)
    comm_summary: Dict[str, float] = field(default_factory=dict)
    config: Dict[str, object] = field(default_factory=dict)

    # ---- 便于报告模块使用的聚合量 ------------------------------------- #
    def steady_state(self, last_k: int = 10) -> Dict[str, float]:
        """取最后 ``last_k`` 轮的均值作为「收敛后」指标（论文表格口径）。

        论文表 2 的说明为「100 轮平均」，但收敛后均值更能反映最终性能；
        本实现同时输出两种口径（见 :mod:`fedcare.reporting.tables`）。
        """
        if not self.per_round:
            return {}
        tail = self.per_round[-min(last_k, len(self.per_round)):]
        keys = ["val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1",
                "rare_f1", "uplink_mb", "energy_j", "compression_ratio"]
        out: Dict[str, float] = {}
        for k in keys:
            vals = np.array([getattr(r, k) for r in tail], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            out[k] = float(vals.mean()) if vals.size else float("nan")
        return out

    def mean_over_rounds(self) -> Dict[str, float]:
        """全部轮次均值（论文表 2 的「100 轮平均」口径）。"""
        if not self.per_round:
            return {}
        keys = ["val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1",
                "rare_f1", "uplink_mb", "energy_j", "compression_ratio"]
        return {
            k: float(np.nanmean([getattr(r, k) for r in self.per_round]))
            for k in keys
        }

    def rounds_to_reach(self, thresholds: Sequence[float], metric: str = "val_accuracy") -> Dict[str, Optional[int]]:
        """首次达到各目标准确率所需轮数（论文表 5 的收敛性指标）。

        返回 ``{阈值: 轮数 or None}``（``None`` 表示 100 轮内未达到）。
        """
        out: Dict[str, Optional[int]] = {}
        for th in thresholds:
            hit: Optional[int] = None
            for r in self.per_round:
                v = float(getattr(r, metric))
                if np.isfinite(v) and v >= float(th):
                    hit = int(r.round_idx)
                    break
            out[f"{float(th):.4f}"] = hit
        return out


# --------------------------------------------------------------------------- #
# 服务器
# --------------------------------------------------------------------------- #
class Server:
    """FedCARE 联邦训练服务器（同时支持所有对比方法）。"""

    def __init__(
        self,
        cfg: ExperimentConfig,
        *,
        method: str = "fedcare",
        shards: Sequence[ClientShard],
        val: Dataset,
        test: Dataset,
        class_names: Sequence[str],
        seed: int,
        meta: Optional[Dict[str, object]] = None,
        use_prox: bool = False,
        rare_classes: Sequence[str] = (),
    ) -> None:
        self.cfg = cfg
        self.method = str(method)
        self.seed = int(seed)
        self.use_prox = bool(use_prox)
        self.class_names = [str(c) for c in class_names]
        self.num_classes = len(self.class_names)
        self.val = val
        self.test = _subsample_for_eval(test, cfg.train.eval_max_samples, seed)
        self.meta = dict(meta or {})
        self.rare_classes = [str(c) for c in rare_classes]
        self.rng = seed_everything(self.seed)

        # ---- 模型 ---- #
        if shards:
            input_dim = int(shards[0].train.n_features)
        elif len(val):
            input_dim = int(val.n_features)
        else:
            raise ValueError("无法推断输入维度：客户端分片与验证集均为空")
        self.model_spec = ModelSpec.from_config(cfg.model, input_dim, self.num_classes)
        self.model = MLP(self.model_spec)
        self.global_params: ParamDict = init_params(self.model_spec, self.rng)
        # Polyak/EMA 权重平均（默认关闭）：仅用于评估，不参与训练与聚合。
        self.polyak_mode = str(getattr(cfg.train, "polyak_mode", "none") or "none").strip().lower()
        self._polyak_beta = float(getattr(cfg.train, "polyak_beta", 0.9))
        self._polyak_window = int(getattr(cfg.train, "polyak_window", 10))
        self.polyak_params: Optional[ParamDict] = None
        self._swa_history: List[ParamDict] = []
        if self.polyak_mode not in ("", "none", "off", "false"):
            logger.info(
                "Polyak 平均已启用: mode=%s, beta=%.2f, window=%d",
                self.polyak_mode, self._polyak_beta, self._polyak_window,
            )

        # ---- 设备与客户端 ---- #
        n_clients = len(shards)
        self.profiles: List[DeviceProfile] = build_device_profiles(
            cfg.sim, num_clients=n_clients, rng=self.rng
        )
        self.states: List[ClientState] = []
        for shard, profile in zip(shards, self.profiles):
            compressor = build_compressor(cfg.compression, self.model_spec, client_id=shard.client_id)
            self.states.append(
                ClientState(
                    client_id=shard.client_id,
                    profile=profile,
                    shard=shard,
                    compressor=compressor,
                    num_classes=self.num_classes,
                )
            )
        self.n_clients = len(self.states)

        # ---- 客户端动态性：网络分区期间不可达的设备集合（固定子集） ---- #
        # 分区集合只由 (运行种子, 比例, 总台数) 决定，与轮次无关；
        # 窗口内这批设备一律不可达，窗口结束后全部恢复。
        _part_frac = float(getattr(cfg.sim, "partition_fraction", 0.0) or 0.0)
        _member_idx = partition_members(self.n_clients, _part_frac, self.seed)
        self.partition_ids = {
            int(self.states[i].client_id) for i in _member_idx if i < len(self.states)
        }
        if self.partition_ids:
            _start = int(getattr(cfg.sim, "partition_start_round", -1))
            _len = int(getattr(cfg.sim, "partition_rounds", 0))
            logger.info(
                "网络分区设定: 0-based 轮次 [%d, %d)，%d/%d 台设备不可达",
                _start, _start + _len, len(self.partition_ids), self.n_clients,
            )

        # ---- 对抗攻击：恶意客户端集合与攻击目标 ---- #
        # 恶意集合按运行种子确定性抽样，保证同配置可复现；
        # 攻击行为本身（放大上报计数、翻转标签）分别在
        # ``ClientState.reported_class_counts`` 与 ``client_round`` 中生效。
        self.malicious_ids = set(
            select_malicious(
                num_clients=self.n_clients,
                seed=self.seed,
                fraction=float(cfg.attack.malicious_fraction),
            )
        )
        for state in self.states:
            state.malicious = state.client_id in self.malicious_ids
        total_counts = np.sum(
            [np.asarray(s.class_counts, dtype=np.float64) for s in self.states], axis=0
        ) if self.states else np.zeros(self.num_classes)
        self.attack_target = resolve_target_class(
            self.class_names, total_counts, str(cfg.attack.target_class)
        )
        self.flip_target = resolve_flip_target(
            self.class_names, total_counts, self.attack_target, str(cfg.attack.flip_to)
        )
        if self.malicious_ids:
            logger.info(
                "对抗设定: %d/%d 台恶意客户端，目标类=%s，膨胀×%.1f，标签翻转 %.0f%% -> %s",
                len(self.malicious_ids), self.n_clients,
                self.class_names[self.attack_target],
                float(cfg.attack.inflation_factor),
                100.0 * float(cfg.attack.label_flip_fraction),
                self.class_names[self.flip_target],
            )
        self.attack_summary = describe(
            cfg.attack,
            target_name=self.class_names[self.attack_target],
            flip_name=self.class_names[self.flip_target],
            n_malicious=len(self.malicious_ids),
        )

        # ---- 记账 ---- #
        self.cycles = cycles_per_sample(self.model_spec, cfg.energy)
        self.energy_accountant = EnergyAccountant(cfg.energy, cfg.sim, cycles=self.cycles)
        self.comm_accountant = CommAccountant(cfg.comm)
        self.downlink_bytes = (
            downlink_bytes_per_client(self.model_spec, cfg.comm) if cfg.comm.count_downlink else 0
        )
        # ---- 客户端并行（懒创建，仅在 cfg.train.parallel_clients > 0 时启用） ---- #
        self._pool = None
        #: 并行路径下 worker 上报的误差反馈残差字节数（诊断/等价性验收）。
        self.worker_error_feedback_bytes = 0

        # ---- 基线选择器的跨轮状态与时间模型 ---- #
        #: Oort 的探索比例 / pacer 时长阈值 / 效用历史（原文为有状态选择器）。
        self.baseline_state: Dict[str, float] = {}
        #: 未压缩模型载荷字节数，供 FedCS 计算上下行传输时间（D_m）。
        self.dense_model_bytes = int(
            sum(int(np.asarray(v).size) for v in self.global_params.values()) * 4
        )

        # ---- 能耗模型：纯解析，不做任何标定 / 拟合 ---- #
        # 三项都直接由论文公式与器件物理参数算出，因此「代码输出 = 按论文公式算出的值」。
        # 与论文报告值的差异留到 compare_with_paper() 里并列展示，
        # 由使用者决定改论文数字还是调物理参数——代码不会为了凑数字而调参。
        self.energy_model = {
            "kappa": float(cfg.energy.kappa),
            "kappa_note": "GHz 口径；等价于论文的 1e-28（Hz 口径）",
            "cycles_per_sample": float(self.cycles),
            "local_epochs": int(cfg.train.local_epochs),
            "p_tx_w": float(cfg.energy.p_tx),
            "p_rx_w": float(cfg.energy.p_rx),
            "static_power_w": float(getattr(cfg.energy, "static_power_w", 0.0)),
            "reference_fedavg_j": float(getattr(cfg.energy, "reference_fedavg_j", 57.62)),
            "reference_fedcare_j": float(getattr(cfg.energy, "reference_fedcare_j", 20.99)),
            "note": "解析模型，无标定参数；reference_* 仅供对照，不影响任何计算",
        }
        logger.info(
            "能耗模型（解析，无标定）: κ=%.3e, C=%.0f 周期/样本, "
            "E_local=%d, P_tx=%.2f W, P_rx=%.2f W, P_static=%.3f W",
            cfg.energy.kappa, self.cycles, int(cfg.train.local_epochs),
            cfg.energy.p_tx, cfg.energy.p_rx,
            float(getattr(cfg.energy, "static_power_w", 0.0)),
        )

        # ---- 期望上行字节（供能量预算估算） ---- #
        self.expected_uplink_bytes: Dict[int, float] = self._estimate_expected_uplink()

        logger.info(
            "服务器就绪: 方法=%s, N=%d, 模型=%s (%d 参数, %.2f KB/更新), 类别=%s",
            self.method, self.n_clients,
            list(self.model_spec.hidden_dims) + [self.num_classes],
            self.model_spec.total_params(),
            self.model_spec.total_params() * 4 / 1000.0,
            self.class_names,
        )
        if self.rare_classes:
            logger.info("稀有类（消融指标）: %s", self.rare_classes)

    # ------------------------------------------------------------------ #
    # 初始化辅助
    # ------------------------------------------------------------------ #
    def _estimate_expected_uplink(self) -> Dict[int, float]:
        """估算各客户端压缩后的上行字节数（用随机更新的压缩结果近似）。

        选择模块需要「本轮预计学习能耗」来施加能量预算约束，
        而真实字节数依赖尚未产生的模型更新。这里用一次
        :meth:`AdaptiveCompressor.compress` 作用于随机更新所得的传输量作为期望值，
        仅在初始化时计算一次（开销 < 10 ms），比每轮重复更高效且足够准确。
        """
        from ..models.mlp import zeros_like_params

        dummy = zeros_like_params(self.global_params)
        for k, v in dummy.items():
            dummy[k] = self.rng.standard_normal(v.shape).astype(np.float32)
        out: Dict[int, float] = {}
        for state in self.states:
            update = state.compressor.compress(
                dummy,
                channel_dbm=channel_at(state.profile, seed=self.seed, round_idx=0, sim=self.cfg.sim),
                energy_ratio=float(state.profile.energy_ratio), round_idx=0,
            )
            out[state.client_id] = float(update.model_bytes)
            state.compressor.reset()  # 清空误差反馈，避免污染正式训练
        return out

    # ------------------------------------------------------------------ #
    # 候选集构造
    # ------------------------------------------------------------------ #
    def _ensure_pool(self) -> None:
        """按需创建客户端并行进程池（``train.parallel_clients <= 0`` 时不创建）。

        进程池在整个 ``run()`` 期间常驻：Windows 用 spawn 建池约需 0.5~0.7 s，
        若每轮重建会把并行收益全部吃掉。
        """
        n_workers = int(getattr(self.cfg.train, "parallel_clients", 0) or 0)
        if n_workers <= 0 or self._pool is not None:
            return
        if self.n_clients <= 1:
            logger.warning("客户端数 %d <= 1，跳过并行（无收益）", self.n_clients)
            return
        self._pool = ClientWorkerPool(
            states=self.states,
            model=self.model,
            model_spec=self.model_spec,
            cfg=self.cfg,
            seed=self.seed,
            cycles=self.cycles,
            use_prox=self.use_prox,
            n_workers=n_workers,
        )

    def close_pool(self) -> None:
        """关闭并行进程池（幂等；未启用时为空操作）。"""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> "Server":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close_pool()

    # ------------------------------------------------------------------ #
    def _effective_n_select(self) -> int:
        """本轮实际选择的设备数 ``N_sel``。

        论文表 2 报告 FedAvg 每轮上行 13.80 MB = 50 × 0.276 MB，
        即 **FedAvg 是全员参与**（与论文正文「所有方法每轮 20 台」的描述不一致）。
        :class:`~fedcare.federated.methods.MethodSpec` 通过
        ``train.full_participation=True`` 为 FedAvg / FedProx 打开全员参与，
        以便复现论文表 2 的通信量与能耗数值；
        置 ``False`` 则严格按正文执行（所有方法每轮 ``clients_per_round`` 台）。

        注意：能量预算仍会生效——若全员参与的能耗超过 ``B_energy``，
        实际参与数会被预算截断（日志中 ``budget_binding=True``）。
        """
        if bool(getattr(self.cfg.train, "full_participation", False)):
            return int(self.n_clients)
        return int(min(self.cfg.train.clients_per_round, self.n_clients))

    def _reported_counts(self) -> Dict[int, np.ndarray]:
        """服务器本轮看到的类别计数（含恶意客户端的上报膨胀）。

        支持两种覆盖度核验，用于对抗「覆盖膨胀攻击」：

        * ``class_sum_cap``（默认推荐）：逐客户端把上报的类别计数按比例缩放，
          使其总和不超过该设备**自报的训练样本数** ``|D_i|``。膨胀一类必然挤压
          其余类，若膨胀后的总和超过 ``|D_i|``，则该上报在逻辑上不自洽，按比例
          压回。这一约束不需要核验原始数据，且不受"多台设备同时膨胀"影响。
        * ``median_clip``：逐类取跨客户端中位数并按倍数截断。实现简单，但多台
          设备协同膨胀时中位数本身会被推高，防御效果有限。
        """
        counts = {
            s.client_id: s.reported_class_counts(
                inflation_factor=float(self.cfg.attack.inflation_factor),
                target=int(self.attack_target),
            )
            for s in self.states
        }
        mode = str(getattr(self.cfg.selection, "coverage_calibration", "none")).lower()
        if mode == "none" or len(counts) < 3:
            return counts
        totals = {s.client_id: int(max(s.n_samples, 1)) for s in self.states}

        if mode == "class_sum_cap":
            out: Dict[int, np.ndarray] = {}
            for cid, row in counts.items():
                arr = _pad_counts(row, self.num_classes)
                s = float(arr.sum())
                cap = float(totals[cid])
                if s > cap > 0:
                    arr = arr * (cap / s)
                out[cid] = arr
            return out
        if mode == "median_clip":
            # 各客户端的 bincount 长度可能不一致（某台设备恰好缺最后一个类别），
            # 统一补齐到 ``C`` 再取逐类中位数。
            mat = np.vstack([_pad_counts(v, self.num_classes) for v in counts.values()])
            med = np.median(mat, axis=0)
            cap = float(getattr(self.cfg.selection, "coverage_clip_multiplier", 3.0)) * med
            out = {}
            for cid, row in counts.items():
                capped = _pad_counts(row, self.num_classes)
                over = capped > cap
                capped[over] = cap[over]
                out[cid] = capped
            return out
        raise ValueError(f"未知的覆盖度核验方式: {mode}")

    def _available_states(
        self, round_idx: int
    ) -> Tuple[List[ClientState], int, bool]:
        """返回本轮**可达**的客户端状态、不可达台数、以及分区是否处于激活窗口。

        两类不可达：网络分区（窗口内固定的设备子集）与随机退出（逐轮
        ``Bernoulli(churn_rate)``）。两者都只是「不进入候选集」——不扣电量、
        不增加参与次数，也不改变设备自身的任何状态，因此故障退去后设备可
        立即无代价回流。
        """
        active = partition_active(
            int(round_idx),
            start_round=int(getattr(self.cfg.sim, "partition_start_round", -1)),
            n_rounds=int(getattr(self.cfg.sim, "partition_rounds", 0)),
        )
        rate = float(getattr(self.cfg.sim, "churn_rate", 0.0) or 0.0)
        available: List[ClientState] = []
        n_down = 0
        for state in self.states:
            cid = int(state.client_id)
            down = bool(active and cid in self.partition_ids) or churn_offline(
                int(round_idx), cid, rate=rate, seed=self.seed
            )
            if down:
                n_down += 1
            else:
                available.append(state)
        if n_down:
            logger.debug(
                "[round %d] 客户端动态性: %d/%d 台不可达（分区激活=%s, churn=%.0f%%）",
                int(round_idx), n_down, self.n_clients, bool(active), 100.0 * rate,
            )
        return available, n_down, bool(active)

    def _build_candidates(
        self, round_idx: int, states: Optional[Sequence[ClientState]] = None
    ) -> List[ClientCandidate]:
        """构造本轮候选集（含能耗估算与参与次数）。

        ``channel_dbm`` 取**本轮有效信道**（:func:`channel_at` 纯函数），
        与客户端在 ``client_round`` 里算出的值必然相同。
        类别计数用 :meth:`_reported_counts` 的结果，即服务器**所见的**上报值。

        ``states`` 为本轮可达的客户端子集（默认全体）；随机退出与网络分区
        不可达的设备在构造候选集之前就已被剔除。
        """
        reported = self._reported_counts()
        candidates: List[ClientCandidate] = []
        pool = list(self.states if states is None else states)
        for state in pool:
            est = estimate_learn_energy(
                state,
                energy_cfg=self.cfg.energy,
                cycles=self.cycles,
                local_epochs=int(self.cfg.train.local_epochs),
                expected_uplink_bytes=self.expected_uplink_bytes.get(state.client_id, 0.0),
                downlink_bytes=float(self.downlink_bytes),
            )
            candidates.append(
                ClientCandidate(
                    client_id=state.client_id,
                    class_counts=reported[state.client_id],
                    energy_j=float(state.battery_j),
                    energy_ratio=float(state.energy_ratio),
                    n_samples=int(state.n_samples),
                    uplink_mbps=float(state.profile.uplink_mbps),
                    channel_dbm=channel_at(
                        state.profile, seed=self.seed, round_idx=int(round_idx), sim=self.cfg.sim
                    ),
                    est_learn_energy_j=float(est),
                    participations=int(state.participations),
                    last_loss=float(state.local_loss),
                    last_round=int(state.last_round),
                    est_train_seconds=float(self._expected_train_seconds(state)),
                )
            )
        return candidates

    def _expected_train_seconds(self, state: ClientState) -> float:
        """本轮预计训练时长（秒），供 Oort 的系统效用使用。

        以「样本数 × 本地 epoch 数 ÷ (频率 × 每样本周期数)」估算，
        与能耗模型共用 ``cycles``，不做额外标定。
        """
        freq_hz = max(float(state.profile.freq_ghz), 1e-9) * 1e9
        work = float(self.cycles) * float(self.cfg.train.local_epochs) * float(state.n_samples)
        return float(work / freq_hz)

    def _label_flip_payload(self) -> Optional[Tuple[int, int, float]]:
        """本轮标签翻转设定 ``(target, flip_to, fraction)``；无攻击时返回 ``None``。"""
        frac = float(getattr(self.cfg.attack, "label_flip_fraction", 0.0))
        if not self.malicious_ids or frac <= 0.0:
            return None
        return (int(self.attack_target), int(self.flip_target), frac)

    # ------------------------------------------------------------------ #
    # 单轮
    # ------------------------------------------------------------------ #
    def run_round(self, round_idx: int, *, total_rounds: Optional[int] = None) -> RoundMetrics:
        """执行一轮联邦训练并返回该轮指标。

        Parameters
        ----------
        round_idx:
            当前轮次（0-based）。
        total_rounds:
            本轮所属训练的总轮数（用于判断是否为最后一轮）。
            ``None`` 时使用 ``cfg.train.rounds``。
        """
        timer = Timer()
        cfg = self.cfg
        n_rounds = int(total_rounds if total_rounds is not None else cfg.train.rounds)
        # 幂等：run() 已经建过就复用；逐轮手动调用 run_round 时也能启用并行。
        self._ensure_pool()

        # 1) 客户端动态性：先剔除本轮不可达设备（网络分区 / 随机退出）
        available_states, n_unavailable, partition_on = self._available_states(int(round_idx))
        if not available_states:
            raise RuntimeError(
                "[round %d] 全部 %d 台设备均不可达（网络分区 / 随机退出），无法继续训练。"
                "请检查 sim.partition_fraction 与 sim.churn_rate 的取值。"
                % (int(round_idx), self.n_clients)
            )

        # 2) 选择客户端
        candidates = self._build_candidates(int(round_idx), states=available_states)
        n_select = self._effective_n_select()
        diag = select_clients(
            candidates,
            cfg=cfg.selection,
            num_classes=self.num_classes,
            n_select=n_select,
            energy_budget_j=float(cfg.energy.energy_budget_per_round),
            min_clients=int(cfg.train.min_clients_per_round),
            round_idx=int(round_idx),
            rng=self.rng,
            baseline_state=self.baseline_state,
            payload_bytes=self.dense_model_bytes,
        )
        selected_ids = list(diag.selected)
        # 选中之后才发现电量不足以完成本轮：设备已关机，无响应。
        # 该名额当轮作废、不补位——这正是“选择时不知道电量”的策略要付的代价。
        _feasible = {int(c.client_id) for c in candidates if c.feasible}
        _dropped = [i for i in selected_ids if int(i) not in _feasible]
        if _dropped:
            logger.info(
                "[round %d] 选中后发现 %d 台已不可用（%s），名额作废且不补位。",
                int(round_idx), len(_dropped), sorted(int(x) for x in _dropped)[:8],
            )
        selected_ids = [i for i in selected_ids if int(i) in _feasible]
        # 本轮被选中的恶意台数：供 Krum 的 f 取值复核（f 是保守上界而非期望值）。
        n_malicious_selected = sum(1 for cid in selected_ids if int(cid) in self.malicious_ids)
        if not selected_ids:
            # 整轮无人可用：选择已经发生、无法回退，只能记为无参与轮。
            # 全局模型保持不变，继续下一轮（供电恢复后仍可回升）。
            logger.warning(
                "[round %d] 本轮选中的设备全部已不可用，记为无参与轮（模型不更新）。",
                int(round_idx),
            )
            lr_now = lr_schedule(
                round_idx, base_lr=float(cfg.train.lr),
                warmup_rounds=int(cfg.train.warmup_rounds),
                cosine_end_round=int(cfg.train.cosine_end_round),
                min_lr=float(cfg.train.lr_min), total_rounds=n_rounds,
            )
            do_eval = bool(cfg.train.eval_every) and (
                (round_idx % int(cfg.train.eval_every) == 0) or round_idx == n_rounds - 1
            )
            val_report = self.evaluate(self.val) if (do_eval and len(self.val)) else None
            return RoundMetrics(
                round_idx=int(round_idx),
                n_selected=0,
                n_offered=int(diag.n_offered),
                n_available=len(available_states),
                n_unavailable=int(n_unavailable),
                partition_active=bool(partition_on),
                n_alive=int(sum(1 for s in self.states if float(s.battery_j) > 0.0)),
                n_feasible=int(diag.n_feasible),
                n_malicious_selected=0,
                selected=[],
                train_loss=float("nan"),
                val_accuracy=val_report.accuracy if val_report else float("nan"),
                val_macro_f1=val_report.macro_f1 if val_report else float("nan"),
                val_weighted_f1=val_report.weighted_f1 if val_report else float("nan"),
                uplink_mb=0.0, uplink_true_mb=0.0, uplink_overhead_mb=0.0, downlink_mb=0.0,
                energy_j=0.0, compute_j=0.0, comm_energy_j=0.0, idle_j=0.0,
                compression_ratio=1.0, effective_rho=1.0,
                coverage_gain=float(diag.coverage_gain()),
                budget_binding=bool(diag.budget_binding),
                fairness_applied=bool(diag.fairness_applied),
                seconds=timer.stop(),
                learning_rate=float(lr_now),
            )
        if diag.shortfall() > 0:
            logger.warning(
                "[round %d] 设备枯竭：计划 %d 台，实际 %d 台（%d 台电量不足出局，不补位）；"
                "本轮可行设备 %d/%d 台。",
                int(round_idx), int(diag.n_offered), len(selected_ids),
                diag.shortfall(), int(diag.n_feasible), len(candidates),
            )

        # 3) 本地训练 + 压缩
        self.energy_accountant.begin_round(local_epochs=int(cfg.train.local_epochs))
        rnd_comm = self.comm_accountant.begin_round(round_idx)
        updates: List[ClientUpdate] = []
        by_id = {s.client_id: s for s in self.states}
        label_flip = self._label_flip_payload()
        if self._pool is not None:
            # 并行路径：客户端固定绑定到 worker，跨轮状态留在 worker 内；
            # 服务器据此写回自留副本，保证端到端与串行路径等价。
            # worker 手里是建池那一刻的 profile 副本；电量由服务器每轮扣减，
            # 必须随本轮一起下发，否则 use_energy_adaptation 时并行与串行不一致。
            batteries = {cid: float(by_id[cid].battery_j) for cid in selected_ids}
            updates, patches = self._pool.run_round(
                round_idx=int(round_idx),
                selected_ids=selected_ids,
                global_params=self.global_params,
                downlink_bytes=int(self.downlink_bytes),
                batteries=batteries,
                label_flip=label_flip,
            )
            apply_state_patches(self.states, patches)
            # 诊断：worker 侧误差反馈残差总量（串行时等价于
            # sum(s.compressor.state_bytes() for s in self.states)）。
            # 并行时服务器自留副本的 compressor 不参与计算，故必须由 worker 上报。
            self.worker_error_feedback_bytes = int(self._pool.last_error_feedback_bytes)
            for upd in updates:
                record = self.comm_accountant.add_client(
                    rnd_comm, client_id=upd.client_id, scheme=self.method,
                    update=upd.compressed, ref=self.global_params,
                )
                upd.comm = record
        else:
            for cid in selected_ids:
                state = by_id[cid]
                upd = client_round(
                    state=state,
                    model=self.model,
                    global_params=self.global_params,
                    model_spec=self.model_spec,
                    round_idx=int(round_idx),
                    local_epochs=int(cfg.train.local_epochs),
                    train_cfg=cfg.train,
                    compression_cfg=cfg.compression,
                    energy_cfg=cfg.energy,
                    sim_cfg=cfg.sim,
                    energy_accountant=self.energy_accountant,
                    base_seed=self.seed,
                    downlink_bytes=int(self.downlink_bytes),
                    use_prox=self.use_prox,
                    label_flip=label_flip,
                )
                record = self.comm_accountant.add_client(
                    rnd_comm, client_id=cid, scheme=self.method,
                    update=upd.compressed, ref=self.global_params,
                )
                upd.comm = record
                updates.append(upd)

        # 4) 聚合
        self._aggregate(updates)
        self._update_polyak()

        # 5) 信任分更新（仅在选择启用信任项时有意义，但成本极低，始终维护）

        # 6) 记账（能耗 -> 电量；通信量 -> 累计）
        breakdowns = [u.energy for u in updates]
        energy_summary = self.energy_accountant.record(breakdowns)
        self.energy_accountant.apply_to_batteries(
            self.profiles, breakdowns,
            recharge_j_per_round=self._recharge_for_round(int(round_idx)),
        )

        # 7) 评估
        lr_now = lr_schedule(
            round_idx, base_lr=float(cfg.train.lr),
            warmup_rounds=int(cfg.train.warmup_rounds),
            cosine_end_round=int(cfg.train.cosine_end_round),
            min_lr=float(cfg.train.lr_min), total_rounds=n_rounds,
        )
        do_eval = bool(cfg.train.eval_every) and (
            (round_idx % int(cfg.train.eval_every) == 0) or round_idx == n_rounds - 1
        )
        val_report = self.evaluate(self.val) if (do_eval and len(self.val)) else None

        train_loss = float(np.nanmean([u.loss for u in updates]))
        rho_values = [u.diagnostics.get("effective_rho", 1.0) for u in updates]
        ratio_values = [u.compressed.compression_ratio for u in updates]

        return RoundMetrics(
            round_idx=int(round_idx),
            n_selected=len(updates),
            n_offered=int(diag.n_offered),
            n_available=len(available_states),
            n_unavailable=int(n_unavailable),
            partition_active=bool(partition_on),
            n_alive=int(sum(1 for s in self.states if float(s.battery_j) > 0.0)),
            n_feasible=int(diag.n_feasible),
            n_malicious_selected=int(n_malicious_selected),
            selected=list(selected_ids),
            train_loss=train_loss,
            val_accuracy=val_report.accuracy if val_report else float("nan"),
            val_macro_f1=val_report.macro_f1 if val_report else float("nan"),
            val_weighted_f1=val_report.weighted_f1 if val_report else float("nan"),
            uplink_mb=bytes_to_mb(rnd_comm.paper_uplink_bytes),
            uplink_true_mb=bytes_to_mb(rnd_comm.true_uplink_bytes),
            uplink_overhead_mb=bytes_to_mb(rnd_comm.overhead_bytes),
            downlink_mb=bytes_to_mb(rnd_comm.downlink_bytes),
            energy_j=energy_summary["total_j"],
            compute_j=energy_summary["compute_j"],
            comm_energy_j=energy_summary["comm_j"],
            idle_j=energy_summary["idle_j"],
            compression_ratio=float(np.mean(ratio_values)) if ratio_values else 1.0,
            effective_rho=float(np.mean(rho_values)) if rho_values else 1.0,
            coverage_gain=float(diag.coverage_gain()),
            budget_binding=bool(diag.budget_binding),
            fairness_applied=bool(diag.fairness_applied),
            seconds=timer.stop(),
            learning_rate=float(lr_now),
        )

    # ------------------------------------------------------------------ #
    # 信任分与恢复回充
    # ------------------------------------------------------------------ #

    def _recharge_for_round(self, round_idx: int) -> float:
        """本轮的回充电量。

        ``robust.recharge_start_round`` 为空时沿用 ``sim.battery_recharge_j_per_round``
        常数（断电场景默认 0）；给出起始轮次后，只有该轮及以后才按
        ``robust.recharge_j_per_round`` 回充，用于「第 N 轮恢复市电」的韧性实验。
        """
        base = float(self.cfg.sim.battery_recharge_j_per_round)
        start = getattr(self.cfg.robust, "recharge_start_round", None)
        amount = float(getattr(self.cfg.robust, "recharge_j_per_round", 0.0))
        if start is None or amount <= 0.0:
            return base
        return amount if int(round_idx) >= int(start) else base

    # ------------------------------------------------------------------ #
    # 聚合
    # ------------------------------------------------------------------ #
    def _aggregate(self, updates: Sequence[ClientUpdate]) -> None:
        """按配置的聚合权重把客户端更新合并进全局模型。

        ``w^{(t+1)} = w^{(t)} + Σ_i p_i · g̃_i``，其中 ``g̃_i`` 为**服务器端解压**
        得到的更新估计，与论文「服务器聚合压缩更新」的流程一致。

        ``train.aggregation`` 还支持三种鲁棒聚合，用于对抗实验：

        * ``median``：逐坐标取中位数，对少数恶意更新不敏感；
        * ``trimmed_mean``：逐坐标去掉最大与最小的 ``trim_ratio`` 比例后取均值；
        * ``krum``：Multi-Krum——先按「与其余更新距离平方和」筛掉
          ``n_byzantine + 2`` 个最可疑更新，再对保留更新等权平均
          （实现见 :func:`krum_select_indices`）。

        这三种模式与压缩器的通信量无关——服务器先解压再聚合，客户端上传的
        仍是压缩更新，因此通信节省不受影响。
        """
        if not updates:
            return
        mode = str(self.cfg.train.aggregation).lower()
        if mode in ("median", "trimmed_mean", "krum"):
            self._aggregate_robust(updates, mode=mode)
            return
        if mode == "sample":
            weights = np.array([u.n_samples for u in updates], dtype=np.float64)
        elif mode == "uniform":
            weights = np.ones(len(updates), dtype=np.float64)
        else:
            raise ValueError(f"未知的聚合方式: {self.cfg.train.aggregation}")
        weights = weights / max(weights.sum(), 1e-12)

        acc: Dict[str, np.ndarray] = {}
        for upd, w in zip(updates, weights):
            dense = AdaptiveCompressor.decompress(upd.compressed, self.global_params)
            for name, value in dense.items():
                term = np.float32(w) * value.astype(np.float32)
                acc[name] = term if name not in acc else (acc[name] + term)

        for name in self.global_params:
            if name in acc:
                self.global_params[name] = (
                    self.global_params[name] + acc[name]
                ).astype(np.float32, copy=False)

    def _aggregate_robust(self, updates: Sequence[ClientUpdate], *, mode: str) -> None:
        """鲁棒聚合（``median`` / ``trimmed_mean`` / ``krum``）。

        ``median`` 与 ``trimmed_mean`` 是**逐坐标**的：服务器先把每个客户端的
        压缩更新解压成完整张量，再沿客户端维度做逐坐标中位数或截尾均值。
        ``krum`` 则是**逐更新**的：先在完整参数空间中计算两两距离、筛掉最
        可疑的更新，再对保留更新等权平均。

        客户端上传的仍是压缩更新，因此**通信量不受影响**；
        代价是服务器侧要承担解压与排序 / 距离计算开销。
        """
        if len(updates) < 3:
            # 样本太少时鲁棒聚合没有意义，退回等权平均
            dense_list = [
                AdaptiveCompressor.decompress(u.compressed, self.global_params) for u in updates
            ]
            for name in self.global_params:
                stack = np.stack([np.asarray(d[name], dtype=np.float64) for d in dense_list])
                self.global_params[name] = (
                    self.global_params[name] + stack.mean(axis=0)
                ).astype(np.float32, copy=False)
            return

        dense_list = [
            AdaptiveCompressor.decompress(u.compressed, self.global_params) for u in updates
        ]

        # ---- Multi-Krum：按更新间距离筛选后等权平均 ---- #
        if mode == "krum":
            f = int(getattr(self.cfg.train, "n_byzantine", 0) or 0)
            vectors = [_flatten_dense(d) for d in dense_list]
            keep = krum_select_indices(vectors, f)
            logger.debug(
                "[round] Krum 聚合: %d/%d 个更新入选（f=%d）", len(keep), len(dense_list), f
            )
            for name in self.global_params:
                agg = np.mean(
                    [np.asarray(dense_list[i][name], dtype=np.float64) for i in keep],
                    axis=0,
                )
                self.global_params[name] = (
                    self.global_params[name] + agg
                ).astype(np.float32, copy=False)
            return

        trim = float(getattr(self.cfg.train, "trim_ratio", 0.1)) if mode == "trimmed_mean" else 0.0
        n = len(dense_list)
        k = int(np.floor(trim * n)) if trim > 0 else 0
        for name in self.global_params:
            stack = np.stack([np.asarray(d[name], dtype=np.float64) for d in dense_list])
            if mode == "median":
                agg = np.median(stack, axis=0)
            else:
                ordered = np.sort(stack, axis=0)
                agg = ordered[k: n - k].mean(axis=0) if n - 2 * k > 0 else ordered.mean(axis=0)
            self.global_params[name] = (
                self.global_params[name] + agg
            ).astype(np.float32, copy=False)

    # ------------------------------------------------------------------ #
    # Polyak / EMA 权重平均
    # ------------------------------------------------------------------ #
    def _update_polyak(self) -> None:
        """按配置更新评估用的平均权重；训练与聚合仍使用普通全局模型。

        * ``ema``：``p ← β·p + (1-β)·w``，首轮初始化为当前全局权重；
        * ``swa``：对最近 ``polyak_window`` 轮全局权重取算术平均。

        平均权重只用于评估，因此不增加任何通信量或计算能耗。
        """
        mode = self.polyak_mode
        if mode in ("", "none", "off", "false"):
            return
        if mode == "ema":
            beta = float(np.clip(self._polyak_beta, 0.0, 0.999))
            if self.polyak_params is None:
                self.polyak_params = clone_params(self.global_params)
            else:
                for k, v in self.global_params.items():
                    self.polyak_params[k] = np.ascontiguousarray(
                        beta * self.polyak_params[k] + (1.0 - beta) * v, dtype=np.float32
                    )
            return
        if mode == "swa":
            self._swa_history.append(clone_params(self.global_params))
            window = max(1, int(self._polyak_window))
            if len(self._swa_history) > window:
                self._swa_history.pop(0)
            acc = clone_params(self._swa_history[0])
            for p in self._swa_history[1:]:
                for k in acc:
                    acc[k] = acc[k] + p[k]
            n = float(len(self._swa_history))
            for k in acc:
                acc[k] = np.ascontiguousarray(acc[k] / n, dtype=np.float32)
            self.polyak_params = acc
            return
        raise ValueError(f"未知 polyak_mode: {mode!r}")

    # ------------------------------------------------------------------ #
    # 评估
    # ------------------------------------------------------------------ #
    def evaluate(self, dataset: Dataset, *, keep_confusion: bool = False) -> ClassificationReport:
        """在给定数据集上评估当前全局模型。"""
        if len(dataset) == 0:
            return ClassificationReport(
                accuracy=float("nan"), macro_f1=float("nan"), weighted_f1=float("nan"),
                loss=float("nan"), num_samples=0,
            )
        params = self.polyak_params if self.polyak_params is not None else self.global_params
        pred = self.model.predict(params, dataset.X)
        loss = self.model.evaluate_loss(params, dataset.X, dataset.y)
        return evaluate_predictions(
            dataset.y, pred, class_names=self.class_names, loss=loss, keep_confusion=keep_confusion
        )

    def rare_f1(self, report: ClassificationReport) -> float:
        """稀有类宏 F1（未配置稀有类时返回全部类别的宏 F1）。"""
        if not self.rare_classes:
            return float(report.macro_f1)
        return macro_f1_over_classes(report, self.rare_classes)

    # ------------------------------------------------------------------ #
    # 完整训练
    # ------------------------------------------------------------------ #
    def run(self, *, rounds: Optional[int] = None, log_every: int = 1) -> TrainResult:
        """执行完整联邦训练，返回 :class:`TrainResult`。"""
        n_rounds = int(rounds if rounds is not None else self.cfg.train.rounds)
        cfg = self.cfg
        result = TrainResult(
            method=self.method, n_clients=self.n_clients, seed=self.seed,
            rounds=n_rounds, config=cfg.to_json_dict(),
        )
        t0 = time.perf_counter()
        self._ensure_pool()
        try:
            for r in range(n_rounds):
                metrics = self.run_round(r, total_rounds=n_rounds)
                # 每轮在测试集上评估代价较高：默认只在最后一轮评估，
                # 若需要收敛曲线上的测试准确率，可把 test_eval_every 设为 >0
                if len(self.test) and _should_eval_test(r, n_rounds, cfg):
                    rep = self.evaluate(self.test)
                    metrics.test_accuracy = float(rep.accuracy)
                    metrics.test_macro_f1 = float(rep.macro_f1)
                    metrics.rare_f1 = self.rare_f1(rep)
                result.per_round.append(metrics)
                if log_every and (r % int(log_every) == 0 or r == n_rounds - 1):
                    logger.info(
                        "[%s|N=%d|seed=%d] 轮 %3d/%d | 选择 %2d 台 | 验证acc %.4f | "
                        "上行 %.3f MB | 能耗 %.1f J | 压缩率 %.4f",
                        self.method, self.n_clients, self.seed, r + 1, n_rounds,
                        metrics.n_selected, metrics.val_accuracy, metrics.uplink_mb,
                        metrics.energy_j, metrics.compression_ratio,
                    )
        finally:
            self.close_pool()

        result.total_seconds = time.perf_counter() - t0
        result.seconds_per_round = result.total_seconds / max(n_rounds, 1)
        result.participations = np.array([s.participations for s in self.states], dtype=np.int64)
        result.final_energy = self.energy_accountant.mean_per_round()
        result.comm_summary = self.comm_accountant.mean_per_round()

        if len(self.test):
            result.test_report = self.evaluate(self.test, keep_confusion=True)
        if len(self.val):
            result.val_report = self.evaluate(self.val)
        logger.info(
            "[%s|N=%d|seed=%d] 完成: 用时 %.1f s (%.1f s/轮), 测试 acc=%.4f, 宏F1=%.4f",
            self.method, self.n_clients, self.seed,
            result.total_seconds, result.seconds_per_round,
            result.test_report.accuracy if result.test_report else float("nan"),
            result.test_report.macro_f1 if result.test_report else float("nan"),
        )
        return result

    # ------------------------------------------------------------------ #
    # 诊断
    # ------------------------------------------------------------------ #
    def participation_report(self) -> Dict[str, object]:
        """参与次数分布（论文消融实验「公平性」一项的指标）。

        返回累计参与次数的排序分布，以及「参与最多的 10% 设备承担的轮次占比」
        「参与最少的 30% 设备承担的轮次占比」与「一次都未参与的设备数」。
        后一项用于说明覆盖机制下的参与集中度。
        """
        p = np.array([s.participations for s in self.states], dtype=np.float64)
        n = p.size
        if n == 0 or p.sum() == 0:
            return {"participations": p.tolist(), "top10_share": float("nan"),
                    "bottom30_share": float("nan")}
        order = np.argsort(-p)
        n_top = max(1, int(round(n * 0.10)))
        n_bottom = max(1, int(round(n * 0.30)))
        top_share = float(p[order[:n_top]].sum() / p.sum())
        bottom_share = float(p[order[-n_bottom:]].sum() / p.sum())
        return {
            "participations": p.tolist(),
            "min": float(p.min()),
            "max": float(p.max()),
            "mean": float(p.mean()),
            "std": float(p.std()),
            "top10_share": top_share,
            "bottom30_share": bottom_share,
            "n_never_selected": int((p == 0).sum()),
        }


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def _should_eval_test(round_idx: int, n_rounds: int, cfg: ExperimentConfig) -> bool:
    """判断本轮是否在测试集上评估。

    默认只在最后一轮评估（避免每轮都做一次全测试集推理）；
    若 ``train.test_eval_every > 0`` 则按其周期评估，
    以便绘制论文图 2 的「训练轮数 vs 测试准确率」曲线。
    """
    every = int(getattr(cfg.train, "test_eval_every", 0) or 0)
    if round_idx == n_rounds - 1:
        return True
    if every > 0 and (round_idx + 1) % every == 0:
        return True
    return False


def _pad_counts(counts, num_classes: int) -> np.ndarray:
    """把类别计数向量补齐/截断到 ``num_classes`` 长度。

    ``ClientState.class_counts`` 用 ``np.bincount(minlength=C)`` 计算，
    但某台设备若恰好不含最后一类，返回长度可能小于 ``C``；服务器做跨客户端
    统计前必须先对齐，否则 ``np.vstack`` 会因形状不一致而失败。
    """
    arr = np.asarray(counts, dtype=np.float64).ravel()
    c = int(num_classes)
    if arr.size == c:
        return arr
    if arr.size > c:
        return arr[:c]
    return np.concatenate([arr, np.zeros(c - arr.size)])


def _subsample_for_eval(dataset: Dataset, max_samples: Optional[int], seed: int) -> Dataset:
    """对评估集做无偏下采样（类别比例保持），把全测试集推理代价控制在可接受范围。"""
    if not max_samples or len(dataset) <= int(max_samples):
        return dataset
    rng = np.random.default_rng(child_seed(seed, "eval_subsample"))
    return dataset.balanced_subsample(int(max_samples), rng)


# --------------------------------------------------------------------------- #
# 客户端动态性：网络分区与随机退出（审稿意见 P1）
# --------------------------------------------------------------------------- #
def partition_members(n_clients: int, fraction: float, seed: int) -> List[int]:
    """按运行种子确定性地抽取分区期间**不可达**的设备下标（固定子集）。

    网络分区是一个空间属性：同一轮内不可达的设备集合固定不变，且只由
    ``(运行种子, 比例, 总台数)`` 决定，与轮次无关。分区窗口结束后这批设备
    全部恢复可达，因此可以干净地度量「故障退去后的回升」。

    返回的是 ``[0, n_clients)`` 区间内的下标；实际客户端编号由服务器
    映射到 :class:`~fedcare.federated.client.ClientState.client_id`。
    """
    n = int(n_clients)
    frac = float(fraction)
    if n <= 0 or frac <= 0.0:
        return []
    k = int(round(min(max(frac, 0.0), 1.0) * n))
    if k <= 0:
        return []
    rng = np.random.default_rng(child_seed(int(seed), "network_partition"))
    return [int(x) for x in rng.choice(n, size=min(k, n), replace=False)]


def partition_active(round_idx: int, *, start_round: int, n_rounds: int) -> bool:
    """判断第 ``round_idx`` 轮（0-based）是否落在网络分区窗口内。

    窗口取 ``[start_round, start_round + n_rounds)``；
    ``start_round < 0`` 或 ``n_rounds <= 0`` 时视为未启用分区。
    例如 ``start_round=30, n_rounds=10`` 对应 0-based 的第 30--39 轮，
    即训练轮次上的第 31--40 轮。
    """
    start = int(start_round)
    length = int(n_rounds)
    if start < 0 or length <= 0:
        return False
    return start <= int(round_idx) < start + length


def churn_offline(round_idx: int, client_id: int, *, rate: float, seed: int) -> bool:
    """判断某设备本轮是否随机离线（churn）。

    概率模型为逐设备逐轮独立的 ``Bernoulli(rate)``，随机流由
    ``(运行种子, 轮次, 客户端)`` 派生——纯函数，与执行顺序、串行/并行无关，
    且在同一随机种子下对所有对比方法**完全一致**（配对掉线序列）。
    这样 FedAvg 与 FedCARE 的差异只来自选择策略，而不是运气不同的掉线抽样。
    """
    p = float(rate)
    if p <= 0.0:
        return False
    if p >= 1.0:
        return True
    rng = np.random.default_rng(
        child_seed(int(seed), "churn", int(round_idx), int(client_id))
    )
    return bool(rng.random() < p)


# --------------------------------------------------------------------------- #
# Krum 鲁棒聚合（审稿意见 P0）
# --------------------------------------------------------------------------- #
def _flatten_dense(dense: Dict[str, np.ndarray]) -> np.ndarray:
    """把逐参数张量字典展平成一维向量（Krum 的距离在完整参数空间中度量）。"""
    return np.concatenate(
        [np.asarray(dense[name], dtype=np.float64).ravel() for name in dense]
    )


def krum_select_indices(vectors: Sequence[np.ndarray], n_byzantine: int = 0) -> List[int]:
    """Multi-Krum：选出 ``n - f - 2`` 个「距离平方和最小」的更新下标。

    对每个更新 ``i``，先取离它最近的 ``n - f - 2`` 个**其它**更新，把这批
    最近邻的距离平方和作为它的 Krum 得分::

        s(i) = Σ_{j ∈ N(i)} ||x_i − x_j||²,   |N(i)| = n − f − 2

    正常客户端的更新彼此接近，得分小；恶意更新的近邻距离和通常明显更大。
    随后从全部更新中取出得分最低的 ``n − f − 2`` 个，交给上层等权平均
    （即 Multi-Krum 的「筛选后平均」步）。当 ``f`` 过大使保留数 ``≤ 0`` 时，
    退化为保留全部更新——鲁棒性无从谈起时至少不制造空聚合。

    参数
    ----
    vectors:
        本轮所有参与更新的展平向量，长度必须一致。
    n_byzantine:
        恶意更新数上界 ``f``（对应 :attr:`~fedcare.config.TrainConfig.n_byzantine`）。

    返回
    ----
    List[int]
        被保留更新的下标（升序，便于按服务器端原有顺序做浮点求和）。
    """
    n = len(vectors)
    if n == 0:
        return []
    f = max(0, int(n_byzantine))
    n_keep = n - f - 2
    if n_keep <= 0:
        logger.warning(
            "Krum: n=%d, f=%d 使保留数 %d <= 0，退化为普通平均；"
            "请检查 train.n_byzantine 与每轮参与者数是否匹配",
            n, f, n_keep,
        )
        return list(range(n))
    mat = np.vstack([np.asarray(v, dtype=np.float64).ravel() for v in vectors])
    # 用 Gram 矩阵展开两两平方距离，避免 N×N×D 的三维临时数组
    sq = np.einsum("ij,ij->i", mat, mat)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * (mat @ mat.T)
    np.maximum(dist2, 0.0, out=dist2)          # 数值误差可能产生极小负值
    np.fill_diagonal(dist2, np.inf)            # 排序时剔除自身
    n_nb = min(n_keep, n - 1)                  # 最近邻个数不超过其它更新数
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        scores[i] = float(np.partition(dist2[i], n_nb - 1)[:n_nb].sum())
    keep = np.argsort(scores, kind="stable")[:n_keep]
    logger.debug(
        "Krum: n=%d, f=%d, 保留 %d 个更新（得分 %.4g ~ %.4g）",
        n, f, n_keep, float(scores.min()), float(np.max(scores[keep])),
    )
    return sorted(int(i) for i in keep)


# --------------------------------------------------------------------------- #
# 工厂函数
# --------------------------------------------------------------------------- #
def build_server(
    cfg: ExperimentConfig,
    *,
    method: str = "fedcare",
    seed: int = 0,
    prepare_if_missing: bool = True,
    apply_method_defaults: bool = False,
) -> Server:
    """按配置装配 :class:`Server`（自动读取或准备数据缓存）。

    Parameters
    ----------
    method:
        方法名，决定 :class:`~fedcare.federated.methods.MethodSpec`
        （是否使用 FedProx 近端项、稀有类定义等）。
    prepare_if_missing:
        缓存不存在时是否自动执行数据准备（首次运行需要，之后直接读缓存）。
    apply_method_defaults:
        是否用方法的默认设置覆盖传入配置中的 ``compression.scheme``
        与 ``selection.strategy``。**默认 ``False``**——配置是唯一事实来源
        （single source of truth），否则消融实验无法通过配置精确控制各开关
        （例如 ``no_compression`` 会被方法的 ``fedcare`` 默认值覆盖回压缩方案）。
        仅当「只给方法名、由代码决定全部配置」的便捷场景才置 ``True``。
    """
    from .methods import resolve_method

    spec = resolve_method(method)
    cfg = spec.apply(cfg) if apply_method_defaults else cfg

    cache_dir = resolve_cache_dir(cfg.data)
    if cfg.data.source == "npz" or (cfg.data.source == "auto" and _cache_exists(cache_dir, cfg.sim.n_clients)):
        shards, val, test, meta = load_cached_partition(cache_dir)
        if int(meta.get("n_clients", -1)) != int(cfg.sim.n_clients):
            raise ValueError(
                f"缓存中的客户端数量 ({meta.get('n_clients')}) 与配置 sim.n_clients "
                f"({cfg.sim.n_clients}) 不一致。请先运行 prepare_data.py 重新准备，"
                "或把 sim.n_clients 改回缓存中的值。"
            )
    else:
        if not prepare_if_missing:
            raise FileNotFoundError(
                f"数据缓存不存在: {cache_dir}。请先运行 prepare_data.py，"
                "或设置 data.source='csv' 直接从原始 CSV 读取。"
            )
        logger.info("未发现数据缓存，自动执行数据准备流程（只读 CSV，不下载数据集）")
        rng = seed_everything(int(seed))
        partition, meta = prepare_dataset(
            cfg.data, rng=rng, num_clients=int(cfg.sim.n_clients),
            num_classes=len(cfg.data.target_classes),
        )
        save_prepared(partition, meta, cache_dir)
        shards, val, test = partition.shards, partition.global_val, partition.global_test

    class_names = [str(c) for c in meta.get("class_names", cfg.data.target_classes)]
    rare = tuple(cfg.rare_classes) if cfg.rare_classes else tuple(spec.rare_classes)
    return Server(
        cfg, method=spec.name, shards=shards, val=val, test=test,
        class_names=class_names, seed=int(seed), meta=meta,
        use_prox=spec.use_prox, rare_classes=rare,
    )


def _cache_exists(cache_dir, n_clients: int) -> bool:
    """判断缓存是否完整可用。"""
    from ..data.prepare import GLOBAL_FILE, META_FILE, client_file
    from pathlib import Path

    cache_dir = Path(cache_dir)
    if not (cache_dir / META_FILE).exists() or not (cache_dir / GLOBAL_FILE).exists():
        return False
    return all(client_file(cache_dir, i).exists() for i in range(int(n_clients)))
