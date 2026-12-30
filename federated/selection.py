# -*- coding: utf-8 -*-
"""覆盖感知客户端选择模块（论文第 4.3 节）。

效用函数（论文式）::

    U(S) = Σ_{i∈S} [ w_e·E_norm(i) + w_d·D_norm(i) ]
           + w_c · Σ_{c=1}^{C} log(1 + Σ_{i∈S} n_{i,c})

其中 ``E_norm`` 为归一化剩余电量、``D_norm`` 为归一化本地数据量、
``n_{i,c}`` 为设备 ``i`` 持有的类别 ``c`` 样本数。
对数覆盖项体现**递减回报**，因此 ``U`` 是单调子模函数；
在基数约束 ``|S| ≤ N_sel`` 下，贪心算法具备 ``(1 - 1/e)`` 近似保证
（Nemhauser et al., 1978）。

实现要点
--------
* 贪心增量用 ``log1p(totals_c)`` 的差分精确计算：
  ``Δcoverage(i|S) = Σ_c log1p(totals_c + n_{i,c}) - Σ_c log1p(totals_c)``；
* ``E_norm`` / ``D_norm`` 每轮在**候选池内**做 min-max 归一化，
  与论文「归一化剩余电量/数据量」的定义一致，且不随绝对量纲漂移；
* 公平性调整按论文 4.3.3 每 ``F`` 轮施加，只影响排序、不覆盖
  电量约束与能量预算约束；
* 每次选择都输出诊断信息（覆盖增量、预算消耗、公平性提升），
  便于论文回答「为什么选了这台设备」。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import SelectionConfig
from ..utils.common import get_logger, minmax_normalize

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 候选与结果
# --------------------------------------------------------------------------- #
@dataclass
class ClientCandidate:
    """一台候选监护仪的静态属性（每轮构造一次）。"""

    client_id: int
    class_counts: np.ndarray        # (C,) 本地各类样本数（服务器所见的**上报值**）
    energy_j: float                 # 剩余电量 e_i(t)
    energy_ratio: float             # 剩余电量比例
    n_samples: int                  # |D_i|
    uplink_mbps: float
    channel_dbm: float
    est_learn_energy_j: float       # 本轮预计学习能耗（用于预算约束）
    participations: int = 0         # 累计参与轮次 p_i
    #: 上一轮本地训练损失 ``F_i``（Oort 的统计效应用；未参训时为 ``nan``）。
    last_loss: float = float("nan")
    #: 上一次参与的轮次（Oort 的 ``time_stamp``，用于 UCB 探索项与陈旧度）。
    last_round: int = -1
    #: 本轮预计训练时长（秒），用于 Oort 的系统效用。
    est_train_seconds: float = 1.0

    @property
    def feasible(self) -> bool:
        """电量是否足以支撑本轮训练 ``E_learn ≤ e_i(t)``。"""
        return self.est_learn_energy_j <= self.energy_j


@dataclass
class SelectionDiagnostics:
    """一次选择的诊断信息。"""

    selected: List[int] = field(default_factory=list)
    marginal_utility: List[float] = field(default_factory=list)
    coverage_before: np.ndarray = field(default_factory=lambda: np.zeros(0))
    coverage_after: np.ndarray = field(default_factory=lambda: np.zeros(0))
    total_energy_j: float = 0.0
    energy_budget_j: float = 0.0
    budget_binding: bool = False     # 是否因预算不足提前停止
    fairness_applied: bool = False
    #: 本轮**计划**选择的设备数 ``N_offered``。
    #: 覆盖感知策略下它等于 ``n_select``；随机策略下它等于实际抽签数。
    n_offered: int = 0
    #: 抽中但因电量不足以支撑本轮训练 ``E_learn > e_i(t)`` 而出局的设备数。
    #: 这些设备**不补位**：本轮参与数因此少于计划数（见 :meth:`shortfall`）。
    n_infeasible: int = 0
    #: 电量足以支撑本轮训练的候选设备数（诊断用，不影响选择行为）。
    n_feasible: int = 0

    def shortfall(self) -> int:
        """计划参与数 − 实际参与数（即因电量出局而未补位的台数）。"""
        return int(max(0, int(self.n_offered) - len(self.selected)))

    def coverage_gain(self) -> float:
        """覆盖项总增益 ``Σ_c log(1+totals_c)`` 的增量。"""
        if self.coverage_before.size == 0 or self.coverage_after.size == 0:
            return 0.0
        return float(
            np.sum(np.log1p(self.coverage_after)) - np.sum(np.log1p(self.coverage_before))
        )

    def to_dict(self) -> Dict[str, float]:
        """转为扁平字典（写入逐轮日志）。"""
        return {
            "n_selected": float(len(self.selected)),
            "n_offered": float(self.n_offered),
            "n_infeasible": float(self.n_infeasible),
            "shortfall": float(self.shortfall()),
            "coverage_gain": self.coverage_gain(),
            "total_energy_j": float(self.total_energy_j),
            "budget_binding": float(self.budget_binding),
            "fairness_applied": float(self.fairness_applied),
            "n_feasible": float(self.n_feasible),
        }


# --------------------------------------------------------------------------- #
# 覆盖感知贪心选择
# --------------------------------------------------------------------------- #
def coverage_aware_select(
    candidates: Sequence[ClientCandidate],
    *,
    cfg: SelectionConfig,
    num_classes: int,
    n_select: int,
    energy_budget_j: float,
    min_clients: int = 1,
    boost: Optional[np.ndarray] = None,
) -> SelectionDiagnostics:
    """覆盖感知贪心选择（FedCARE 默认策略）。

    算法（算法 1）
    -------------
    1. 在候选池内对 ``E_norm`` / ``D_norm`` 做 min-max 归一化，
       得基础得分 ``base_i = w_e·E_norm(i) + w_d·D_norm(i)``（``+ boost_i``）；
    2. 令已选集合 ``S = ∅``、覆盖计数 ``totals_c = 0``、剩余预算 ``B = B_energy``；
    3. 重复 ``N_sel`` 次：对每个可行且未选的候选 ``i`` 计算边际增益

       ``Δ(i|S) = base_i + w_c · [Σ_c log1p(totals_c + n_{i,c}) − Σ_c log1p(totals_c)]``

       选出 ``Δ`` 最大者，更新 ``totals`` 与 ``B``；
    4. 预算耗尽、或剩余候选全部因电量不足出局时提前停止（``budget_binding=True``）；
       **出局设备不补位**，因此实际参与数可能少于 ``N_sel``
       （见 :meth:`SelectionDiagnostics.shortfall`）。

    复杂度：``O(N_sel · N · C)``，``N=50``、``C=6`` 时每轮不足 0.1 ms。

    Parameters
    ----------
    candidates:
        候选监护仪列表（全体设备）。
    cfg:
        选择模块配置（权重、公平性参数）。
    num_classes:
        类别数 ``C``。
    n_select:
        目标参与设备数 ``N_sel``。
    energy_budget_j:
        本轮能量预算 ``B_energy``。
    min_clients:
        最少参与设备数 ``N_min``。仅用于**告警**（实际参与数低于它时提示），
        不再用于放宽约束——设备电量不足时一律不补位。
    boost:
        可选的公平性调整量 ``Δ(i)``，与基础得分同量纲地相加
        （论文 4.3.3 的临时调整项）。

    Returns
    -------
    SelectionDiagnostics
        选中设备编号与诊断信息。
    """
    return _greedy_core(
        candidates,
        cfg=cfg,
        num_classes=num_classes,
        n_select=n_select,
        energy_budget_j=energy_budget_j,
        min_clients=min_clients,
        boost=boost,
    )


def fairness_boost(
    candidates: Sequence[ClientCandidate],
    *,
    beta_fair: float,
    w_participation: float = 0.6,
    w_coverage: float = 0.25,
    w_energy: float = 0.15,
    rare_quantile: float = 0.30,
) -> np.ndarray:
    """按论文 4.3.3 计算公平性调整量（三维加权版本）。

    定义参与缺口
    ``g_i = max(0, p̄ - p_i) / max(p̄, 1)``，其中 ``p_i`` 为累计参与次数、
    ``p̄`` 为平均值；再对三个维度加权：

    * **参与维度**：``g_i`` 本身，补偿被长期排除的设备；
    * **覆盖维度**：``g_i · r_i``，其中 ``r_i`` 是设备在稀有类上的样本占比经最大值归一，
      使「持有稀有类却参与不足」的设备获得更高补偿，避免公平调整与覆盖目标相互抵消；
    * **能量维度**：``g_i · e_i``，其中 ``e_i`` 为剩余电量比例经归一，
      使电量充裕的低参与设备优先回补，而电量即将耗尽的设备不被无谓抬高。

    ``Δ(i) = β_fair · g_i · (w_p + w_c·r_i + w_e·e_i)``，三个权重和为 1，
    因此 ``0 ≤ Δ(i) ≤ β_fair``。含稀有类与电量乘子的调整只作用于 ``g_i > 0``
    的设备，仍与已选集合 ``\\mathcal{S}`` 无关，故不破坏覆盖项的子模性与贪心近似保证。

    该调整**只影响贪心排序得分**，不覆盖电量与能量预算约束
    （约束在 :func:`_greedy_core` 的可行性掩码中独立生效）。
    """
    n = len(candidates)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    p = np.array([c.participations for c in candidates], dtype=np.float64)
    p_bar = float(p.mean())
    gap = np.maximum(0.0, p_bar - p) / max(p_bar, 1.0)

    # 覆盖维度：稀有类持有量的归一化份额
    counts = np.vstack([np.asarray(c.class_counts, dtype=np.float64) for c in candidates])
    totals = counts.sum(axis=0)
    n_rare = max(1, int(np.ceil(counts.shape[1] * float(rare_quantile))))
    rare_idx = np.argsort(totals)[:n_rare]
    rare_mass = counts[:, rare_idx].sum(axis=1)
    rare_peak = float(rare_mass.max())
    rare_norm = rare_mass / rare_peak if rare_peak > 1e-12 else np.zeros(n)

    # 能量维度：剩余电量比例的归一化
    e = np.array([float(c.energy_ratio) for c in candidates], dtype=np.float64)
    e = np.clip(e, 0.0, 1.0)
    e_peak = float(e.max())
    e_norm = e / e_peak if e_peak > 1e-12 else np.zeros(n)

    w = float(w_participation) + float(w_coverage) + float(w_energy)
    scale = (float(w_participation) + float(w_coverage) * rare_norm
             + float(w_energy) * e_norm) / max(w, 1e-12)
    return float(beta_fair) * gap * scale


def _greedy_core(
    candidates: Sequence[ClientCandidate],
    *,
    cfg: SelectionConfig,
    num_classes: int,
    n_select: int,
    energy_budget_j: float,
    min_clients: int,
    boost: Optional[np.ndarray] = None,
) -> SelectionDiagnostics:
    """覆盖感知贪心的唯一实现（基线策略不经过此处）。

    ``min_clients`` 现在只用于告警：设备电量不足时**不补位**，
    因此实际参与数可以低于它（甚至为 0，此时由服务器侧报错中止）。
    """
    diag = SelectionDiagnostics(energy_budget_j=float(energy_budget_j))
    if not candidates:
        return diag

    ids = [c.client_id for c in candidates]
    counts = np.vstack([np.asarray(c.class_counts, dtype=np.float64) for c in candidates])
    if counts.shape[1] < int(num_classes):
        counts = np.hstack(
            [counts, np.zeros((counts.shape[0], int(num_classes) - counts.shape[1]))]
        )
    else:
        counts = counts[:, :int(num_classes)]

    e_norm = minmax_normalize(np.array([c.energy_ratio for c in candidates], dtype=np.float64))
    d_norm = minmax_normalize(np.array([c.n_samples for c in candidates], dtype=np.float64))
    base = float(cfg.w_energy) * e_norm + float(cfg.w_data) * d_norm
    if boost is not None:
        base = base + np.asarray(boost, dtype=np.float64)
    w_cov = float(cfg.w_coverage)

    feasible_mask = np.array([c.feasible for c in candidates], dtype=bool)
    diag.n_feasible = int(feasible_mask.sum())
    # n_offered 记录的是**算法本轮的目标台数**（即 N_sel），不按候选池大小夹取，
    # 否则「池子本身就小于 N_sel」会被记成没有缺口（shortfall==0），掩盖设备枯竭。
    diag.n_offered = int(max(0, int(n_select)))
    diag.n_infeasible = int(len(candidates) - int(feasible_mask.sum()))
    if not feasible_mask.any():
        logger.warning(
            "本轮没有任何监护仪的电量足以支撑训练：%d 台候选全部出局，本轮无设备参与。"
            "请检查 sim.tier_battery_kj 与 energy.energy_budget_per_round 的标定。",
            len(candidates),
        )

    est_energy = np.array([c.est_learn_energy_j for c in candidates], dtype=np.float64)
    totals = np.zeros(int(num_classes), dtype=np.float64)
    diag.coverage_before = totals.copy()
    remaining_energy = float(energy_budget_j)
    chosen_idx: List[int] = []
    selected_mask = np.zeros(len(candidates), dtype=bool)

    for _ in range(int(max(0, n_select))):
        if w_cov > 0.0:
            gains = (np.log1p(totals[None, :] + counts) - np.log1p(totals)[None, :]).sum(axis=1)
        else:
            gains = np.zeros(len(candidates), dtype=np.float64)
        marginal = base + w_cov * gains

        # 电量不可行的设备一律出局，且**不补位**：预算不足时同样提前停止，
        # 不再放宽约束去凑 N_min（放宽会让能量预算形同虚设，并掩盖设备枯竭）。
        mask = feasible_mask & (~selected_mask)
        budget_mask = mask
        if cfg.enforce_energy_budget:
            budget_mask = mask & (est_energy <= remaining_energy + 1e-12)

        if not budget_mask.any():
            # 区分两种停止原因：可行设备已选完 vs 预算真的不够了
            diag.budget_binding = bool(mask.any())
            break

        scores = np.where(budget_mask, marginal, -np.inf)
        best = int(np.argmax(scores))
        chosen_idx.append(best)
        selected_mask[best] = True
        diag.marginal_utility.append(float(scores[best]))
        totals = totals + counts[best]
        remaining_energy -= float(est_energy[best])

    diag.selected = [ids[i] for i in chosen_idx]
    diag.coverage_after = totals
    diag.total_energy_j = float(sum(est_energy[i] for i in chosen_idx))
    if diag.shortfall() > 0:
        if diag.budget_binding:
            reason = "能量预算已用尽（%.1f J）" % float(energy_budget_j)
        else:
            reason = "可行候选已全部选中，其中 %d 台电量不足出局" % int(diag.n_infeasible)
        logger.warning(
            "覆盖感知选择：计划 %d 台，实际 %d 台（缺口 %d 台；%s）；出局设备不补位。",
            diag.n_offered, len(diag.selected), diag.shortfall(), reason,
        )
    return diag


# --------------------------------------------------------------------------- #
# 基线策略
# --------------------------------------------------------------------------- #
def random_select(
    candidates: Sequence[ClientCandidate],
    *,
    n_select: int,
    rng: np.random.Generator,
    min_clients: int = 1,
) -> SelectionDiagnostics:
    """随机选择（FedAvg / FedProx / Top-k / PowerSGD 基线使用）。

    **电量不可行的设备与本文方法采用同一规则处置：抽中后跳过、且不补位**
    （``E_learn > e_i(t)`` 的监护仪本轮不参与，参与台数因此可能少于
    ``n_select``）。之所以先按候选池抽签、再按电量过滤，而不是先过滤再抽签：

    1. 两种做法的随机流不同，先抽后滤可以保证「电量充足时」与历史结果逐位一致；
    2. 若先过滤再抽签，基线会在每轮自动补足 ``n_select`` 台，而覆盖感知策略
       是被动地凑不满——两者对"设备枯竭"的响应方式不一致，比较就不再公平。
       统一为"抽中即放弃"后，随机策略要为每一次枯竭付出参与台数的代价，
       覆盖感知策略则通过主动避开低电量设备获得收益，差异归于策略本身。
    """
    diag = SelectionDiagnostics()
    ids = np.array([c.client_id for c in candidates], dtype=np.int64)
    if ids.size == 0:
        return diag
    k = int(min(max(1, n_select), ids.size))
    chosen = rng.choice(ids, size=k, replace=False)
    diag.n_offered = int(k)
    index = {c.client_id: i for i, c in enumerate(candidates)}
    kept: List[int] = []
    n_infeasible = 0
    for value in chosen:
        cid = int(value)
        if candidates[index[cid]].feasible:
            kept.append(cid)
        else:
            n_infeasible += 1
    diag.selected = kept
    diag.n_infeasible = int(n_infeasible)
    diag.n_feasible = int(sum(1 for c in candidates if c.feasible))
    counts = np.vstack([np.asarray(c.class_counts, dtype=np.float64) for c in candidates])
    diag.coverage_after = (
        counts[[index[c] for c in kept]].sum(axis=0) if kept else np.zeros(counts.shape[1])
    )
    diag.coverage_before = np.zeros_like(diag.coverage_after)
    diag.total_energy_j = float(
        sum(candidates[index[c]].est_learn_energy_j for c in kept)
    )
    if n_infeasible and len(kept) < int(min_clients):
        logger.warning(
            "随机选择：抽中 %d 台中有 %d 台电量不足以支撑本轮训练，"
            "实际仅 %d 台参与（少于 N_min=%d）；电量不足的设备不补位。",
            k, n_infeasible, len(kept), int(min_clients),
        )
    return diag


def energy_greedy_select(
    candidates: Sequence[ClientCandidate],
    *,
    n_select: int,
    energy_budget_j: float,
    min_clients: int = 1,
) -> SelectionDiagnostics:
    """按剩余电量贪心选择（对照策略：只看电量、不考虑覆盖）。"""
    diag = SelectionDiagnostics(energy_budget_j=float(energy_budget_j))
    pool = sorted(candidates, key=lambda c: -c.energy_ratio)
    remaining = float(energy_budget_j)
    counts: List[np.ndarray] = []
    for c in pool:
        if len(diag.selected) >= int(n_select):
            break
        if not c.feasible:
            continue
        if c.est_learn_energy_j > remaining and len(diag.selected) >= int(min_clients):
            diag.budget_binding = True
            break
        diag.selected.append(c.client_id)
        remaining -= c.est_learn_energy_j
        counts.append(np.asarray(c.class_counts, dtype=np.float64))
    diag.n_feasible = int(sum(1 for c in candidates if c.feasible))
    diag.coverage_after = np.sum(counts, axis=0) if counts else np.zeros(0)
    diag.coverage_before = np.zeros_like(diag.coverage_after)
    diag.total_energy_j = float(sum(c.est_learn_energy_j for c in candidates
                                    if c.client_id in set(diag.selected)))
    return diag


def data_greedy_select(
    candidates: Sequence[ClientCandidate],
    *,
    n_select: int,
    energy_budget_j: float,
    min_clients: int = 1,
) -> SelectionDiagnostics:
    """按本地数据量贪心选择（对照策略：只看数据量）。"""
    diag = SelectionDiagnostics(energy_budget_j=float(energy_budget_j))
    pool = sorted(candidates, key=lambda c: -c.n_samples)
    remaining = float(energy_budget_j)
    counts: List[np.ndarray] = []
    for c in pool:
        if len(diag.selected) >= int(n_select):
            break
        if not c.feasible:
            continue
        if c.est_learn_energy_j > remaining and len(diag.selected) >= int(min_clients):
            diag.budget_binding = True
            break
        diag.selected.append(c.client_id)
        remaining -= c.est_learn_energy_j
        counts.append(np.asarray(c.class_counts, dtype=np.float64))
    diag.n_feasible = int(sum(1 for c in candidates if c.feasible))
    diag.coverage_after = np.sum(counts, axis=0) if counts else np.zeros(0)
    diag.coverage_before = np.zeros_like(diag.coverage_after)
    diag.total_energy_j = float(sum(c.est_learn_energy_j for c in candidates
                                    if c.client_id in set(diag.selected)))
    return diag


# --------------------------------------------------------------------------- #
# Oort 与 FedCS（第二类基线：**做客户端选择**的方法）
#
# 两个实现都对齐各自论文/官方源码的选择逻辑：
#
# * Oort（Lai et al., OSDI'21；参考 SymbioticLab/Oort 的 ``oort/oort.py``）：
#   统计效用 ``sqrt(loss)·|D|``（源码 param_server.py），得分 = 归一化效用 +
#   UCB 探索项 + 时长百分位惩罚，按得分**概率无放回抽样**，未探索设备按权重补位，
#   探索比例逐轮衰减，并有 pacer 调整时长阈值。
# * FedCS（Nishio & Yonetani, ICC'19；论文 Protocol 2 + Algorithm 3）：
#   随机请求 ``⌈K·C⌉`` 个客户端上报资源 → 以「增量耗时最小」为贪心准则逐个装入，
#   累计耗时 ``Θ`` 不超过每轮截止时间 ``T_round``；上传时间 ``t^UL=D_m/θ``，
#   下发时间 ``T^d_S=D_m/min θ``。
# --------------------------------------------------------------------------- #
def _weighted_sample_without_replacement(
    idx: Sequence[int],
    weights: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> List[int]:
    """按权重无放回抽样 ``k`` 个（对应 Oort 源码的 ``np.random.choice(..., p, replace=False)``）。"""
    pool = list(int(i) for i in idx)
    w = np.asarray(weights, dtype=np.float64).copy()
    if pool.__len__() == 0 or k <= 0:
        return []
    w = np.where(np.isfinite(w) & (w > 0), w, 1e-12)
    k = int(min(k, len(pool)))
    out: List[int] = []
    for _ in range(k):
        p = w / w.sum()
        j = int(rng.choice(len(pool), p=p))
        out.append(pool.pop(j))
        w = np.delete(w, j)
    if not pool:
        pass
    return out


def _pacer_bump(state: Dict[str, float], *, pacer_step: int = 20, delta: float = 5.0) -> None:
    """Oort 的 pacer：累计效用停滞则放宽时长阈值，增长过快则收紧。

    对应源码 ``_training_selector.pacer()``：比较最近一个 ``pacer_step`` 窗口与
    上一个窗口的累计利用效用。
    """
    hist = state.setdefault("util_hist", [])  # type: ignore[arg-type]
    if len(hist) < 2 * pacer_step:
        return
    last = float(np.sum(hist[-2 * pacer_step: -pacer_step]))
    cur = float(np.sum(hist[-pacer_step:]))
    thr = float(state.get("round_threshold", 100.0))
    if abs(cur - last) <= max(last, 1e-9) * 0.1:
        state["round_threshold"] = min(100.0, thr + delta)
    elif abs(cur - last) >= max(last, 1e-9) * 5.0:
        state["round_threshold"] = max(delta, thr - delta)


def oort_select(
    candidates: Sequence[ClientCandidate],
    *,
    n_select: int,
    energy_budget_j: float,
    min_clients: int = 1,
    cfg: Optional[SelectionConfig] = None,
    rng: Optional[np.random.Generator] = None,
    state: Optional[Dict[str, float]] = None,
    round_idx: int = 0,
) -> SelectionDiagnostics:
    """Oort 式选择，按官方源码的逻辑重实现。

    流程（与 ``oort/oort.py:getTopK`` 对应）：

    1. 探索比例按轮衰减（``exploration ← max(exploration·decay, min)``）；
    2. 计算时长阈值 ``round_prefer_duration``（按时长百分位，pacer 调整）；
    3. 对已参与的设备：得分 = 归一化统计效用 + UCB 项 ``sqrt(0.1·log t / timestamp)``，
       时长超过阈值的再乘 ``(prefer/duration)^round_penalty``；
    4. 取分最高的一段（高于 ``cut_off_util`` 倍截断值），按得分概率无放回抽样
       ``n·(1−exploration)`` 台；
    5. 剩余名额从未参与过的设备按权重抽样补足。
    """
    cfg = cfg if cfg is not None else SelectionConfig()
    rng = rng if rng is not None else np.random.default_rng(0)
    st: Dict[str, float] = state if state is not None else {}

    diag = SelectionDiagnostics(energy_budget_j=float(energy_budget_j))
    diag.n_offered = int(max(0, int(n_select)))
    if not candidates:
        return diag

    n_total = len(candidates)
    exploration = float(st.get("exploration", float(cfg.oort_exploration)))
    # 官方的探索下界随状态走：未探索集合耗尽后把 exploration_min 一并清零
    # （oort.py L356-359），因此不能恒定取配置值。
    expl_min = float(st.get("exploration_min", float(cfg.oort_exploration_min)))
    exploration = max(exploration * float(cfg.oort_exploration_decay), expl_min)
    st["exploration"] = exploration

    # 时长阈值：按时长百分位取（round_threshold=100 时不惩罚）
    thr_pct = float(st.get("round_threshold", float(cfg.oort_round_threshold)))
    st["round_threshold"] = thr_pct  # 回写，供 pacer 读取（其默认值不是配置值）
    durations = np.array([float(c.est_train_seconds) for c in candidates], dtype=np.float64)
    if thr_pct < 100.0 and durations.size:
        pos = int(min(len(durations) * thr_pct / 100.0, len(durations) - 1))
        prefer_duration = float(np.sort(durations)[pos])
    else:
        prefer_duration = float("inf")

    # 统计效用 = sqrt(loss)·|D|（源码 param_server.py）
    rewards = np.array([
        float(np.sqrt(max(c.last_loss, 1e-6))) * float(max(c.n_samples, 1))
        if np.isfinite(c.last_loss) else float(np.sqrt(1.0)) * float(max(c.n_samples, 1))
        for c in candidates
    ], dtype=np.float64)
    if float(cfg.oort_noise_factor) > 0.0:
        med = float(np.median(rewards))
        rewards = rewards + rng.normal(0.0, float(cfg.oort_noise_factor) * max(med, 1e-9), rewards.size)

    counts = np.array([int(c.participations) for c in candidates], dtype=np.int64)
    explored_idx = np.flatnonzero(counts > 0)
    unexplored_idx = np.flatnonzero(counts == 0)

    # 归一化与官方 get_norm 一致：分母为 max−min×0.999（不是 clip_value−min），
    # clip_value 只用于截断单台效用；归一化样本集为全体候选
    # （含未探索设备的初始效用，对应源码 moving_reward 的构造方式）。
    def _norm(v: np.ndarray) -> tuple[float, float, float, float]:
        if v.size == 0:
            return 1.0, 0.0, 1.0, 0.0
        s = np.sort(v)
        clip_pos = int(min(len(s) * float(cfg.oort_clip_bound), len(s) - 1))
        clip_value = float(s[clip_pos])
        lo = float(s[0]) * 0.999
        hi = float(s[-1])
        rng_ = max(hi - lo, 1e-4)
        return hi, lo, rng_, clip_value

    if explored_idx.size:
        max_r, min_r, range_r, clip_v = _norm(rewards)
        scores = np.zeros(explored_idx.size, dtype=np.float64)
        for pos, ci in enumerate(explored_idx):
            c = candidates[ci]
            creward = min(float(rewards[ci]), clip_v)
            ts = max(int(c.last_round) + 1, 1)
            sc = (creward - min_r) / range_r + float(np.sqrt(0.1 * np.log(max(round_idx + 1, 2)) / ts))
            if float(c.est_train_seconds) > prefer_duration:
                sc *= (prefer_duration / max(1e-4, float(c.est_train_seconds))) ** float(cfg.oort_round_penalty)
            scores[pos] = sc
    else:
        scores = np.zeros(0, dtype=np.float64)

    exploit_len = int(n_select * (1.0 - exploration)) if scores.size else 0
    exploit_len = int(min(exploit_len, scores.size))

    chosen: List[int] = []
    if exploit_len > 0:
        order = np.argsort(-scores)
        cut_pos = int(min(exploit_len, scores.size - 1))
        cut_off = float(scores[order[cut_pos]]) * float(cfg.oort_cut_off_util)
        above = [int(explored_idx[p]) for p in order if scores[p] >= cut_off]
        exploit_pick = _weighted_sample_without_replacement(
            above,
            np.array([scores[int(np.where(explored_idx == i)[0][0])] for i in above], dtype=np.float64),
            exploit_len,
            rng,
        )
        chosen.extend(exploit_pick)
        # pacer 统计（对应源码 calculateSumUtil / pacer）
        util_hist = st.setdefault("util_hist", [])  # type: ignore[arg-type]
        util_hist.append(float(np.mean([rewards[i] for i in exploit_pick])) if exploit_pick else 0.0)
        # 官方 pacer 每 pacer_step 轮触发一次
        # （training_round % pacer_step == 0 且 training_round ≥ 2×pacer_step）
        _pacer_step = 20
        if round_idx >= 2 * _pacer_step and round_idx % _pacer_step == 0:
            _pacer_bump(st, pacer_step=_pacer_step, delta=5.0)

    # 探索：初始效用取该设备的当前效用（未探索设备没有损失记录，rewards 已回退为
    # |D_i|），时长超阈值时乘 (prefer/duration)^penalty；官方随后先取
    # top-(sample_window×exploreLen) 的候选窗口，再按权重无放回抽样（oort.py L337-355）。
    remaining = int(n_select) - len(chosen)
    if remaining > 0 and unexplored_idx.size:
        taken = set(chosen)
        pool = [int(i) for i in unexplored_idx if int(i) not in taken]
        init = np.array([float(rewards[i]) for i in pool], dtype=np.float64)
        if prefer_duration < float("inf"):
            for pos, i in enumerate(pool):
                d = float(candidates[i].est_train_seconds)
                if d > prefer_duration:
                    init[pos] *= (prefer_duration / max(1e-4, d)) ** float(cfg.oort_round_penalty)
        take_n = min(remaining, len(pool))
        window = int(max(int(float(cfg.oort_sample_window) * take_n), take_n))
        keep = np.argsort(-init)[: min(window, len(pool))]
        fill = _weighted_sample_without_replacement(
            [pool[k] for k in keep], init[keep], take_n, rng
        )
        chosen.extend(fill)
    elif remaining > 0:
        # 官方在未探索集合耗尽后把探索比例与下界一并清零（oort.py L356-359）
        st["exploration_min"] = 0.0
        st["exploration"] = 0.0

    # 兜底填充：仍未选满时从全体候选中随机补足（官方 oort.py L361-364，orderedKeys 即全体可选设备）。
    if len(chosen) < int(n_select):
        taken = set(chosen)
        pool_all = [i for i in range(n_total) if i not in taken]
        need = int(n_select) - len(chosen)
        if pool_all:
            picked = rng.choice(np.asarray(pool_all), size=min(need, len(pool_all)), replace=False)
            chosen.extend(int(i) for i in np.atleast_1d(picked))

    # 官方 Oort 不感知电量：选择阶段不做可行性与能量预算过滤。
    # 选中的设备是否真的还能训练，由服务器在选后按“设备已关机、无响应”处理，
    # 该名额当轮作废且不补位（见 server.run_round）。
    diag.n_feasible = int(sum(1 for c in candidates if c.feasible))
    diag.n_infeasible = int(n_total - diag.n_feasible)
    diag.selected = [candidates[i].client_id for i in chosen]
    return diag


def fedcs_select(
    candidates: Sequence[ClientCandidate],
    *,
    n_select: int,
    energy_budget_j: float,
    min_clients: int = 1,
    cfg: Optional[SelectionConfig] = None,
    rng: Optional[np.random.Generator] = None,
    payload_bytes: Optional[int] = None,
) -> SelectionDiagnostics:
    """FedCS 式选择，按论文 Protocol 2 + Algorithm 3 重实现。

    步骤：

    1. **Resource Request**：随机请求 ``⌈K·C⌉`` 个客户端上报资源（候选池 ``K'``）；
    2. **Client Selection**：在池内反复选取「增量耗时最小」的设备——
       增量耗时 = 下发时间增量 + 上传时间 + ``max{0, 更新时长 − Θ}``，
       其中 ``Θ`` 为已选设备的累计上传/计算耗时；
       若加入后 ``T_cs + T^d_S + Θ' + T_agg`` 超过每轮截止时间 ``T_round`` 则拒绝
       （原文 Alg.3 第 4/7/11 行：**仅把该客户端移出池，不更新 Θ，也不终止循环**）；
    3. 直到池空、达到目标台数或预算耗尽。

    最终集合同时受三个约束：候选池 ``|K'| = ⌈K·C⌉``、``n_select``（本文为等预算
    比较而设的目标台数）与 ``T_round``。因此 ``|S|`` 是**输出**而非输入，
    实际可能小于 ``n_select``（原文即如此：目标是"在截止时间内尽量多装"）。

    时间量：上传 ``t^UL = D_m/θ_k``，下发 ``T^d_S = D_m/min_{k∈S} θ_k``，
    更新时长用本地训练时长近似；``T_cs = T_agg = 0``（与原文仿真一致，服务器计算可忽略）。
    """
    cfg = cfg if cfg is not None else SelectionConfig()
    rng = rng if rng is not None else np.random.default_rng(0)

    diag = SelectionDiagnostics(energy_budget_j=float(energy_budget_j))
    diag.n_offered = int(max(0, int(n_select)))
    if not candidates:
        return diag

    n_total = len(candidates)
    feasible = np.array([c.feasible for c in candidates], dtype=bool)
    diag.n_feasible = int(feasible.sum())
    diag.n_infeasible = int(n_total - diag.n_feasible)

    # 1) Resource Request：随机请求 ⌈K·C⌉ 个客户端（原文 Protocol 2 第 2 步，C ∈ (0, 1]）
    #    |K'| 同时也是 |S| 的上界（原文 IV-B「select a maximum of K×C clients」），
    #    因此这里**不得**为凑够 n_select 而放大候选池——否则 C 会被静默覆盖、旋钮失效。
    ratio = float(cfg.fedcs_pool_ratio)
    if not (0.0 < ratio <= 1.0):
        raise ValueError(
            f"FedCS 的 fedcs_pool_ratio（原文 C）必须落在 (0, 1] 内，当前为 {ratio}。"
        )
    pool_size = int(min(max(int(np.ceil(n_total * ratio)), 1), n_total))
    pool = list(rng.choice(n_total, size=pool_size, replace=False).tolist())
    if pool_size < int(n_select):
        logger.info(
            "FedCS: 候选池 |K'|=%d 小于目标台数 %d（C=%.2f）；原文以 ⌈K·C⌉ 为上界，"
            "本轮最多只能选 %d 台。",
            pool_size, int(n_select), ratio, pool_size,
        )

    # 时间模型：D_m 取未压缩模型载荷（FedCS 自身不压缩）
    if payload_bytes is None:
        payload_bytes = int(getattr(cfg, "fedcs_model_bytes", None) or 0)
    dm_bits = float(max(int(payload_bytes), 0)) * 8.0
    deadline = getattr(cfg, "fedcs_deadline_s", None)
    if deadline is not None and dm_bits <= 0.0:
        raise ValueError(
            "FedCS 需要模型载荷字节数 D_m 才能估算传输时间：请传入 payload_bytes，"
            "或设置 selection.fedcs_model_bytes。若缺失，所有传输时间为 0，"
            "截止时间机制会静默失效（退化为按候选池顺序取前 n_select 台）。"
        )
    thr = np.array([max(float(c.uplink_mbps), 1e-6) * 1e6 for c in candidates], dtype=np.float64)
    t_ul = dm_bits / thr if dm_bits > 0 else np.zeros(n_total, dtype=np.float64)
    t_ud = np.array([float(c.est_train_seconds) for c in candidates], dtype=np.float64)

    est = np.array([c.est_learn_energy_j for c in candidates], dtype=np.float64)
    remaining_e = float(energy_budget_j)

    def _dist_time(sel: List[int]) -> float:
        """下发时间 T^d_S = D_m / min θ（广播受最差信道限制）。"""
        if not sel or dm_bits <= 0:
            return 0.0
        return dm_bits / float(np.min(thr[np.array(sel)]))

    chosen: List[int] = []
    theta = 0.0
    dist_cur = 0.0
    remaining_pool = [i for i in pool if feasible[i]]

    while remaining_pool and len(chosen) < int(n_select):
        best_i, best_cost = None, float("inf")
        for i in remaining_pool:
            dist_new = _dist_time(chosen + [i])
            cost = (dist_new - dist_cur) + t_ul[i] + max(0.0, t_ud[i] - theta)
            if cost < best_cost:
                best_i, best_cost = i, cost
        if best_i is None:
            break

        dist_new = _dist_time(chosen + [best_i])
        theta_new = theta + t_ul[best_i] + max(0.0, t_ud[best_i] - theta)
        total_time = dist_new + theta_new  # T_cs = T_agg = 0

        if deadline is not None and total_time >= float(deadline):
            remaining_pool.remove(best_i)
            continue
        if est[best_i] > remaining_e + 1e-12:
            diag.budget_binding = True
            remaining_pool.remove(best_i)
            continue

        chosen.append(best_i)
        theta, dist_cur = theta_new, dist_new
        remaining_e -= float(est[best_i])
        remaining_pool.remove(best_i)

    diag.selected = [candidates[i].client_id for i in chosen]
    return diag


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def select_clients(
    candidates: Sequence[ClientCandidate],
    *,
    cfg: SelectionConfig,
    num_classes: int,
    n_select: int,
    energy_budget_j: float,
    min_clients: int,
    round_idx: int,
    rng: np.random.Generator,
    baseline_state: Optional[Dict[str, float]] = None,
    payload_bytes: Optional[int] = None,
) -> SelectionDiagnostics:
    """按 ``cfg.strategy`` 派发到具体选择策略，并在需要时施加公平性调整。

    公平性调整每 ``fairness_period`` 轮生效一次（论文 4.3.3：每 ``F`` 轮
    对参与次数低于平均的设备施加临时公平性调整）。

    ``baseline_state`` 供 Oort 保存跨轮状态（探索比例、pacer 时长阈值、效用历史）；
    ``payload_bytes`` 供 FedCS 计算上/下行传输时间（``D_m``）。
    """
    strategy = str(cfg.strategy).lower()
    if strategy == "random":
        return random_select(candidates, n_select=n_select, rng=rng, min_clients=min_clients)
    if strategy == "energy":
        return energy_greedy_select(
            candidates, n_select=n_select, energy_budget_j=energy_budget_j, min_clients=min_clients
        )
    if strategy == "data":
        return data_greedy_select(
            candidates, n_select=n_select, energy_budget_j=energy_budget_j, min_clients=min_clients
        )
    if strategy == "oort":
        return oort_select(
            candidates, n_select=n_select, energy_budget_j=energy_budget_j,
            min_clients=min_clients, cfg=cfg, rng=rng,
            state=baseline_state, round_idx=int(round_idx),
        )
    if strategy == "fedcs":
        return fedcs_select(
            candidates, n_select=n_select, energy_budget_j=energy_budget_j,
            min_clients=min_clients, cfg=cfg, rng=rng,
            payload_bytes=payload_bytes,
        )
    if strategy != "coverage":
        raise ValueError(f"未知的选择策略: {cfg.strategy}")

    # 覆盖感知 + （周期性）公平性调整
    apply_fair = bool(
        cfg.use_fairness
        and cfg.fairness_period
        and cfg.fairness_period > 0
        and (round_idx + 1) % int(cfg.fairness_period) == 0
    )
    boost = (
        fairness_boost(
            candidates,
            beta_fair=float(cfg.beta_fair),
            w_participation=float(getattr(cfg, "fairness_w_participation", 0.6)),
            w_coverage=float(getattr(cfg, "fairness_w_coverage", 0.25)),
            w_energy=float(getattr(cfg, "fairness_w_energy", 0.15)),
            rare_quantile=float(getattr(cfg, "fairness_rare_quantile", 0.30)),
        )
        if apply_fair
        else None
    )
    diag = coverage_aware_select(
        candidates, cfg=cfg, num_classes=num_classes,
        n_select=n_select, energy_budget_j=energy_budget_j, min_clients=min_clients,
        boost=boost,
    )
    diag.fairness_applied = bool(apply_fair)
    return diag
