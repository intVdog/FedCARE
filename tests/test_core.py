# -*- coding: utf-8 -*-
"""核心算法单元测试：压缩、选择、能耗、指标。

这些测试**不依赖数据集**，用随机张量直接验证数学正确性。
这是「代码是否严谨」的关键证据：压缩能否无损往返、误差反馈是否符合公式、
子模效用是否真的次模、能耗三项之和是否等于总能耗。

运行::

    python code/tests/test_core.py
"""

from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedcare.config import CompressionConfig, EnergyConfig, SelectionConfig, SimConfig  # noqa: E402
from fedcare.evaluation.metrics import (  # noqa: E402
    confusion_matrix,
    evaluate_predictions,
    macro_f1_over_classes,
    per_class_prf,
)
from fedcare.federated.compression import (  # noqa: E402
    AdaptiveCompressor,
    allocate_layer_ratios,
    channel_retention,
    low_rank_bytes,
    power_iteration_low_rank,
    topk_mask,
)
from fedcare.federated.energy import (  # noqa: E402
    build_device_profiles,
    channel_at,
    comm_energy_j,
    compute_energy_j,
    cycles_per_sample,
)
from fedcare.utils.common import device_tier_indices  # noqa: E402
from fedcare.federated.selection import (  # noqa: E402
    ClientCandidate,
    coverage_aware_select,
    fairness_boost,
    random_select,
)
from fedcare.models.mlp import (  # noqa: E402
    MLP,
    SGD,
    ModelSpec,
    init_params,
    lr_schedule,
    param_dict_delta,
    softmax_cross_entropy,
)

FAILURES: List[str] = []


def check(condition: bool, message: str) -> None:
    """断言辅助：记录失败而不中断（一次跑完所有检查）。"""
    if condition:
        print(f"[OK ] {message}")
    else:
        print(f"[BAD] {message}")
        FAILURES.append(message)


def approx(a: float, b: float, tol: float = 1e-6) -> bool:
    """浮点近似相等。"""
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def _random_params(spec: ModelSpec, rng: np.random.Generator) -> "OrderedDict[str, np.ndarray]":
    """生成随机参数字典（模拟模型更新 Δw）。"""
    params: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for name, shape in spec.param_shapes():
        params[name] = rng.standard_normal(shape).astype(np.float32)
    return params


# --------------------------------------------------------------------------- #
# 1. Top-k 稀疏化
# --------------------------------------------------------------------------- #
def test_topk_mask() -> None:
    """Top-k 掩码：数量正确、只保留绝对值最大的元素。"""
    print("\n--- Top-k 稀疏化 ---")
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    mask = topk_mask(x, 0.1, rounding="floor")
    check(int(mask.sum()) == 100, f"floor 取整：期望 100 个非零，得到 {int(mask.sum())}")

    mask_r = topk_mask(x, 0.105, rounding="round")
    check(int(mask_r.sum()) == 105, f"round 取整：期望 105，得到 {int(mask_r.sum())}")

    # 保留的确实是最大的 k 个
    kept = np.sort(np.abs(x[mask]))[::-1]
    thr = np.sort(np.abs(x))[::-1][int(mask.sum()) - 1]
    check(bool(np.all(kept >= thr - 1e-12)), "保留的是绝对值最大的前 k 个元素")

    # 边界：ratio=0 / 1 / 极小
    check(int(topk_mask(x, 0.0).sum()) == 0, "ratio=0 时不保留任何元素")
    check(int(topk_mask(x, 1.0).sum()) == 1000, "ratio=1 时全部保留")
    check(int(topk_mask(np.ones(4), 0.02).sum()) == 0, "ratio*numel<1 时返回空（floor 语义）")

    # 稀疏化后形状保持
    mat = rng.standard_normal((7, 5))
    m2 = topk_mask(mat, 0.4)
    check(m2.shape == mat.shape, "掩码形状与输入一致")


# --------------------------------------------------------------------------- #
# 2. 低秩分解
# --------------------------------------------------------------------------- #
def test_low_rank() -> None:
    """幂迭代低秩近似：误差应随秩增加而下降（在满秩矩阵上检验）。"""
    print("\n--- 低秩分解（幂迭代） ---")
    rng = np.random.default_rng(1)
    m, n, r_true = 32, 24, 4
    U_true = rng.standard_normal((m, r_true))
    V_true = rng.standard_normal((n, r_true))
    # 关键：叠加小幅满秩噪声，使矩阵**不是**严格低秩。
    # 否则在秩 = 真实秩处误差直接为 0，无法检验单调性。
    M = (U_true @ V_true.T + 0.05 * rng.standard_normal((m, n))).astype(np.float32)

    errs: List[float] = []
    for r in (2, 4, 8):
        U, S, V = power_iteration_low_rank(M, r, n_iter=12, rng=np.random.default_rng(2))
        approx_M = (U * S[None, :]) @ V.T
        errs.append(float(np.linalg.norm(M - approx_M) / np.linalg.norm(M)))
    check(errs[0] > errs[1] > errs[2], f"误差随秩单调下降: {[f'{e:.4f}' for e in errs]}")
    check(errs[2] < errs[0] * 0.7,
          f"秩 8 的误差明显优于秩 2（{errs[2]:.4f} vs {errs[0]:.4f}）")

    # 传输量公式 r(m+n)·4
    check(low_rank_bytes((32, 24), 8) == 8 * (32 + 24) * 4, "低秩字节数 = r(m+n)·4")
    check(low_rank_bytes((3, 4), 8) == 3 * (3 + 4) * 4, "秩被 min(m,n) 截断")

    # rank=0 / 空矩阵的边界
    U, S, V = power_iteration_low_rank(M, 0, rng=np.random.default_rng(3))
    check(U.shape[1] == 0 and S.size == 0, "rank=0 返回空因子")


# --------------------------------------------------------------------------- #
# 3. 层级重要性分配
# --------------------------------------------------------------------------- #
def test_layer_ratios() -> None:
    """ρ_ℓ 分配：单调性、上下界、可选预算守恒。"""
    print("\n--- 层级重要性保留率分配 ---")
    norms = np.array([10.0, 1.0, 0.1, 0.01])   # L=4
    ratios = allocate_layer_ratios(
        norms, rho_eff=0.1, alpha=1.0, rho_min=0.02, rho_max=0.5
    )
    check(ratios[0] > ratios[1] > ratios[2], f"更新幅度大的层保留率更高: {ratios.round(4)}")
    check(bool(np.all(ratios >= 0.02 - 1e-12)) and bool(np.all(ratios <= 0.5 + 1e-12)),
          f"全部落在 [rho_min, rho_max] 内: {ratios.round(4)}")

    # α=0 退化为均匀
    uni = allocate_layer_ratios(norms, rho_eff=0.1, alpha=0.0, rho_min=0.02, rho_max=0.5)
    check(bool(np.allclose(uni, 0.1)), "alpha=0 时各层保留率相同（退化为全局 Top-k）")

    # 投影后预算守恒
    proj = allocate_layer_ratios(norms, rho_eff=0.1, alpha=1.0, rho_min=0.02,
                                 rho_max=0.5, projection=True)
    check(approx(float(proj.mean()), 0.1, 1e-6), f"projection=True 时均值 == rho_eff（得到 {proj.mean():.6f}）")

    # 关闭层级重要性
    flat = allocate_layer_ratios(norms, rho_eff=0.2, alpha=1.0, rho_min=0.02,
                                 rho_max=0.5, use_layer_importance=False)
    check(bool(np.allclose(flat, 0.2)), "use_layer_importance=False 时所有层使用同一 ρ_eff")


# --------------------------------------------------------------------------- #
# 4. 信道自适应
# --------------------------------------------------------------------------- #
def test_channel_retention() -> None:
    """信道自适应：好信道用 ρ_high，差信道用 ρ_low，关闭时用 ρ_base。"""
    print("\n--- 信道自适应保留率 ---")
    cfg = CompressionConfig()
    check(approx(channel_retention(cfg, channel_dbm=-70.0), 0.15),
          "信道 -70 dBm (> 阈值) -> rho_high = 0.15")
    check(approx(channel_retention(cfg, channel_dbm=-85.0), 0.05),
          "信道 -85 dBm (< 阈值) -> rho_low = 0.05")
    check(approx(channel_retention(cfg, channel_dbm=-80.0), 0.15),
          "信道恰好等于阈值 -> rho_high（论文用 >=）")
    cfg_off = CompressionConfig(use_channel_adaptation=False)
    check(approx(channel_retention(cfg_off, channel_dbm=-85.0), 0.10),
          "关闭信道自适应 -> 统一使用 rho_base = 0.10")


# --------------------------------------------------------------------------- #
# 4b. 信道随时间变化（纯函数，串行/并行一致）
# --------------------------------------------------------------------------- #
def test_channel_drift_is_pure_and_consistent() -> None:
    """``channel_at`` 必须是纯函数：同 (种子, 客户端, 轮次) 处处取值相同。

    这条性质保证了「服务器与客户端」「串行与并行」算出的有效信道一致——
    此前的实现就地修改 profile，并行时 worker 会读到建池那一刻的过期信道。
    """
    print("\n--- 信道随时间变化（纯函数） ---")
    profs = build_device_profiles(SimConfig(), num_clients=8, rng=np.random.default_rng(51))
    p = profs[0]

    # 1) σ=0：恒等于基准信道，且与轮次无关
    sim_off = SimConfig(channel_drift_std=0.0)
    vals_off = [channel_at(p, seed=0, round_idx=r, sim=sim_off) for r in range(5)]
    check(all(v == float(p.channel_dbm) for v in vals_off),
          f"σ=0 时信道应全程恒定（{vals_off[0]:.2f} vs 基准 {p.channel_dbm:.2f}）")

    # 2) σ>0：确实随轮次变化，且始终落在 [low, high]
    sim_on = SimConfig(channel_drift_std=3.0)
    traj = [channel_at(p, seed=0, round_idx=r, sim=sim_on) for r in range(20)]
    check(len(set(np.round(traj, 9))) > 1,
          f"σ>0 时信道应随轮次变化（前 5 轮 {np.round(traj[:5], 2)}）")
    check(all(sim_on.channel_low_dbm <= v <= sim_on.channel_high_dbm for v in traj),
          "漂移后的信道必须落在 [channel_low_dbm, channel_high_dbm] 内")

    # 3) 纯函数性：同参数重复调用逐位相同（→ 串行/并行、服务器/客户端一致）
    again = [channel_at(p, seed=0, round_idx=r, sim=sim_on) for r in range(20)]
    check(np.array_equal(np.asarray(traj), np.asarray(again)),
          "同一 (种子, 客户端, 轮次) 重复调用必须逐位相同")

    # 4) 随机流确实按种子派生：不同种子给出不同轨迹
    traj_b = [channel_at(p, seed=1, round_idx=r, sim=sim_on) for r in range(20)]
    check(not np.array_equal(np.asarray(traj), np.asarray(traj_b)),
          "不同种子应给出不同的信道轨迹")

    # 5) walk 模式：随机游走同样有界、随时间变化
    sim_walk = SimConfig(channel_drift_std=3.0, channel_drift_mode="walk")
    walk = [channel_at(p, seed=0, round_idx=r, sim=sim_walk) for r in range(20)]
    check(all(sim_walk.channel_low_dbm <= v <= sim_walk.channel_high_dbm for v in walk),
          "walk 模式的信道也必须落在区间内")
    check(len(set(np.round(walk, 9))) > 1, "walk 模式也应随轮次变化")
    walk_again = [channel_at(p, seed=0, round_idx=r, sim=sim_walk) for r in range(20)]
    check(np.array_equal(np.asarray(walk), np.asarray(walk_again)),
          "walk 模式同样必须是纯函数（可复现）")


# --------------------------------------------------------------------------- #
# 5. 压缩往返与误差反馈
# --------------------------------------------------------------------------- #
def test_compression_roundtrip() -> None:
    """压缩 -> 服务器解压 的一致性；误差反馈是否符合论文公式。"""
    print("\n--- 压缩往返与误差反馈 ---")
    spec = ModelSpec(input_dim=20, hidden_dims=(16, 8), num_classes=6)
    rng = np.random.default_rng(4)
    delta = _random_params(spec, rng)

    # (a) scheme=none：解压必须完全等于原更新
    cfg_none = CompressionConfig(scheme="none")
    comp = AdaptiveCompressor(cfg_none, spec, client_id=0)
    upd = comp.compress(delta)
    rec = AdaptiveCompressor.decompress(upd, delta)
    max_err = max(float(np.max(np.abs(rec[k] - delta[k]))) for k in delta)
    check(max_err == 0.0, f"scheme=none 无损往返（最大误差 {max_err:.2e}）")
    check(upd.model_bytes == sum(v.size * 4 for v in delta.values()),
          "scheme=none 的 model_bytes 等于完整更新字节数")

    # (b) scheme=fedcare：往返形状正确、压缩确实减小
    cfg = CompressionConfig(scheme="fedcare", rho_base=0.1, rank=4)
    comp = AdaptiveCompressor(cfg, spec, client_id=0)
    upd = comp.compress(delta, channel_dbm=-70.0)
    rec = AdaptiveCompressor.decompress(upd, delta)
    check(set(rec.keys()) == set(delta.keys()), "解压后参数名与形状完整")
    check(all(rec[k].shape == delta[k].shape for k in delta), "解压后形状正确")
    check(upd.model_bytes < upd.raw_bytes,
          f"压缩有效: {upd.model_bytes} < {upd.raw_bytes} 字节")
    check(0.0 < upd.compression_ratio < 1.0,
          f"压缩比在 (0,1) 内: {upd.compression_ratio:.4f}")

    # (c) 误差反馈公式：e = a - g̃，且第二轮的目标 = Δw + e
    cfg_ef = CompressionConfig(scheme="fedcare", rho_base=0.1, rank=2,
                               use_error_feedback=True)
    comp_ef = AdaptiveCompressor(cfg_ef, spec, client_id=0)
    upd1 = comp_ef.compress(delta, channel_dbm=-70.0)
    g1 = AdaptiveCompressor.decompress(upd1, delta)
    err1 = {k: delta[k] - g1[k] for k in delta}
    # 与压缩器内部残差对比
    internal = comp_ef._error
    max_diff = max(float(np.max(np.abs(internal[k] - err1[k]))) for k in delta)
    check(max_diff < 1e-5, f"误差反馈残差 == Δw - g̃（最大偏差 {max_diff:.2e}）")

    # 关闭误差反馈时残差应为空
    cfg_noef = CompressionConfig(scheme="fedcare", use_error_feedback=False)
    comp_noef = AdaptiveCompressor(cfg_noef, spec, client_id=0)
    comp_noef.compress(delta, channel_dbm=-70.0)
    check(len(comp_noef._error) == 0, "关闭误差反馈后不保留残差")

    # (d) 误差反馈让「两轮累积」的传输信息更多（残差趋近于 0）
    comp2 = AdaptiveCompressor(cfg_ef, spec, client_id=0)
    resid_norms: List[float] = []
    for _ in range(3):
        u = comp2.compress(delta, channel_dbm=-70.0)
        g = AdaptiveCompressor.decompress(u, delta)
        resid_norms.append(float(np.sqrt(sum(np.sum((delta[k] - g[k]) ** 2) for k in delta))))
    # 注意：误差反馈是把「上一轮没传的部分」补上，因此单轮残差不会单调下降，
    # 但压缩器内部残差的范数应保持有界（不发散）
    check(all(np.isfinite(v) for v in resid_norms), f"多轮压缩残差有限: {[f'{v:.3f}' for v in resid_norms]}")


def test_topk_and_powersgd_schemes() -> None:
    """Top-k / PowerSGD 基线：压缩比与论文设定一致。"""
    print("\n--- Top-k / PowerSGD 基线 ---")
    spec = ModelSpec(input_dim=43, hidden_dims=(64, 32, 16), num_classes=6)
    rng = np.random.default_rng(5)
    delta = _random_params(spec, rng)
    total = sum(v.size for v in delta.values())

    # 注意：基线 Top-k 在论文中是「每轮独立压缩」，因此这里关闭误差反馈，
    # 使实际非零数严格等于 Σ floor(0.1 · d_ℓ)（便于逐元素核对）。
    # 取整方式必须显式指定为 floor：压缩器默认已是 round（config.py 的
    # compression.rounding），不显式指定会让本用例按 round 得到 Σ round(0.1·d_ℓ)。
    cfg_topk = CompressionConfig(
        scheme="topk", rho_base=0.1, use_error_feedback=False, rounding="floor"
    )
    upd = AdaptiveCompressor(cfg_topk, spec, client_id=0).compress(delta)
    nnz = sum(int(np.asarray(upd.payload[k][0]).size) for k in delta)
    expected = sum(int(np.floor(0.1 * v.size)) for v in delta.values())
    check(nnz == expected, f"Top-k 非零数 = Σ floor(0.1·d_ℓ)（{nnz} vs {expected}）")

    # 默认取整（round）语义：非零数 = Σ round(0.1·d_ℓ)，且逐层不少于 floor 的结果
    cfg_topk_round = CompressionConfig(
        scheme="topk", rho_base=0.1, use_error_feedback=False, rounding="round"
    )
    upd_r = AdaptiveCompressor(cfg_topk_round, spec, client_id=0).compress(delta)
    nnz_r = sum(int(np.asarray(upd_r.payload[k][0]).size) for k in delta)
    expected_r = sum(int(np.round(0.1 * v.size)) for v in delta.values())
    check(nnz_r == expected_r, f"Top-k(round) 非零数 = Σ round(0.1·d_ℓ)（{nnz_r} vs {expected_r}）")
    check(nnz_r >= nnz, f"round 保留的元素不少于 floor（{nnz_r} >= {nnz}）")
    check(approx(upd.model_bytes / upd.raw_bytes, nnz / total, 1e-6),
          "Top-k 压缩比 == 非零比例")

    cfg_psgd = CompressionConfig(scheme="powersgd", rank=8)
    upd2 = AdaptiveCompressor(cfg_psgd, spec, client_id=0).compress(delta)
    # 矩阵参数走低秩、向量参数完整传输
    kinds = set(upd2.kinds.values())
    check(kinds == {"lowrank", "dense"}, f"PowerSGD 编码方式: {kinds}")
    check(upd2.model_bytes < upd2.raw_bytes, "PowerSGD 确实降低了传输量")


# --------------------------------------------------------------------------- #
# 6. 客户端选择：子模性与贪心
# --------------------------------------------------------------------------- #
def _make_candidates(
    n: int, c: int, rng: np.random.Generator, *, seed: int = 0,
    energy_j: float = 1000.0,
) -> List[ClientCandidate]:
    """构造候选集（类别分布刻意偏斜，复现覆盖不足的困境）。

    ``energy_j`` 为每台设备的剩余电量，默认充裕；传入小值可制造
    「电量不足以支撑本轮训练」的候选（``est_learn_energy_j`` 取 5~20 J）。
    """
    out: List[ClientCandidate] = []
    for i in range(n):
        counts = rng.integers(0, 200, size=c).astype(np.float64)
        if i % 3 == 0:
            counts[-1] = 0.0        # 部分设备完全缺失稀有类
        out.append(
            ClientCandidate(
                client_id=i,
                class_counts=counts,
                energy_j=float(energy_j),
                energy_ratio=float(rng.uniform(0.2, 1.0)),
                n_samples=int(counts.sum()) + 100,
                uplink_mbps=5.0,
                channel_dbm=-75.0,
                est_learn_energy_j=float(rng.uniform(5.0, 20.0)),
                participations=0,
            )
        )
    return out


def _make_candidates_with_dead(
    n: int, c: int, rng: np.random.Generator, *, dead_ids: Sequence[int],
) -> List[ClientCandidate]:
    """指定若干台设备电量归零（``E_learn > e_i``，必然不可行）。"""
    cands = _make_candidates(n, c, rng)
    dead = {int(i) for i in dead_ids}
    for cand in cands:
        if cand.client_id in dead:
            cand.energy_j = 0.0
    return cands


def test_submodularity() -> None:
    """覆盖效用项 log(1+Σn) 的边际增益必须随集合增大而递减（次模性）。"""
    print("\n--- 子模性验证 ---")
    rng = np.random.default_rng(6)
    cands = _make_candidates(12, 5, rng)
    counts = np.vstack([c.class_counts for c in cands])

    def coverage(S: List[int]) -> float:
        totals = counts[S].sum(axis=0) if S else np.zeros(counts.shape[1])
        return float(np.sum(np.log1p(totals)))

    # 随机抽样验证：Δ(i|S) >= Δ(i|S∪T)
    violations = 0
    for _ in range(200):
        perm = rng.permutation(len(cands))
        S = list(perm[: rng.integers(0, 4)])
        T = list(perm[4: 4 + rng.integers(1, 4)])
        i = int(perm[-1])
        d_s = coverage(S + [i]) - coverage(S)
        d_st = coverage(sorted(set(S) | set(T) | {i})) - coverage(sorted(set(S) | set(T)))
        if d_s < d_st - 1e-9:
            violations += 1
    check(violations == 0, f"覆盖项是次模函数（200 次随机检验，违反 {violations} 次）")


# --------------------------------------------------------------------------- #
# 8b. Krum 鲁棒聚合（审稿意见 P0）
# --------------------------------------------------------------------------- #
def test_krum_selection() -> None:
    """Multi-Krum：从「正常更新 + 恶意偏移更新」中筛掉恶意更新。"""
    print("\n--- Krum 鲁棒聚合 ---")
    from fedcare.federated.server import krum_select_indices

    rng = np.random.default_rng(13)
    n_honest, n_bad, dim = 10, 2, 500
    honest = [rng.normal(0.0, 1.0, dim) for _ in range(n_honest)]
    bad = [rng.normal(50.0, 1.0, dim) for _ in range(n_bad)]
    vectors = honest + bad

    n_keep = len(vectors) - n_bad - 2
    keep = krum_select_indices(vectors, n_bad)
    check(len(keep) == n_keep, f"Krum 保留 n-f-2 = {n_keep} 个更新（得到 {len(keep)}）")
    check(all(i < n_honest for i in keep), "Krum 选出的更新全部来自正常客户端（恶意更新被剔除）")
    check(krum_select_indices(vectors, n_bad) == keep, "Krum 是确定性算符（同输入同保留集）")
    check(len(set(keep)) == len(keep), "Krum 不会重复保留同一个更新")

    keep0 = krum_select_indices(vectors, 0)
    check(len(keep0) == n_honest, f"f=0 时保留 n-2 = {n_honest} 个更新（得到 {len(keep0)}）")

    fallback = krum_select_indices(honest[:4], 999)
    check(fallback == [0, 1, 2, 3], "f 过大使保留数 <= 0 时退化为保留全部（不制造空聚合）")


def test_coverage_selection() -> None:
    """覆盖感知选择：选满 N_sel、覆盖增益为正、非 IID 下优于随机。"""
    print("\n--- 覆盖感知客户端选择 ---")
    rng = np.random.default_rng(7)
    cands = _make_candidates(30, 6, rng)
    cfg = SelectionConfig(strategy="coverage")

    diag = coverage_aware_select(
        cands, cfg=cfg, num_classes=6, n_select=10,
        energy_budget_j=1e9, min_clients=1,
    )
    check(len(diag.selected) == 10, f"选满 N_sel=10（得到 {len(diag.selected)}）")
    check(len(set(diag.selected)) == 10, "无重复选择")
    check(diag.coverage_gain() > 0, f"覆盖增益为正（{diag.coverage_gain():.4f}）")

    # 与随机选择对比：覆盖增益应更高
    gains_cov: List[float] = []
    gains_rnd: List[float] = []
    for s in range(20):
        r = np.random.default_rng(s)
        d1 = coverage_aware_select(cands, cfg=cfg, num_classes=6, n_select=10,
                                   energy_budget_j=1e9)
        d2 = random_select(cands, n_select=10, rng=r)
        gains_cov.append(d1.coverage_gain())
        gains_rnd.append(float(np.sum(np.log1p(d2.coverage_after))))
    check(np.mean(gains_cov) > np.mean(gains_rnd),
          f"覆盖感知的覆盖增益高于随机选择（{np.mean(gains_cov):.3f} vs {np.mean(gains_rnd):.3f}）")

    # 能量预算约束确实生效
    diag_b = coverage_aware_select(cands, cfg=cfg, num_classes=6, n_select=10,
                                   energy_budget_j=30.0, min_clients=1)
    check(diag_b.total_energy_j <= 30.0 + 1e-9,
          f"预算约束生效：总能耗 {diag_b.total_energy_j:.2f} <= 30.0")
    check(bool(diag_b.budget_binding), "预算受限时置 budget_binding=True")


def test_skip_infeasible_without_backfill() -> None:
    """电量不足的设备：抽中即出局、**不补位**（随机与覆盖感知两条路径必须一致）。"""
    print("\n--- 电量不足的设备不补位 ---")
    rng = np.random.default_rng(21)
    dead = (1, 5, 7, 10, 11)          # 复现用户给出的例子
    cands = _make_candidates_with_dead(30, 6, rng, dead_ids=dead)

    n_dead = sum(1 for c in cands if not c.feasible)
    check(n_dead == len(dead), f"构造出 {len(dead)} 台不可行设备（得到 {n_dead}）")

    # --- 覆盖感知路径 ---
    diag = coverage_aware_select(
        cands, cfg=SelectionConfig(strategy="coverage"), num_classes=6,
        n_select=10, energy_budget_j=1e9, min_clients=1,
    )
    check(diag.n_offered == 10, f"计划台数记为 10（得到 {diag.n_offered}）")
    check(len(diag.selected) == 10, f"可行设备充足时仍选满 10 台（得到 {len(diag.selected)}）")
    check(not (set(diag.selected) & set(dead)), "不可行设备未被选中")
    check(diag.shortfall() == 0, "可行设备充足时 shortfall 为 0")

    # 把可行设备砍到只剩 5 台：计划 10 台、实际只能 5 台，且不补位
    mostly_dead = _make_candidates_with_dead(
        30, 6, np.random.default_rng(23), dead_ids=tuple(i for i in range(30) if i not in (0, 2, 3, 4, 6))
    )
    n_alive = sum(1 for c in mostly_dead if c.feasible)
    check(n_alive == 5, f"构造出 5 台可行设备（得到 {n_alive}）")
    diag_s = coverage_aware_select(
        mostly_dead, cfg=SelectionConfig(strategy="coverage"), num_classes=6,
        n_select=10, energy_budget_j=1e9, min_clients=1,
    )
    check(len(diag_s.selected) == 5,
          f"可行设备仅 5 台时实际参与 5 台（得到 {len(diag_s.selected)}）")
    check(diag_s.n_offered == 10, f"计划台数仍记为 10（得到 {diag_s.n_offered}）")
    check(diag_s.shortfall() == 5, f"shortfall == 10-5 = 5（得到 {diag_s.shortfall()}）")
    check(diag_s.n_infeasible == 25, f"出局台数记为 25（得到 {diag_s.n_infeasible}）")
    check(all(not c.feasible for c in mostly_dead if c.client_id in diag_s.selected) is False,
          "参与设备全部来自可行集合")
    check(all(any(c.client_id == cid and c.feasible for c in mostly_dead)
              for cid in diag_s.selected), "参与设备逐台核验为可行")

    # 预算耗尽路径：预算只够约 3 台时提前停止（旧实现在此会放宽预算凑 N_min）
    rich = _make_candidates(30, 6, np.random.default_rng(24))
    diag_b = coverage_aware_select(
        rich, cfg=SelectionConfig(strategy="coverage"), num_classes=6,
        n_select=10, energy_budget_j=25.0, min_clients=1,
    )
    check(len(diag_b.selected) < 10,
          f"预算不足时不会凑满 10 台（得到 {len(diag_b.selected)}）")
    check(diag_b.budget_binding, "预算不足时 budget_binding=True")
    check(diag_b.shortfall() == 10 - len(diag_b.selected), "预算路径 shortfall 与计划-实际一致")
    spent = sum(c.est_learn_energy_j for c in rich if c.client_id in set(diag_b.selected))
    check(spent <= 25.0 + 1e-9, f"实际消耗不超预算（{spent:.2f} <= 25.00）")

    # --- 随机路径（基线）：抽中不可行设备即出局，不补位 ---
    all_dead = _make_candidates_with_dead(20, 6, np.random.default_rng(22),
                                          dead_ids=tuple(range(20)))
    diag_all_dead = random_select(all_dead, n_select=10, rng=np.random.default_rng(0))
    check(diag_all_dead.selected == [],
          f"全部设备不可行时随机选择返回空（得到 {diag_all_dead.selected}）")
    check(diag_all_dead.shortfall() == 10,
          f"全部出局时 shortfall == 10（得到 {diag_all_dead.shortfall()}）")

    # 固定随机流：抽中哪些就是哪些，其中不可行的被剔除
    rs_rng = np.random.default_rng(123)
    diag_r = random_select(cands, n_select=10, rng=rs_rng)
    drawn = np.random.default_rng(123).choice(
        np.array([c.client_id for c in cands], dtype=np.int64), size=10, replace=False
    )
    expected = [int(v) for v in drawn if int(v) not in set(dead)]
    check(diag_r.selected == expected,
          f"随机路径：抽中 {[int(v) for v in drawn]} -> 参与 {diag_r.selected}（期望 {expected}）")
    check(diag_r.n_offered == 10, f"计划台数记为 10（得到 {diag_r.n_offered}）")
    check(diag_r.n_infeasible == len(set(int(v) for v in drawn) & set(dead)),
          f"n_infeasible 与抽中集合中的死设备数一致（得到 {diag_r.n_infeasible}）")
    check(diag_r.shortfall() == len(set(int(v) for v in drawn) & set(dead)),
          "随机路径 shortfall == 抽中且出局的台数")

    # 诊断字段可序列化（会写进逐轮 CSV）
    for key in ("n_selected", "n_offered", "n_infeasible", "shortfall"):
        check(key in diag_r.to_dict(), f"to_dict() 含字段 {key}")

    # 电量充足时，随机路径与改动前逐位一致（RNG 流未变）
    rich = _make_candidates(30, 6, np.random.default_rng(21))
    diag_rich = random_select(rich, n_select=10, rng=np.random.default_rng(7))
    legacy = np.random.default_rng(7).choice(
        np.array([c.client_id for c in rich], dtype=np.int64), size=10, replace=False
    )
    check(diag_rich.selected == [int(v) for v in legacy],
          "电量充足时随机选择结果与旧实现逐位一致（K 台、同序）")
    check(diag_rich.shortfall() == 0, "电量充足时 shortfall 为 0")


def test_fairness_boost() -> None:
    """公平性调整：参与次数少的设备获得更大 boost。"""
    print("\n--- 公平性调整 ---")
    cands = _make_candidates(10, 3, np.random.default_rng(8))
    for i, c in enumerate(cands):
        c.participations = i  # 0..9，均值 4.5
    boost = fairness_boost(cands, beta_fair=0.2)
    check(boost[0] > boost[-1], f"参与少的设备 boost 更大（{boost[0]:.4f} > {boost[-1]:.4f}）")
    check(bool(np.all(boost >= 0)) and float(np.max(boost)) <= 0.2 + 1e-9,
          "boost 落在 [0, β_fair] 区间内（三维加权后仍不超过 β_fair）")
    # 参与次数高于均值的设备不应获得补偿
    p = np.array([c.participations for c in cands], dtype=float)
    above = p > p.mean()
    check(bool(np.all(boost[above] <= 1e-12)), "参与次数高于均值的设备 boost 为 0")
    # 同一参与缺口下，持有稀有类更多的设备应获得更大的补偿
    cands2 = _make_candidates(3, 3, np.random.default_rng(9))
    # 类别 0 的总样本数最少，视为稀有类
    cands2[0].class_counts = np.array([5.0, 500.0, 500.0])    # 持有稀有类、参与不足
    cands2[1].class_counts = np.array([0.0, 500.0, 500.0])    # 不持有稀有类、参与不足
    cands2[2].class_counts = np.array([0.0, 500.0, 500.0])    # 参与充分，把均值抬起来
    cands2[0].participations = 0
    cands2[1].participations = 0
    cands2[2].participations = 30
    for _c in cands2:
        _c.energy_ratio = 0.5   # 固定电量，隔离能量维度，仅比较稀有类维度
    b2 = fairness_boost(cands2, beta_fair=0.2)
    check(b2[0] > b2[1], f"持有稀有类的设备补偿更大（{b2[0]:.4f} > {b2[1]:.4f}）")


# --------------------------------------------------------------------------- #
# 7. 能耗模型
# --------------------------------------------------------------------------- #
def test_energy() -> None:
    """能耗：三项之和 == 总能耗；档位分配符合论文比例。"""
    print("\n--- 能耗模型 ---")
    sim = SimConfig()
    tiers = device_tier_indices(50, sim.tier_ratios, rng=np.random.default_rng(9))
    counts = np.bincount(tiers, minlength=3)
    check(tuple(counts) == (9, 13, 28),
          f"N=50 时档位分配 18%/26%/56% -> {tuple(counts)}（期望 9/13/28）")

    profs = build_device_profiles(sim, num_clients=50, rng=np.random.default_rng(10))
    check(len(profs) == 50, "生成 50 台设备")
    check(all(p.freq_ghz in (1.2, 0.8, 0.5) for p in profs), "频率取自三档取值")
    check(all(sim.channel_low_dbm <= p.channel_dbm <= sim.channel_high_dbm for p in profs),
          f"信道质量落在 [{sim.channel_low_dbm}, {sim.channel_high_dbm}] dBm")
    check(all(p.energy_ratio == 1.0 for p in profs), "初始电量比例为 1.0")

    # 计算能耗量级 —— 用论文 κ 原值（1e-28 @ Hz ≡ 1e-10 @ GHz），不做任何修正。
    #
    # 论文表 6 报告 FedAvg 计算能耗 172.4 J/轮，但**未给出精确的 |D_i|**。
    # 反推可知 172.4 J 对应 |D_i| ≈ 20000（论文 5.1.1 设定的上界）：
    #   1e-10 × 0.5656 × 1e6 × 3 × 20000 × 50 ≈ 169.7 J
    # 因此下面同时验证两个样本量下的量级，确认「论文 κ 与表 6 自洽」。
    energy_cfg = EnergyConfig()
    check(approx(energy_cfg.kappa, 1e-10, 1e-12),
          f"κ 使用论文原值换算到 GHz 口径（1e-28 × 1e18 = 1e-10，得到 "
          f"{energy_cfg.kappa:.3e}）")
    spec = ModelSpec(input_dim=43, hidden_dims=(64, 32, 16), num_classes=6)
    cycles = cycles_per_sample(spec, energy_cfg)

    def _fedavg_compute_j(n_per_client: int) -> float:
        return sum(
            compute_energy_j(freq_ghz=p.freq_ghz, cycles=cycles, local_epochs=3,
                             n_samples=n_per_client, kappa=energy_cfg.kappa)
            for p in profs
        )

    j_14340 = _fedavg_compute_j(14340)
    j_20000 = _fedavg_compute_j(20000)
    check(115.0 < j_14340 < 130.0,
          f"|D_i|=14340 时计算能耗 {j_14340:.1f} J（论文 κ 原值下的解析结果）")
    check(160.0 < j_20000 < 180.0,
          f"|D_i|=20000 时计算能耗 {j_20000:.1f} J，"
          f"与论文表 6 的 172.4 J 相差 {abs(j_20000 - 172.4) / 172.4 * 100:.1f}%")

    # 通信能耗（含字节→比特换算因子 8）
    e_comm = comm_energy_j(uplink_bytes=7352, downlink_bytes=7424,
                           uplink_mbps=5.0, downlink_mbps=5.0,
                           p_tx=0.5, p_rx=0.1)
    # 与 comm_energy_j 一致：MB 按 SI（10^6 字节）换算，速率按 Mbps（10^6 bit/s）
    manual = 8.0 * (0.5 * (7352 / 1e6) / 5.0 + 0.1 * (7424 / 1e6) / 5.0)
    check(approx(e_comm, manual, 1e-9), "通信能耗公式与手算一致（含 ×8 字节→比特）")

    # cycles_per_sample 自动推算
    cfg_auto = EnergyConfig(cycles_per_sample=None)
    c_auto = cycles_per_sample(spec, cfg_auto)
    check(approx(c_auto, spec.macs_per_sample() * 2.0, 1e-9),
          f"cycles_per_sample=None 时按模型 MAC 自动推算（{c_auto:.0f}）")


def test_energy_is_pure_analytic() -> None:
    """回归测试：能耗模型**只含物理参数**，不得引入标定/拟合系数。

    背景：早期版本为了凑论文表格，引入过 ``comm_scale``（通信能耗缩放）与
    ``base_energy_per_sample``（基础能耗系数）两个反解出来的拟合参数。
    在得知论文数值本身是投稿前的估算值后，这些参数被移除——
    用编造的数字去标定模型、再用模型"复现"那些数字，是循环论证。

    本测试锁定三条不变量：

    1. 能耗的每一项都随**物理量**变化，而不随"论文报告值"变化；
    2. 改 ``reference_*`` 字段**不影响**任何计算结果（只影响对照展示）；
    3. 静态能耗默认关闭（``static_power_w = 0``），且开启后与训练时长成正比。
    """
    print("\n--- 能耗模型为纯解析（回归测试） ---")
    from fedcare.federated.energy import compare_with_paper, static_energy_j

    spec = ModelSpec(input_dim=43, hidden_dims=(64, 32, 16), num_classes=6)
    n = 15000
    cycles = cycles_per_sample(spec, EnergyConfig())

    # 1) 计算能耗 = κ·f²·C·E_local·|D_i|，逐因子可验证
    c = EnergyConfig()
    e1 = compute_energy_j(freq_ghz=1.0, cycles=cycles, local_epochs=3,
                          n_samples=n, kappa=c.kappa)
    e2 = compute_energy_j(freq_ghz=2.0, cycles=cycles, local_epochs=3,
                          n_samples=n, kappa=c.kappa)
    check(approx(e2 / e1, 4.0, 1e-9), f"能耗 ∝ f²（2 倍频率 -> 4 倍能耗：{e2/e1:.4f}）")
    e3 = compute_energy_j(freq_ghz=1.0, cycles=cycles, local_epochs=3,
                          n_samples=2 * n, kappa=c.kappa)
    check(approx(e3 / e1, 2.0, 1e-9), "能耗 ∝ |D_i|")
    e4 = compute_energy_j(freq_ghz=1.0, cycles=cycles, local_epochs=6,
                          n_samples=n, kappa=c.kappa)
    check(approx(e4 / e1, 2.0, 1e-9), "能耗 ∝ E_local")

    # 2) 改论文参考值不得影响任何计算
    c_ref_a = EnergyConfig()
    c_ref_b = EnergyConfig()
    c_ref_b.reference_fedavg_j = 9999.0
    c_ref_b.reference_fedcare_j = 1111.0
    e_a = compute_energy_j(freq_ghz=1.0, cycles=cycles, local_epochs=3,
                           n_samples=n, kappa=c_ref_a.kappa)
    e_b = compute_energy_j(freq_ghz=1.0, cycles=cycles, local_epochs=3,
                           n_samples=n, kappa=c_ref_b.kappa)
    check(approx(e_a, e_b, 1e-12), "修改论文参考值不影响能耗计算（只影响对照展示）")

    cmp = compare_with_paper(measured_fedavg_j=120.0, measured_fedcare_j=60.0,
                             cfg=c_ref_a, n_clients=50, n_selected=20)
    ref_avg = float(c_ref_a.reference_fedavg_j)
    ref_care = float(c_ref_a.reference_fedcare_j)
    check(approx(cmp["fedavg_rel_dev"], (120.0 - ref_avg) / ref_avg, 1e-9),
          "对照函数正确给出与论文值的相对偏差")
    check(approx(cmp["paper_ratio"], ref_care / ref_avg, 1e-9), "论文报告的比值正确")

    # 3) 静态能耗默认关闭，开启后 ∝ 训练时长
    check(approx(static_energy_j(c, n_samples=n, freq_ghz=1.0, cycles=cycles,
                                 local_epochs=3), 0.0, 1e-12),
          "static_power_w=0（默认）时不建模静态能耗")
    c_static = EnergyConfig()
    c_static.static_power_w = 0.033          # 3.3 V × 10 mA 漏电
    t_1ghz = static_energy_j(c_static, n_samples=n, freq_ghz=1.0,
                             cycles=cycles, local_epochs=3)
    t_2ghz = static_energy_j(c_static, n_samples=n, freq_ghz=2.0,
                             cycles=cycles, local_epochs=3)
    expect = 0.033 * (cycles * 3 * n) / (1.0 * 1e9)
    check(approx(t_1ghz, expect, 1e-9),
          f"静态能耗 = P_static × t（期望 {expect:.4f} J，得到 {t_1ghz:.4f} J）")
    check(approx(t_1ghz / t_2ghz, 2.0, 1e-9),
          "静态能耗与频率成反比（频率越高训练越快、静态消耗越少）")


# --------------------------------------------------------------------------- #
# 8. 指标
# --------------------------------------------------------------------------- #
def test_metrics() -> None:
    """分类指标：与手算一致。"""
    print("\n--- 分类指标 ---")
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    cm = confusion_matrix(y_true, y_pred, 3)
    check(cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]], f"混淆矩阵正确: {cm.tolist()}")

    prec, rec, f1, sup = per_class_prf(cm)
    check(approx(prec[0], 0.5) and approx(rec[0], 0.5) and approx(f1[0], 0.5),
          "类别 0: P=R=F1=0.5")
    check(approx(prec[1], 2 / 3) and approx(rec[1], 1.0),
          "类别 1: P=2/3, R=1.0")
    check(tuple(sup) == (2, 2, 2), "support 正确")

    rep = evaluate_predictions(y_true, y_pred, class_names=["A", "B", "C"])
    check(approx(rep.accuracy, 4 / 6), f"准确率 = 4/6（得到 {rep.accuracy:.4f}）")
    manual_macro = float(np.mean(f1))
    check(approx(rep.macro_f1, manual_macro), "宏 F1 == 各类 F1 均值")

    # 类别子集宏 F1
    sub = macro_f1_over_classes(rep, ["A", "B"])
    check(approx(sub, float(np.mean([f1[0], f1[1]]))), "指定类别的宏 F1 正确")
    check(np.isnan(macro_f1_over_classes(rep, ["NotExist"])), "不存在的类别返回 NaN")

    # 空类别（真值与预测都不出现）F1 = 0
    rep2 = evaluate_predictions(np.array([0, 0]), np.array([0, 0]), class_names=["A", "B"])
    check(rep2.per_class["B"]["f1"] == 0.0, "未出现的类别 F1 = 0（与 sklearn 约定一致）")


# --------------------------------------------------------------------------- #
# 9. MLP 前向/反向
# --------------------------------------------------------------------------- #
def test_mlp_gradient() -> None:
    """梯度数值检验：解析梯度与中心差分一致（反向传播正确性的硬证据）。

    说明
    ----
    有限差分的精度受「截断误差（∝ ε²）与舍入误差（∝ 1/ε）」的双重制约，
    因此在 float64 参数下 ``ε = 1e-5`` 是本问题的最佳折中。
    判据采用**相对范数误差** ``‖g_a − g_n‖ / (‖g_a‖ + ‖g_n‖)``，
    它比逐元素相对误差稳健得多（逐元素判据会被接近 0 的分量放大）。
    """
    print("\n--- MLP 梯度数值检验 ---")
    spec = ModelSpec(input_dim=6, hidden_dims=(5, 4), num_classes=3, dropout=0.0)
    rng = np.random.default_rng(11)
    # 用 float64 参数做检验，避免 float32 舍入淹没梯度信号
    params = OrderedDict(
        (k, v.astype(np.float64)) for k, v in init_params(spec, rng).items()
    )
    model = MLP(spec)
    X = rng.standard_normal((8, 6))
    y = rng.integers(0, 3, size=8).astype(np.int64)

    loss0, grads = model.loss_and_grads(params, X, y)
    check(np.isfinite(loss0), f"损失有限（{loss0:.4f}）")

    eps = 1e-5
    worst = 0.0
    worst_name = ""
    for name in params:
        flat = params[name].ravel()
        numeric = np.zeros(flat.size, dtype=np.float64)
        for j in range(flat.size):
            orig = flat[j]
            flat[j] = orig + eps
            lp, _ = model.loss_and_grads(params, X, y)
            flat[j] = orig - eps
            lm, _ = model.loss_and_grads(params, X, y)
            flat[j] = orig
            numeric[j] = (lp - lm) / (2 * eps)
        analytic = np.asarray(grads[name], dtype=np.float64).ravel()
        rel = float(np.linalg.norm(analytic - numeric) /
                    max(np.linalg.norm(analytic) + np.linalg.norm(numeric), 1e-12))
        if rel > worst:
            worst, worst_name = rel, name
    check(worst < 2e-2,
          f"解析梯度与中心差分一致（最大相对范数误差 {worst:.2e} @ {worst_name}）")

    # 拆分验证：单层线性模型的梯度误差应更小（无 ReLU 链式误差累积）
    spec_lin = ModelSpec(input_dim=6, hidden_dims=(), num_classes=3, dropout=0.0)
    params_lin = OrderedDict(
        (k, v.astype(np.float64)) for k, v in init_params(spec_lin, rng).items()
    )
    model_lin = MLP(spec_lin)
    _, grads_lin = model_lin.loss_and_grads(params_lin, X, y)
    worst_lin = 0.0
    for name in params_lin:
        flat = params_lin[name].ravel()
        numeric = np.zeros(flat.size)
        for j in range(flat.size):
            orig = flat[j]
            flat[j] = orig + eps
            lp, _ = model_lin.loss_and_grads(params_lin, X, y)
            flat[j] = orig - eps
            lm, _ = model_lin.loss_and_grads(params_lin, X, y)
            flat[j] = orig
            numeric[j] = (lp - lm) / (2 * eps)
        analytic = np.asarray(grads_lin[name], dtype=np.float64).ravel()
        worst_lin = max(worst_lin, float(
            np.linalg.norm(analytic - numeric) /
            max(np.linalg.norm(analytic) + np.linalg.norm(numeric), 1e-12)
        ))
    check(worst_lin < 1e-2, f"单层线性模型梯度误差 {worst_lin:.2e} < 1e-2")

    # softmax 交叉熵的数值性质
    logits = np.array([[10.0, 0.0, 0.0]])
    loss_one, grad_one = softmax_cross_entropy(logits, np.array([0]))
    check(loss_one < 1e-3, f"单样本高置信度正确预测的损失接近 0（{loss_one:.2e}）")
    check(bool(np.all(np.isfinite(grad_one))), "梯度有限（数值稳定）")

    # 批次平均：一半确定正确 + 一半均匀分布 -> 损失 = (≈0 + ln3) / 2
    logits2 = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    loss_two, _ = softmax_cross_entropy(logits2, np.array([0, 0]))
    expected_two = (float(-np.log(np.exp(10.0) / (np.exp(10.0) + 2.0))) + float(np.log(3.0))) / 2.0
    check(approx(loss_two, expected_two, 1e-9),
          f"批次平均损失 == (ln3 + ln(1+2e^-10))/2（得到 {loss_two:.6f}，期望 {expected_two:.6f}）")

    big = np.array([[1000.0, -1000.0]])
    loss_b, grad_b = softmax_cross_entropy(big, np.array([0]))
    check(np.isfinite(loss_b) and np.all(np.isfinite(grad_b)),
          "极大 logits 不产生 NaN/Inf（max 平移生效）")


def test_sgd_and_lr() -> None:
    """SGD 更新方向与学习率调度。"""
    print("\n--- SGD 与学习率调度 ---")
    params: "OrderedDict[str, np.ndarray]" = OrderedDict(w=np.ones(3, dtype=np.float32))
    grads: "OrderedDict[str, np.ndarray]" = OrderedDict(w=np.ones(3, dtype=np.float32))
    SGD(lr=0.1, momentum=0.0).step(params, grads)
    check(bool(np.allclose(params["w"], 0.9)), f"无动量 SGD: w <- w - lr·g（得到 {params['w']}）")

    params2: "OrderedDict[str, np.ndarray]" = OrderedDict(w=np.zeros(1, dtype=np.float32))
    opt = SGD(lr=1.0, momentum=0.9)
    for _ in range(2):
        opt.step(params2, OrderedDict(w=np.ones(1, dtype=np.float32)))
    # v1 = 1, w = -1 ; v2 = 0.9*1+1 = 1.9, w = -1-1.9 = -2.9
    check(approx(float(params2["w"][0]), -2.9, 1e-5),
          f"动量累积正确（期望 -2.9，得到 {float(params2['w'][0]):.4f}）")

    # 学习率调度
    def lr(r: int) -> float:
        return lr_schedule(r, base_lr=0.01, warmup_rounds=10,
                           cosine_end_round=50, min_lr=1e-4)

    lr0, lr9, lr10, lr50, lr99 = lr(0), lr(9), lr(10), lr(50), lr(99)
    check(approx(lr0, 0.001, 1e-9), f"预热第 0 轮 lr = η0/10（得到 {lr0:.6f}）")
    check(approx(lr9, 0.01, 1e-9), f"预热结束 lr = η0（得到 {lr9:.6f}）")
    check(approx(lr10, 0.01, 1e-9), f"余弦起点 lr = η0（得到 {lr10:.6f}）")
    check(approx(lr50, 1e-4, 1e-9), f"余弦终点 lr = η_min（得到 {lr50:.6f}）")
    check(approx(lr99, 1e-4, 1e-9), f"终点之后保持 η_min（得到 {lr99:.6f}）")
    check(lr10 > lr(20) > lr(40) > lr50,
          f"余弦段单调下降（{lr10:.5f} > {lr(20):.5f} > {lr(40):.5f} > {lr50:.5f}）")


def test_mlp_learns() -> None:
    """端到端可学习性：在可分数据上损失必须下降。"""
    print("\n--- MLP 可学习性 ---")
    rng = np.random.default_rng(12)
    n, d, c = 600, 10, 3
    centers = rng.standard_normal((c, d)) * 3.0
    y = rng.integers(0, c, size=n)
    X = (centers[y] + rng.standard_normal((n, d))).astype(np.float32)

    spec = ModelSpec(input_dim=d, hidden_dims=(16, 8), num_classes=c, dropout=0.0)
    params = init_params(spec, rng)
    model = MLP(spec)
    opt = SGD(lr=0.05, momentum=0.9)
    loss0, _ = model.loss_and_grads(params, X, y)
    for _ in range(40):
        for start in range(0, n, 64):
            xb, yb = X[start:start + 64], y[start:start + 64]
            _, g = model.loss_and_grads(params, xb, yb, rng=rng)
            opt.step(params, g)
    loss1, _ = model.loss_and_grads(params, X, y)
    acc = float(np.mean(model.predict(params, X) == y))
    check(loss1 < loss0 * 0.5, f"损失下降: {loss0:.4f} -> {loss1:.4f}")
    check(acc > 0.95, f"可分数据上准确率 > 95%（得到 {acc:.4f}）")


# --------------------------------------------------------------------------- #
# 10. 上行口径一致性
# --------------------------------------------------------------------------- #
def test_uplink_caliber_consistency() -> None:
    """口径回归：通信口径 == 能耗口径；真实传输 = 通信口径 + 索引 + 头；下行不含协议头。"""
    print("\n--- 上行口径一致性 ---")
    from fedcare.federated.comm import (
        CommConfig,
        downlink_bytes_per_client,
        paper_uplink_bytes,
        payload_overhead_bytes,
    )

    spec = ModelSpec(input_dim=43, hidden_dims=(64, 32, 16), num_classes=6)
    cfg_comm = CommConfig()
    delta = _random_params(spec, np.random.default_rng(41))

    for scheme in ("none", "topk", "powersgd", "fedcare"):
        comp = AdaptiveCompressor(CompressionConfig(scheme=scheme), spec, client_id=0)
        upd = comp.compress(delta, channel_dbm=-70.0)
        paper = paper_uplink_bytes(upd, delta)
        check(paper == upd.model_bytes,
              f"{scheme}: 上行载荷口径({paper}) 必须等于能耗使用的 model_bytes({upd.model_bytes})")
        true_bytes = paper + payload_overhead_bytes(upd, cfg_comm)
        check(true_bytes >= paper,
              f"{scheme}: 真实传输({true_bytes}) 不得小于上行载荷({paper})")

    check(downlink_bytes_per_client(spec, cfg_comm) == spec.total_params() * 4,
          "下行广播只计模型参数（不含协议头）")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 78)
    print("FedCARE 核心算法单元测试")
    print("=" * 78)
    test_topk_mask()
    test_low_rank()
    test_layer_ratios()
    test_channel_retention()
    test_channel_drift_is_pure_and_consistent()
    test_compression_roundtrip()
    test_topk_and_powersgd_schemes()
    test_submodularity()
    test_krum_selection()
    test_coverage_selection()
    test_skip_infeasible_without_backfill()
    test_fairness_boost()
    test_energy()
    test_energy_is_pure_analytic()
    test_metrics()
    test_mlp_gradient()
    test_sgd_and_lr()
    test_mlp_learns()
    test_uplink_caliber_consistency()
    print("\n" + "=" * 78)
    if FAILURES:
        print(f"[失败] 共 {len(FAILURES)} 项未通过：")
        for f in FAILURES:
            print("   -", f)
        return 1
    print("[通过] 全部核心算法测试通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
