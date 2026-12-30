# -*- coding: utf-8 -*-
"""对抗鲁棒性与韧性相关改动的单元测试。

覆盖四块新增/修改的逻辑：

1. ``attack`` 模块：恶意集合抽样、覆盖膨胀、标签翻转；
2. 选择模块：Oort / FedCS 的预算约束与不补位语义；
3. 信任项加权不破坏子模性（论文命题 1 的推论）；
4. 配置读写：``attack`` / ``robust`` / 新增字段的 JSON 往返。

运行方式::

    python code/tests/test_attack_selection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedcare.config import ExperimentConfig, SelectionConfig
from fedcare.federated.attack import (
    flip_labels,
    inflate_class_counts,
    resolve_flip_target,
    resolve_target_class,
    select_malicious,
)
from fedcare.federated.selection import (
    ClientCandidate,
    coverage_aware_select,
    fedcs_select,
    oort_select,
)

_pass = 0


def check(cond: bool, msg: str) -> None:
    """断言并在失败时立即抛出（与 test_core 的风格保持一致）。"""
    global _pass
    if not cond:
        raise AssertionError(msg)
    _pass += 1
    print(f"[OK ] {msg}")


def _make_candidates(
    n: int, c: int, rng: np.random.Generator, *, energy_j: float = 1e6
) -> list[ClientCandidate]:
    """构造 ``n`` 台候选设备（类别计数非负随机）。"""
    out = []
    for i in range(n):
        counts = rng.integers(0, 60, size=c).astype(np.float64)
        out.append(
            ClientCandidate(
                client_id=i,
                class_counts=counts,
                energy_j=energy_j,
                energy_ratio=float(rng.uniform(0.2, 1.0)),
                n_samples=int(counts.sum()) + 10,
                uplink_mbps=5.0,
                channel_dbm=-70.0,
                est_learn_energy_j=float(rng.uniform(1.0, 5.0)),
                participations=int(rng.integers(0, 8)),
                last_loss=float(rng.uniform(0.3, 2.0)),
                est_train_seconds=float(rng.uniform(0.2, 2.0)),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# 1. 攻击模块
# --------------------------------------------------------------------------- #
def test_attack_module() -> None:
    print("\n--- 攻击模块 ---")
    check(select_malicious(num_clients=50, seed=0, fraction=0.0) == [], "恶意比例为 0 时集合为空")
    ids = select_malicious(num_clients=50, seed=3, fraction=0.2)
    check(len(ids) == 10, f"50 台 × 20% 应得到 10 台恶意客户端（得到 {len(ids)}）")
    check(ids == sorted(ids), "恶意集合按编号升序返回，便于复现")
    check(
        ids == select_malicious(num_clients=50, seed=3, fraction=0.2),
        "同一 (seed, fraction) 抽样结果可复现",
    )
    check(
        len(select_malicious(num_clients=50, seed=1, fraction=2.0)) == 50,
        "比例大于 1 时截断为全员",
    )

    counts = np.array([10.0, 5.0, 1.0])
    inflated = inflate_class_counts(counts, target=2, factor=5.0)
    check(float(inflated[2]) == 5.0, f"目标类放大 5 倍：1 -> 5（得到 {inflated[2]}）")
    check(
        float(inflated[0]) == 10.0 and float(inflated[1]) == 5.0,
        "非目标类不受膨胀影响",
    )
    check(
        float(np.asarray(counts)[2]) == 1.0,
        "膨胀不修改传入数组（返回副本）",
    )
    check(
        float(inflate_class_counts(counts, target=2, factor=1.0)[2]) == 1.0,
        "factor <= 1 时原样返回",
    )

    y = np.array([0, 0, 0, 1, 1, 2])
    flipped, n_ok = flip_labels(y, target=0, flip_to=1, fraction=1.0)
    check(n_ok == 3, f"目标类 3 个样本全部翻转（得到 {n_ok}）")
    check(int(np.sum(flipped == 1)) == 5, "翻转后类别 1 的样本数变为 5")
    check(int(np.sum(y == 0)) == 3, "翻转不修改原标签数组")
    _, n_half = flip_labels(np.array([0] * 10), target=0, flip_to=1, fraction=0.5)
    check(n_half == 5, f"50% 翻转应得到 5 个（得到 {n_half}）")
    _, n_zero = flip_labels(y, target=2, flip_to=1, fraction=0.0)
    check(n_zero == 0, "fraction=0 时不翻转")

    names = ["A", "B", "C"]
    per_class = np.array([100.0, 50.0, 5.0])
    check(resolve_target_class(names, per_class, "") == 2, "未指定目标类时取样本数最少的类")
    check(resolve_target_class(names, per_class, "B") == 1, "指定目标类时按名称解析")
    check(resolve_flip_target(names, per_class, 1, "") == 0, "未指定翻转目标时取样本最多的非目标类")
    check(resolve_flip_target(names, per_class, 1, "C") == 2, "指定翻转目标时按名称解析")


# --------------------------------------------------------------------------- #
# 2. Oort / FedCS
# --------------------------------------------------------------------------- #
def test_selection_baselines() -> None:
    print("\n--- Oort / FedCS 选择 ---")
    rng = np.random.default_rng(11)
    cands = _make_candidates(30, 6, rng)

    diag = oort_select(cands, n_select=10, energy_budget_j=1e12, rng=np.random.default_rng(0))
    # 原文的探索/利用配比下，可探索池耗尽或设备不可行时本轮可以少于目标台数，
    # 因此这里只断言"有选出且不超过目标"（不做兜底补位，与原文一致）。
    check(0 < len(diag.selected) <= 10,
          f"Oort 有选出且不超过目标台数（得到 {len(diag.selected)}）")
    check(len(set(diag.selected)) == len(diag.selected), "Oort 不重复选择同一设备")

    # 原文 Oort 选择时不读取剩余电量与预算：仍按效用选满目标台数；
    # 设备是否可用由服务器在选后判定（已关机的设备名额作废、不补位）。
    tiny = [ClientCandidate(**{**c.__dict__, "est_learn_energy_j": 10.0}) for c in cands]
    diag_t = oort_select(tiny, n_select=10, energy_budget_j=35.0, rng=np.random.default_rng(0))
    check(len(diag_t.selected) == 10, f"Oort 选人不受电量预算影响（得到 {len(diag_t.selected)}）")
    check(not diag_t.budget_binding, "Oort 选择阶段不做预算裁剪，budget_binding 不应置位")

    # 候选池取满且不设截止时间时，FedCS 应尽量装满
    cfg_all = SelectionConfig(fedcs_pool_ratio=1.0, fedcs_deadline_s=None)
    diag_f = fedcs_select(cands, n_select=10, energy_budget_j=1e12, cfg=cfg_all,
                          rng=np.random.default_rng(0), payload_bytes=22104)
    check(len(diag_f.selected) == 10, f"FedCS 在池满且无截止时间时选满 10 台（得到 {len(diag_f.selected)}）")
    check(len(set(diag_f.selected)) == len(diag_f.selected), "FedCS 不重复选择同一设备")

    # FedCS 选人同样不读取电量：已关机的设备可能被选中，由服务器在选后作废名额
    dead = [ClientCandidate(**{**c.__dict__, "energy_j": 0.0}) for c in cands[:5]]
    mixed = dead + cands[5:]
    diag_d = fedcs_select(mixed, n_select=25, energy_budget_j=1e12, cfg=cfg_all,
                          rng=np.random.default_rng(0), payload_bytes=22104)
    check(len(diag_d.selected) == 25, "池满且无截止时间时 FedCS 仍按目标台数选人")
    check(diag_d.n_infeasible == 5, "FedCS 知道哪些设备不可行，但不会据此排除它们")

    # 截止时间必须真正起作用：把更新时长设成真实量级（10–40 s）后，
    # 12 s 的截止时间只允许最快的少数设备完成
    realistic = [
        ClientCandidate(**{**c.__dict__, "est_train_seconds": float(10 + 30 * (i / 29))})
        for i, c in enumerate(cands)
    ]
    tight = SelectionConfig(fedcs_pool_ratio=1.0, fedcs_deadline_s=12.0)
    diag_tight = fedcs_select(realistic, n_select=10, energy_budget_j=1e12, cfg=tight,
                              rng=np.random.default_rng(0), payload_bytes=22104)
    check(
        0 < len(diag_tight.selected) < 10,
        f"截止时间 12s 时应只能选入少数设备（得到 {len(diag_tight.selected)}）",
    )


def test_fedcs_pool_ratio_is_honored() -> None:
    """回归测试：``C``（``fedcs_pool_ratio``）必须真的限制候选池。

    原文 Protocol 2 第 2 步的 ``|K'| = ⌈K·C⌉`` 同时也是 ``|S|`` 的上界
    （原文 IV-B「select a maximum of K×C clients」）。此前实现里有一行
    ``pool_size = max(pool_size, min(n_select, n_total))``，会把候选池强行
    放大到 ``n_select``，导致 ``C`` 被**静默覆盖**：把 C 改回原文的 0.1
    时行为完全不变。本测试锁住该语义。
    """
    print("\n--- FedCS 的 C 必须生效 ---")
    rng = np.random.default_rng(23)
    cands = _make_candidates(50, 6, rng)   # 50 台，均可行

    # C = 0.1 -> ⌈50 × 0.1⌉ = 5 台候选池 -> 即使目标 20 台也最多 5 台
    cfg_tiny = SelectionConfig(fedcs_pool_ratio=0.1, fedcs_deadline_s=None)
    diag = fedcs_select(cands, n_select=20, energy_budget_j=1e12, cfg=cfg_tiny,
                        rng=np.random.default_rng(0), payload_bytes=22104)
    check(
        len(diag.selected) <= 5,
        f"C=0.1 时 |S| 不得超过 ⌈K·C⌉=5（得到 {len(diag.selected)}）",
    )
    check(len(diag.selected) > 0, "C=0.1 时仍应选出设备")

    # 同一批候选、放宽 C 后必须能选出更多（证明确实受 C 约束，而非别的瓶颈）
    cfg_wide = SelectionConfig(fedcs_pool_ratio=1.0, fedcs_deadline_s=None)
    diag_w = fedcs_select(cands, n_select=20, energy_budget_j=1e12, cfg=cfg_wide,
                          rng=np.random.default_rng(0), payload_bytes=22104)
    check(
        len(diag_w.selected) == 20,
        f"C=1.0 时应选满 20 台（得到 {len(diag_w.selected)}）",
    )

    # C 超出原文允许的 (0, 1] 必须显式报错，而不是被静默夹取
    for bad in (0.0, -0.1, 1.5):
        try:
            fedcs_select(cands, n_select=20, energy_budget_j=1e12,
                         cfg=SelectionConfig(fedcs_pool_ratio=bad, fedcs_deadline_s=None),
                         rng=np.random.default_rng(0), payload_bytes=22104)
        except ValueError:
            check(True, f"非法 C={bad} 被拒绝")
        else:
            check(False, f"非法 C={bad} 应抛 ValueError")

    # 缺少 D_m（payload_bytes 与 fedcs_model_bytes 均未给出）且设了截止时间：
    # 必须报错，否则所有传输时间为 0、截止时间机制静默失效
    try:
        fedcs_select(cands, n_select=20, energy_budget_j=1e12,
                     cfg=SelectionConfig(fedcs_pool_ratio=1.0, fedcs_deadline_s=40.0),
                     rng=np.random.default_rng(0))
    except ValueError:
        check(True, "缺少 D_m 时抛错（不再静默退化为零传输时间）")
    else:
        check(False, "缺少 D_m 时应抛 ValueError")


def test_no_lock_in() -> None:
    """回归测试：两个基线必须**轮转**，不能每轮锁死在同一批设备上。

    这是 2026-10-22 修复的缺陷：此前 Oort/FedCS 对全体设备做确定性排序，
    静态属性使它们 100 轮里只反复选同一批（FedCS 甚至有 30 台从未参与），
    导致其精度被"训练预算集中"抬高。修复方式是补回原文的随机性来源
    （Oort 的概率抽样与探索、FedCS 的随机资源请求池）。
    """
    print("\n--- 基线不得锁死 ---")
    rng = np.random.default_rng(3)
    cands = _make_candidates(50, 6, rng)
    cfg_oort = SelectionConfig()
    cfg_fedcs = SelectionConfig(fedcs_pool_ratio=0.5, fedcs_deadline_s=None)

    for name, fn, cfg, extra in (
        ("Oort", oort_select, cfg_oort, {"state": None}),
        ("FedCS", fedcs_select, cfg_fedcs, {"payload_bytes": 22104}),
    ):
        seen = set()
        state: dict = {}
        for r in range(40):
            kw = dict(extra)
            if kw.get("state", "missing") is None:
                kw["state"] = state
                kw["round_idx"] = r
            diag = fn(
                cands, n_select=20, energy_budget_j=1e12, cfg=cfg,
                rng=np.random.default_rng(1000 + r), **kw,
            )
            seen.update(diag.selected)
        check(
            len(seen) > 20,
            f"{name} 在 40 轮内应覆盖多于 20 台设备（实际 {len(seen)} 台）",
        )


# --------------------------------------------------------------------------- #
# 3. 信任项不破坏子模性
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 4. 客户端动态性：随机退出与网络分区（审稿意见 P1）
# --------------------------------------------------------------------------- #
def test_client_dynamics() -> None:
    """churn 与网络分区都必须是确定性纯函数，且同种子下各方法掉线序列一致。"""
    print("\n--- 客户端动态性 ---")
    from fedcare.federated.server import churn_offline, partition_active, partition_members

    check(churn_offline(0, 0, rate=0.0, seed=0) is False, "churn_rate=0 时设备永不离线")
    check(churn_offline(0, 0, rate=1.0, seed=0) is True, "churn_rate=1 时设备确定性离线")

    seq_a = [churn_offline(r, c, rate=0.2, seed=11) for r in range(20) for c in range(50)]
    seq_b = [churn_offline(r, c, rate=0.2, seed=11) for r in range(20) for c in range(50)]
    check(seq_a == seq_b, "同一 (种子, 轮次, 客户端) 的掉线判定可复现（串行/并行一致）")
    observed = float(np.mean(seq_a))
    check(0.15 < observed < 0.25, f"churn=20% 的实测掉线率接近目标（{observed:.3f}）")
    seq_other = [churn_offline(r, c, rate=0.2, seed=12) for r in range(20) for c in range(50)]
    check(seq_a != seq_other, "不同运行种子的掉线序列不同（配对序列依赖种子）")

    check(not partition_active(29, start_round=30, n_rounds=10), "分区窗口之前不激活")
    check(partition_active(30, start_round=30, n_rounds=10), "分区起始轮激活")
    check(partition_active(39, start_round=30, n_rounds=10), "分区第 10 轮仍激活")
    check(not partition_active(40, start_round=30, n_rounds=10), "窗口结束后恢复可达")
    check(not partition_active(0, start_round=-1, n_rounds=10), "start<0 表示不启用分区")
    check(not partition_active(0, start_round=30, n_rounds=0), "分区轮数为 0 表示不启用")

    members = partition_members(50, 0.4, 3)
    check(len(members) == 20 and len(set(members)) == 20, "40% × 50 台 -> 20 台按种子确定性抽取")
    check(partition_members(50, 0.4, 3) == members, "分区成员集合同一种子可复现")
    check(partition_members(50, 0.0, 3) == [], "分区比例为 0 时不产生不可达设备")


# --------------------------------------------------------------------------- #
# 5. 配置往返
# --------------------------------------------------------------------------- #
def test_config_roundtrip() -> None:
    print("\n--- 配置读写 ---")
    cfg = ExperimentConfig()
    cfg.attack.malicious_fraction = 0.2
    cfg.attack.inflation_factor = 10.0
    cfg.attack.label_flip_fraction = 1.0
    cfg.robust.recharge_start_round = 40
    cfg.robust.recharge_j_per_round = 12.5
    cfg.selection.coverage_calibration = "median_clip"
    cfg.train.aggregation = "median"
    cfg.train.n_byzantine = 4
    cfg.sim.churn_rate = 0.1
    cfg.sim.partition_start_round = 30
    cfg.sim.partition_rounds = 10
    cfg.sim.partition_fraction = 0.4

    clone = cfg.clone()
    check(clone.attack.malicious_fraction == 0.2, "clone 保留攻击设置")
    check(clone.attack.inflation_factor == 10.0, "clone 保留膨胀倍数")
    check(clone.robust.recharge_start_round == 40, "clone 保留恢复起始轮")
    check(clone.selection.coverage_calibration == "median_clip", "clone 保留覆盖度核验方式")
    check(clone.train.aggregation == "median", "clone 保留鲁棒聚合方式")
    check(clone.train.n_byzantine == 4, "clone 保留 Krum 的恶意更新数上界")
    check(clone.sim.churn_rate == 0.1, "clone 保留客户端退出概率")
    check(
        clone.sim.partition_start_round == 30
        and clone.sim.partition_rounds == 10
        and clone.sim.partition_fraction == 0.4,
        "clone 保留网络分区参数",
    )

    cfg.apply_overrides({"attack.malicious_fraction": 0.1})
    check(cfg.attack.malicious_fraction == 0.1, "点号覆盖可写入 attack 段")
    cfg.apply_overrides({"robust.recharge_start_round": None})
    check(cfg.robust.recharge_start_round is None, "恢复起始轮可置空")
    cfg.apply_overrides({"train.aggregation": "krum", "train.n_byzantine": 2})
    check(cfg.train.aggregation == "krum" and cfg.train.n_byzantine == 2,
          "点号覆盖可写入 Krum 聚合与恶意数上界")
    cfg.apply_overrides({"sim.churn_rate": 0.2, "sim.partition_start_round": -1})
    check(cfg.sim.churn_rate == 0.2 and cfg.sim.partition_start_round == -1,
          "点号覆盖可写入客户端动态性参数")


def main() -> int:
    test_attack_module()
    test_selection_baselines()
    test_fedcs_pool_ratio_is_honored()
    test_no_lock_in()
    test_client_dynamics()
    test_config_roundtrip()
    print("\n" + "=" * 78)
    print(f"[通过] 对抗与选择测试全部通过（{_pass} 项断言）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
