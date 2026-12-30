# -*- coding: utf-8 -*-
"""批量实验入口：一键生成论文全部表格与图所需的数据。

实验清单（与论文一一对应）
--------------------------
============  =============================================  ======================================
名称           内容                                           对应论文
============  =============================================  ======================================
``main``       5 个方法 × 5 个种子（N=50）                     表 2、图 1
``swarm``      集群规模 N = 10/20/30/40/50（FedAvg 与 FedCARE） 表 3
``ablation``   5 个消融配置 × 5 个种子                          表 4
``converge``   每 5 轮评估测试集（FedCARE/FedAvg/FedProx）     表 5、图 2
``energy``     能耗分解（计算/通信/基础）                       表 6
``runtime``    每轮墙钟时间                                    论文 6.2 部署考量
``robust``     20% 标签翻转下的鲁棒聚合对比（P0）              对抗鲁棒性小节
``churn``      随机退出 10%/20% 与网络分区（P1）               客户端动态性小节
============  =============================================  ======================================

用法
----
::

    # 推荐：先小规模验证全流程（1 个种子、3 轮）
    python code/scripts/run_all.py --smoke

    # 只打印计划，不执行
    python code/scripts/run_all.py --dry-run

    # 论文完整实验（耗时长，建议后台运行并重定向日志）
    python code/scripts/run_all.py --experiments main swarm ablation converge energy

    # 断点续跑（跳过已有结果文件）
    python code/scripts/run_all.py --experiments main --resume

    # 审稿补充实验（P0 鲁棒聚合 / P1 客户端动态性），2 个种子、10 进程并行
    python code/scripts/run_all.py --experiments robust churn --seeds 0,1 --parallel-clients 10

产物
----
``<output_dir>/<timestamp>/``::

    plan.json                   本次实验计划
    runinfo.json / config.json  环境与配置（可复现性凭证）
    runs/<experiment>/*.json    每次运行的 summary（供 report.py 聚合）
    all_summaries.json          全部运行摘要（不含逐轮数据）
    run.log                     完整日志
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from _cli import (
    add_common_args,
    banner,
    build_config,
    dump_config,
    run_dir,
    seeds_from_args,
    setup_from_args,
    write_runinfo,
)

from fedcare.config import ExperimentConfig
from fedcare.federated.methods import (
    METHODS,
    PAPER_ABLATIONS,
    PARTICIPATION_OVERRIDE,
    ablation_display_name,
    apply_ablation,
)
from fedcare.federated.server import TrainResult, build_server
from fedcare.utils.common import get_logger, save_json
from fedcare.utils.repro import seed_everything

logger = get_logger(__name__)

ALL_EXPERIMENTS = (
    "main", "main_uniform", "swarm", "ablation", "converge", "energy", "runtime",
)
#: 对抗与韧性实验。这些实验需要注入攻击或恢复场景，配置由实验函数内部
#: 显式覆盖（不依赖外部 JSON），因此可以安全地放进可选集合。
#: ``robust`` 是鲁棒聚合对比（审稿意见 P0），``churn`` 是客户端动态性实验（P1）。
OPTIONAL_EXPERIMENTS = ("emergency", "poison", "inflate", "defense", "recovery", "robust", "churn")
#: CLI 允许的全部实验名。
VALID_EXPERIMENTS = ALL_EXPERIMENTS + OPTIONAL_EXPERIMENTS
#: 集群规模实验扫描的 N 值（论文表 3）
SWARM_SIZES = (10, 20, 30, 40, 50)
#: 紧急模式（断电场景）实验比较的方法：基线 + 本文方法 + 去掉覆盖选择的消融，
#: 用于分离"覆盖感知选择"在电量枯竭条件下的贡献。
EMERGENCY_METHODS = ("fedavg", "fedprox", "fedcare", "oort", "fedcs")
EMERGENCY_ABLATIONS = ("no_coverage",)
#: 收敛曲线实验使用的方法（论文图 2）
CONVERGE_METHODS = ("fedcare", "fedavg", "fedprox", "oort", "fedcs")
#: 收敛曲线在测试集上评估的周期（轮）
CONVERGE_EVAL_EVERY = 5
#: 对抗实验比较的方法：四个资源效率基线 + 两个选择式基线 + 本文方法。
ADVERSARIAL_METHODS = ("fedavg", "fedprox", "topk", "powersgd", "oort", "fedcs", "fedcare")
#: 对抗实验**精简口径**使用的方法子集：只保留与"选择"直接相关的方法。
#: 投毒与覆盖膨胀实验共用此子集，以控制机时（完整 7 方法 × 2 种子 × 100 轮约需 5 小时）。
ADVERSARIAL_CORE_METHODS = ("fedavg", "oort", "fedcs", "fedcare")
#: 标签翻转投毒的恶意客户端比例。
POISON_FRACTIONS = (0.1, 0.2)
#: 覆盖膨胀攻击的放大倍数。取 2、5、10 三档，分别对应温和、中等与激进。
INFLATION_FACTORS = (2.0, 5.0, 10.0)
#: 鲁棒聚合对照（``train.aggregation`` 取值）。
ROBUST_AGGREGATIONS = ("median", "trimmed_mean")
#: P0 鲁棒聚合实验的配置：``(aggregation, 显示名)``。
#:
#: 前四项都在 FedAvg 的「随机选择 + 无压缩」之上只替换服务器端聚合方式，
#: 第五项是 FedCARE 的完整默认配置（覆盖选择 + 自适应压缩 + uniform 聚合）。
#: 这样「鲁棒聚合」与「覆盖感知选择」两条防御路线可以在同一投毒强度下比较。
ROBUST_VARIANTS = (
    ("uniform", "FedAvg（无防御）"),
    ("median", "Median"),
    ("trimmed_mean", "Trimmed-Mean"),
    ("krum", "Krum"),
)
#: P0 实验的投毒强度：20% 恶意客户端、目标类标签整体翻转（与 poison20 档一致）。
ROBUST_POISON_FRACTION = 0.2
#: Krum 的恶意更新数上界 ``f``。
#:
#: **``f`` 是拜占庭台数的保守上界，不是期望值。** n=20 台、20% 恶意比例时，
#: 每轮实际被选中的恶意台数服从超几何分布：期望 4 台，但方差非零，实际常
#: 出现 5–7 台。若真实恶意数超过 f，Krum 的「最近邻距离和」筛选就会失效，
#: 因此这里取 8（20 台的 40%，覆盖到实际分布的高分位），并满足 Krum 的
#: 可行性条件 ``2f + 3 = 19 <= n = 20``；此时保留数为 ``n - f - 2 = 10``。
#: 每轮实际选中的恶意台数由 ``RoundMetrics.n_malicious_selected`` 记录，
#: 汇总在结果 JSON 的 ``attack_selection_stats`` 中，供论文复核 f 是否足够。
ROBUST_N_BYZANTINE = 8
#: P1 客户端动态性实验的条件：``(标签, churn_rate, 分区起始轮, 分区轮数, 分区比例)``。
#:
#: 分区窗口取 0-based 的 ``[30, 40)``，即训练轮次上的第 31--40 轮，共 10 轮；
#: 窗口结束后全部设备恢复可达，用于度量精度回升。
CHURN_CONDITIONS = (
    ("clean", 0.0, -1, 0, 0.0),
    ("churn10", 0.10, -1, 0, 0.0),
    ("churn20", 0.20, -1, 0, 0.0),
    ("partition40", 0.0, 30, 10, 0.40),
)
#: 客户端动态性实验比较的方法（等预算口径，每轮 20 台）。
CHURN_METHODS = ("fedavg", "fedcare")
#: 论文表 2 的七个方法：四个资源效率基线 + 两个**做客户端选择**的基线 + 本文方法。
#: Oort / FedCS 必须同时出现在部署口径与等预算口径两张表里，否则「覆盖感知选择是否
#: 优于已有选择策略」这一问题无法回答。
MAIN_METHODS = ("fedavg", "fedprox", "topk", "powersgd", "oort", "fedcs", "fedcare")


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _stem(experiment: str, tag: str, n_clients: int, seed: int) -> str:
    """结果文件名（无扩展名），格式 ``<experiment>_<tag>_N<n>_s<seed>``。"""
    return f"{experiment}_{tag}_N{int(n_clients)}_s{int(seed)}"


@dataclass
class RunRecord:
    """一次运行的元信息 + 摘要。"""

    experiment: str
    tag: str
    method: str
    display: str
    n_clients: int
    seed: int
    rounds: int
    summary: Dict[str, Any]
    seconds: float
    variant: Optional[str] = None


def _fmt(value: Optional[float], ndigits: int = 4) -> str:
    """格式化数值（兼容 None / NaN）。"""
    if value is None:
        return "---"
    v = float(value)
    if not np.isfinite(v):
        return "---"
    return f"{v:.{ndigits}f}"


# --------------------------------------------------------------------------- #
# 单次运行
# --------------------------------------------------------------------------- #
def execute(
    cfg: ExperimentConfig,
    *,
    method: str,
    seed: int,
    display: str,
    experiment: str,
    tag: str,
    runs_dir: Path,
    rounds: Optional[int] = None,
    variant: Optional[str] = None,
    log_every: int = 0,
    resume: bool = False,
) -> Optional[RunRecord]:
    """执行一次训练并保存摘要。

    ``resume=True`` 且目标文件已存在时跳过（断点续跑），返回 ``None``。
    """
    out_dir = Path(runs_dir) / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{_stem(experiment, tag, cfg.sim.n_clients, seed)}.json"
    if resume and target.exists():
        logger.info("[跳过] 已有结果: %s", target.name)
        return None

    server = build_server(cfg, method=method, seed=seed)
    result = server.run(rounds=rounds, log_every=log_every)

    summary = _build_summary(result, server, cfg, display=display, variant=variant)
    record = RunRecord(
        experiment=experiment, tag=tag, method=method, display=display,
        n_clients=result.n_clients, seed=seed, rounds=result.rounds,
        summary=summary, seconds=result.total_seconds, variant=variant,
    )
    save_json(summary | {"experiment": experiment, "tag": tag}, target)
    return record


def _build_summary(
    result: TrainResult,
    server: Any,
    cfg: ExperimentConfig,
    *,
    display: str,
    variant: Optional[str],
) -> Dict[str, Any]:
    """把 :class:`TrainResult` 打包成可 JSON 序列化的摘要。

    除常规指标外，这里写入审稿意见 P2 要求的两项攻击补充指标：

    * ``attack_metrics.target_recall``：翻转目标类的召回率（从测试集
      ``per_class`` 中取），与干净基线同方法同种子的数值相减即得退化量；
    * ``rounds_to_reach["0.8000"]``：验证准确率首次达到 80% 的轮数
      （收敛延迟的直接度量；未达到时为 ``null``）。

    两者都从既有逐轮 / 逐类别结果中计算，不增加额外训练开销。
    """
    per_class: Dict[str, Any] = (
        result.test_report.per_class if result.test_report is not None else {}
    )
    attack = dict(getattr(server, "attack_summary", {}) or {})
    target_class = str(attack.get("target_class", ""))
    flip_to = str(attack.get("flip_to", "")).strip()

    def _per_class_value(name: str, key: str) -> float:
        """从逐类别报告中安全取一个数值（缺失时返回 NaN）。"""
        entry = per_class.get(name) if name else None
        if not isinstance(entry, dict):
            return float("nan")
        try:
            return float(entry.get(key, float("nan")))
        except (TypeError, ValueError):
            return float("nan")

    rounds_to_reach = result.rounds_to_reach((0.75, 0.80, 0.90, 0.95, 0.96), metric="val_accuracy")
    per_round_records = [r.to_dict() for r in result.per_round]

    # 对抗实验诊断：逐轮实际被选中的恶意台数。
    # Krum 的恶意台上界 f 是「保守上界」而非期望值（n=20、20% 恶意比例时期望 4 台，
    # 但超几何分布会实际出现 5–8 台），因此必须用实测分布复核 f 是否足够。
    mal_selected = [
        float(rec.get("n_malicious_selected", float("nan"))) for rec in per_round_records
    ]
    sel_total = [float(rec.get("n_selected", float("nan"))) for rec in per_round_records]
    mal_selected_valid = np.asarray([v for v in mal_selected if np.isfinite(v)], dtype=np.float64)
    sel_total_valid = np.asarray([v for v in sel_total if np.isfinite(v)], dtype=np.float64)
    n_mal_configured = int(len(getattr(server, "malicious_ids", ()) or ()))
    mean_total = float(sel_total_valid.mean()) if sel_total_valid.size else float("nan")
    attack_selection_stats = {
        "n_malicious_configured": n_mal_configured,
        "n_rounds": int(mal_selected_valid.size),
        "mean_selected_malicious": (
            float(mal_selected_valid.mean()) if mal_selected_valid.size else float("nan")
        ),
        "max_selected_malicious": (
            int(mal_selected_valid.max()) if mal_selected_valid.size else 0
        ),
        "mean_selected_total": mean_total,
        # 均匀随机抽样下的期望入选恶意台数（诊断参照；选择有偏时实际值会偏离）
        "expected_selected_malicious": (
            mean_total * n_mal_configured / max(int(server.n_clients), 1)
            if np.isfinite(mean_total) else float("nan")
        ),
    }
    return {
        "method": result.method,
        "display": display,
        "variant": variant,
        "n_clients": result.n_clients,
        "seed": result.seed,
        "rounds": result.rounds,
        "seconds_total": result.total_seconds,
        "seconds_per_round": result.seconds_per_round,
        "mean_over_rounds": result.mean_over_rounds(),
        "steady_state_last10": result.steady_state(last_k=min(10, result.rounds)),
        "rounds_to_reach": rounds_to_reach,
        "final_val_accuracy": (
            result.val_report.accuracy if result.val_report is not None else float("nan")
        ),
        "final_test_accuracy": (
            result.test_report.accuracy if result.test_report is not None else float("nan")
        ),
        "final_test_macro_f1": (
            result.test_report.macro_f1 if result.test_report is not None else float("nan")
        ),
        "final_test_weighted_f1": (
            result.test_report.weighted_f1 if result.test_report is not None else float("nan")
        ),
        "per_class": per_class,
        # 审稿意见 P2：目标类退化与收敛轮数变化（对抗实验的补充指标）
        "attack_metrics": {
            "target_class": target_class,
            "flip_to": flip_to,
            "target_precision": _per_class_value(target_class, "precision"),
            "target_recall": _per_class_value(target_class, "recall"),
            "target_f1": _per_class_value(target_class, "f1"),
            "flip_to_recall": _per_class_value(flip_to, "recall"),
            "rounds_to_80": rounds_to_reach.get("0.8000"),
        },
        # 关键配置快照：分析脚本据此区分「同方法、不同服务器处置」的运行
        # （例如鲁棒聚合实验中 FedAvg 配 uniform / median / krum 的五行）
        "config_summary": {
            "aggregation": str(getattr(cfg.train, "aggregation", "uniform")),
            "n_byzantine": int(getattr(cfg.train, "n_byzantine", 0) or 0),
            "selection_strategy": str(getattr(cfg.selection, "strategy", "")),
            "compression_scheme": str(getattr(cfg.compression, "scheme", "")),
            "full_participation": bool(getattr(cfg.train, "full_participation", False)),
        },
        # 审稿意见 P1：客户端动态性场景参数（分析脚本据此切分条件）
        "dynamics": {
            "churn_rate": float(getattr(cfg.sim, "churn_rate", 0.0) or 0.0),
            "partition_start_round": int(getattr(cfg.sim, "partition_start_round", -1)),
            "partition_rounds": int(getattr(cfg.sim, "partition_rounds", 0)),
            "partition_fraction": float(getattr(cfg.sim, "partition_fraction", 0.0) or 0.0),
        },
        "energy_breakdown_per_round": result.final_energy,
        "comm_summary_per_round": result.comm_summary,
        "participation": server.participation_report(),
        "attack": attack,
        "attack_selection_stats": attack_selection_stats,
        "energy_model": getattr(server, "energy_model", {}),
        "class_names": list(server.class_names),
        "rare_classes": list(server.rare_classes),
        "per_round": per_round_records,
    }


# --------------------------------------------------------------------------- #
# 各实验
# --------------------------------------------------------------------------- #
def exp_main(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
             log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """主实验：5 个方法 × 种子（论文表 2、图 1）。"""
    records: List[RunRecord] = []
    for name in MAIN_METHODS:
        spec = METHODS[name]
        mcfg = spec.apply(cfg)
        for seed in seeds:
            logger.info("[main] %s seed=%d", spec.display_name, seed)
            rec = execute(mcfg, method=name, seed=seed, display=spec.display_name,
                          experiment="main", tag=name, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    return records


def exp_main_uniform(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
                     log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """等预算对照实验：5 个方法**全部**每轮 ``train.clients_per_round`` 台。

    与 :func:`exp_main` 结构完全相同，唯一差别是把 :data:`PARTICIPATION_OVERRIDE`
    传入 ``skip_overrides``，于是 FedAvg / FedProx 不再全员参与，
    所有方法处在同一「每轮参与台数」预算下。

    两张表的分工：

    * ``main``（部署口径）：各方案按自身形态运行——不做选择的基线用满全部设备，
      FedCARE 由选择模块决定实际动用数。回答「作为完整部署方案谁更省」。
    * ``main_uniform``（等预算口径）：固定每轮台数，只有算法不同。
      回答「覆盖感知选择相比随机选择贡献了多少」，用于隔离算法本身的贡献。
    """
    records: List[RunRecord] = []
    for name, spec in METHODS.items():
        mcfg = spec.apply(cfg, skip_overrides=(PARTICIPATION_OVERRIDE,))
        for seed in seeds:
            logger.info("[main_uniform] %s seed=%d", spec.display_name, seed)
            rec = execute(mcfg, method=name, seed=seed, display=spec.display_name,
                          experiment="main_uniform", tag=name, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    return records


def exp_swarm(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
              log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """集群规模实验：N ∈ {10,20,30,40,50}（论文表 3，仅 FedAvg 与 FedCARE）。"""
    records: List[RunRecord] = []
    for n in SWARM_SIZES:
        for name in ("fedavg", "fedcare"):
            mcfg = _resize_clients(METHODS[name].apply(cfg), int(n))
            for seed in seeds:
                logger.info("[swarm] N=%d %s seed=%d", n, name, seed)
                rec = execute(mcfg, method=name, seed=seed,
                              display=METHODS[name].display_name,
                              experiment="swarm", tag=name, runs_dir=runs_dir,
                              log_every=log_every, resume=resume)
                if rec is not None:
                    records.append(rec)
    return records


def exp_ablation(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
                 variants: Sequence[str] = PAPER_ABLATIONS,
                 log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """消融实验（论文表 4）。"""
    records: List[RunRecord] = []
    for variant in variants:
        mcfg = apply_ablation(cfg, variant)
        display = ablation_display_name(variant)
        for seed in seeds:
            logger.info("[ablation] %s seed=%d", display, seed)
            rec = execute(mcfg, method="fedcare", seed=seed, display=display,
                          experiment="ablation", tag=f"fedcare_{variant}",
                          variant=variant, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    return records


def exp_converge(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
                 log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """收敛性实验：每 ``CONVERGE_EVAL_EVERY`` 轮在测试集上评估（论文表 5、图 2）。"""
    records: List[RunRecord] = []
    for name in CONVERGE_METHODS:
        mcfg = METHODS[name].apply(cfg)
        mcfg.train.test_eval_every = int(CONVERGE_EVAL_EVERY)
        for seed in seeds:
            logger.info("[converge] %s seed=%d", name, seed)
            rec = execute(mcfg, method=name, seed=seed, display=METHODS[name].display_name,
                          experiment="converge", tag=name, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    return records


def exp_energy(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
               log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """能耗分解实验：FedAvg vs FedCARE（论文表 6）。"""
    records: List[RunRecord] = []
    for name in ("fedavg", "fedcare"):
        mcfg = METHODS[name].apply(cfg)
        for seed in seeds:
            logger.info("[energy] %s seed=%d", name, seed)
            rec = execute(mcfg, method=name, seed=seed, display=METHODS[name].display_name,
                          experiment="energy", tag=name, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    return records


def exp_runtime(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
                log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """运行时实验：各方法每轮墙钟时间（论文 6.2「每轮约 12.6 秒」）。

    只用一个种子——运行时的主要方差来自机器负载而非随机种子。
    """
    records: List[RunRecord] = []
    seed = int(seeds[0]) if seeds else 0
    for name in METHODS:
        mcfg = METHODS[name].apply(cfg)
        logger.info("[runtime] %s seed=%d", name, seed)
        rec = execute(mcfg, method=name, seed=seed, display=METHODS[name].display_name,
                      experiment="runtime", tag=name, runs_dir=runs_dir,
                      log_every=log_every, resume=resume)
        if rec is not None:
            records.append(rec)
    return records


def exp_emergency(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
                  log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """紧急模式（断电场景）实验。

    模拟 ICU 突发断电：设备失去市电、仅靠电池续航，且无回充。能量侧参数
    （``sim.tier_battery_kj``、``energy.energy_budget_per_round``、
    ``compression.use_energy_adaptation``）由 ``code/configs/emergency.json``
    提供，取值来自 :mod:`calibrate_emergency` 的实测标定。

    与主实验共用同一份数据与切分缓存（不经过 :func:`_resize_clients`，
    因此不会加 ``_N<n>`` 后缀），便于与表 2 直接对照。

    比较对象为 FedAvg / FedProx / FedCARE，外加 ``no_coverage`` 消融——
    后者用于分离"覆盖感知选择"在电量枯竭条件下的贡献。
    """
    records: List[RunRecord] = []
    for name in EMERGENCY_METHODS:
        mcfg = METHODS[name].apply(cfg)
        for seed in seeds:
            logger.info("[emergency] %s seed=%d", name, seed)
            rec = execute(mcfg, method=name, seed=seed, display=METHODS[name].display_name,
                          experiment="emergency", tag=name, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    for variant in EMERGENCY_ABLATIONS:
        mcfg = apply_ablation(cfg, variant)
        display = ablation_display_name(variant)
        for seed in seeds:
            logger.info("[emergency] %s seed=%d", display, seed)
            rec = execute(mcfg, method="fedcare", seed=seed, display=display,
                          experiment="emergency", tag=f"fedcare_{variant}",
                          variant=variant, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    return records


def _selection_method_config(cfg: ExperimentConfig, name: str) -> ExperimentConfig:
    """为对抗实验构造某方法的配置。

    与主实验不同，这里**不**应用 ``PARTICIPATION_OVERRIDE``：对抗实验关心的是
    「同样的每轮设备预算下谁更抗攻击」，因此统一走等预算口径（每轮
    ``train.clients_per_round`` 台），否则 FedAvg 全员参与会掩盖选择策略的差异。
    """
    new_cfg = cfg.clone()
    spec = METHODS[name]
    new_cfg.selection.strategy = str(spec.selection)
    new_cfg.compression.scheme = str(spec.compression)
    new_cfg.train.full_participation = False
    for key, value in dict(spec.overrides).items():  # type: ignore[arg-type]
        if str(key) == "train.full_participation":
            continue
        new_cfg.apply_overrides({str(key): value})
    return new_cfg


def exp_poison(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
               log_every: int = 0, resume: bool = False,
               fractions: Sequence[float] = POISON_FRACTIONS) -> List[RunRecord]:
    """标签翻转投毒：``10%`` / ``20%`` 恶意客户端，全部方法等预算对比。

    恶意客户端把自己的目标类标签翻到样本最多的类；其余设定与主实验一致。
    该实验回答论文「覆盖机制在恶意客户端存在时放大还是抑制投毒」的问题。
    两档恶意比例都覆盖全部七个方法，方法集合记为 :data:`MAIN_METHODS`。
    """
    records: List[RunRecord] = []
    for frac in fractions:
        for name in MAIN_METHODS:
            mcfg = _selection_method_config(cfg, name)
            mcfg.attack.malicious_fraction = float(frac)
            mcfg.attack.label_flip_fraction = 1.0
            display = METHODS[name].display_name
            tag = f"poison{int(round(frac * 100)):02d}_{name}"
            for seed in seeds:
                logger.info("[poison] %s 恶意比例=%.0f%% seed=%d", display, frac * 100, seed)
                rec = execute(mcfg, method=name, seed=seed, display=display,
                              experiment="poison", tag=tag, runs_dir=runs_dir,
                              log_every=log_every, resume=resume)
                if rec is not None:
                    records.append(rec)
    return records


def exp_inflate(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
                log_every: int = 0, resume: bool = False,
                factors: Sequence[float] = INFLATION_FACTORS) -> List[RunRecord]:
    """覆盖膨胀攻击：恶意客户端把目标类的自报样本数放大 ``k`` 倍。

    ``k`` 取 2、5 与 10，分别对应温和、中等与激进三档，只改上报统计、不投毒更新，
    用于**单独**度量「自报统计不可信」带来的入选倾斜。恶意比例固定为 20%。
    方法取 :data:`ADVERSARIAL_CORE_METHODS`，只保留与选择直接相关的四个。
    """
    records: List[RunRecord] = []
    for k in factors:
        for name in ADVERSARIAL_CORE_METHODS:
            mcfg = _selection_method_config(cfg, name)
            mcfg.attack.malicious_fraction = 0.2
            mcfg.attack.inflation_factor = float(k)
            display = METHODS[name].display_name
            tag = f"inflate{k:02.0f}_{name}"
            for seed in seeds:
                logger.info("[inflate] %s k=%.0f seed=%d", display, k, seed)
                rec = execute(mcfg, method=name, seed=seed, display=display,
                              experiment="inflate", tag=tag, runs_dir=runs_dir,
                              log_every=log_every, resume=resume)
                if rec is not None:
                    records.append(rec)
    return records


def exp_defense(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
                log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """防御消融：在覆盖膨胀 + 标签翻转同时存在时比较三种防御强度。

    * ``none``：无防御（对应攻击实验本身）；
    * ``clip``：类别和约束（``coverage_calibration='class_sum_cap'``）；
    只保留两档：无防御与类别和约束（``class_sum_cap`` 截断校准）。
    信任项 ``τ_i`` 已按审稿意见删除，不再作为防御手段。
    """
    records: List[RunRecord] = []
    defenses = (
        ("none", {"selection.coverage_calibration": "none"}),
        ("clip", {"selection.coverage_calibration": "class_sum_cap"}),
    )
    for label, overrides in defenses:
        for name in ("fedavg", "fedcare"):
            mcfg = _selection_method_config(cfg, name)
            mcfg.attack.malicious_fraction = 0.2
            mcfg.attack.inflation_factor = 10.0
            mcfg.attack.label_flip_fraction = 1.0
            for key, value in overrides.items():
                mcfg.apply_overrides({key: value})
            display = f"{METHODS[name].display_name}-{label}"
            tag = f"defense_{label}_{name}"
            for seed in seeds:
                logger.info("[defense] %s seed=%d", display, seed)
                rec = execute(mcfg, method=name, seed=seed, display=display,
                              experiment="defense", tag=tag, runs_dir=runs_dir,
                              log_every=log_every, resume=resume)
                if rec is not None:
                    records.append(rec)
    return records


def exp_recovery(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
                 log_every: int = 0, resume: bool = False,
                 restore_round: int = 40) -> List[RunRecord]:
    """供电恢复实验：第 ``restore_round`` 轮市电恢复、设备按轮回充。

    这是韧性实验的「recover」半边——在断电退化之后观察精度能否回到正常水平、
    需要多少轮。能量侧参数由 ``code/configs/emergency.json`` 提供，
    回充设定由本函数覆盖。

    另跑一组 ``no_coverage`` 消融，用于分离覆盖感知选择的贡献。
    """
    records: List[RunRecord] = []
    for name in EMERGENCY_METHODS:
        mcfg = METHODS[name].apply(cfg)
        mcfg.robust.recharge_start_round = int(restore_round)
        # 每轮回充量取「一轮全员参与的总能耗」量级，保证设备在若干轮内可回流
        mcfg.robust.recharge_j_per_round = float(cfg.energy.energy_budget_per_round) * 0.25
        display = METHODS[name].display_name
        for seed in seeds:
            logger.info("[recovery] %s seed=%d", display, seed)
            rec = execute(mcfg, method=name, seed=seed, display=display,
                          experiment="recovery", tag=name, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    for variant in EMERGENCY_ABLATIONS:
        mcfg = apply_ablation(cfg, variant)
        mcfg.robust.recharge_start_round = int(restore_round)
        mcfg.robust.recharge_j_per_round = float(cfg.energy.energy_budget_per_round) * 0.25
        display = ablation_display_name(variant)
        for seed in seeds:
            logger.info("[recovery] %s seed=%d", display, seed)
            rec = execute(mcfg, method="fedcare", seed=seed, display=display,
                          experiment="recovery", tag=f"fedcare_{variant}",
                          variant=variant, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)
    return records


def exp_robust(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
               log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """鲁棒聚合对比（审稿意见 P0）：20% 标签翻转投毒下五种服务器处置。

    比较对象：

    * **FedAvg（无防御）**：随机选择 + 无压缩 + 等权平均（``aggregation=uniform``）；
    * **Median** / **Trimmed-Mean** / **Krum**：在上一行基础上只替换服务器端
      聚合方式，其余配置完全相同（每轮 20 台、同一投毒集合与翻转比例）；
    * **FedCARE**：覆盖感知选择 + 自适应压缩 + 默认等权平均，作为完整方案参照。

    前四者共用一个「FedAvg 等预算」配置，只让聚合方式一个变量变化，
    因此可以把「鲁棒聚合」的贡献从「覆盖感知选择」的贡献中隔离出来。
    Krum 的恶意更新数上界取 :data:`ROBUST_N_BYZANTINE`（20 台 × 20% = 4）。

    投毒的更新幅度与 ``exp_poison`` 的 20% 档一致：恶意设备把目标类标签
    整体翻到样本最多的类。种子数由调用方给出（本实验取 2 个，与对抗实验一致）。
    """
    records: List[RunRecord] = []
    for agg, display in ROBUST_VARIANTS:
        mcfg = _selection_method_config(cfg, "fedavg")
        mcfg.attack.malicious_fraction = float(ROBUST_POISON_FRACTION)
        mcfg.attack.label_flip_fraction = 1.0
        mcfg.train.aggregation = str(agg)
        mcfg.train.n_byzantine = int(ROBUST_N_BYZANTINE)
        tag = f"robust20_{agg}"
        for seed in seeds:
            logger.info("[robust] %s 聚合=%s seed=%d", display, agg, seed)
            rec = execute(mcfg, method="fedavg", seed=seed, display=display,
                          experiment="robust", tag=tag, runs_dir=runs_dir,
                          log_every=log_every, resume=resume)
            if rec is not None:
                records.append(rec)

    # 完整 FedCARE（覆盖选择 + 自适应压缩 + 默认等权聚合）作为参照
    mcfg = _selection_method_config(cfg, "fedcare")
    mcfg.attack.malicious_fraction = float(ROBUST_POISON_FRACTION)
    mcfg.attack.label_flip_fraction = 1.0
    # 显式写回默认聚合方式：避免外部 --set 污染本实验的「默认」含义
    mcfg.train.aggregation = "uniform"
    for seed in seeds:
        logger.info("[robust] FedCARE（默认）seed=%d", seed)
        rec = execute(mcfg, method="fedcare", seed=seed, display="FedCARE（默认）",
                      experiment="robust", tag="robust20_fedcare", runs_dir=runs_dir,
                      log_every=log_every, resume=resume)
        if rec is not None:
            records.append(rec)
    return records


def exp_churn(cfg: ExperimentConfig, seeds: Sequence[int], runs_dir: Path, *,
              log_every: int = 0, resume: bool = False) -> List[RunRecord]:
    """客户端动态性实验（审稿意见 P1）：随机退出（churn）与网络分区。

    条件由 :data:`CHURN_CONDITIONS` 给出：

    * ``clean``：无退出、无分区（对照组）；
    * ``churn10`` / ``churn20``：每轮每台设备以 10% / 20% 概率随机离线；
    * ``partition40``：0-based 第 30--39 轮有 40% 的固定设备子集不可达，
      窗口结束后全部恢复可达。

    对每个条件比较 FedAvg 与 FedCARE，二者统一走**等预算口径**（每轮 20 台，
    FedAvg 无压缩、FedCARE 自适应压缩），且同一随机种子下掉线序列完全配对
    （见 :func:`fedcare.federated.server.churn_offline` 的纯函数设计），
    因此差异只来自「随机选择 vs 覆盖感知选择」。逐轮验证准确率保存在
    ``per_round`` 中，分析脚本据此计算分区期退化与窗口结束后的恢复轮数。
    """
    records: List[RunRecord] = []
    for label, rate, pstart, prounds, pfrac in CHURN_CONDITIONS:
        for name in CHURN_METHODS:
            mcfg = _selection_method_config(cfg, name)
            mcfg.sim.churn_rate = float(rate)
            mcfg.sim.partition_start_round = int(pstart)
            mcfg.sim.partition_rounds = int(prounds)
            mcfg.sim.partition_fraction = float(pfrac)
            display = METHODS[name].display_name
            tag = f"{label}_{name}"
            for seed in seeds:
                logger.info("[churn] %s %s seed=%d", label, display, seed)
                rec = execute(mcfg, method=name, seed=seed, display=display,
                              experiment="churn", tag=tag, runs_dir=runs_dir,
                              log_every=log_every, resume=resume)
                if rec is not None:
                    records.append(rec)
    return records


def _resize_clients(cfg: ExperimentConfig, n: int) -> ExperimentConfig:
    """把集群规模改为 ``n``，并为该规模指定独立的预处理缓存目录。

    数据缓存是按某个 ``N`` 切分好的；改变 ``N`` 必须重新切分，
    因此给缓存目录加 ``_N<n>`` 后缀，避免不同规模互相覆盖
    （首次运行会重新读取一次 CSV，之后命中缓存）。
    """
    new_cfg = cfg.clone()
    new_cfg.sim.n_clients = int(n)
    new_cfg.train.clients_per_round = int(min(new_cfg.train.clients_per_round, max(1, n)))
    base_cache = (
        Path(new_cfg.data.cache_dir) if new_cfg.data.cache_dir
        else Path(new_cfg.data.root) / "prepared"
    )
    new_cfg.data.cache_dir = str(base_cache.parent / f"{base_cache.name}_N{int(n)}")
    return new_cfg


# --------------------------------------------------------------------------- #
# 终端汇总
# --------------------------------------------------------------------------- #
def _summarize(records: Sequence[RunRecord]) -> None:
    """打印一批运行的结果概览。"""
    if not records:
        return
    print("\n" + "=" * 100)
    print(f"{'实验':<10}{'方法/配置':<24}{'N':>4}{'seed':>6}{'验证acc':>10}{'验证宏F1':>10}"
          f"{'MB/轮':>10}{'J/轮':>10}{'s/轮':>8}")
    print("-" * 100)
    for r in records:
        steady = r.summary.get("steady_state_last10", {})
        print(
            f"{r.experiment:<10}{str(r.display):<24}{r.n_clients:>4}{r.seed:>6}"
            f"{_fmt(steady.get('val_accuracy')):>10}"
            f"{_fmt(steady.get('val_macro_f1')):>10}"
            f"{_fmt(steady.get('uplink_mb')):>10}"
            f"{_fmt(steady.get('energy_j'), 2):>10}"
            f"{r.summary.get('seconds_per_round', float('nan')):>8.2f}"
        )
    print("=" * 100)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="FedCARE 批量实验（生成论文全部表格与图数据）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common_args(parser)
    parser.add_argument("--experiments", default=",".join(ALL_EXPERIMENTS),
                        help=f"要运行的实验，逗号分隔。可选: {','.join(VALID_EXPERIMENTS)}"
                             f"（emergency 需配合 --config code/configs/emergency.json）")
    parser.add_argument("--rounds", type=int, default=None,
                        help="覆盖联邦轮数（任何模式下都生效；不指定则用配置里的值）")
    parser.add_argument("--smoke", action="store_true",
                        help="冒烟模式：1 个种子、3 轮、小规模")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不执行")
    parser.add_argument("--resume", action="store_true",
                        help="跳过已有结果文件的运行（断点续跑）")
    args = parser.parse_args(argv)

    cfg = build_config(args)
    seeds = seeds_from_args(args)

    # --rounds 在任何模式下都必须生效（此前只在 --smoke 分支里被读取，
    # 不带 --smoke 时会被静默忽略，容易误以为参数生效而跑错轮数）。
    if args.rounds is not None:
        cfg.train.rounds = int(args.rounds)

    if args.smoke:
        if args.rounds is None:
            cfg.train.rounds = 3
        cfg.train.eval_max_samples = 20_000
        cfg.train.test_eval_every = 1
        cfg.output_dir = str(Path(cfg.output_dir) / "smoke")
        seeds = seeds[:1]
        cfg.log_level = "WARNING"

    experiments = [e.strip() for e in str(args.experiments).split(",") if e.strip()]
    unknown = [e for e in experiments if e not in VALID_EXPERIMENTS]
    if unknown:
        print(f"[错误] 未知实验: {unknown}；可选: {list(VALID_EXPERIMENTS)}")
        return 2
    if "emergency" in experiments and "emergency" not in str(args.config or ""):
        print(
            "[警告] 已选择 emergency 实验，但未通过 --config 指定紧急模式配置。\n"
            "       紧急模式必须收紧能量参数，否则不是断电场景。请使用：\n"
            "         --config code/configs/emergency.json --experiments emergency"
        )

    plan = {
        "experiments": experiments,
        "seeds": list(seeds),
        "rounds": cfg.train.rounds,
        "n_clients": cfg.sim.n_clients,
        "clients_per_round": cfg.train.clients_per_round,
        "parallel_clients": int(cfg.train.parallel_clients),
        "methods": list(METHODS),
        "ablations": list(PAPER_ABLATIONS),
        "swarm_sizes": list(SWARM_SIZES),
        "smoke": bool(args.smoke),
    }
    banner("FedCARE 批量实验计划")
    for k, v in plan.items():
        print(f"  {k:20s}: {v}")
    if args.dry_run:
        print("\n[--dry-run] 未执行任何训练。")
        return 0

    out_root = run_dir(cfg.output_dir, "runall")
    runs_dir = out_root / "runs"
    setup_from_args(args, cfg, out_root)
    dump_config(out_root, cfg)
    save_json(plan, out_root / "plan.json")
    write_runinfo(out_root, cfg, extra={"stage": "run_all", "plan": plan})
    print(f"\n输出目录: {out_root}\n")

    seed_everything(int(seeds[0]))
    all_records: List[RunRecord] = []
    t0 = time.perf_counter()
    dispatcher = {
        "main": exp_main,
        "main_uniform": exp_main_uniform,
        "swarm": exp_swarm,
        "ablation": exp_ablation,
        "converge": exp_converge,
        "energy": exp_energy,
        "runtime": exp_runtime,
        "emergency": exp_emergency,
        "poison": exp_poison,
        "inflate": exp_inflate,
        "defense": exp_defense,
        "recovery": exp_recovery,
        "robust": exp_robust,
        "churn": exp_churn,
    }
    for name in experiments:
        banner(f"实验: {name}")
        records = dispatcher[name](cfg, seeds, runs_dir, log_every=0, resume=bool(args.resume))
        all_records.extend(records)
        _summarize(records)

    elapsed = time.perf_counter() - t0
    save_json(
        [{k: v for k, v in r.summary.items() if k != "per_round"} for r in all_records],
        out_root / "all_summaries.json",
    )
    print(f"\n[完成] 共 {len(all_records)} 次运行，总耗时 {elapsed / 60:.1f} 分钟")
    print(f"       结果目录: {out_root}")
    print(f"       下一步: python code/scripts/report.py --results {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
