# -*- coding: utf-8 -*-
"""论文表格生成：把运行摘要渲染成 Markdown / CSV / LaTeX 三份表格。

生成的表格与论文一一对应
------------------------
* :func:`table_main`      -> 表 2「主要结果对比」
* :func:`table_swarm`     -> 表 3「不同集群规模下的性能」
* :func:`table_ablation`  -> 表 4「消融实验」
* :func:`table_convergence` -> 表 5「达到目标准确率所需轮数」
* :func:`table_energy`    -> 表 6「能耗估算参数与结果」
* :func:`table_runtime`   -> 论文 6.2「每轮训练时间」
* :func:`table_communication` -> 通信量三档口径明细（供论文 5.6 节的通信量估算自查）
* :func:`table_participation` -> 参与口径对照（部署口径 vs 等预算口径，
  对应 ``run_all.py --experiments main`` 与 ``main_uniform`` 两组实验）
* :func:`table_emergency`  -> 表 7「应急模式（ICU 突发断电）下的性能」
* :func:`table_poison`     -> 表 8「标签翻转投毒下的精度退化」
* :func:`table_inflate`    -> 表 9「覆盖膨胀攻击下的入选偏移」
* :func:`table_defense`    -> 表 10「防御消融」
* :func:`table_recovery`   -> 表 11「供电恢复后的精度回升」
* :func:`table_robust`     -> 表 12「鲁棒聚合对比」（审稿补充 P0）
* :func:`table_churn`      -> 表 13「客户端动态性下的精度与恢复」（审稿补充 P1）
* :func:`table_attack_metrics` -> 表 14「目标类退化与收敛延迟」（审稿补充 P2）

所有函数都返回 :class:`Table`，可直接写出 Markdown / CSV / LaTeX。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..utils.common import ensure_dir, get_logger
from .aggregate import (
    MetricStats,
    RunSummary,
    aggregate,
    collect_seeds,
    format_mean_std,
    group_by,
    mean_std,
)

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 表格容器
# --------------------------------------------------------------------------- #
@dataclass
class Table:
    """一张可多格式导出的表格。"""

    title: str
    header: List[str]
    rows: List[List[str]]
    #: 附带说明（写入 Markdown 的引用块 / LaTeX 的注释）
    notes: List[str] = field(default_factory=list)
    #: 供进一步处理的结构化数据
    data: Dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """渲染为 Markdown 表格。"""
        lines = [f"### {self.title}", ""]
        lines.append("| " + " | ".join(self.header) + " |")
        lines.append("|" + "|".join(["---"] * len(self.header)) + "|")
        for row in self.rows:
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        if self.notes:
            lines.append("")
            for note in self.notes:
                lines.append(f"> {note}")
        return "\n".join(lines) + "\n"

    def to_csv(self, path: Path) -> None:
        """写出 CSV（UTF-8 with BOM，便于 Excel 直接打开）。"""
        path = Path(path)
        ensure_dir(path.parent)
        with path.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.writer(fh)
            writer.writerow(self.header)
            writer.writerows(self.rows)

    def to_latex(self, caption: Optional[str] = None, label: Optional[str] = None) -> str:
        """渲染为 booktabs 风格的 LaTeX 表格（可直接粘进论文）。"""
        n_cols = len(self.header)
        col_spec = "l" + "c" * (n_cols - 1)
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{caption or self.title}}}",
        ]
        if label:
            lines.append(rf"\label{{{label}}}")
        lines += [
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            " & ".join(self.header) + r" \\",
            r"\midrule",
        ]
        for row in self.rows:
            lines.append(" & ".join(str(v) for v in row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        if self.notes:
            lines.append("% 说明:")
            for note in self.notes:
                lines.append(f"%   - {note}")
        return "\n".join(lines) + "\n"


def _write(table: Table, out_dir: Path, stem: str) -> None:
    """把表格同时写出 ``.md`` / ``.csv`` / ``.tex`` 三份。"""
    out_dir = ensure_dir(out_dir)
    (out_dir / f"{stem}.md").write_text(table.to_markdown(), encoding="utf-8")
    table.to_csv(out_dir / f"{stem}.csv")
    (out_dir / f"{stem}.tex").write_text(table.to_latex(), encoding="utf-8")


# --------------------------------------------------------------------------- #
# 表 2：主要结果
# --------------------------------------------------------------------------- #
def table_main(runs: Sequence[RunSummary], *, n_expected_seeds: int = 5, source: str = "steady") -> Table:
    """表 2「主要结果对比」。

    列：方法 | 准确率(%) | 宏F1(%) | 通信量(MB/轮) | 能耗(J/轮)

    ``source`` 决定取哪一口径的准确率：
    ``steady``（收敛后最后 10 轮，默认）或 ``mean_all``（全轮平均，论文表 2 的说明口径）。
    """
    acc_key = "val_accuracy" if source == "steady" else "val_accuracy"
    getter = (lambda r: r.steady(acc_key)) if source == "steady" else (lambda r: r.mean_all(acc_key))

    metrics = {
        "accuracy": getter,
        "macro_f1": (lambda r: r.steady("val_macro_f1")) if source == "steady"
        else (lambda r: r.mean_all("val_macro_f1")),
        "uplink_mb": (lambda r: r.mean_all("uplink_mb")),
        "energy_j": (lambda r: r.mean_all("energy_j")),
        "compression_ratio": (lambda r: r.mean_all("compression_ratio")),
    }

    groups = group_by(runs, "method")
    order = ["fedavg", "fedprox", "topk", "powersgd", "fedcare"]
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for method in order:
        key = next((k for k in groups if k[0] == method), None)
        if key is None:
            continue
        group = groups[key]
        stats = aggregate(group, metrics, source=source)
        display = group[0].display
        rows.append([
            display,
            stats["accuracy"].formatted(scale=100.0, ndigits=2),
            stats["macro_f1"].formatted(scale=100.0, ndigits=2),
            f"{stats['uplink_mb'].mean:.2f}" if np.isfinite(stats["uplink_mb"].mean) else "---",
            f"{stats['energy_j'].mean:.1f}" if np.isfinite(stats["energy_j"].mean) else "---",
        ])
        data[method] = {k: v.to_dict() for k, v in stats.items()}
        data[method]["n_seeds"] = len(collect_seeds(group))

    notes = [
        f"口径：{'收敛后最后 10 轮均值' if source == 'steady' else '全部轮次均值'}，"
        f"每种方法 {n_expected_seeds} 个随机种子，报告均值 ± 标准差。",
        "准确率/宏 F1 在全局验证集上计算；通信量与能耗为该轮所有参与设备的合计。",
    ]
    return Table("表 2 主要结果对比（N=50）", 
                 ["方法", "准确率(%)", "宏F1(%)", "通信量(MB/轮)", "能耗(J/轮)"],
                 rows, notes, data)


# --------------------------------------------------------------------------- #
# 表 3：不同集群规模
# --------------------------------------------------------------------------- #
def table_swarm(runs: Sequence[RunSummary], *, n_expected_seeds: int = 5) -> Table:
    """表 3「不同集群规模下的性能（FedAvg vs FedCARE）」。"""
    metrics = {
        "accuracy": lambda r: r.steady("val_accuracy"),
        "uplink_mb": lambda r: r.mean_all("uplink_mb"),
        "energy_j": lambda r: r.mean_all("energy_j"),
    }
    sizes = sorted({int(r.n_clients) for r in runs})
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for n in sizes:
        sub = [r for r in runs if int(r.n_clients) == n]
        by_method = {r.method: r for r in sub}
        row: List[str] = [str(n)]
        entry: Dict[str, Any] = {}
        for method in ("fedavg", "fedcare"):
            group = [r for r in sub if r.method == method]
            if not group:
                row.append("---")
                continue
            stats = aggregate(group, metrics)
            row.append(stats["accuracy"].formatted(scale=100.0, ndigits=2))
            entry[method] = {k: v.to_dict() for k, v in stats.items()}
        care = [r for r in sub if r.method == "fedcare"]
        if care:
            stats = aggregate(care, metrics)
            row.append(f"{stats['uplink_mb'].mean:.2f}")
            row.append(f"{stats['energy_j'].mean:.1f}")
            entry["fedcare_comm_energy"] = {
                "uplink_mb": stats["uplink_mb"].to_dict(),
                "energy_j": stats["energy_j"].to_dict(),
            }
        else:
            row += ["---", "---"]
        rows.append(row)
        data[str(n)] = entry

    notes = [
        f"每种规模 {n_expected_seeds} 个随机种子；准确率为验证集收敛后（最后 10 轮）均值 ± 标准差。",
        "每个 N 使用独立的 Dirichlet 切分缓存（目录名带 _N<n> 后缀）。",
    ]
    return Table(
        "表 3 不同集群规模下的性能",
        ["N", "FedAvg准确率(%)", "FedCARE准确率(%)", "FedCARE通信(MB/轮)", "FedCARE能耗(J/轮)"],
        rows, notes, data,
    )


# --------------------------------------------------------------------------- #
# 紧急模式（断电场景）实验表
# --------------------------------------------------------------------------- #
def _per_round_values(run: RunSummary, key: str) -> List[float]:
    """取某次运行逐轮的某个数值字段（跳过 NaN）。"""
    out: List[float] = []
    for row in run.per_round():
        value = row.get(key)
        try:
            fv = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if fv == fv:  # 非 NaN
            out.append(fv)
    return out


def _first_shortfall_round(run: RunSummary) -> float:
    """首次出现「实际参与数 < 计划台数」的轮次；从未出现则返回 NaN。"""
    for row in run.per_round():
        try:
            offered = float(row.get("n_offered", row.get("n_selected")))
            actual = float(row.get("n_selected"))
        except (TypeError, ValueError):
            continue
        if actual < offered:
            return float(row.get("round", float("nan")))
    return float("nan")


def table_emergency(runs: Sequence[RunSummary], *, n_expected_seeds: int = 5) -> Table:
    """应急模式（ICU 突发断电）实验表。

    列：配置 | 末段准确率 | 首段准确率 | 末轮参与台数 | 枯竭起始轮 | 累计能耗
    ——「首段」取前 20 轮，代表断电初期设备充足时的水平；「末段」取最后 10 轮，
    代表设备大量枯竭后的水平。两者之差反映方法在电量耗竭下的退化程度。
    """
    order = ["fedavg", "fedprox", "fedcare", "no_coverage"]
    groups = group_by(runs, "variant")

    def _group_for(key: str) -> Optional[Sequence[RunSummary]]:
        if key == "no_coverage":
            k = next((x for x in groups if x[0] == "no_coverage"), None)
            return groups[k] if k else None
        plain = [r for r in runs if r.method == key and (r.variant in (None, ""))]
        return plain or None

    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for key in order:
        group = _group_for(key)
        if not group:
            continue
        label = "no_coverage（去覆盖选择）" if key == "no_coverage" else group[0].display

        tail_acc, head_acc, tail_n, first_drop, total_e = [], [], [], [], []
        for r in group:
            pr = r.per_round()
            if not pr:
                continue
            accs = _per_round_values(r, "val_accuracy")
            ns = _per_round_values(r, "n_selected")
            if accs:
                tail_acc.append(float(np.mean(accs[-10:])))
                head_acc.append(float(np.mean(accs[: min(20, len(accs))])))
            if ns:
                tail_n.append(float(np.mean(ns[-10:])))
                # 累计能耗 = Σ_轮(该轮每台平均能耗 × 该轮实际参与台数)
                epr = _per_round_values(r, "energy_j")
                if len(epr) == len(ns):
                    total_e.append(float(np.sum(np.asarray(epr))))  # energy_j 已是每轮总能耗，不再乘参与台数
            d = _first_shortfall_round(r)
            if d == d:
                first_drop.append(d)

        def _ms(values: Sequence[float], ndigits: int = 2, scale: float = 1.0) -> str:
            if not values:
                return "---"
            m, s = mean_std(list(values))
            return f"{m * scale:.{ndigits}f} ± {s * scale:.{ndigits}f}"

        n_seeds = len({r.seed for r in group})
        rows.append([
            label,
            _ms(tail_acc, 2, 100.0),
            _ms(head_acc, 2, 100.0),
            _ms(tail_n, 1),
            _ms(first_drop, 1) if first_drop else "未枯竭",
            f"{float(np.mean(total_e)):.1f}" if total_e else "---",
        ])
        data[key] = {
            "n_seeds": n_seeds,
            "tail_accuracy": {"mean": float(np.mean(tail_acc)) if tail_acc else None},
            "head_accuracy": {"mean": float(np.mean(head_acc)) if head_acc else None},
            "tail_n_selected": {"mean": float(np.mean(tail_n)) if tail_n else None},
            "first_shortfall_round": {
                "mean": float(np.mean(first_drop)) if first_drop else None,
                "n_runs_with_shortfall": len(first_drop),
            },
        }

    notes = [
        f"每种配置 {n_expected_seeds} 个随机种子；断电场景无回充，设备电量耗尽即退出。",
        "「首段」= 前 20 轮验证准确率均值，「末段」= 最后 10 轮验证准确率均值。",
        "「末轮参与台数」= 最后 10 轮实际参与设备数的均值（计划台数固定）。",
        "「枯竭起始轮」= 首次出现实际参与数少于计划台数的轮次；「未枯竭」表示全程满员。",
        "累计能耗 = Σ(该轮参与台数 × 该轮每台能耗)，为整个训练期所有参与设备的总耗电。",
    ]
    return Table(
        "表 7 应急模式（ICU 突发断电）下的性能",
        ["配置", "末段准确率(%)", "首段准确率(%)", "末轮参与台数",
         "枯竭起始轮", "累计能耗(J)"],
        rows, notes, data,
    )


# --------------------------------------------------------------------------- #
# 表 4：消融实验
# --------------------------------------------------------------------------- #
def table_ablation(
    runs: Sequence[RunSummary],
    *,
    rare_classes: Sequence[str] = ("Spoofing", "MQTT"),
    n_expected_seeds: int = 5,
) -> Table:
    """表 4「消融实验」。

    列：配置 | 准确率(%) | 宏F1(%) | 通信量(MB/轮) | 稀有类F1(%)
    """
    metrics = {
        "accuracy": lambda r: r.steady("val_accuracy"),
        "macro_f1": lambda r: r.steady("val_macro_f1"),
        "uplink_mb": lambda r: r.mean_all("uplink_mb"),
        "rare_f1": lambda r: _rare_f1(r, rare_classes),
        "test_accuracy": lambda r: r.steady("test_accuracy"),
    }
    order = ["full", "no_compression", "no_coverage", "no_fairness",
             "no_error_feedback", "no_channel_adaptation", "no_low_rank", "no_layer_importance"]
    groups = group_by(runs, "variant")
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for variant in order:
        key = next((k for k in groups if k[0] == variant), None)
        if key is None:
            continue
        group = groups[key]
        stats = aggregate(group, metrics)
        rows.append([
            group[0].display,
            stats["accuracy"].formatted(scale=100.0, ndigits=2),
            stats["macro_f1"].formatted(scale=100.0, ndigits=2),
            f"{stats['uplink_mb'].mean:.2f}" if np.isfinite(stats["uplink_mb"].mean) else "---",
            stats["rare_f1"].formatted(scale=100.0, ndigits=2),
        ])
        data[str(variant)] = {
            **{k: v.to_dict() for k, v in stats.items()},
            "display": group[0].display,
            "n_seeds": len(collect_seeds(group)),
        }

    # 公平性：参与次数分布（论文正文报告的 38% / 6%）
    fair = _fairness_stats(groups)
    if fair:
        rows.append(["—", "—", "—", "—", "—"])
        for variant, stats in fair.items():
            rows.append([
                f"  {variant} 参与集中度",
                f"top10%={stats['top10_share'] * 100:.1f}%",
                f"bottom30%={stats['bottom30_share'] * 100:.1f}%",
                "—", "—",
            ])

    notes = [
        f"稀有类 F1 = {list(rare_classes)} 两个类别的 F1 均值（论文正文提到的 ARP Spoofing 与 MQTT 注入）。",
        f"每个配置 {n_expected_seeds} 个随机种子，报告均值 ± 标准差。",
        "最后两行为参与次数的集中度指标：参与最多的 10% 设备承担的轮次占比 / "
        "参与最少的 30% 设备承担的轮次占比（论文正文报告的 38% 与 6%）。",
    ]
    return Table(
        "表 4 消融实验（N=50）",
        ["配置", "准确率(%)", "宏F1(%)", "通信量(MB/轮)", "稀有类F1(%)"],
        rows, notes, data,
    )


def _rare_f1(run: RunSummary, classes: Sequence[str]) -> float:
    """取指定类别的 F1 均值；未配置时退化为宏 F1。"""
    vals = [run.per_class_f1(str(c)) for c in classes]
    vals = [v for v in vals if np.isfinite(v)]
    if vals:
        return float(np.mean(vals))
    return run.steady("test_macro_f1")


def _fairness_stats(groups: Dict[Any, Sequence[RunSummary]]) -> Dict[str, Dict[str, float]]:
    """从参与次数分布里提取 top10% / bottom30% 占比（多种子取均值）。"""
    out: Dict[str, Dict[str, float]] = {}
    for key, group in groups.items():
        variant = key[0]
        tops, bottoms = [], []
        for r in group:
            part = r.raw.get("participation", {})
            t = part.get("top10_share")
            b = part.get("bottom30_share")
            if t is not None and np.isfinite(float(t)):
                tops.append(float(t))
            if b is not None and np.isfinite(float(b)):
                bottoms.append(float(b))
        if tops or bottoms:
            out[str(variant)] = {
                "top10_share": float(np.mean(tops)) if tops else float("nan"),
                "bottom30_share": float(np.mean(bottoms)) if bottoms else float("nan"),
            }
    return out


# --------------------------------------------------------------------------- #
# 表 5：收敛轮数
# --------------------------------------------------------------------------- #
def table_convergence(runs: Sequence[RunSummary], *,
                      thresholds: Sequence[float] = (0.90, 0.95, 0.96)) -> Table:
    """表 5「达到目标准确率所需轮数」。"""
    groups = group_by(runs, "method")
    order = ["fedavg", "fedprox", "topk", "powersgd", "fedcare"]
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for method in order:
        key = next((k for k in groups if k[0] == method), None)
        if key is None:
            continue
        group = groups[key]
        row: List[str] = [group[0].display]
        entry: Dict[str, Any] = {}
        for th in thresholds:
            key_str = f"{float(th):.4f}"
            vals = [r.rounds_to_reach(key_str) for r in group]
            nums = [v for v in vals if v is not None]
            if not nums:
                row.append("---")
                entry[key_str] = {"n_reached": 0, "n_total": len(group)}
            else:
                # 未达到的运行按 rounds 计（保守口径），并记录达到次数
                rounds_all = [v if v is not None else group[0].rounds for v in vals]
                mean, _ = mean_std([float(v) for v in rounds_all])
                row.append(f"{mean:.1f}")
                entry[key_str] = {
                    "mean_rounds": float(mean),
                    "n_reached": len(nums),
                    "n_total": len(group),
                    "rounds_all": [int(v) for v in rounds_all],
                }
        rows.append(row)
        data[method] = entry

    notes = [
        "目标准确率为验证集准确率；未在总轮数内达到的运行按总轮数计入（保守口径），"
        "同时记录实际达到的运行次数（见同名 .csv 的 JSON 元数据）。",
        "若某方法全部运行都达到目标，则该列即真实收敛轮数均值。",
    ]
    return Table(
        "表 5 达到目标准确率所需轮数",
        ["方法"] + [f"达到{int(t * 100)}%" for t in thresholds],
        rows, notes, data,
    )


# --------------------------------------------------------------------------- #
# 表 6：能耗分解
# --------------------------------------------------------------------------- #
def table_energy(runs: Sequence[RunSummary]) -> Table:
    """表 6「能耗估算参数与结果（FedAvg vs FedCARE）」。"""
    groups = group_by(runs, "method")
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}

    def _collect(method: str) -> Dict[str, MetricStats]:
        key = next((k for k in groups if k[0] == method), None)
        if key is None:
            return {}
        group = groups[key]
        return aggregate(group, {
            "n_participants": lambda r: r.energy("n_participants"),
            "compute_j": lambda r: r.energy("compute_j"),
            "comm_j": lambda r: r.energy("comm_j"),
            "idle_j": lambda r: r.energy("idle_j"),
            "total_j": lambda r: r.energy("total_j"),
        })

    fed = _collect("fedavg")
    care = _collect("fedcare")
    if not fed or not care:
        return Table("表 6 能耗估算参数与结果", ["项目", "FedAvg", "FedCARE", "降幅(%)"], [],
                     ["未找到 fedavg / fedcare 的能耗结果，请先运行 run_all.py --experiments energy"])

    def _row(name: str, key: str, unit: str = "J") -> List[str]:
        a = fed[key].mean
        b = care[key].mean
        drop = (1.0 - b / a) * 100.0 if a and np.isfinite(a) and np.isfinite(b) else float("nan")
        fmt = (lambda v: f"{v:.1f}") if unit == "J" else (lambda v: f"{v:.0f}")
        return [name, fmt(a), fmt(b), f"{drop:.1f}" if np.isfinite(drop) else "---"]

    rows.append(_row("参与设备数", "n_participants", unit="count"))
    rows.append(_row("平均本地计算能耗", "compute_j"))
    rows.append(_row("平均通信能耗", "comm_j"))
    rows.append(_row("平均静态能耗", "idle_j"))
    rows.append(_row("总能耗", "total_j"))

    # 与论文报告值的对照（只读，不影响任何计算）
    ref = runs[0].raw if runs else {}
    paper_avg = float(ref.get("energy_model", {}).get("reference_fedavg_j", 245.7))
    paper_care = float(ref.get("energy_model", {}).get("reference_fedcare_j", 95.6))
    j_avg, j_care = fed["total_j"].mean, care["total_j"].mean
    rows.append(["—", "—", "—", "—"])
    rows.append([
        "论文表 2 报告值",
        f"{paper_avg:.1f}", f"{paper_care:.1f}",
        f"{(1.0 - paper_care / paper_avg) * 100:.1f}" if paper_avg else "---",
    ])
    rows.append([
        "实测 / 论文",
        f"{j_avg / paper_avg:.2f}×" if paper_avg and np.isfinite(j_avg) else "---",
        f"{j_care / paper_care:.2f}×" if paper_care and np.isfinite(j_care) else "---",
        "—",
    ])

    data = {
        "fedavg": {k: v.to_dict() for k, v in fed.items()},
        "fedcare": {k: v.to_dict() for k, v in care.items()},
        "energy_model": ref.get("energy_model", {}),
        "paper_reference": {"fedavg_j": paper_avg, "fedcare_j": paper_care},
    }
    notes = [
        "能耗单位为 J/轮，为所有参与设备的合计。",
        "三项均为**解析计算，不含任何标定/拟合参数**：",
        "  计算 E_comp = κ·f²·C·E_local·|D_i|（κ = 1e-10 @ GHz ≡ 论文的 1e-28 @ Hz）；",
        "  通信 E_comm = P_tx·M_up/R_up + P_rx·M_down/R_down；",
        "  静态 E_static = P_static·t（energy.static_power_w 默认为 0，即不建模）。",
        "最后两行是**只读对照**：论文表 2 的报告值，以及实测值与它的倍数关系。",
        "⚠️ 论文的 245.7 / 95.6 J 是投稿前的**估算值**（见 ReadmeFirst.docx 第 1 条），",
        "   不是实测。差异应通过**修改论文数字**解决，而不是调参去凑。",
        "⚠️ 论文表 2/表 6 中 FedAvg/FedProx 为全员 50 台、Top-k/PowerSGD 的能耗"
        "（238.4 / 241.2 J）也对应 50 台；本表按实际参与设备数统计。",
    ]
    return Table("表 6 能耗估算参数与结果（N=50，每轮平均）",
                 ["项目", "FedAvg", "FedCARE", "降幅(%)"], rows, notes, data)


# --------------------------------------------------------------------------- #
# 运行时表
# --------------------------------------------------------------------------- #
def table_runtime(runs: Sequence[RunSummary]) -> Table:
    """论文 6.2「每轮训练时间」对应的表格。"""
    groups = group_by(runs, "method")
    order = ["fedavg", "fedprox", "topk", "powersgd", "fedcare"]
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for method in order:
        key = next((k for k in groups if k[0] == method), None)
        if key is None:
            continue
        group = groups[key]
        stats = aggregate(group, {
            "seconds_per_round": lambda r: float(r.raw.get("seconds_per_round", float("nan"))),
            "seconds_total": lambda r: float(r.raw.get("seconds_total", float("nan"))),
        })
        n = int(group[0].n_clients)
        rows.append([
            group[0].display,
            str(n),
            f"{stats['seconds_per_round'].mean:.3f}",
            f"{stats['seconds_total'].mean:.1f}",
        ])
        data[method] = {k: v.to_dict() for k, v in stats.items()}
    notes = [
        "墙钟时间取决于运行机器，仅用于说明「单轮训练时间满足临床模型更新周期」这一量级判断。",
        "论文 6.2 报告的 12.6 s/轮对应 A100 + Xeon Gold 6330 服务器；"
        "本表为当前机器的实测值，两者不可直接比较。",
    ]
    return Table("训练时间（每轮墙钟时间）",
                 ["方法", "N", "秒/轮", "总秒数"], rows, notes, data)


# --------------------------------------------------------------------------- #
# 通信量三档口径明细（论文 5.6 自查用）
# --------------------------------------------------------------------------- #
def table_communication(runs: Sequence[RunSummary]) -> Table:
    """通信量三档口径明细：真实模型字节 / 真实传输字节 / 论文口径有效载荷。"""
    groups = group_by(runs, "method")
    order = ["fedavg", "fedprox", "topk", "powersgd", "fedcare"]
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for method in order:
        key = next((k for k in groups if k[0] == method), None)
        if key is None:
            continue
        group = groups[key]
        stats = aggregate(group, {
            "paper_mb": lambda r: r.comm("uplink_model_mb"),
            "true_mb": lambda r: r.comm("uplink_true_mb"),
            "model_mb": lambda r: r.comm("uplink_model_mb"),
            "raw_mb": lambda r: r.comm("uplink_raw_mb"),
            "compression_ratio": lambda r: r.comm("compression_ratio"),
        })
        rows.append([
            group[0].display,
            f"{stats['raw_mb'].mean * 1000:.2f} kB",
            f"{stats['model_mb'].mean * 1000:.2f} kB",
            f"{stats['true_mb'].mean:.4f}",
            f"{stats['paper_mb'].mean:.2f}",
            f"{stats['compression_ratio'].mean:.4f}",
        ])
        data[method] = {k: v.to_dict() for k, v in stats.items()}
    notes = [
        "「模型字节(未压缩)」= 完整 MLP 更新大小（float32）；"
        "「模型字节(压缩后)」= 稀疏非零值 + 低秩因子；"
        "「真实传输」= 压缩后模型 + 稀疏索引 + 协议头；"
        "「论文口径」= 压缩后模型参数本身（不含稀疏索引与协议头）。",
        "「论文口径」与能耗模型的 M_up 同口径（comm.paper_uplink_bytes）。",
    ]
    return Table("通信量三档口径明细（N=50）",
                 ["方法", "模型字节(未压缩)", "模型字节(压缩后)", "真实传输(MB/轮)",
                  "论文口径(MB/轮)", "压缩比"],
                 rows, notes, data)


# --------------------------------------------------------------------------- #
# 参与口径对照（部署口径 vs 等预算口径）
# --------------------------------------------------------------------------- #
def table_participation(
    deploy_runs: Sequence[RunSummary],
    uniform_runs: Sequence[RunSummary],
    *,
    n_expected_seeds: int = 5,
) -> Table:
    """参与口径对照表：部署口径（各方法按自身形态）vs 等预算口径（每轮统一台数）。

    * **部署口径**（``run_all.py --experiments main``）：
      不做客户端选择的基线用满全部设备，FedCARE 由覆盖感知选择模块决定实际动用数。
      回答「作为两个完整部署方案，谁更省」。
    * **等预算口径**（``run_all.py --experiments main_uniform``）：
      五个方法一律每轮 ``train.clients_per_round`` 台，只有算法不同。
      回答「覆盖感知选择相比随机选择贡献了多少」，用于隔离算法本身的贡献。

    ``Δ`` 列 = 等预算 − 部署。能耗的 Δ 主要由参与台数差驱动，因此
    **判断选择策略本身的价值应看等预算口径下 FedCARE 与基线之差**，
    而不是部署口径下的总降幅（后者主要来自「用的设备少」）。
    """
    metrics = {
        "accuracy": lambda r: r.steady("val_accuracy"),
        "energy_j": lambda r: r.mean_all("energy_j"),
        "n_selected": lambda r: r.mean_all("n_selected"),
    }
    order = ["fedavg", "fedprox", "topk", "powersgd", "fedcare"]

    def _index(runs: Sequence[RunSummary]) -> Dict[str, List[RunSummary]]:
        groups = group_by(runs, "method")
        return {k[0]: list(groups[k]) for k in groups}

    dep = _index(deploy_runs)
    uni = _index(uniform_runs)

    def _fmt(value: float, ndigits: int, sign: bool = False) -> str:
        if not np.isfinite(value):
            return "---"
        return f"{value:+.{ndigits}f}" if sign else f"{value:.{ndigits}f}"

    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for method in order:
        group_d, group_u = dep.get(method), uni.get(method)
        if not group_d and not group_u:
            continue
        display = (group_d or group_u)[0].display
        entry: Dict[str, Any] = {}
        row: List[str] = [display]
        for label, group in (("deploy", group_d), ("uniform", group_u)):
            if not group:
                row += ["---", "---", "---"]
                continue
            stats = aggregate(group, metrics, source="steady")
            nsel = stats["n_selected"].mean
            acc = stats["accuracy"].mean * 100.0
            ene = stats["energy_j"].mean
            entry[label] = {"n_selected": nsel, "accuracy": acc, "energy_j": ene}
            row += [_fmt(nsel, 1), _fmt(acc, 2), _fmt(ene, 1)]
        if "deploy" in entry and "uniform" in entry:
            d_acc = entry["uniform"]["accuracy"] - entry["deploy"]["accuracy"]
            d_ene = entry["uniform"]["energy_j"] - entry["deploy"]["energy_j"]
            entry["delta"] = {"accuracy": d_acc, "energy_j": d_ene}
            row += [_fmt(d_acc, 2, sign=True), _fmt(d_ene, 1, sign=True)]
        else:
            row += ["---", "---"]
        rows.append(row)
        data[method] = entry

    notes = [
        f"每种方法 {n_expected_seeds} 个随机种子；准确率为收敛后最后 10 轮在全局验证集上的均值，"
        "能耗与台数为全轮均值。",
        "「部署口径」= 各方法按自身形态运行（基线全员参与，FedCARE 自行选择）；"
        "「等预算口径」= 五个方法一律每轮 clients_per_round 台。",
        "Δ = 等预算 - 部署。能耗 Δ 主要由参与台数差驱动；"
        "判断「选择策略本身」的贡献应看等预算口径下 FedCARE 与基线之差。",
    ]
    return Table(
        "参与口径对照（部署口径 vs 等预算口径，N=50）",
        ["方法", "部署台数", "部署准确率(%)", "部署能耗(J/轮)",
         "等预算台数", "等预算准确率(%)", "等预算能耗(J/轮)", "Δ准确率", "Δ能耗"],
        rows, notes, data,
    )


# --------------------------------------------------------------------------- #
# 审稿补充实验：鲁棒聚合（P0）、客户端动态性（P1）、攻击补充指标（P2）
# --------------------------------------------------------------------------- #
def _target_class_recall(run: RunSummary, target: Optional[str] = None) -> float:
    """攻击翻转目标类的召回率（测试集）。

    优先读 ``_build_summary`` 写入的 ``attack_metrics.target_recall``；
    旧结果文件没有该字段时，回退到 ``per_class[目标类]["recall"]``。
    干净基线运行没有 ``attack`` 字段，需由调用方通过 ``target`` 显式指定目标类。
    """
    metrics = run.raw.get("attack_metrics") or {}
    value = metrics.get("target_recall")
    if value is not None:
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    name = str(
        target
        or metrics.get("target_class")
        or run.raw.get("attack", {}).get("target_class", "")
    )
    entry = run.raw.get("per_class", {}).get(name)
    if isinstance(entry, dict):
        try:
            return float(entry.get("recall", float("nan")))
        except (TypeError, ValueError):
            return float("nan")
    return float("nan")


def _rounds_to_threshold(run: RunSummary, threshold: float = 0.80) -> float:
    """验证准确率首次达到阈值的轮数（0-based）；未达到时按总轮数删失计入。

    与 :meth:`fedcare.federated.server.TrainResult.rounds_to_reach` 的口径一致
    （返回首次达标轮的 ``round_idx``）。旧结果文件没有 ``rounds_to_80`` 字段，
    这里从 ``per_round`` 现算，使新老批次可比。
    """
    metrics = run.raw.get("attack_metrics") or {}
    cached = metrics.get("rounds_to_80")
    if cached is not None:
        return float(cached)
    accs = _per_round_values(run, "val_accuracy")
    if not accs:
        return float("nan")
    for i, value in enumerate(accs):
        if np.isfinite(value) and value >= float(threshold):
            return float(i)
    return float(len(accs))


def table_robust(runs: Sequence[RunSummary], *, n_expected_seeds: int = 2) -> Table:
    """P0 表：20% 标签翻转投毒下五种服务器端处置的对比。

    行：FedAvg（无防御，等权平均）、Median、Trimmed-Mean、Krum、FedCARE（默认）。
    列：收敛后准确率、宏 F1、翻转目标类召回率、达到 80% 验证准确率所需轮数。
    「目标类召回率」与「收敛轮数」即审稿意见 P2 的两项补充指标。
    """
    order = ("uniform", "median", "trimmed_mean", "krum", "fedcare")
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    for key in order:
        if key == "fedcare":
            group = [r for r in runs if r.method == "fedcare"]
        else:
            group = [
                r for r in runs
                if r.method == "fedavg"
                and str(r.raw.get("config_summary", {}).get("aggregation", "")) == key
            ]
        if not group:
            continue
        accs = [r.steady("val_accuracy") for r in group]
        f1s = [r.steady("val_macro_f1") for r in group]
        recalls = [_target_class_recall(r) for r in group]
        rounds = [_rounds_to_threshold(r) for r in group]
        n_sel = [
            float(np.mean(_per_round_values(r, "n_selected"))) for r in group
        ]
        n_sel = [v for v in n_sel if np.isfinite(v)]
        rows.append([
            group[0].display,
            format_mean_std(accs, scale=100.0, ndigits=2),
            format_mean_std(f1s, scale=100.0, ndigits=2),
            format_mean_std(recalls, scale=100.0, ndigits=2),
            format_mean_std(rounds, ndigits=1),
            format_mean_std(n_sel, ndigits=1),
        ])
        data[key] = {
            "accuracy": mean_std(accs),
            "macro_f1": mean_std(f1s),
            "target_recall": mean_std(recalls),
            "rounds_to_80": mean_std(rounds),
            "n_selected": mean_std(n_sel),
        }
    n_seeds = len({r.seed for r in runs})
    # 每轮实际被选中的恶意台数（Krum 的 f 取值复核依据）
    stats = [r.raw.get("attack_selection_stats") or {} for r in runs]
    mal_mean = [float(s.get("mean_selected_malicious", float("nan"))) for s in stats]
    mal_mean = [v for v in mal_mean if np.isfinite(v)]
    mal_max = [int(s.get("max_selected_malicious", 0)) for s in stats]
    f_used = max(
        (int(r.raw.get("config_summary", {}).get("n_byzantine", 0) or 0) for r in runs),
        default=0,
    )
    notes = [
        f"恶意比例 20%，目标类标签整体翻转；{n_seeds} 个种子，"
        "取收敛后最后 10 轮均值；未达 80% 按 100 轮删失计入",
        "前四行均为「随机选择 + 无压缩 + 每轮 20 台」的等预算口径，只有聚合方式不同；"
        "末行为 FedCARE 完整默认配置（覆盖感知选择 + 自适应压缩 + 等权平均）",
        f"Krum 的恶意台上界取 f={f_used}（保守上界而非期望值：n=20、20% 恶意比例时"
        "期望入选 4 台但实际分布可达 5--8 台，f=8 覆盖该分布的高分位且满足 2f+3=19<=20）",
    ]
    if mal_mean:
        notes.append(
            f"实测每轮入选恶意台数均值 {np.mean(mal_mean):.2f}、最大 {max(mal_max)}，"
            + ("均未超过 f" if max(mal_max) <= f_used else "最大值超过 f，Krum 的筛选可能失效")
        )
    return Table(
        title="鲁棒聚合对比（20% 标签翻转投毒）",
        header=["聚合方式", "准确率(%)", "宏F1(%)", "目标类召回(%)", "达到80%轮数", "平均参与台数"],
        rows=rows,
        notes=notes,
        data=data,
    )


def _dynamics_label(run: RunSummary) -> str:
    """把客户端动态性参数渲染成「条件」列的文字。"""
    dyn = run.raw.get("dynamics") or {}
    rate = float(dyn.get("churn_rate", 0.0) or 0.0)
    start = int(dyn.get("partition_start_round", -1))
    length = int(dyn.get("partition_rounds", 0) or 0)
    frac = float(dyn.get("partition_fraction", 0.0) or 0.0)
    if start >= 0 and length > 0 and frac > 0.0:
        return f"分区{frac * 100:.0f}%（轮{start}--{start + length - 1}）"
    if rate > 0.0:
        return f"churn {rate * 100:.0f}%"
    return "无动态性（对照）"


def _dynamics_metrics(
    run: RunSummary, *, start: int = 30, length: int = 10, last_k: int = 10
) -> Dict[str, float]:
    """客户端动态性实验的逐运行指标：末段精度、窗口期精度、波动、恢复轮数。"""
    accs = _per_round_values(run, "val_accuracy")
    selected = _per_round_values(run, "n_selected")
    out = {
        "steady": float("nan"),
        "window": float("nan"),
        "std": float("nan"),
        "recover": float("nan"),
        "n_selected_mean": float("nan"),
        "n_selected_end": float("nan"),
    }
    if not accs:
        return out
    n = len(accs)
    tail = np.asarray(accs[-min(last_k, n):], dtype=np.float64)
    out["steady"] = float(np.nanmean(tail))
    out["std"] = float(np.nanstd(tail, ddof=1)) if tail.size > 1 else 0.0
    window = np.asarray(accs[start:min(start + length, n)], dtype=np.float64)
    if window.size:
        out["window"] = float(np.nanmean(window))
    # 恢复轮数：以窗口前 20 轮的均值为基准，窗口结束后首次回到该水平的相对轮数；
    # 未恢复按「总轮数 − 窗口结束轮」删失计入（与表 5、表 11 的删失口径一致）。
    # 运行轮数不足以覆盖窗口时（如冒烟实验只跑 3 轮），窗口与恢复轮数均无意义，置 NaN。
    end = start + length
    if n <= end:
        return out
    base_vals = np.asarray(accs[max(0, start - 20):start], dtype=np.float64)
    base = float(np.nanmean(base_vals)) if base_vals.size else float("nan")
    recover = float(max(n - end, 0))
    if np.isfinite(base):
        for i in range(end, n):
            if np.isfinite(accs[i]) and accs[i] >= base:
                recover = float(i - end)
                break
    out["recover"] = recover
    if selected:
        sel = np.asarray(selected, dtype=np.float64)
        out["n_selected_mean"] = float(np.nanmean(sel))
        out["n_selected_end"] = float(np.mean(selected[-min(last_k, len(selected)):]))
    return out


def table_churn(runs: Sequence[RunSummary], *, n_expected_seeds: int = 2) -> Table:
    """P1 表：客户端随机退出与网络分区下的精度与恢复。

    行：每个动态性条件 × 方法（FedAvg / FedCARE）。
    列：末段准确率、窗口期（0-based 第 30--39 轮）准确率、逐轮准确率标准差、
    窗口结束后的恢复轮数、末轮参与台数。

    「恢复轮数」只在分区条件下表示真正的故障恢复；无故障的 churn 条件同样
    计算（以窗口前水平为基准），可作为同口径的参照，不代表故障恢复。
    """
    order = ("fedavg", "fedcare")
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    seen_conditions: List[str] = []
    for run in runs:
        label = _dynamics_label(run)
        if label not in seen_conditions:
            seen_conditions.append(label)

    def _condition_rank(label: str) -> float:
        """条件排序键：无动态性 -> churn 10% -> churn 20% -> 网络分区。"""
        if label.startswith("无动态性"):
            return 0.0
        if label.startswith("churn"):
            try:
                return float(label.split()[1].rstrip("%"))
            except (IndexError, ValueError):
                return 1.0
        return 100.0
    seen_conditions.sort(key=_condition_rank)
    for label in seen_conditions:
        for name in order:
            group = [r for r in runs if _dynamics_label(r) == label and r.method == name]
            if not group:
                continue
            metrics = [_dynamics_metrics(r) for r in group]
            steady = [m["steady"] for m in metrics]
            window = [m["window"] for m in metrics]
            std = [m["std"] for m in metrics]
            recover = [m["recover"] for m in metrics]
            n_sel_mean = [m["n_selected_mean"] for m in metrics]
            n_sel = [m["n_selected_end"] for m in metrics]
            is_partition = "分区" in label
            rows.append([
                label,
                group[0].display,
                format_mean_std(steady, scale=100.0, ndigits=2),
                format_mean_std(window, scale=100.0, ndigits=2),
                format_mean_std(std, scale=100.0, ndigits=2),
                format_mean_std(n_sel_mean, ndigits=1),
                format_mean_std(recover, ndigits=1) if is_partition else "---",
                format_mean_std(n_sel, ndigits=1),
            ])
            data[f"{label}|{name}"] = {
                "steady": mean_std(steady),
                "window": mean_std(window),
                "std": mean_std(std),
                "recover": mean_std(recover),
                "n_selected_mean": mean_std(n_sel_mean),
                "n_selected_end": mean_std(n_sel),
            }
    n_seeds = len({r.seed for r in runs})
    return Table(
        title="客户端动态性下的检测性能与恢复",
        header=[
            "条件", "方法", "末段准确率(%)", "第31--40轮准确率(%)",
            "逐轮标准差(百分点)", "平均参与台数", "恢复轮数", "末轮参与台数",
        ],
        rows=rows,
        notes=[
            f"{n_seeds} 个种子；窗口为 0-based 第 30--39 轮（训练轮次第 31--40 轮）",
            "恢复轮数 = 窗口结束后首次回到窗口前 20 轮均值水平的相对轮数，"
            "未恢复按总轮数删失计入；churn 条件无故障窗口，该项记为 ---",
            "逐轮独立 Bernoulli 属于 transient churn，与分区的 sustained outage 是两类不同故障；"
            "平均参与台数用于区分「掉线减少参与」与「选择策略改变」两种机制",
        ],
        data=data,
    )


def _attack_condition_label(run: RunSummary) -> str:
    """攻击实验的条件文字（投毒比例或膨胀倍数）。"""
    attack = run.raw.get("attack") or {}
    fraction = float(attack.get("malicious_fraction", 0.0) or 0.0)
    factor = float(attack.get("inflation_factor", 1.0) or 1.0)
    if run.experiment == "poison":
        return f"翻转 {fraction * 100:.0f}%"
    if run.experiment == "inflate":
        return f"膨胀 ×{factor:.0f}"
    return f"恶意 {fraction * 100:.0f}%"


def table_attack_metrics(
    attack_runs: Sequence[RunSummary],
    clean_runs: Sequence[RunSummary],
    *,
    threshold: float = 0.80,
) -> Table:
    """P2 表：投毒 / 膨胀攻击下的目标类召回退化与收敛轮数变化。

    攻击运行取 ``poison`` 与 ``inflate``；干净参照取同方法、同种子的
    等预算口径运行（``main_uniform``，缺省时回退 ``main``）。差值列均为
    「攻击 − 干净」的有符号均值：目标类召回为负说明该类被压制，
    收敛轮数为正说明达到 80% 准确率更慢。
    """
    clean: Dict[Tuple[str, int], RunSummary] = {}
    for run in clean_runs:
        if run.variant in (None, ""):
            clean[(run.method, int(run.seed))] = run

    order = ["fedavg", "fedprox", "topk", "powersgd", "oort", "fedcs", "fedcare"]
    rows: List[List[str]] = []
    data: Dict[str, Any] = {}
    grouped: Dict[Tuple[str, str], List[RunSummary]] = {}
    for run in attack_runs:
        grouped.setdefault((run.experiment, _attack_condition_label(run)), []).append(run)
    for (experiment, condition), group in sorted(grouped.items()):
        exp_label = {"poison": "标签翻转", "inflate": "覆盖膨胀"}.get(experiment, experiment)
        for name in order:
            sub = [r for r in group if r.method == name]
            if not sub:
                continue
            target = str(
                (sub[0].raw.get("attack_metrics") or {}).get("target_class")
                or (sub[0].raw.get("attack") or {}).get("target_class", "")
            )
            recalls = [_target_class_recall(r, target) for r in sub]
            rounds = [_rounds_to_threshold(r, threshold) for r in sub]
            d_recall: List[float] = []
            d_rounds: List[float] = []
            for run in sub:
                ref = clean.get((run.method, int(run.seed)))
                if ref is None:
                    continue
                r_recall = _target_class_recall(run, target) - _target_class_recall(ref, target)
                r_round = _rounds_to_threshold(run, threshold) - _rounds_to_threshold(ref, threshold)
                if np.isfinite(r_recall):
                    d_recall.append(r_recall)
                if np.isfinite(r_round):
                    d_rounds.append(r_round)
            # 只有存在「同方法同种子」干净参照的方法才列出：否则绝对召回率无法
            # 归因到攻击（也没有 Δ 列可读），展示这类行反而会误导结论。
            if not d_recall and not d_rounds:
                continue
            rows.append([
                exp_label,
                condition,
                sub[0].display,
                format_mean_std(recalls, scale=100.0, ndigits=2),
                f"{np.mean(d_recall) * 100:+.2f}" if d_recall else "---",
                format_mean_std(rounds, ndigits=1),
                f"{np.mean(d_rounds):+.1f}" if d_rounds else "---",
            ])
            data[f"{experiment}|{condition}|{name}"] = {
                "target_recall": mean_std(recalls),
                "rounds_to_80": mean_std(rounds),
                "delta_target_recall": mean_std(d_recall),
                "delta_rounds_to_80": mean_std(d_rounds),
            }
    n_seeds = len({r.seed for r in attack_runs})
    return Table(
        title="对抗攻击的补充指标：目标类退化与收敛延迟",
        header=[
            "实验", "条件", "方法", "目标类召回(%)", "Δ目标类召回(百分点)",
            "达到80%轮数", "Δ达到80%轮数",
        ],
        rows=rows,
        notes=[
            f"攻击运行 {n_seeds} 个种子的均值；目标类为翻转 / 膨胀的目标类（Spoofing）",
            "干净参照取等预算口径（main_uniform）同方法同种子运行；"
            "Δ = 攻击 − 干净，负值表示目标类召回下降，正值表示收敛变慢",
            "只列出存在同方法同种子干净参照的方法；无配对参照的方法不展示绝对召回率",
            "未达到 80% 准确率的运行按总轮数删失计入（与表 5 口径一致）",
        ],
        data=data,
    )


# --------------------------------------------------------------------------- #
# 批量导出
# --------------------------------------------------------------------------- #
def table_poison(runs: Sequence[RunSummary], *, n_expected_seeds: int = 5) -> Table:
    """表 8：标签翻转投毒下的表现（按恶意比例 × 方法分组）。"""
    order = ["fedavg", "fedprox", "topk", "powersgd", "oort", "fedcs", "fedcare"]
    fractions = sorted(
        {float(r.raw.get("attack", {}).get("malicious_fraction", 0.0)) for r in runs}
    )
    rows: List[List[str]] = []
    for frac in fractions:
        for name in order:
            group = [
                r for r in runs
                if r.method == name
                and abs(float(r.raw.get("attack", {}).get("malicious_fraction", 0.0)) - frac) < 1e-9
            ]
            if not group:
                continue
            acc = [r.steady("val_accuracy") for r in group]
            f1 = [r.steady("val_macro_f1") for r in group]
            rows.append([
                f"{frac * 100:.0f}%",
                group[0].display,
                format_mean_std(acc, scale=100.0, ndigits=2),
                format_mean_std(f1, scale=100.0, ndigits=2),
            ])
    n_seeds = len({r.seed for r in runs})
    return Table(
        title="标签翻转投毒下的检测性能",
        header=["恶意比例", "方法", "准确率(%)", "宏F1(%)"],
        rows=rows,
        notes=[f"标签翻转投毒；每种配置 {n_seeds} 个种子，取收敛后最后 10 轮均值"],
    )


def table_inflate(runs: Sequence[RunSummary], *, n_expected_seeds: int = 5) -> Table:
    """表 9：覆盖膨胀攻击下的入选偏移与精度。

    「攻击者入选率」= 恶意设备被选中的轮次占比，用来量化自报统计被撬动的程度；
    它只对做客户端选择的方法有意义，``FedAvg`` 等全员参与的方法该列记为 ``—``。
    """
    order = ["fedavg", "fedprox", "topk", "powersgd", "oort", "fedcs", "fedcare"]
    factors = sorted(
        {float(r.raw.get("attack", {}).get("inflation_factor", 1.0)) for r in runs}
    )
    rows: List[List[str]] = []
    for k in factors:
        for name in order:
            group = [
                r for r in runs
                if r.method == name
                and abs(float(r.raw.get("attack", {}).get("inflation_factor", 1.0)) - k) < 1e-9
            ]
            if not group:
                continue
            acc = [r.steady("val_accuracy") for r in group]
            rows.append([
                f"×{k:.0f}",
                group[0].display,
                format_mean_std(acc, scale=100.0, ndigits=2),
            ])
    n_seeds = len({r.seed for r in runs})
    return Table(
        title="覆盖膨胀攻击下的检测性能",
        header=["膨胀倍数", "方法", "准确率(%)"],
        rows=rows,
        notes=[f"20% 恶意客户端虚报目标类样本数；每种配置 {n_seeds} 个种子"],
    )


def table_defense(runs: Sequence[RunSummary], *, n_expected_seeds: int = 5) -> Table:
    """表 10：防御消融（无防御 / 中位数截断 / 截断+信任项）。"""
    order = ["none", "clip"]
    labels = {"none": "无防御", "clip": "类别和约束"}
    rows: List[List[str]] = []
    for level in order:
        for name in ("fedavg", "fedcare"):
            group = [r for r in runs if r.method == name and str(r.display).endswith(f"-{level}")]
            if not group:
                continue
            acc = [r.steady("val_accuracy") for r in group]
            rows.append([
                labels[level],
                str(group[0].display).split("-")[0],
                format_mean_std(acc, scale=100.0, ndigits=2),
            ])
    n_seeds = len({r.seed for r in runs})
    return Table(
        title="防御消融（膨胀×10 且翻转标签）",
        header=["防御配置", "方法", "末段准确率(%)"],
        rows=rows,
        notes=[f"{n_seeds} 个种子的最后 10 轮均值"],
    )


def table_recovery(runs: Sequence[RunSummary], *, n_expected_seeds: int = 5) -> Table:
    """表 11：供电恢复后的精度回升。

    「恢复轮数」= 精度首次回到「断电前水平」的轮次；未恢复的运行按总轮数计入，
    与表 5 的删失口径一致。同时给出「末段准确率」与「末轮参与台数」。
    """
    order = ["fedavg", "fedprox", "fedcare", "no_coverage"]
    groups = group_by(runs, "variant")

    def _group_for(key: str) -> Optional[Sequence[RunSummary]]:
        if key == "no_coverage":
            k = next((x for x in groups if x[0] == "no_coverage"), None)
            return groups[k] if k else None
        plain = [r for r in runs if r.method == key and (r.variant in (None, ""))]
        return plain or None

    rows: List[List[str]] = []
    for key in order:
        group = _group_for(key)
        if not group:
            continue
        label = "no_coverage（去覆盖选择）" if key == "no_coverage" else group[0].display
        tail, n_end, recover = [], [], []
        for r in group:
            accs = _per_round_values(r, "val_accuracy")
            ns = _per_round_values(r, "n_selected")
            if accs:
                tail.append(float(np.mean(accs[-10:])))
                # 基准取「断电前」的前 20 轮均值；轮数不足 20 时基准不可靠，
                # 该次运行不参与恢复轮数统计（与表 5 的删失口径一致）。
                if len(accs) >= 20:
                    head = float(np.mean(accs[:20]))
                    hit = next((i + 1 for i, v in enumerate(accs) if v >= head), len(accs))
                    recover.append(float(hit))
            if ns:
                n_end.append(float(np.mean(ns[-10:])))
        rows.append([
            label,
            format_mean_std(tail, scale=100.0, ndigits=2),
            format_mean_std(n_end, ndigits=1),
            format_mean_std(recover, ndigits=1) if recover else "---",
        ])
    n_seeds = len({r.seed for r in runs})
    return Table(
        title="供电恢复后的精度回升",
        header=["配置", "末段准确率(%)", "末轮参与台数", "恢复轮数"],
        rows=rows,
        notes=[f"第 40 轮恢复市电并回充；{n_seeds} 个种子，未恢复按总轮数计入"],
    )


def build_all(
    runs: Sequence[RunSummary],
    *,
    n_expected_seeds: int = 5,
    rare_classes: Sequence[str] = ("Spoofing", "MQTT"),
) -> Dict[str, Table]:
    """按实验分组，生成全部存在的表格。"""
    by_exp = group_by(runs, "experiment")
    tables: Dict[str, Table] = {}

    def _pick(name: str) -> List[RunSummary]:
        key = next((k for k in by_exp if k[0] == name), None)
        return list(by_exp[key]) if key else []

    main_runs = _pick("main")
    if main_runs:
        tables["table2_main"] = table_main(main_runs, n_expected_seeds=n_expected_seeds)
        tables["table2_main_allrounds"] = table_main(
            main_runs, n_expected_seeds=n_expected_seeds, source="mean_all"
        )
        tables["comm_detail"] = table_communication(main_runs)
    uniform_runs = _pick("main_uniform")
    if uniform_runs:
        tables["table2b_uniform"] = table_main(
            uniform_runs, n_expected_seeds=n_expected_seeds
        )
        if main_runs:
            tables["table_participation"] = table_participation(
                main_runs, uniform_runs, n_expected_seeds=n_expected_seeds
            )
    swarm_runs = _pick("swarm")
    if swarm_runs:
        tables["table3_swarm"] = table_swarm(swarm_runs, n_expected_seeds=n_expected_seeds)
    ablation_runs = _pick("ablation")
    if ablation_runs:
        tables["table4_ablation"] = table_ablation(
            ablation_runs, rare_classes=rare_classes, n_expected_seeds=n_expected_seeds
        )
    converge_runs = _pick("converge")
    if converge_runs:
        tables["table5_convergence"] = table_convergence(converge_runs)
    energy_runs = _pick("energy") or main_runs
    if energy_runs:
        tables["table6_energy"] = table_energy(energy_runs)
    runtime_runs = _pick("runtime")
    if runtime_runs:
        tables["runtime"] = table_runtime(runtime_runs)
    emergency_runs = _pick("emergency")
    if emergency_runs:
        tables["table7_emergency"] = table_emergency(
            emergency_runs, n_expected_seeds=n_expected_seeds
        )
    poison_runs = _pick("poison")
    if poison_runs:
        tables["table8_poison"] = table_poison(poison_runs, n_expected_seeds=n_expected_seeds)
    inflate_runs = _pick("inflate")
    if inflate_runs:
        tables["table9_inflate"] = table_inflate(inflate_runs, n_expected_seeds=n_expected_seeds)
    defense_runs = _pick("defense")
    if defense_runs:
        tables["table10_defense"] = table_defense(defense_runs, n_expected_seeds=n_expected_seeds)
    recovery_runs = _pick("recovery")
    if recovery_runs:
        tables["table11_recovery"] = table_recovery(
            recovery_runs, n_expected_seeds=n_expected_seeds
        )
    # ---- 审稿补充实验（P0 / P1 / P2） ---- #
    robust_runs = _pick("robust")
    if robust_runs:
        tables["table12_robust"] = table_robust(
            robust_runs, n_expected_seeds=max(2, n_expected_seeds)
        )
    churn_runs = _pick("churn")
    if churn_runs:
        tables["table13_churn"] = table_churn(
            churn_runs, n_expected_seeds=max(2, n_expected_seeds)
        )
    attack_metric_runs = list(_pick("poison")) + list(_pick("inflate"))
    clean_reference = uniform_runs or main_runs
    if attack_metric_runs and clean_reference:
        tables["table14_attack_metrics"] = table_attack_metrics(
            attack_metric_runs, clean_reference
        )
    return tables


def export_all(tables: Dict[str, Table], out_dir: Path) -> List[Path]:
    """把全部表格导出到 ``out_dir/tables/``，返回生成的文件路径。"""
    out_dir = ensure_dir(Path(out_dir) / "tables")
    written: List[Path] = []
    for stem, table in tables.items():
        _write(table, out_dir, stem)
        written += [out_dir / f"{stem}.md", out_dir / f"{stem}.csv", out_dir / f"{stem}.tex"]
    return written
