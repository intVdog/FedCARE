# -*- coding: utf-8 -*-
"""攻击补充指标提取（审稿意见 P2）：目标类退化与收敛轮数变化。

背景
----
既有的投毒 / 覆盖膨胀实验只报告了总体准确率与宏 F1，这不足以刻画攻击
的着力点。本脚本从**已有结果 JSON** 中再提取两项指标，不重训模型：

1. **目标类召回率**：恶意客户端翻转 / 膨胀所针对的类别（默认 ``Spoofing``）
   在测试集上的召回率，以及相对「同方法、同种子」干净基线的退化量
   （百分点）。它回答「攻击是否真的压制了目标类」。
2. **达到 80% 验证准确率所需轮数**：攻击下收敛被拖慢多少轮。未在总轮数内
   达到的运行按总轮数删失计入（与论文表 5 的删失口径一致）。

数据来源
--------
攻击运行取 ``poison``（标签翻转）与 ``inflate``（覆盖膨胀）两组；
干净参照优先取**等预算口径**（``main_uniform``）的同方法同种子运行，
缺失时回退 ``main``。多个 ``--results`` 目录按「后者优先」去重，
以便用新实现批次覆盖旧实现批次里的同名运行。

用法
----
::

    python code/scripts/attack_metrics.py \
        --results results/runall_20261022-084033 results/runall_20261023-180643 \
        --clean results/runall_20261013-161632 results/runall_20261023-180643 \
        --out results/attack_metrics

产物
----
``<out>/attack_metrics.json``：逐运行指标 + 按条件聚合的均值 / 标准差；
``<out>/attack_metrics.md``：可直接贴进论文草稿的 Markdown 表格。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 允许 `python code/scripts/attack_metrics.py` 直接运行
_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from _cli import banner  # noqa: E402

from fedcare.reporting.aggregate import RunSummary, load_runs, mean_std  # noqa: E402
from fedcare.reporting.tables import Table  # noqa: E402
from fedcare.utils.common import ensure_dir, get_logger, save_json, setup_logging  # noqa: E402

logger = get_logger(__name__)

#: 参与汇总的方法顺序（与论文表 2 一致）。
METHOD_ORDER = ("fedavg", "fedprox", "topk", "powersgd", "oort", "fedcs", "fedcare")
#: 默认的收敛阈值：验证准确率达到 80% 所需的轮数。
DEFAULT_THRESHOLD = 0.80


# --------------------------------------------------------------------------- #
# 逐运行指标
# --------------------------------------------------------------------------- #
def _target_class(run: RunSummary) -> str:
    """本次攻击运行的目标类名。"""
    metrics = run.raw.get("attack_metrics") or {}
    target = metrics.get("target_class")
    if target:
        return str(target)
    return str((run.raw.get("attack") or {}).get("target_class", ""))


def _per_class_value(run: RunSummary, class_name: str, key: str) -> float:
    """从测试集逐类别报告中取一个数值（缺失时返回 NaN）。"""
    if not class_name:
        return float("nan")
    entry = (run.raw.get("per_class") or {}).get(class_name)
    if not isinstance(entry, dict):
        return float("nan")
    try:
        return float(entry.get(key, float("nan")))
    except (TypeError, ValueError):
        return float("nan")


def _rounds_to_threshold(run: RunSummary, threshold: float) -> float:
    """验证准确率首次达到阈值的轮数（0-based）；未达到按总轮数删失计入。"""
    metrics = run.raw.get("attack_metrics") or {}
    cached = metrics.get("rounds_to_80")
    if cached is not None and abs(float(threshold) - DEFAULT_THRESHOLD) < 1e-12:
        try:
            return float(cached)
        except (TypeError, ValueError):
            pass
    accs = [
        float(row.get("val_accuracy", float("nan")))
        for row in run.raw.get("per_round", [])
    ]
    if not accs:
        return float("nan")
    for idx, value in enumerate(accs):
        if np.isfinite(value) and value >= float(threshold):
            return float(idx)
    return float(len(accs))


def _condition_label(run: RunSummary) -> str:
    """攻击条件文字（投毒比例或膨胀倍数）。"""
    attack = run.raw.get("attack") or {}
    if run.experiment == "poison":
        return f"翻转 {float(attack.get('malicious_fraction', 0.0)) * 100:.0f}%"
    if run.experiment == "inflate":
        return f"膨胀 ×{float(attack.get('inflation_factor', 1.0)):.0f}"
    return f"恶意 {float(attack.get('malicious_fraction', 0.0)) * 100:.0f}%"


def _experiment_label(experiment: str) -> str:
    """实验名 -> 中文标签。"""
    return {"poison": "标签翻转投毒", "inflate": "覆盖膨胀攻击"}.get(experiment, experiment)


# --------------------------------------------------------------------------- #
# 数据装载与去重
# --------------------------------------------------------------------------- #
def load_merged(result_dirs: Sequence[str], experiment: Optional[str] = None) -> List[RunSummary]:
    """读取多个结果目录并去重（**后者优先**）。

    去重键为 ``(experiment, tag, seed)``：同一实验、同一配置标签、同一种子的
    运行在多个批次里重复出现时，保留 ``--results`` 列表中靠后的那份。
    这样可以用新实现批次覆盖旧实现批次的同名运行，而不必手工挑目录。
    """
    merged: Dict[Tuple[str, str, int], RunSummary] = {}
    for raw_dir in result_dirs:
        path = Path(raw_dir)
        if not path.exists():
            logger.warning("结果目录不存在，跳过: %s", path)
            continue
        runs = load_runs(path, experiment=experiment)
        logger.info("从 %s 读取 %d 条运行摘要", path, len(runs))
        for run in runs:
            merged[(run.experiment, run.tag, int(run.seed))] = run
    return list(merged.values())


def pick_clean_reference(runs: Sequence[RunSummary]) -> Dict[Tuple[str, int], RunSummary]:
    """构造「干净基线」查找表：``(method, seed) -> 运行``。

    优先等预算口径（``main_uniform``），缺失时回退部署口径（``main``）；
    同口径下若同方法同种子有多个运行，后出现者覆盖前者。
    """
    clean: Dict[Tuple[str, int], RunSummary] = {}
    for experiment in ("main", "main_uniform"):  # main_uniform 后写入，优先级更高
        for run in runs:
            if run.experiment != experiment or run.variant not in (None, ""):
                continue
            clean[(run.method, int(run.seed))] = run
    return clean


# --------------------------------------------------------------------------- #
# 指标计算
# --------------------------------------------------------------------------- #
def compute_rows(
    attack_runs: Sequence[RunSummary],
    clean: Dict[Tuple[str, int], RunSummary],
    *,
    threshold: float,
) -> List[Dict[str, Any]]:
    """逐运行计算 P2 指标与相对干净基线的差值。"""
    rows: List[Dict[str, Any]] = []
    for run in sorted(
        attack_runs,
        key=lambda r: (r.experiment, int(r.raw.get("attack", {}).get("malicious_fraction", 0.0)),
                       int(r.raw.get("attack", {}).get("inflation_factor", 1.0)), r.method, r.seed),
    ):
        target = _target_class(run)
        recall = _per_class_value(run, target, "recall")
        precision = _per_class_value(run, target, "precision")
        f1 = _per_class_value(run, target, "f1")
        rounds = _rounds_to_threshold(run, threshold)
        ref = clean.get((run.method, int(run.seed)))
        ref_recall = _per_class_value(ref, target, "recall") if ref is not None else float("nan")
        ref_rounds = _rounds_to_threshold(ref, threshold) if ref is not None else float("nan")
        rows.append({
            "experiment": run.experiment,
            "experiment_label": _experiment_label(run.experiment),
            "condition": _condition_label(run),
            "method": run.method,
            "display": run.display,
            "seed": int(run.seed),
            "target_class": target,
            "accuracy": run.steady("val_accuracy"),
            "macro_f1": run.steady("val_macro_f1"),
            "target_recall": recall,
            "target_precision": precision,
            "target_f1": f1,
            "rounds_to_80": rounds,
            "clean_reference": (
                None if ref is None else
                {"tag": ref.tag, "seed": int(ref.seed), "accuracy": ref.steady("val_accuracy")}
            ),
            "delta_target_recall": (
                float(recall - ref_recall)
                if np.isfinite(recall) and np.isfinite(ref_recall) else float("nan")
            ),
            "delta_rounds_to_80": (
                float(rounds - ref_rounds)
                if np.isfinite(rounds) and np.isfinite(ref_rounds) else float("nan")
            ),
        })
    return rows


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按（实验, 条件, 方法）聚合：均值、标准差、样本数。"""
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["experiment"]), str(row["condition"]), str(row["method"]))
        grouped.setdefault(key, []).append(row)

    def _stats(key: str, values: Sequence[float]) -> Dict[str, float]:
        mean, std = mean_std([float(v) for v in values if v is not None])
        return {"key": key, "mean": mean, "std": std, "n": int(len(values))}

    out: List[Dict[str, Any]] = []
    for (experiment, condition, method), group in sorted(grouped.items()):
        out.append({
            "experiment": experiment,
            "experiment_label": _experiment_label(experiment),
            "condition": condition,
            "method": method,
            "display": str(group[0]["display"]),
            "n": len(group),
            "target_class": str(group[0]["target_class"]),
            "accuracy": _stats("accuracy", [r["accuracy"] for r in group]),
            "macro_f1": _stats("macro_f1", [r["macro_f1"] for r in group]),
            "target_recall": _stats("target_recall", [r["target_recall"] for r in group]),
            "delta_target_recall": _stats("delta_target_recall", [r["delta_target_recall"] for r in group]),
            "rounds_to_80": _stats("rounds_to_80", [r["rounds_to_80"] for r in group]),
            "delta_rounds_to_80": _stats("delta_rounds_to_80", [r["delta_rounds_to_80"] for r in group]),
        })
    return out


# --------------------------------------------------------------------------- #
# 表格渲染
# --------------------------------------------------------------------------- #
def _fmt_stats(stats: Dict[str, float], *, scale: float = 1.0, ndigits: int = 2) -> str:
    """把 ``mean/std`` 渲染成 ``"mean ± std"``（NaN 显示 ``---``）。"""
    mean = float(stats.get("mean", float("nan")))
    if not np.isfinite(mean):
        return "---"
    std = float(stats.get("std", float("nan")))
    if not np.isfinite(std):
        std = 0.0
    return f"{mean * scale:.{ndigits}f} ± {std * scale:.{ndigits}f}"


def build_tables(summary: Sequence[Dict[str, Any]], *, threshold: float) -> Dict[str, Table]:
    """生成两张 Markdown 表：目标类退化、收敛延迟。"""
    rows_recall: List[List[str]] = []
    rows_rounds: List[List[str]] = []
    for entry in summary:
        rows_recall.append([
            entry["experiment_label"],
            str(entry["condition"]),
            str(entry["display"]),
            _fmt_stats(entry["target_recall"], scale=100.0),
            _fmt_stats(entry["delta_target_recall"], scale=100.0),
            _fmt_stats(entry["accuracy"], scale=100.0),
        ])
        delta = float(entry["delta_rounds_to_80"].get("mean", float("nan")))
        rows_rounds.append([
            entry["experiment_label"],
            str(entry["condition"]),
            str(entry["display"]),
            _fmt_stats(entry["rounds_to_80"], ndigits=1),
            f"{delta:+.1f}" if np.isfinite(delta) else "---",
        ])
    notes = [
        f"收敛阈值 {threshold * 100:.0f}% 验证准确率；未达到按总轮数删失计入",
        "目标类为攻击所针对的类别（翻转 / 膨胀的目标类）",
        "Δ = 攻击 − 干净基线（同方法同种子，优先等预算口径）；"
        "负的目标类召回差表示该类被压制，正的收敛轮数差表示收敛变慢",
    ]
    return {
        "attack_target_recall": Table(
            title="对抗攻击下的目标类召回退化（P2 指标 b）",
            header=["实验", "条件", "方法", "目标类召回(%)", "Δ目标类召回(百分点)", "准确率(%)"],
            rows=rows_recall,
            notes=notes,
        ),
        "attack_rounds_to_80": Table(
            title="对抗攻击下的收敛延迟（P2 指标 c）",
            header=["实验", "条件", "方法", f"达到{threshold * 100:.0f}%轮数", "Δ轮数"],
            rows=rows_rounds,
            notes=notes,
        ),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="攻击补充指标提取（目标类退化 + 收敛轮数变化）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results", nargs="+", required=True,
        help="包含 poison / inflate 运行的结果目录（可给多个；靠后者覆盖同名运行）",
    )
    parser.add_argument(
        "--clean", nargs="+", default=None,
        help="干净基线的结果目录（默认沿用 --results 中的 main / main_uniform）",
    )
    parser.add_argument(
        "--out", default="results/attack_metrics",
        help="输出目录（默认 results/attack_metrics）",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"收敛轮数的准确率阈值（默认 {DEFAULT_THRESHOLD}）",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    setup_logging(args.log_level)
    banner("攻击补充指标提取（P2）")

    attack_runs = load_merged(args.results)
    attack_runs = [r for r in attack_runs if r.experiment in ("poison", "inflate")]
    if not attack_runs:
        print("[错误] 未找到 poison / inflate 运行摘要。")
        return 2

    clean_dirs = args.clean if args.clean else list(args.results)
    clean_runs = load_merged(clean_dirs)
    clean = pick_clean_reference(clean_runs)
    print(f"攻击运行 {len(attack_runs)} 条；干净基线 {len(clean)} 条（(方法, 种子) 对）")

    rows = compute_rows(attack_runs, clean, threshold=float(args.threshold))
    summary = summarize_rows(rows)
    tables = build_tables(summary, threshold=float(args.threshold))

    out_dir = ensure_dir(Path(args.out))
    save_json({
        "threshold": float(args.threshold),
        "n_attack_runs": len(rows),
        "n_clean_reference": len(clean),
        "result_dirs": [str(Path(p)) for p in args.results],
        "clean_dirs": [str(Path(p)) for p in clean_dirs],
        "runs": rows,
        "summary": summary,
    }, out_dir / "attack_metrics.json")

    lines = ["# 攻击补充指标（P2）", ""]
    lines.append(f"- 攻击运行: **{len(rows)}** 条；干净基线: **{len(clean)}** 条 (方法, 种子) 对")
    lines.append(f"- 收敛阈值: **{float(args.threshold) * 100:.0f}%** 验证准确率")
    lines.append(f"- 攻击结果目录: {', '.join(str(Path(p)) for p in args.results)}")
    lines.append("")
    for stem, table in tables.items():
        lines += [f'<a id="{stem}"></a>', "", table.to_markdown(), ""]
    path = out_dir / "attack_metrics.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    for stem, table in tables.items():
        (out_dir / f"{stem}.md").write_text(table.to_markdown(), encoding="utf-8")
        (out_dir / f"{stem}.csv").parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / f"{stem}.csv")

    print(f"\n[完成] 指标写入: {out_dir / 'attack_metrics.json'}")
    print(f"       表格写入: {path}")
    for table in tables.values():
        print("\n" + table.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
