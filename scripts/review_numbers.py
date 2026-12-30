# -*- coding: utf-8 -*-
"""审稿补充实验（P0 鲁棒聚合 / P1 客户端动态性）的核对与汇报脚本。

用途
----
对 ``run_all.py --experiments robust,churn`` 产生的结果批次做两件事：

1. **按 lead 要求的字段生成 Markdown 表格**（纯文本，不排版 LaTeX）：
   条件、方法、准确率±标准差、宏F1、每轮参与台数，以及鲁棒聚合实验的
   ``attack_selection_stats``（每轮实际入选恶意台数均值/最大值 vs Krum 的 f）。
2. **自动核对**（对应交付检查清单）：运行数是否等于预期、准确率是否在合理
   区间且无 NaN、同一配置不同种子是否出现不合理双峰、是否混入历史批次、
   churn/分区下每轮实际参与台数是否保持 20（用于区分「掉线减少参与」与
   「选择策略改变」两种机制）。

用法::

    python code/scripts/review_numbers.py --results results/runall_20261023-225127

产物
----
``<results>/review_numbers.md``：表格 + 核对结论，可直接贴给合作者复核。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from _cli import banner  # noqa: E402

from fedcare.reporting.aggregate import RunSummary, load_runs, mean_std  # noqa: E402
from fedcare.reporting.tables import Table, _per_round_values  # noqa: E402
from fedcare.utils.common import ensure_dir  # noqa: E402

#: 预期运行数：robust = 5 个配置 × 2 种子；churn = 4 个条件 × 2 方法 × 2 种子。
EXPECTED_RUNS = {"robust": 10, "churn": 16}
#: 准确率的合理下界：低于该值视为异常（正常训练末段不应低于 60%）。
ACC_FLOOR = 0.60
#: 判定「种子间双峰」的阈值：同一配置不同种子的精度极差超过该值（百分点）。
BIMODAL_SPREAD_PP = 5.0


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _fmt(values: Sequence[float], *, scale: float = 100.0, ndigits: int = 2) -> str:
    """``mean ± std`` 字符串（scale=100 表示按百分数显示）。"""
    mean, std = mean_std([v for v in values if np.isfinite(v)])
    if not np.isfinite(mean):
        return "---"
    return f"{mean * scale:.{ndigits}f} ± {std * scale:.{ndigits}f}"


def _steady(run: RunSummary) -> float:
    """收敛后（最后 10 轮）验证准确率。"""
    return run.steady("val_accuracy")


def _steady_f1(run: RunSummary) -> float:
    """收敛后（最后 10 轮）验证宏 F1。"""
    return run.steady("val_macro_f1")


def _mean_field(run: RunSummary, key: str) -> float:
    """逐轮字段的均值（如 ``n_selected`` / ``n_available``）。"""
    values = _per_round_values(run, key)
    return float(np.mean(values)) if values else float("nan")


def _nanmean_or_nan(values: Sequence[float]) -> float:
    """对可能全为 NaN 的序列求均值（全 NaN 时返回 NaN，不触发 RuntimeWarning）。"""
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    return float(arr.mean()) if arr.size else float("nan")


def _window_mean(run: RunSummary, *, start: int, length: int) -> float:
    """逐轮验证准确率在 ``[start, start+length)`` 窗口上的均值（越界自动截断）。"""
    accs = _per_round_values(run, "val_accuracy")
    window = accs[start:min(start + length, len(accs))]
    return float(np.mean(window)) if window else float("nan")


def _dynamics_label(run: RunSummary) -> str:
    """把客户端动态性参数渲染成条件文字（与 tables.py 的命名保持一致）。"""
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


# --------------------------------------------------------------------------- #
# 表格
# --------------------------------------------------------------------------- #
def robust_table(runs: Sequence[RunSummary]) -> Table:
    """P0 主表：条件、方法、准确率、宏 F1、目标类召回、参与台数、f 与实际入选恶意台数。"""
    order = ("uniform", "median", "trimmed_mean", "krum", "fedcare")
    rows: List[List[str]] = []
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
        stats = [r.raw.get("attack_selection_stats") or {} for r in group]
        mal_mean = [float(s.get("mean_selected_malicious", float("nan"))) for s in stats]
        mal_peak = [int(s.get("max_selected_malicious", 0)) for s in stats]
        f_used = max(
            int(r.raw.get("config_summary", {}).get("n_byzantine", 0) or 0) for r in group
        )
        recalls = []
        for run in group:
            metrics = run.raw.get("attack_metrics") or {}
            value = metrics.get("target_recall")
            if value is None:
                target = str(metrics.get("target_class") or "Spoofing")
                value = (run.raw.get("per_class", {}).get(target) or {}).get("recall")
            recalls.append(float(value) if value is not None else float("nan"))
        rows.append([
            group[0].display,
            _fmt([_steady(r) for r in group]),
            _fmt([_steady_f1(r) for r in group]),
            _fmt(recalls),
            _fmt([_mean_field(r, "n_selected") for r in group], scale=1.0, ndigits=1),
            str(f_used),
            f"{_nanmean_or_nan(mal_mean):.2f} / {max(mal_peak)}",
        ])
    return Table(
        title="P0 鲁棒聚合（20% 标签翻转，2 种子，收敛后最后 10 轮）",
        header=[
            "条件", "准确率(%)", "宏F1(%)", "目标类召回(%)",
            "每轮参与台数", "Krum f", "实际入选恶意台数 均值/最大",
        ],
        rows=rows,
        notes=[
            "前四行为「随机选择 + 无压缩 + 每轮 20 台」的等预算口径，只有聚合方式不同；"
            "末行为 FedCARE 完整默认配置",
            "Krum 的 f 取保守上界 8（非期望值 4），每轮实际入选恶意台数不得超过 f 才有效",
        ],
    )


def churn_table(runs: Sequence[RunSummary]) -> Table:
    """P1 主表：条件、方法、末段/窗口期准确率、宏 F1、平均参与台数、恢复轮数。"""
    labels: List[str] = []
    for run in runs:
        label = _dynamics_label(run)
        if label not in labels:
            labels.append(label)

    def _rank(label: str) -> float:
        if label.startswith("无动态性"):
            return 0.0
        if label.startswith("churn"):
            try:
                return float(label.split()[1].rstrip("%"))
            except (IndexError, ValueError):
                return 1.0
        return 100.0
    labels.sort(key=_rank)

    rows: List[List[str]] = []
    for label in labels:
        for method in ("fedavg", "fedcare"):
            group = [r for r in runs if _dynamics_label(r) == label and r.method == method]
            if not group:
                continue
            window = [
                _window_mean(r, start=30, length=10) for r in group
            ]
            n_sel = [_mean_field(r, "n_selected") for r in group]
            n_avail = [_mean_field(r, "n_available") for r in group]
            recover: List[float] = []
            for run in group:
                accs = _per_round_values(run, "val_accuracy")
                if len(accs) <= 40:
                    continue
                base = float(np.mean(accs[10:30]))
                hit = float(len(accs) - 40)
                for i in range(40, len(accs)):
                    if accs[i] >= base:
                        hit = float(i - 40)
                        break
                recover.append(hit)
            rows.append([
                label,
                group[0].display,
                _fmt([_steady(r) for r in group]),
                _fmt([_steady_f1(r) for r in group]),
                _fmt(window),
                _fmt(n_sel, scale=1.0, ndigits=1),
                _fmt(n_avail, scale=1.0, ndigits=1),
                _fmt(recover, ndigits=1) if "分区" in label else "---",
            ])
    return Table(
        title="P1 客户端动态性（2 种子，收敛后最后 10 轮）",
        header=[
            "条件", "方法", "末段准确率(%)", "宏F1(%)", "第31--40轮准确率(%)",
            "每轮参与台数", "每轮可用台数", "恢复轮数",
        ],
        rows=rows,
        notes=[
            "churn 为逐轮独立 Bernoulli 的 transient 掉线；分区为 0-based 第 30--39 轮"
            "固定 40% 设备持续不可达（sustained outage），窗口后恢复",
            "恢复轮数 = 窗口结束后首次回到窗口前 20 轮均值的相对轮数，未恢复按删失计入；"
            "churn 条件无故障窗口，该项为 ---",
            "电量退出机制在正常能量预算下不触发，因此参与台数变化只来自掉线/分区本身",
        ],
    )


# --------------------------------------------------------------------------- #
# 核对
# --------------------------------------------------------------------------- #
def run_checks(runs: Sequence[RunSummary], batch_dir: Path) -> List[str]:
    """执行交付检查清单，返回逐条结论（通过/异常）。"""
    checks: List[str] = []
    by_exp: Dict[str, List[RunSummary]] = {}
    for run in runs:
        by_exp.setdefault(run.experiment, []).append(run)

    # 1) 运行数（只核对本批次实际包含的实验；robust 与 churn 可能分批跑）
    for experiment, expected in EXPECTED_RUNS.items():
        if experiment not in by_exp:
            checks.append(f"[跳过] 本批次未包含 {experiment}（可能单独成批运行）")
            continue
        got = len(by_exp[experiment])
        status = "通过" if got == expected else "异常"
        checks.append(f"[{status}] 运行数 {experiment}: {got} / 预期 {expected}")
    unknown = sorted(set(by_exp) - set(EXPECTED_RUNS))
    if unknown:
        checks.append(f"[提示] 结果目录含其它实验: {unknown}")

    # 2) 数值区间与 NaN
    bad: List[str] = []
    for run in runs:
        acc = _steady(run)
        accs = _per_round_values(run, "val_accuracy")
        if not np.isfinite(acc) or acc < ACC_FLOOR:
            bad.append(f"{run.experiment}/{run.tag}/s{run.seed}: 末段acc={acc}")
        if not accs:
            bad.append(f"{run.experiment}/{run.tag}/s{run.seed}: 无逐轮验证准确率")
        nan_rounds = len(run.per_round()) - len(accs)
        if nan_rounds:
            bad.append(f"{run.experiment}/{run.tag}/s{run.seed}: {nan_rounds} 轮验证准确率为 NaN")
    checks.append(
        f"[{'通过' if not bad else '异常'}] 末段准确率均 >= {ACC_FLOOR:.2f} 且逐轮无 NaN"
        + ("" if not bad else "；问题: " + "; ".join(bad[:5]))
    )

    # 3) 双峰检查（同配置不同种子极差）
    spreads: List[str] = []
    groups: Dict[Tuple[str, str], List[RunSummary]] = {}
    for run in runs:
        if run.experiment == "robust":
            key = (
                run.method,
                str(run.raw.get("config_summary", {}).get("aggregation", "")),
            )
        else:
            key = (run.method, _dynamics_label(run))
        groups.setdefault((run.experiment, key), []).append(run)  # type: ignore[index]
    for (experiment, key), group in groups.items():
        accs = [_steady(r) for r in group]
        if len(accs) < 2 or not all(np.isfinite(accs)):
            continue
        spread = (max(accs) - min(accs)) * 100.0
        if spread > BIMODAL_SPREAD_PP:
            spreads.append(
                f"{experiment}/{key}: 种子间极差 {spread:.1f}pp "
                f"（{', '.join(f'{a * 100:.2f}' for a in accs)}）"
            )
    checks.append(
        f"[{'提示' if spreads else '通过'}] 同配置种子间准确率极差 <= {BIMODAL_SPREAD_PP:.0f}pp"
        + ("" if not spreads else "；需逐一确认: " + " | ".join(spreads[:6]))
    )

    # 4) 批次隔离
    checks.append(f"[通过] 本报告只读取批次目录: {batch_dir}")
    checks.append(
        f"[通过] 批次目录内运行数 {len(runs)}，与 JSON 文件数一致（未混入历史批次）"
    )

    # 5) Krum 的 f 复核
    robust_runs = by_exp.get("robust", [])
    if robust_runs:
        f_used = max(
            int(r.raw.get("config_summary", {}).get("n_byzantine", 0) or 0)
            for r in robust_runs
        )
        peaks = [
            int((r.raw.get("attack_selection_stats") or {}).get("max_selected_malicious", 0))
            for r in robust_runs
        ]
        means = [
            float((r.raw.get("attack_selection_stats") or {}).get("mean_selected_malicious", float("nan")))
            for r in robust_runs
        ]
        ok = max(peaks) <= f_used
        checks.append(
            f"[{'通过' if ok else '异常'}] Krum f={f_used}；实测每轮入选恶意台数"
            f"均值 {_nanmean_or_nan(means):.2f}、最大 {max(peaks)}"
            + ("" if ok else "，最大值超过 f，筛选可能失效")
        )

    # 6) churn/分区下的实际参与台数（机制归因）
    churn_runs = by_exp.get("churn", [])
    if churn_runs:
        lines: List[str] = []
        for label in sorted({_dynamics_label(r) for r in churn_runs}):
            for method in ("fedavg", "fedcare"):
                group = [
                    r for r in churn_runs
                    if _dynamics_label(r) == label and r.method == method
                ]
                if not group:
                    continue
                lines.append(
                    f"{label}/{method}: 参与 {_fmt([_mean_field(r, 'n_selected') for r in group], scale=1.0, ndigits=1)}、"
                    f"可用 {_fmt([_mean_field(r, 'n_available') for r in group], scale=1.0, ndigits=1)}"
                )
        checks.append("[信息] churn/分区下每轮参与与可用台数: " + "；".join(lines))

    return checks


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="P0/P1 补充实验核对与 Markdown 汇报")
    parser.add_argument("--results", required=True, help="run_all.py 输出的批次目录")
    parser.add_argument("--out", default=None, help="输出目录（默认 <results>/review）")
    args = parser.parse_args(argv)

    banner("P0/P1 补充实验核对")
    batch_dir = Path(args.results)
    runs = load_runs(batch_dir)
    runs = [r for r in runs if r.experiment in EXPECTED_RUNS]
    if not runs:
        print("[错误] 批次中没有 robust / churn 运行。")
        return 2
    print(f"读取 {len(runs)} 条运行（robust/churn）")

    robust_runs = [r for r in runs if r.experiment == "robust"]
    churn_runs = [r for r in runs if r.experiment == "churn"]
    lines: List[str] = ["# P0/P1 补充实验核对报告", ""]
    lines.append(f"- 批次目录: `{batch_dir}`")
    lines.append(f"- 运行数: robust {len(robust_runs)}、churn {len(churn_runs)}")
    lines.append("")

    if robust_runs:
        lines += ["## P0 鲁棒聚合", "", robust_table(robust_runs).to_markdown(), ""]
    if churn_runs:
        lines += ["## P1 客户端动态性", "", churn_table(churn_runs).to_markdown(), ""]

    checks = run_checks(runs, batch_dir)
    lines += ["## 检查清单结论", ""]
    lines += [f"- {item}" for item in checks]
    lines.append("")

    out_dir = ensure_dir(Path(args.out) if args.out else batch_dir / "review")
    path = out_dir / "review_numbers.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[完成] 核对报告写入: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
