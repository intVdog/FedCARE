# -*- coding: utf-8 -*-
"""图数据生成：为论文图 1（通信-能耗散点）与图 2（收敛曲线）导出数据文件。

论文的图是 pgfplots/TikZ 绘制的，因此本模块**不绘图**，
而是导出可直接 ``\\addplot table`` 的数据文件与完整的 LaTeX 片段，
避免引入 matplotlib 依赖，也避免「代码画的图和论文里的图不一致」。

导出内容
--------
* ``fig1_efficiency.dat``  : ``方法 通信量(MB/轮) 能耗(J/轮)`` —— 对应论文图 1；
* ``fig2_convergence.dat`` : ``轮数 方法1 方法2 ...`` 的宽表 —— 对应论文图 2；
* ``fig2_<method>.dat``    : 每个方法一份 ``轮数 测试准确率`` 长表；
* ``fig1.tex`` / ``fig2.tex``: 可直接 \\input 的 pgfplots 片段（含中文标签）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..utils.common import ensure_dir, get_logger, save_json
from .aggregate import RunSummary, group_by

logger = get_logger(__name__)

#: 论文图 1 使用的颜色与标记（与论文 TikZ 源码保持一致）
FIGURE1_STYLES: Dict[str, Tuple[str, str]] = {
    "fedavg": ("blue", "*"),
    "fedprox": ("cyan", "square*"),
    "topk": ("orange", "triangle*"),
    "powersgd": ("green!70!black", "diamond*"),
    "fedcare": ("red", "pentagon*"),
}
#: 论文图 2 中曲线的绘制顺序
FIGURE2_ORDER = ("fedavg", "fedprox", "topk", "powersgd", "fedcare")


# --------------------------------------------------------------------------- #
# 图 1
# --------------------------------------------------------------------------- #
def export_figure1(
    runs: Sequence[RunSummary],
    out_dir: Path,
    *,
    source: str = "steady",
) -> Optional[Path]:
    """导出图 1（通信量 vs 能耗散点）的数据与 LaTeX 片段。

    Parameters
    ----------
    source:
        ``steady`` 取收敛后均值，``mean_all`` 取全轮平均。

    Returns
    -------
    Path or None
        生成的 ``.dat`` 文件路径（数据不足时返回 ``None``）。
    """
    groups = group_by(runs, "method")
    rows: List[Tuple[str, float, float]] = []
    for method in FIGURE1_STYLES:
        key = next((k for k in groups if k[0] == method), None)
        if key is None:
            continue
        group = groups[key]
        mb = np.array([r.mean_all("uplink_mb") for r in group], dtype=np.float64)
        joule = np.array([r.mean_all("energy_j") for r in group], dtype=np.float64)
        mb = mb[np.isfinite(mb)]
        joule = joule[np.isfinite(joule)]
        if mb.size == 0 or joule.size == 0:
            continue
        rows.append((group[0].display, float(mb.mean()), float(joule.mean())))
    if not rows:
        logger.warning("图 1：没有可用的主实验结果（需要 run_all.py --experiments main）")
        return None

    out_dir = ensure_dir(out_dir)
    dat = out_dir / "fig1_efficiency.dat"
    with dat.open("w", encoding="utf-8") as fh:
        fh.write("# 方法 通信量(MB/轮) 能耗(J/轮)\n")
        for display, mb, joule in rows:
            fh.write(f"{display} {mb:.6f} {joule:.6f}\n")

    (out_dir / "fig1.tex").write_text(_figure1_latex(rows), encoding="utf-8")
    logger.info("图 1 数据已导出: %s", dat)
    return dat


def _figure1_latex(rows: Sequence[Tuple[str, float, float]]) -> str:
    """生成图 1 的 pgfplots 片段（含每点坐标）。"""
    styles = list(FIGURE1_STYLES.items())
    lines = [
        "% 由 code/scripts/report.py 自动生成；可直接替换论文中的 figure 环境",
        r"\begin{figure}[htbp]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    width=0.75\textwidth,",
        r"    height=0.5\textwidth,",
        r"    xlabel={每轮通信量 (MB, log scale)},",
        r"    ylabel={每轮能耗 (J)},",
        r"    xmode=log,",
        r"    grid=both,",
        r"    legend pos=north east,",
        r"    legend style={font=\small},",
        r"    mark size=3pt,",
        r"]",
    ]
    for i, (display, mb, joule) in enumerate(rows):
        colour, mark = styles[i][1] if i < len(styles) else ("black", "*")
        lines.append(
            rf"\addplot[only marks, mark={mark}, mark size=5pt, {colour}] "
            rf"coordinates {{({mb:.4f}, {joule:.2f})}};"
        )
        lines.append(rf"\addlegendentry{{{display}}}")
    lines += [
        r"\end{axis}",
        r"\end{tikzpicture}",
        r"\caption{通信量与能耗效率对比（气泡越靠左下越优）}",
        r"\label{fig:efficiency}",
        r"\end{figure}",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# 图 2
# --------------------------------------------------------------------------- #
def export_figure2(runs: Sequence[RunSummary], out_dir: Path) -> Optional[Path]:
    """导出图 2（训练轮数 vs 测试准确率）的数据与 LaTeX 片段。

    需要 ``run_all.py --experiments converge``（``train.test_eval_every > 0``），
    否则逐轮记录里没有测试准确率。
    """
    groups = group_by(runs, "method")
    series: Dict[str, Dict[int, float]] = {}
    for method in FIGURE2_ORDER:
        key = next((k for k in groups if k[0] == method), None)
        if key is None:
            continue
        per_round: Dict[int, List[float]] = {}
        for r in groups[key]:
            for row in r.per_round():
                acc = row.get("test_accuracy", float("nan"))
                if acc is None or not np.isfinite(acc):
                    continue
                per_round.setdefault(int(row["round"]), []).append(float(acc))
        if per_round:
            series[method] = {k: float(np.mean(v)) for k, v in sorted(per_round.items())}

    if not series:
        logger.warning(
            "图 2：逐轮记录中没有测试准确率。"
            "请运行 run_all.py --experiments converge（会把 train.test_eval_every 设为 5）。"
        )
        return None

    out_dir = ensure_dir(out_dir)
    rounds = sorted({r for s in series.values() for r in s})
    methods = [m for m in FIGURE2_ORDER if m in series]

    wide = out_dir / "fig2_convergence.dat"
    with wide.open("w", encoding="utf-8") as fh:
        fh.write("# 轮数 " + " ".join(methods) + "\n")
        for r in rounds:
            values = [
                f"{series[m][r] * 100:.4f}" if r in series[m] else "nan" for m in methods
            ]
            fh.write(f"{r} " + " ".join(values) + "\n")

    for m in methods:
        path = out_dir / f"fig2_{m}.dat"
        with path.open("w", encoding="utf-8") as fh:
            fh.write("# 轮数 测试准确率(%)\n")
            for r in sorted(series[m]):
                fh.write(f"{r} {series[m][r] * 100:.4f}\n")

    (out_dir / "fig2.tex").write_text(_figure2_latex(series, methods), encoding="utf-8")
    logger.info("图 2 数据已导出: %s（%d 个方法 × %d 个轮次点）", wide, len(methods), len(rounds))
    return wide


def _figure2_latex(series: Dict[str, Dict[int, float]], methods: Sequence[str]) -> str:
    """生成图 2 的 pgfplots 片段。"""
    lines = [
        "% 由 code/scripts/report.py 自动生成；可直接替换论文中的 figure 环境",
        r"\begin{figure*}[htbp]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"    width=0.92\linewidth,",
        r"    height=0.42\linewidth,",
        r"    xlabel={训练轮数},",
        r"    ylabel={测试准确率 (\%)},",
        r"    grid=both,",
        r"    legend pos=south east,",
        r"    legend style={font=\small},",
        r"    cycle list name=color list,",
        r"]",
    ]
    for i, method in enumerate(methods):
        coords = " ".join(
            f"({r},{series[method][r] * 100:.3f})" for r in sorted(series[method])
        )
        opts = "smooth, very thick, red" if method == "fedcare" else "smooth, thick"
        lines.append(rf"\addplot[{opts}] coordinates {{{coords}}};")
        lines.append(rf"\addlegendentry{{{_display_name(method)}}}")
    lines += [
        r"\end{axis}",
        r"\end{tikzpicture}",
        r"\caption{训练轮数与测试准确率的关系}",
        r"\label{fig:convergence}",
        r"\end{figure*}",
    ]
    return "\n".join(lines) + "\n"


def _display_name(method: str) -> str:
    """方法名 -> 论文中的显示名。"""
    from ..federated.methods import METHODS

    spec = METHODS.get(method)
    return spec.display_name if spec else method


# --------------------------------------------------------------------------- #
# 批量导出
# --------------------------------------------------------------------------- #
def export_all(runs: Sequence[RunSummary], out_dir: Path) -> Dict[str, Optional[Path]]:
    """导出全部图数据到 ``out_dir/figures/``。"""
    fig_dir = ensure_dir(Path(out_dir) / "figures")
    return {
        "figure1": export_figure1(runs, fig_dir),
        "figure2": export_figure2(runs, fig_dir),
    }
