# -*- coding: utf-8 -*-
"""把两张图以 pgfplots 形式插入论文（矢量，风格与现有图一致）。

数据：
    图 (a) 断电期每轮“剩余电量足以完成本轮训练的设备数”，FedCARE / FedCS，5 种子均值；
    图 (b) 标签翻转攻击 Clean / 10% / 20% 的准确率，FedCARE / FedCS，均值±标准差。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"E:\Code_data\MLearning\FedCARE")
RESULTS = ROOT / "results"
TEX = ROOT / "_paper" / "ICU_v3_2026-10-25.tex"


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_curve(method: str, metric: str = "n_feasible") -> np.ndarray:
    by_seed: dict[int, list[float]] = {}
    for f in sorted(RESULTS.glob(f"emgcurve*/runs/emergency/emergency_{method}_N50_*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        by_seed.setdefault(int(j["seed"]), [float(r.get(metric, np.nan)) for r in j["per_round"]])
    assert len(by_seed) == 5, f"{method} 种子数 {len(by_seed)}"
    return np.array([by_seed[s] for s in sorted(by_seed)]).mean(axis=0)


def load_bars(method: str) -> dict[str, tuple[float, float]]:
    if method == "fedcare":
        clean_dir, clean_tag = RESULTS / "runall_20261025-164246/runs/main_uniform", "fedcare"
        poison_dir = RESULTS / "runall_20261025-164251/runs/poison"
        extra_dir = None
    else:
        clean_dir, clean_tag = RESULTS / "runall_20261023-180643/runs/main_uniform", "fedcs"
        poison_dir = RESULTS / "runall_20261023-180643/runs/poison"
        extra_dir = RESULTS / "runall_20261025-020358/runs/poison"
    out = {}
    vals = []
    for f in sorted(clean_dir.glob(f"*{clean_tag}*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        if str(j.get("tag")) == clean_tag:
            pr = j["per_round"]
            vals.append(float(np.mean([r["val_accuracy"] * 100 for r in pr[-10:]])))
    out["clean"] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    for frac in ("10", "20"):
        tag = f"poison{frac}_{method}"
        vals = []
        for d in (poison_dir, extra_dir):
            if d is None:
                continue
            for f in sorted(d.glob("*.json")):
                j = json.loads(f.read_text(encoding="utf-8"))
                if str(j.get("tag")) == tag:
                    pr = j["per_round"]
                    vals.append(float(np.mean([r["val_accuracy"] * 100 for r in pr[-10:]])))
        out[frac] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    return out


# --------------------------------------------------------------------------- #
# 生成 pgfplots 代码
# --------------------------------------------------------------------------- #
def coords(seq: np.ndarray, step: int = 1) -> str:
    pts = []
    for i in range(0, len(seq), step):
        pts.append(f"({i + 1},{seq[i]:.2f})")
    return "".join(pts)


def figure_a_block(care: np.ndarray, fcs: np.ndarray) -> str:
    def first_drop(seq):
        for i, v in enumerate(seq):
            if v < 49.5:
                return i + 1
        return len(seq)
    return f"""
\\begin{{figure*}}[pos=htbp]
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
    width=0.92\\linewidth,
    height=0.42\\linewidth,
    xlabel={{通信轮数}},
    ylabel={{可继续参与训练的监护仪台数}},
    xmin=0, xmax=100,
    ymin=0, ymax=52,
    grid=both,
    legend pos=north east,
    legend style={{font=\\small}},
]
\\addplot[very thick, red] coordinates {{{coords(care)}}};
\\addlegendentry{{FedCARE}}
\\addplot[thick, dashed, blue!60!black, mark=*, mark repeat=10, mark size=1.2pt]
    coordinates {{{coords(fcs)}}};
\\addlegendentry{{FedCS}}
\\end{{axis}}
\\end{{tikzpicture}}
\\caption{{断电应急场景下可继续参与训练的监护仪台数，5个种子均值。纵轴为剩余电量足以完成本轮训练的台数。FedCARE在第{first_drop(care)}轮后才开始出现不可用设备，末轮仍有{care[-1]:.0f}台；FedCS从第{first_drop(fcs)}轮起持续下降，末轮只剩{fcs[-1]:.0f}台}}
\\label{{fig:survivors}}
\\end{{figure*}}
"""


def figure_b_block(care: dict, fcs: dict) -> str:
    c = care
    f = fcs
    bars = f"""\\addplot[ybar, bar width=13pt, fill=red!85!black, draw=red!60!black,
    error bars/.cd, y dir=both, y explicit]
    coordinates {{
        (Clean,{c['clean'][0]:.2f}) +- (0,{c['clean'][1]:.2f})
        ({10},{c['10'][0]:.2f}) +- (0,{c['10'][1]:.2f})
        ({20},{c['20'][0]:.2f}) +- (0,{c['20'][1]:.2f})
    }};
\\addlegendentry{{FedCARE}}
\\addplot[ybar, bar width=13pt, fill=blue!55!white, draw=blue!40!black,
    error bars/.cd, y dir=both, y explicit]
    coordinates {{
        (Clean,{f['clean'][0]:.2f}) +- (0,{f['clean'][1]:.2f})
        ({10},{f['10'][0]:.2f}) +- (0,{f['10'][1]:.2f})
        ({20},{f['20'][0]:.2f}) +- (0,{f['20'][1]:.2f})
    }};
\\addlegendentry{{FedCS}}"""
    return f"""
\\begin{{figure*}}[pos=htbp]
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[
    width=0.78\\linewidth,
    height=0.42\\linewidth,
    ybar,
    xlabel={{攻击强度}},
    ylabel={{准确率 (\\%)}},
    ymin=50, ymax=95,
    xtick={{Clean,10,20}},
    xticklabels={{Clean,10\\%,20\\%}},
    xtick pos=bottom,
    bar width=13pt,
    grid=major,
    ymajorgrids=true,
    xmajorgrids=false,
    legend pos=north east,
    legend style={{font=\\small, cells={{anchor=west}}}},
    nodes near coords={{\\pgfmathprintnumber[fixed, precision=1]{{\\pgfplotspointmeta}}}},
    nodes near coords style={{font=\\scriptsize, yshift=6pt}},
]
{bars}
\\end{{axis}}
\\end{{tikzpicture}}
\\caption{{标签翻转投毒下的准确率，Clean、10\\%与20\\%三档，5个种子均值与标准差。FedCARE三档基本持平，为{c['clean'][0]:.1f}\\%、{c['10'][0]:.1f}\\%与{c['20'][0]:.1f}\\%；FedCS为{f['clean'][0]:.1f}\\%、{f['10'][0]:.1f}\\%与{f['20'][0]:.1f}\\%，在10\\%与20\\%档反而略高于干净运行}}
\\label{{fig:label_flip}}
\\end{{figure*}}
"""


# --------------------------------------------------------------------------- #
# 插入论文
# --------------------------------------------------------------------------- #
def main() -> int:
    care_a = load_curve("fedcare")
    fcs_a = load_curve("fedcs")
    care_b = load_bars("fedcare")
    fcs_b = load_bars("fedcs")

    t = TEX.read_text(encoding="utf-8")

    # 图 (a)：插在 §5.4 台数轨迹段之后
    anchor_a = "只有FedCARE让参与设备始终有电量支撑：它把剩余电量纳入选择条件，"
    i = t.find(anchor_a)
    assert i > 0, "未找到图 (a) 插入锚点"
    end_a = t.find("\n", t.find("不再被选中。", i))
    assert end_a > 0
    ref_a = ("\n\n图\\ref{fig:survivors}把这一差别画成逐轮曲线：FedCARE的可参与设备数在前"
             f"{[k for k, v in enumerate(care_a) if v < 49.5][0] + 1}轮保持在50台，"
             f"此后缓慢下降、末轮仍有{care_a[-1]:.0f}台；"
             f"FedCS从第{[k for k, v in enumerate(fcs_a) if v < 49.5][0] + 1}轮起持续流失，"
             f"末轮只剩{fcs_a[-1]:.0f}台。")
    t = t[:end_a] + ref_a + figure_a_block(care_a, fcs_a) + t[end_a:]

    # 图 (b)：插在 §5.6 投毒讨论之后、细粒度指标小节之前
    anchor_b = "只能作为待验证的假设而非结论。"
    j = t.find(anchor_b)
    assert j > 0, "未找到图 (b) 插入锚点"
    end_b = j + len(anchor_b)
    ref_b = ("\n\n图\\ref{fig:label_flip}把三档条件下的准确率并排给出："
             f"FedCARE为{care_b['clean'][0]:.1f}\\%、{care_b['10'][0]:.1f}\\%与{care_b['20'][0]:.1f}\\%，"
             f"FedCS为{fcs_b['clean'][0]:.1f}\\%、{fcs_b['10'][0]:.1f}\\%与{fcs_b['20'][0]:.1f}\\%。")
    t = t[:end_b] + ref_b + figure_b_block(care_b, fcs_b) + t[end_b:]

    TEX.write_text(t, encoding="utf-8")

    lab = set(re.findall(r"\\label\{([^}]+)\}", t))
    ref = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", t))
    print("行数:", len(t.splitlines()), "| 花括号:", t.count("{"), t.count("}"),
          "| 未定义引用:", sorted(ref - lab - {"thm"}) or "无")
    print("图 (a) 数据：FedCARE末轮", round(float(care_a[-1]), 1), "| FedCS末轮", round(float(fcs_a[-1]), 1))
    print("图 (b) 数据：", {k: tuple(round(x, 2) for x in v) for k, v in care_b.items()},
          {k: tuple(round(x, 2) for x in v) for k, v in fcs_b.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())