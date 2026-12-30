# -*- coding: utf-8 -*-
"""渲染两张论文图为 600 dpi PNG（先画 SVG，再由 Chrome 以 6.25× 缩放栅格化）。

图 (a) 断电期“仍能完成本轮训练的设备数”（energy-feasible clients），FedCARE vs FedCS。
图 (b) 标签翻转攻击下的准确率，Clean / 10% / 20%，FedCARE vs FedCS。

用法::

    python code/scripts/make_paper_figures.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "_paper" / "figures"

DPI = 600
CSS_PX_PER_INCH = 96.0
SCALE = DPI / CSS_PX_PER_INCH  # 6.25

C_DARK = "#1F3864"
C_LIGHT = "#5BA3D9"
C_AXIS = "#3A3A3A"
C_BAND = "#DCE9F5"
FONT = "Segoe UI, Arial, Helvetica, sans-serif"


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_emergency(method: str, metric: str = "n_feasible") -> np.ndarray:
    """按种子去重读取断电逐轮序列（跨 emgcurve* 批次）。"""
    by_seed: dict[int, list[float]] = {}
    for f in sorted(RESULTS.glob(f"emgcurve*/runs/emergency/emergency_{method}_N50_*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        by_seed.setdefault(int(j["seed"]), [float(r.get(metric, np.nan)) for r in j["per_round"]])
    if not by_seed:
        raise FileNotFoundError(f"未找到 {method} 的断电逐轮数据")
    return np.array([by_seed[s] for s in sorted(by_seed)])


def poison_values(method: str) -> dict[str, tuple[float, float]]:
    if method == "fedcare":
        clean_dir, clean_tag = RESULTS / "runall_20261025-164246/runs/main_uniform", "fedcare"
        poison_dir = RESULTS / "runall_20261025-164251/runs/poison"
    else:
        clean_dir, clean_tag = RESULTS / "runall_20261023-180643/runs/main_uniform", "fedcs"
        poison_dir = RESULTS / "runall_20261023-180643/runs/poison"
    out: dict[str, tuple[float, float]] = {}

    vals = []
    for f in sorted(clean_dir.glob(f"*{clean_tag}*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        if str(j.get("tag")) != clean_tag:
            continue
        pr = j["per_round"]
        vals.append(float(np.mean([r["val_accuracy"] * 100 for r in pr[-10:]])))
    out["clean"] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))

    for frac in ("10", "20"):
        tag = f"poison{frac}_{method}"
        vals = []
        for f in sorted(poison_dir.glob("*.json")):
            j = json.loads(f.read_text(encoding="utf-8"))
            if str(j.get("tag")) == tag:
                pr = j["per_round"]
                vals.append(float(np.mean([r["val_accuracy"] * 100 for r in pr[-10:]])))
        if method == "fedcs" and len(vals) < 5:
            for f in sorted((RESULTS / "runall_20261025-020358/runs/poison").glob("*.json")):
                j = json.loads(f.read_text(encoding="utf-8"))
                if str(j.get("tag")) == tag:
                    pr = j["per_round"]
                    vals.append(float(np.mean([r["val_accuracy"] * 100 for r in pr[-10:]])))
        out[frac] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    return out


# --------------------------------------------------------------------------- #
# SVG 基础元件
# --------------------------------------------------------------------------- #
def _scale(v, lo, hi, a, b):
    return a + (v - lo) / (hi - lo) * (b - a)


def svg_open(w, h):
    # 物理尺寸按 96 CSS px = 1 in 标定：640×480 px = 6.6667×5 in，栅格化到 4000×3000 px 即 600 dpi
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w / CSS_PX_PER_INCH:.4f}in" '
        f'height="{h / CSS_PX_PER_INCH:.4f}in" viewBox="0 0 {w} {h}" font-family="{FONT}">'
        f'<rect width="100%" height="100%" fill="#FFFFFF"/>'
    )


def title_band(w, text):
    return (
        f'<rect x="6" y="6" width="{w - 12}" height="44" rx="6" fill="{C_BAND}"/>'
        f'<text x="{w / 2:.0f}" y="35" text-anchor="middle" font-size="20.5" '
        f'font-weight="600" fill="#17457A">{text}</text>'
    )


def legend_h(cx, y, items, marker="circle", gap=140):
    total = gap * (len(items) - 1) + 104
    x = cx - total / 2
    s = []
    for i, (label, color) in enumerate(items):
        xx = x + i * gap
        if marker == "circle":
            s.append(f'<line x1="{xx}" y1="{y}" x2="{xx + 30}" y2="{y}" stroke="{color}" stroke-width="2.8"/>')
            s.append(f'<circle cx="{xx + 15}" cy="{y}" r="4.8" fill="{color}"/>')
        else:
            s.append(f'<rect x="{xx}" y="{y - 8}" width="16" height="16" fill="{color}"/>')
        s.append(f'<text x="{xx + 38}" y="{y + 6}" font-size="15" fill="{C_AXIS}">{label}</text>')
    return "".join(s)


def frame(x0, y0, x1, y1, xlabel, ylabel, yticks, ytop, ybot):
    s = [
        f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{C_AXIS}" stroke-width="1.7"/>',
        f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="{C_AXIS}" stroke-width="1.7"/>',
    ]
    for v in yticks:
        y = _scale(v, ybot, ytop, y0, y1)
        s.append(f'<line x1="{x0 - 5}" y1="{y:.1f}" x2="{x0}" y2="{y:.1f}" stroke="{C_AXIS}" stroke-width="1.2"/>')
        s.append(f'<text x="{x0 - 10}" y="{y + 5:.1f}" text-anchor="end" font-size="13.5" fill="{C_AXIS}">{v:g}</text>')
    s.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{y0 + 46}" text-anchor="middle" font-size="14.5" fill="{C_AXIS}">{xlabel}</text>')
    s.append(
        f'<text transform="translate({x0 - 44},{(y0 + y1) / 2:.0f}) rotate(-90)" text-anchor="middle" '
        f'font-size="14.5" fill="{C_AXIS}">{ylabel}</text>'
    )
    return "".join(s)


# --------------------------------------------------------------------------- #
# 图 (a)
# --------------------------------------------------------------------------- #
def figure_a(metric: str = "n_feasible", xmax: int = 100) -> dict:
    care = load_emergency("fedcare", metric)
    fcs = load_emergency("fedcs", metric)
    a_care = np.nanmean(care, axis=0)
    a_fcs = np.nanmean(fcs, axis=0)
    n = min(len(a_care), len(a_fcs), xmax)

    W, H = 640, 480
    x0, x1 = 92, W - 34
    y0, y1 = H - 76, 120
    ytop = 50
    parts = [svg_open(W, H), title_band(W, "(a) Surviving Clients under Power Failure")]
    parts.append(frame(x0, y0, x1, y1, "Communication Rounds", "Surviving Clients",
                       [0, 10, 20, 30, 40, 50], ytop, 0))
    for t in range(0, xmax + 1, 10):
        x = _scale(t, 0, xmax, x0 + 6, x1 - 6)
        parts.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + 5}" stroke="{C_AXIS}"/>')
        parts.append(f'<text x="{x:.1f}" y="{y0 + 20}" text-anchor="middle" font-size="13.5" fill="{C_AXIS}">{t}</text>')

    for arr, color in ((a_fcs, C_LIGHT), (a_care, C_DARK)):
        pts = []
        for i in range(n):
            x = _scale(i + 1, 0, xmax, x0 + 6, x1 - 6)
            y = _scale(float(arr[i]), 0, ytop, y0, y1)
            pts.append(f"{x:.1f},{y:.1f}")
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        for i in range(0, n, 10):
            x = _scale(i + 1, 0, xmax, x0 + 6, x1 - 6)
            y = _scale(float(arr[i]), 0, ytop, y0, y1)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" fill="{color}"/>')

    parts.append(legend_h((x0 + x1) / 2, 86, [("FedCARE", C_DARK), ("FedCS", C_LIGHT)]))
    parts.append("</svg>")
    (OUT / "fig_a_surviving_clients.svg").write_text("".join(parts), encoding="utf-8")
    return {
        "metric": metric,
        "seeds": (int(care.shape[0]), int(fcs.shape[0])),
        "fedcare": (float(np.nanmean(a_care[:n])), float(a_care[n - 1])),
        "fedcs": (float(np.nanmean(a_fcs[:n])), float(a_fcs[n - 1])),
    }


# --------------------------------------------------------------------------- #
# 图 (b)
# --------------------------------------------------------------------------- #
def figure_b() -> dict:
    care = poison_values("fedcare")
    fcs = poison_values("fedcs")
    conds = [("clean", "Clean"), ("10", "10%"), ("20", "20%")]

    W, H = 640, 480
    x0, x1 = 88, W - 32
    y0, y1 = H - 90, 116
    ytop, ybot = 100, 50
    parts = [svg_open(W, H), title_band(W, "(b) Model Accuracy under Label-Flipping Attack")]
    parts.append(frame(x0, y0, x1, y1, "Attack Rate", "Accuracy (%)",
                       [50, 60, 70, 80, 90, 100], ytop, ybot))

    slot = (x1 - x0) / len(conds)
    bw = slot * 0.25
    for i, (key, label) in enumerate(conds):
        cx = x0 + slot * (i + 0.5)
        parts.append(f'<text x="{cx:.0f}" y="{y0 + 20}" text-anchor="middle" font-size="14.5" fill="{C_AXIS}">{label}</text>')
        for k, (vals, color) in enumerate(((care, C_DARK), (fcs, C_LIGHT))):
            m, sd = vals[key]
            bx = cx - bw - 3 + k * (bw + 6)
            ytop_px = _scale(m, ybot, ytop, y0, y1)
            parts.append(f'<rect x="{bx:.1f}" y="{ytop_px:.1f}" width="{bw:.1f}" height="{y0 - ytop_px:.1f}" fill="{color}"/>')
            ylo = _scale(m - sd, ybot, ytop, y0, y1)
            yhi = _scale(m + sd, ybot, ytop, y0, y1)
            mid = bx + bw / 2
            parts.append(
                f'<line x1="{mid:.1f}" y1="{ylo:.1f}" x2="{mid:.1f}" y2="{yhi:.1f}" stroke="#222" stroke-width="1.4"/>'
                f'<line x1="{mid - 5.5:.1f}" y1="{ylo:.1f}" x2="{mid + 5.5:.1f}" y2="{ylo:.1f}" stroke="#222" stroke-width="1.4"/>'
                f'<line x1="{mid - 5.5:.1f}" y1="{yhi:.1f}" x2="{mid + 5.5:.1f}" y2="{yhi:.1f}" stroke="#222" stroke-width="1.4"/>'
            )
            parts.append(f'<text x="{mid:.1f}" y="{yhi - 10:.1f}" text-anchor="middle" font-size="12" fill="{C_AXIS}">{m:.1f}</text>')

    parts.append(legend_h((x0 + x1) / 2, 84, [("FedCARE", C_DARK), ("FedCS", C_LIGHT)], marker="square"))
    parts.append("</svg>")
    (OUT / "fig_b_label_flip_accuracy.svg").write_text("".join(parts), encoding="utf-8")
    return {"fedcare": {k: care[k] for k, _ in conds}, "fedcs": {k: fcs[k] for k, _ in conds}}


# --------------------------------------------------------------------------- #
# 栅格化到 600 dpi
# --------------------------------------------------------------------------- #
def rasterize(svg: Path, png: Path, w: int, h: int) -> bool:
    exe = None
    for cand in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(cand).exists():
            exe = cand
            break
    if exe is None:
        return False
    cmd = [
        exe, "--headless", "--disable-gpu",
        f"--force-device-scale-factor={SCALE}",
        f"--window-size={w},{h}",
        "--default-background-color=FFFFFFFF",
        "--hide-scrollbars",
        f"--screenshot={png}",
        svg.as_uri(),
    ]
    subprocess.run(cmd, check=False, timeout=180,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return png.exists()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    a = figure_a()
    b = figure_b()
    ok_a = rasterize(OUT / "fig_a_surviving_clients.svg", OUT / "fig_a_surviving_clients.png", 640, 480)
    ok_b = rasterize(OUT / "fig_b_label_flip_accuracy.svg", OUT / "fig_b_label_flip_accuracy.png", 640, 480)

    lines = [
        "# 论文两张图的数据与说明（真实实验，600 dpi）",
        "",
        "## 图 (a) 断电期存活设备数",
        "",
        "纵轴为“剩余电量足以完成本轮训练的监护仪台数”（`n_feasible`），"
        "即真正还能参与训练的存活设备；每轮统计，5 个种子取均值。",
        "",
        f"- 数据来源批次：`results/emgcurve_20261029-0137xx`（FedCARE {a['seeds'][0]} 种子、"
        f"FedCS {a['seeds'][1]} 种子）",
        f"- FedCARE：全程均值 {a['fedcare'][0]:.1f} 台，第 100 轮 {a['fedcare'][1]:.1f} 台",
        f"- FedCS：全程均值 {a['fedcs'][0]:.1f} 台，第 100 轮 {a['fedcs'][1]:.1f} 台",
        "",
        "## 图 (b) 标签翻转攻击下的准确率",
        "",
        "与论文表 `tab:poison` 同源：Clean 取等预算口径，10%/20% 取投毒实验，5 个种子均值±标准差。",
        "",
        "| 条件 | FedCARE | FedCS |",
        "|---|---|---|",
    ]
    for key, label in (("clean", "Clean"), ("10", "10%"), ("20", "20%")):
        m1, s1 = b["fedcare"][key]
        m2, s2 = b["fedcs"][key]
        lines.append(f"| {label} | {m1:.2f}±{s1:.2f} | {m2:.2f}±{s2:.2f} |")
    (OUT / "fig_data.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("PNG (a):", ok_a, "| PNG (b):", ok_b)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())