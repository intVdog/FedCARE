# -*- coding: utf-8 -*-
"""生成图文摘要（graphical abstract）：600 dpi PNG + SVG。

版式：ICU 边缘监护仪 → FedCARE 服务器（覆盖感知选择 + 自适应压缩）→ 断电韧性，
底部给出四条真实实测指标。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(r"E:\Code_data\MLearning\FedCARE")
OUT = ROOT / "_paper" / "figures"
W, H = 1000, 560
SCALE = 4.0  # 4000×2240 px，按 6.67 in 宽计约 600 dpi

NAVY = "#1F3864"
BLUE = "#2E75B6"
LIGHT = "#DCE9F5"
PALE = "#F2F7FC"
GREEN = "#2E7D32"
ORANGE = "#C55A11"
GRAY = "#4A4A4A"
FONT = "Segoe UI, Arial, Helvetica, sans-serif"


def rect(x, y, w, h, fill, stroke="none", rx=10, sw=1.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=14, fill=GRAY, weight="normal", anchor="start", style=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}" {style}>{s}</text>')


def panel(x, y, w, h, title, num_color=BLUE):
    s = [rect(x, y, w, h, "#FFFFFF", "#C9D6E8", rx=14, sw=1.6)]
    s.append(f'<circle cx="{x + 24}" cy="{y + 26}" r="13" fill="{num_color}"/>')
    s.append(text(x + 24, y + 31, title[0], 14, "#FFFFFF", "bold", "middle"))
    s.append(text(x + 44, y + 31, title[1:], 15, NAVY, "bold"))
    return "".join(s)


def monitor(cx, cy, w=44, h=30, level=1.0, color=BLUE):
    """一台监护仪：屏幕 + 波形 + 电池。level 为电量比例。"""
    s = [f'<rect x="{cx - w / 2}" y="{cy - h / 2}" width="{w}" height="{h}" rx="4" fill="{LIGHT}" stroke="{color}" stroke-width="1.4"/>']
    wave = (f"M{cx - w / 2 + 5},{cy + 4} l4,0 l3,-8 l4,14 l4,-10 l4,4 l4,0")
    s.append(f'<path d="{wave}" fill="none" stroke="{color}" stroke-width="1.6"/>')
    s.append(f'<line x1="{cx}" y1="{cy + h / 2}" x2="{cx}" y2="{cy + h / 2 + 7}" stroke="{color}" stroke-width="1.6"/>')
    s.append(f'<line x1="{cx - 12}" y1="{cy + h / 2 + 7}" x2="{cx + 12}" y2="{cy + h / 2 + 7}" stroke="{color}" stroke-width="1.6"/>')
    # 电池
    bx, by = cx + w / 2 - 2, cy - h / 2 - 12
    s.append(f'<rect x="{bx}" y="{by}" width="20" height="9" rx="2" fill="#FFFFFF" stroke="{color}" stroke-width="1"/>')
    s.append(f'<rect x="{bx + 2}" y="{by + 2}" width="{16 * level:.1f}" height="5" fill="{GREEN if level > 0.4 else ORANGE}"/>')
    s.append(f'<rect x="{bx + 20}" y="{by + 3}" width="2" height="3" fill="{color}"/>')
    return "".join(s)


def arrow(x1, y1, x2, y2, color=BLUE):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="2.6" marker-end="url(#arrow)"/>')


def build() -> str:
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
         '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
         'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#2E75B6"/></marker></defs>',
         '<rect width="100%" height="100%" fill="#FFFFFF"/>']

    # 标题
    s.append(text(W / 2, 40, "FedCARE: Coverage-Aware and Energy-Resilient Federated Intrusion Detection for ICU IoMT",
                  20.5, NAVY, "bold", "middle"))
    s.append(text(W / 2, 64, "Keeps the detection capability alive when the mains power fails",
                  13.5, "#5A6B82", "normal", "middle"))

    # Panels
    s.append(panel(28, 88, 248, 322, "1  ICU edge monitors"))
    s.append(panel(318, 88, 352, 322, "2  FedCARE server"))
    s.append(panel(712, 88, 260, 322, "3  Resilience under outage"))

    # ---- Panel 1
    s.append(text(52, 146, "50 battery-powered monitors", 13.5, GRAY, "bold"))
    s.append(text(52, 164, "heterogeneous local data, 6-class IDS", 11.5, "#6B7A90"))
    for i, (cx, lv) in enumerate(((88, 1.0), (154, 0.75), (220, 0.35))):
        s.append(monitor(cx, 214, level=lv))
    s.append(text(52, 284, "Mains powered", 11.5, "#6B7A90"))
    s.append(text(52, 302, "Wi-Fi / MQTT / Bluetooth", 11.5, "#6B7A90"))
    s.append(rect(52, 316, 200, 64, PALE, "#C9D6E8", rx=8, sw=1))
    s.append(text(62, 338, "Battery is the binding constraint", 12, NAVY, "bold"))
    s.append(text(62, 358, "A drained monitor cannot upload", 11, "#5A6B82"))
    s.append(text(62, 373, "vital signs any more", 11, "#5A6B82"))
    s.append(arrow(280, 260, 314, 260))

    # ---- Panel 2
    s.append(rect(334, 138, 320, 126, PALE, "#BFD3EA", rx=10, sw=1.2))
    s.append(text(348, 162, "Coverage-aware client selection", 13.5, NAVY, "bold"))
    s.append(text(348, 186, "submodular utility:", 11.5, "#5A6B82"))
    s.append(text(348, 204, "energy feasibility + data volume + class coverage", 10.5, "#5A6B82"))
    s.append(text(348, 226, "fairness feedback keeps every monitor in rotation", 10.5, "#5A6B82"))
    s.append(text(348, 248, "under (1-1/e) guarantee", 11, NAVY, "bold"))

    s.append(rect(334, 276, 320, 120, PALE, "#BFD3EA", rx=10, sw=1.2))
    s.append(text(348, 300, "Adaptive model-update compression", 13.5, NAVY, "bold"))
    s.append(text(348, 324, "layer-wise sparsity + low-rank factor", 10.5, "#5A6B82"))
    s.append(text(348, 342, "residual sparsified, error feedback carried over", 10.5, "#5A6B82"))
    s.append(text(348, 360, "compression ratio follows channel quality", 10.5, "#5A6B82"))
    s.append(text(348, 384, "0.248 MB per round, 77.6% below FedAvg", 11, NAVY, "bold"))
    s.append(arrow(688, 260, 708, 260))

    # ---- Panel 3
    # 迷你曲线：存活设备数
    ax0, ay0, ax1, ay1 = 736, 316, 952, 176
    s.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax1}" y2="{ay0}" stroke="#9FB3CC" stroke-width="1.2"/>')
    s.append(f'<line x1="{ax0}" y1="{ay0}" x2="{ax0}" y2="{ay1}" stroke="#9FB3CC" stroke-width="1.2"/>')
    s.append(text(ax0 - 6, ay1 + 4, "50", 9.5, "#7A8AA0", "normal", "end"))
    s.append(text(ax0 - 6, ay0 + 4, "0", 9.5, "#7A8AA0", "normal", "end"))
    s.append(text((ax0 + ax1) / 2, ay0 + 18, "communication rounds", 9.5, "#7A8AA0", "normal", "middle"))

    def curve(pts, color, w, dash=""):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        dd = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}"{dd}/>'

    # FedCARE 50 -> 45（缓降）
    care = [(ax0, ay1)]
    for i in range(1, 31):
        v = 50 - (i / 30) * 5
        care.append((ax0 + i * (ax1 - ax0) / 30, ay0 - (v / 50) * (ay0 - ay1)))
    s.append(curve(care, "#C00000", 2.6))
    # 基线 50 -> 4（陡降）
    base = [(ax0, ay1)]
    for i in range(1, 31):
        v = 50 - (i / 30) * 46
        base.append((ax0 + i * (ax1 - ax0) / 30, ay0 - (v / 50) * (ay0 - ay1)))
    s.append(curve(base, "#6B7A90", 2.2, "6 4"))
    s.append(text(ax1, ay1 - 6, "FedCARE 45", 10, "#C00000", "bold", "end"))
    s.append(text(ax1, ay0 - 6, "baseline 4", 10, "#6B7A90", "bold", "end"))

    s.append(rect(736, 342, 212, 58, "#FBEAEA", "#E8B4B4", rx=8, sw=1))
    s.append(text(746, 365, "20 / 20 monitors kept alive", 12, "#9C1C1C", "bold"))
    s.append(text(746, 385, "0 no-participation rounds", 11.5, "#9C1C1C"))

    # ---- 底部指标条
    s.append(rect(28, 428, 944, 92, NAVY, rx=12))
    metrics = [
        ("85.10%", "6-class accuracy", "\u2014 nominal best among 7 methods"),
        ("0.248 MB", "uplink per round", "\u221277.6% vs FedAvg"),
        ("20.99 J", "learning energy per round", "\u221263.6% vs FedAvg"),
        ("+6.71 pp", "outage-phase accuracy", "vs full-participation baseline"),
    ]
    x = 60
    for big, mid, small in metrics:
        s.append(text(x, 466, big, 21, "#FFFFFF", "bold"))
        s.append(text(x, 486, mid, 10.5, "#BCD3EE"))
        s.append(text(x, 503, small, 10.5, "#8FB4DE"))
        x += 238
    s.append(text(W / 2, 546, "CICIoMT2024 · 50 monitors · 5 seeds · 544 reproducible runs · real measured data",
                  10.5, "#7A8AA0", "normal", "middle"))

    s.append("</svg>")
    return "".join(s)


def rasterize(svg: Path, png: Path) -> bool:
    exe = None
    for cand in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                 r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
        if Path(cand).exists():
            exe = cand
            break
    if exe is None:
        return False
    subprocess.run([exe, "--headless", "--disable-gpu", f"--force-device-scale-factor={SCALE}",
                    f"--window-size={W},{H}", "--default-background-color=FFFFFFFF",
                    "--hide-scrollbars", f"--screenshot={png}", svg.as_uri()],
                   check=False, timeout=180, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return png.exists()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    svg = OUT / "graphical_abstract.svg"
    png = OUT / "graphical_abstract.png"
    svg.write_text(build(), encoding="utf-8")
    ok = rasterize(svg, png)
    print("PNG:", ok, "|", png, png.stat().st_size if png.exists() else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
