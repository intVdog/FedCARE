# -*- coding: utf-8 -*-
"""汇总 N=500 规模对齐实验，并与 N=50 的等预算结果对照。"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
WD = Path(r"E:\Code_data\MLearning\FedCARE") / "results"
METHODS = ["fedavg", "fedprox", "topk", "powersgd", "oort", "fedcs", "fedcare"]
DISPLAY = {"fedavg": "FedAvg", "fedprox": "FedProx", "topk": "Top-k",
           "powersgd": "PowerSGD", "oort": "Oort", "fedcs": "FedCS",
           "fedcare": "FedCARE"}


def load(pattern: str, exp: str, tag: str):
    out = {}
    for b in sorted(WD.glob(pattern), key=lambda p: p.stat().st_mtime):
        d = b / "runs" / exp
        if not d.exists():
            continue
        for f in d.glob("*.json"):
            j = json.loads(f.read_text(encoding="utf-8"))
            if j.get("tag") == tag:
                out[j["seed"]] = j
    return out


def ms(v):
    a = np.asarray(v, float)
    return float(a.mean()), float(a.std(ddof=1) if a.size > 1 else 0.0)


def val(j):
    return j["steady_state_last10"]["val_accuracy"] * 100


def f1(j):
    return j["steady_state_last10"]["val_macro_f1"] * 100


def test(j):
    v = j["steady_state_last10"].get("test_accuracy")
    return v * 100 if v is not None and np.isfinite(v) else float("nan")


def comm(j):
    return float(np.mean([r["uplink_mb"] for r in j["per_round"]]))


def energy(j):
    return float(np.mean([r["energy_j"] for r in j["per_round"]]))


def nsel(j):
    return float(np.mean([r["n_selected"] for r in j["per_round"]]))


def per_class(j):
    return {c: v["f1"] * 100 for c, v in (j.get("per_class") or {}).items()}


# N=50 等预算基线（现有论文口径）：各方法来自各自批次
BASE50 = {
    "fedavg": ("runall_20261011-221436", "fedavg"),
    "fedprox": ("runall_20261011-221436", "fedprox"),
    "topk": ("runall_20261011-221436", "topk"),
    "powersgd": ("powergd_r10_*", "powersgd"),
    "oort": ("runall_20261023-180643", "oort"),
    "fedcs": ("runall_20261023-180643", "fedcs"),
    "fedcare": ("runall_20261025-164246", "fedcare"),
}

print("=== N=500（K=20，K/N=4%）主结果 ===")
print(f"{'方法':<9}{'验证准确率':>14}{'宏F1':>12}{'通信MB':>9}{'能耗J':>8}{'台数':>6}")
new500 = {}
for m in METHODS:
    runs = load("scale500_*", "main_uniform", m)
    if not runs:
        print(f"{DISPLAY[m]:<9}  （尚未完成）")
        continue
    a = ms([val(runs[s]) for s in sorted(runs)])
    b = ms([f1(runs[s]) for s in sorted(runs)])
    new500[m] = runs
    print(f"{DISPLAY[m]:<9}{a[0]:>8.2f}±{a[1]:<5.2f}{b[0]:>7.2f}±{b[1]:<4.2f}"
          f"{np.mean([comm(runs[s]) for s in runs]):>9.3f}"
          f"{np.mean([energy(runs[s]) for s in runs]):>8.2f}"
          f"{np.mean([nsel(runs[s]) for s in runs]):>6.1f}")

print("\n=== 与 N=50 等预算口径对比（Δ = N500 − N50）===")
print(f"{'方法':<9}{'N=50 准确率':>13}{'N=500 准确率':>14}{'Δ(pp)':>9}")
for m in METHODS:
    if m not in new500:
        continue
    pat, tag = BASE50[m]
    base = load(pat, "main_uniform", tag) or load(pat, "main", tag)
    if not base:
        continue
    b50 = ms([val(base[s]) for s in sorted(base)])
    b500 = ms([val(new500[m][s]) for s in sorted(new500[m])])
    print(f"{DISPLAY[m]:<9}{b50[0]:>13.2f}{b500[0]:>14.2f}{b500[0] - b50[0]:>+9.2f}")

print("\n=== 逐类别 F1（N=500）===")
for m in METHODS:
    if m not in new500:
        continue
    pc = {}
    for s in new500[m]:
        for c, v in per_class(new500[m][s]).items():
            pc.setdefault(c, []).append(v)
    print(f"  {DISPLAY[m]:<9} " + ", ".join(f"{c}={np.mean(v):.1f}" for c, v in sorted(pc.items())))

print("\n=== 收敛：达到目标准确率的轮数（N=500，每 5 轮评估测试集）===")
THR = [75, 80, 82, 84, 86]
print(f"{'方法':<9}" + "".join(f"{t}%".rjust(10) for t in THR))
for m in METHODS:
    runs = load("scale500_*", "converge", m)
    if not runs:
        continue
    row = []
    for t in THR:
        vals = []
        for s in sorted(runs):
            accs = [r["test_accuracy"] * 100 if r.get("test_accuracy") is not None and np.isfinite(r["test_accuracy"])
                    else np.nan for r in runs[s]["per_round"]]
            hit = next((i for i, a in enumerate(accs) if np.isfinite(a) and a >= t), 100)
            vals.append(hit)
        row.append(np.mean(vals))
    print(f"{DISPLAY[m]:<9}" + "".join(f"{v:>9.1f}" for v in row))