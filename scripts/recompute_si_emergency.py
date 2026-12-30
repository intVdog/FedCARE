# -*- coding: utf-8 -*-
"""重算断电表与能耗分项表的数值（全轮 + SI 口径）。"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
WD = Path(r"E:\Code_data\MLearning\FedCARE")
SI = (1024.0 ** 2) / 1e6 - 1.0  # 0.048576


def load(batch, exp, tag, base=WD / "results"):
    d = base / batch / "runs" / exp
    out = {}
    if not d.exists():
        return out
    for f in d.glob("*.json"):
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("tag") == tag:
            out[j["seed"]] = j
    return out


def emergency_cum(runs):
    """累计能耗 = Σ_round (e + 7C + SI*8C)；单台 = 累计 / 平均台数。"""
    tots, per_dev, nsel = [], [], []
    for j in runs.values():
        pr = j["per_round"]
        s = 0.0
        for r in pr:
            c = r["comm_energy_j"]
            s += r["energy_j"] + 7.0 * c + SI * 8.0 * c
        tots.append(s)
        n = float(np.mean([r["n_selected"] for r in pr]))
        nsel.append(n)
        per_dev.append(s / n)
    return float(np.mean(tots)), float(np.mean(per_dev)), float(np.mean(nsel))


print("=== 断电累计能耗（SI 口径）===")
EM = [
    ("FedAvg", "runall_20261013-185407", "emergency", "fedavg", WD),
    ("FedProx", "runall_20261013-185407", "emergency", "fedprox", WD),
    ("Oort", "runall_20261025-022728", "emergency", "oort", WD / "results"),
    ("FedCS", "runall_20261025-022728", "emergency", "fedcs", WD / "results"),
    ("FedCARE", "runall_20261025-164248", "emergency", "fedcare", WD / "results"),
    ("去除覆盖", "runall_20261025-164248", "emergency", "fedcare_no_coverage", WD / "results"),
]
em_out = {}
for name, b, exp, tag, base in EM:
    r = load(b, exp, tag, base)
    if not r:
        print(f"  {name}: 无数据（{b}/{tag}）")
        continue
    tot, pd, n = emergency_cum(r)
    em_out[name] = (tot, pd, n)
    print(f"  {name:<8s} 累计 {tot:7.0f} J | 单台 {pd:6.1f} J | 平均台数 {n:5.1f}")

if "FedCARE" in em_out and "FedAvg" in em_out:
    print(f"\n  占比: FedCARE/FedAvg = {em_out['FedCARE'][0] / em_out['FedAvg'][0] * 100:.1f}%")

print("\n=== 能耗分项（全轮 + SI）===")
for name, b, tag in (("FedAvg", "runall_20261011-221436", "fedavg"),
                     ("FedCARE", "runall_20261025-164246", "fedcare")):
    for exp in ("main", "main_uniform"):
        r = load(b, exp, tag)
        if not r:
            continue
        comp, cm, tot = [], [], []
        for j in r.values():
            pr = j["per_round"]
            c = float(np.mean([x["comm_energy_j"] for x in pr]))
            comp.append(float(np.mean([x["compute_j"] for x in pr])))
            cm.append(c * 8.0 * ((1024.0 ** 2) / 1e6))
            tot.append(float(np.mean([x["compute_j"] + x["idle_j"] for x in pr])) + c * 8.0 * ((1024.0 ** 2) / 1e6))
        print(f"  {name:<8s}{exp:<14s} 计算 {np.mean(comp):6.2f} | 通信 {np.mean(cm):5.3f} | 总 {np.mean(tot):6.2f} | 通信占比 {np.mean(cm) / np.mean(tot) * 100:5.2f}%")