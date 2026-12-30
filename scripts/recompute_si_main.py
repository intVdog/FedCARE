# -*- coding: utf-8 -*-
"""按「全轮均值 + SI 口径」重算论文中所有通信量与能耗数值。

换算关系
    MB:   SI 值 = 存储值（1024² 口径）× 1e6/1024² = ×0.953674
    能耗: 存储值（旧批次未含 ×8）先做 ×8 修正（+7·C），
          再对通信项做 SI 修正（+0.048576×8C = +0.3886C）
          即  E_SI = E_stored + 7.3886·C
    若批次已是修正后口径（+0 而非 +7C），则 E_SI = E_stored + 0.3886·C
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
WD = Path(r"E:\Code_data\MLearning\FedCARE")
K_MB = 1e6 / (1024.0 ** 2)          # 0.953674
SI_COMM = (1024.0 ** 2) / 1e6 - 1.0  # 0.048576（通信项放大比例）


def load(batch, exp, tag, base_dir=WD / "results"):
    d = base_dir / batch / "runs" / exp
    out = {}
    if not d.exists():
        return out
    for f in d.glob("*.json"):
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("tag") == tag:
            out[j["seed"]] = j
    return out


def stats(runs, legacy=True):
    """返回 (comm_MB_SI, energy_J_SI, n_rounds)。"""
    comms, energies = [], []
    for j in runs.values():
        pr = j["per_round"]
        c = float(np.mean([r["comm_energy_j"] for r in pr]))
        e = float(np.mean([r["energy_j"] for r in pr]))
        comms.append(float(np.mean([r["uplink_mb"] for r in pr])))
        if legacy:
            e = e + 7.0 * c
        e = e + SI_COMM * 8.0 * c
        energies.append(e)
    return float(np.mean(comms)) * K_MB, float(np.mean(energies)), len(next(iter(runs.values()))["per_round"])


MAIN = [
    ("FedAvg", "runall_20261011-221436", "main", "fedavg"),
    ("FedProx", "runall_20261011-221436", "main", "fedprox"),
    ("Top-k", "runall_20261011-221436", "main", "topk"),
    ("PowerSGD", "runall_20261011-221436", "main", "powersgd"),
    ("Oort", "runall_20261023-180643", "main", "oort"),
    ("FedCS", "runall_20261023-180643", "main", "fedcs"),
    ("FedCARE", "runall_20261025-164246", "main", "fedcare"),
]

print("=== 主表（部署口径）===")
print(f"{'方法':<9}{'通信MB(SI)':>11}{'能耗J(全轮+SI)':>15}")
for name, b, e, tag in MAIN:
    r = load(b, e, tag)
    if not r:
        print(f"{name:<9}  无数据（{b}）")
        continue
    mb, en, _ = stats(r)
    print(f"{name:<9}{mb:>11.3f}{en:>15.2f}")

print("\n=== 等预算表（20 台口径）===")
UNIFORM = [
    ("FedAvg", "main_uniform", "fedavg"),
    ("FedProx", "main_uniform", "fedprox"),
    ("Top-k", "main_uniform", "topk"),
    ("PowerSGD", "main_uniform", "powersgd"),
    ("Oort", "runall_20261023-180643", "oort"),
    ("FedCS", "runall_20261023-180643", "fedcs"),
    ("FedCARE", "runall_20261025-164246", "fedcare"),
]
for name, b, tag in UNIFORM:
    if b == "main_uniform":
        # 等预算批次需查找
        found = None
        for cand in sorted(WD.glob("results/*"), key=lambda p: p.stat().st_mtime):
            rr = load(cand.name, "main_uniform", tag)
            if len(rr) >= 5:
                found = (cand.name, rr)
        if not found:
            print(f"{name:<9}  等预算批次缺失")
            continue
        mb, en, _ = stats(found[1]); print(f"{name:<9}{mb:>11.3f}{en:>15.2f}   ({found[0]})")
    else:
        r = load(b, "main", tag)
        if r:
            mb, en, _ = stats(r); print(f"{name:<9}{mb:>11.3f}{en:>15.2f}")

print("\n=== 效率图坐标 (通信MB, 能耗J, 错误率%) ===")
for name, b, e, tag in MAIN:
    r = load(b, e, tag)
    if not r:
        continue
    mb, en, _ = stats(r)
    acc = float(np.mean([j["steady_state_last10"]["val_accuracy"] for j in r.values()])) * 100
    print(f"  {name:<9} ({mb:.3f},{en:.2f},{100 - acc:.2f})")