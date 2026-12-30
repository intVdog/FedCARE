# -*- coding: utf-8 -*-
"""轻量诊断：各选择方法在 N=500 时选中设备的「数据量」与「频率」因子。

只构建一次服务器，直接调用 select_clients，不做训练。
E_comp ∝ f²·|D|，因此每台计算能耗的相对大小 = 选中集合 E[f²·|D|] / 全体 E[f²·|D|]。
"""
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"E:\Code_data\MLearning\FedCARE\code")

from fedcare.config import load_config
from fedcare.federated.methods import METHODS
from fedcare.federated.selection import select_clients
from fedcare.federated.server import build_server

WD = Path(r"E:\Code_data\MLearning\FedCARE")
CACHE = WD / "data" / "prepared_scale500"

cfg = load_config(None, None)
cfg.data.root = str(WD / "data")
cfg.data.cache_dir = str(CACHE)
cfg.data.client_min_samples = 0
cfg.data.client_max_samples = 200_000
cfg.sim.n_clients = 500
cfg.train.rounds = 1
cfg.train.parallel_clients = 1
cfg.log_level = "ERROR"

mcfg = METHODS["fedcare"].apply(cfg)
srv = build_server(mcfg, method="fedcare", seed=0)

profiles = {int(p.client_id): p for p in srv.profiles}
sizes = {int(st.client_id): int(sum(st.class_counts)) for st in srv.states}
mcfg.train.full_participation = False
cands = srv._build_candidates(0, states=srv.states)

pop_size = float(np.mean([sizes[c] for c in sizes]))
pop_f2 = float(np.mean([profiles[c].freq_ghz ** 2 for c in sizes]))
pop_f2d = float(np.mean([profiles[c].freq_ghz ** 2 * sizes[c] for c in sizes]))
pop_tier = np.bincount([profiles[c].tier for c in sizes], minlength=3) / len(sizes)

print(f"总体：|D| 均值 {pop_size:.0f} | f² 均值 {pop_f2:.3f} | "
      f"tier 分布 H/M/L = {pop_tier[0]*100:.0f}%/{pop_tier[1]*100:.0f}%/{pop_tier[2]*100:.0f}%")
print()
print(f"{'方法':<10}{'台数':>6}{'选中|D|':>9}{'倍':>6}{'选中f²':>8}{'强度':>7}{'相对':>7}  tier(H/M/L)")

rows = []
for name in ("fedavg", "topk", "powersgd", "fedcs", "oort", "fedcare"):
    spec = METHODS[name]
    c = cfg.clone()
    c.selection.strategy = spec.selection
    c.compression.scheme = spec.compression
    c.train.full_participation = False
    for k, v in dict(spec.overrides).items():
        if str(k) == "train.full_participation":
            continue
        c.apply_overrides({str(k): v})
    diag = select_clients(
        cands, cfg=c.selection, num_classes=srv.num_classes,
        n_select=20, energy_budget_j=float(c.energy.energy_budget_per_round),
        min_clients=1, round_idx=0, rng=np.random.default_rng(0),
        baseline_state={}, payload_bytes=srv.dense_model_bytes,
    )
    ids = [int(x) for x in diag.selected]
    if not ids:
        print(f"{name:<10} 未选出")
        continue
    sz = float(np.mean([sizes[i] for i in ids]))
    f2 = float(np.mean([profiles[i].freq_ghz ** 2 for i in ids]))
    inten = float(np.mean([profiles[i].freq_ghz ** 2 * sizes[i] for i in ids])) / pop_f2d
    tiers = np.bincount([profiles[i].tier for i in ids], minlength=3) / len(ids)
    rows.append((name, len(ids), sz, f2, inten, tiers))
    print(f"{name:<10}{len(ids):>6}{sz:>9.0f}{sz/pop_size:>6.2f}{f2:>8.3f}{inten:>7.2f}"
          f"{inten/(rows[0][4]):>7.2f}  " + "/".join(f"{x*100:.0f}%" for x in tiers))

print("\n说明：'强度' = 选中设备 E[f²·|D|] / 全体 E[f²·|D|]，正比于每台计算能耗；")
print("      '相对' = 相对 FedAvg（随机选择）的每台计算能耗倍数。")