# -*- coding: utf-8 -*-
"""汇总 Oort 对齐后重跑结果，并与旧值（v1 基线）对照。

用法::

    python code/scripts/summarize_oort_aligned.py [--tag oortalign]

输出：各实验的准确率/宏F1/通信/能耗/台数，以及新旧差值与论文需替换的数值清单。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
WD = Path(r"E:\Code_data\MLearning\FedCARE")
SI = (1024.0 ** 2) / 1e6  # binary MB -> SI MB
LEGACY_BEFORE = 20261026

# 旧值（v1 基线，论文当前口径；SI 通信、含 ×8 修正的能耗）
OLD = {
    "main": dict(acc=(84.79, 4.27), f1=(83.49, 3.42), comm=0.328, en=(22.26, 0.80), nsel=14.8),
    "converge": dict(r75=10.4, r82=29.0, r84=44.0),
    "poison10": dict(acc=(84.37, 4.28), f1=(82.70, 3.63)),
    "poison20": dict(acc=(85.41, 3.11), f1=(82.59, 4.68)),
    "inflate02": dict(acc=84.79), "inflate05": dict(acc=84.79), "inflate10": dict(acc=84.79),
    "emergency": dict(acc=(83.61, 4.87), f1=81.83, nsel=11.4, cum=1357.0, per=119.4),
    "recovery": dict(acc=(84.78, 4.26), nsel=16.0),
}


def legacy(batch: str) -> bool:
    import re
    m = re.search(r"(\d{8})", batch)
    return bool(m) and int(m.group(1)) < LEGACY_BEFORE


def find_runs(tag: str, exp: str, cond: str = "oort"):
    """在所有批次里找该实验+tag 的最新一组运行。"""
    best = {}
    best_batch = ""
    for b in sorted((WD / "results").iterdir(), key=lambda p: p.stat().st_mtime):
        d = b / "runs" / exp
        if not d.exists():
            continue
        got = {}
        for f in d.glob("*.json"):
            j = json.loads(f.read_text(encoding="utf-8"))
            if j.get("tag") == cond:
                got[j["seed"]] = j
        if len(got) >= len(best) and got:
            best, best_batch = got, b.name
    return best, best_batch


def ms(v):
    a = np.asarray([x for x in v if np.isfinite(x)], float)
    return (float(a.mean()), float(a.std(ddof=1) if a.size > 1 else 0.0)) if a.size else (float("nan"), float("nan"))


def metrics(runs, batch):
    acc, f1, comm, en, nsel, cum = [], [], [], [], [], []
    for s in sorted(runs):
        pr = runs[s]["per_round"]
        acc.append(ms([r["val_accuracy"] * 100 for r in pr[-10:]])[0])
        f1.append(ms([r["val_macro_f1"] * 100 for r in pr[-10:]])[0])
        c = float(np.mean([r["comm_energy_j"] for r in pr]))
        e = float(np.mean([r["energy_j"] for r in pr])) + (7.0 * c if legacy(batch) else 0.0) + (SI - 1.0) * 8.0 * c
        comm.append(float(np.mean([r["uplink_mb"] for r in pr])) * SI)
        en.append(e)
        nsel.append(float(np.mean([r["n_selected"] for r in pr])))
        cum.append(sum(r["energy_j"] + (7.0 * r["comm_energy_j"] if legacy(batch) else 0.0)
                       + (SI - 1.0) * 8.0 * r["comm_energy_j"] for r in pr))
    return dict(acc=ms(acc), f1=ms(f1), comm=float(np.mean(comm)), en=ms(en),
                nsel=float(np.mean(nsel)), cum=float(np.mean(cum)), n=len(runs), batch=batch)


def reach(runs, thr):
    return float(np.mean([next((i for i, r in enumerate(runs[s]["per_round"])
                                if r["val_accuracy"] >= thr), 100) for s in runs]))


def show(name, m, old):
    print(f"\n[{name}] n={m['n']} batch={m['batch']}")
    print(f"  acc  {old.get('acc', ('-',))[0] if 'acc' in old else '-':>8} -> {m['acc'][0]:.2f}±{m['acc'][1]:.2f}")
    print(f"  f1   {old.get('f1', ('-',))[0] if 'f1' in old else '-':>8} -> {m['f1'][0]:.2f}±{m['f1'][1]:.2f}")
    print(f"  comm {'-' if 'comm' not in old else old['comm']:>8} -> {m['comm']:.3f} MB")
    print(f"  en   {old.get('en', ('-',))[0] if 'en' in old else '-':>8} -> {m['en'][0]:.2f}±{m['en'][1]:.2f} J")
    print(f"  nsel {'-' if 'nsel' not in old else old['nsel']:>8} -> {m['nsel']:.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="oortalign")
    args = ap.parse_args(argv)

    print("=" * 80)
    print("Oort 对齐后重跑 vs 旧值")
    print("=" * 80)

    runs, batch = find_runs(args.tag, "main", "oort")
    if runs:
        m = metrics(runs, batch)
        show("main", m, OLD["main"])

    runs, batch = find_runs(args.tag, "converge", "oort")
    if runs:
        print(f"\n[converge] n={len(runs)} batch={batch}")
        print(f"  75/82/84% 轮数: {OLD['converge']['r75']}/{OLD['converge']['r82']}/{OLD['converge']['r84']}"
              f" -> {reach(runs,0.75):.1f}/{reach(runs,0.82):.1f}/{reach(runs,0.84):.1f}")

    for frac in (10, 20):
        runs, batch = find_runs(args.tag, "poison", f"poison{frac:02d}_oort")
        if runs:
            show(f"poison{frac}", metrics(runs, batch), OLD[f"poison{frac}"])

    for k in (2, 5, 10):
        runs, batch = find_runs(args.tag, "inflate", f"inflate{k:02.0f}_oort")
        if runs:
            m = metrics(runs, batch)
            print(f"\n[inflate{k}] n={m['n']} acc {OLD[f'inflate{k:02d}']['acc']:.2f} -> {m['acc'][0]:.2f}±{m['acc'][1]:.2f}")

    for exp in ("emergency", "recovery"):
        runs, batch = find_runs(args.tag, exp, "oort")
        if runs:
            m = metrics(runs, batch)
            if exp == "emergency":
                print(f"\n[emergency] n={m['n']} acc {OLD['emergency']['acc'][0]:.2f} -> {m['acc'][0]:.2f}±{m['acc'][1]:.2f}")
                print(f"  nsel {OLD['emergency']['nsel']} -> {m['nsel']:.1f} | cum {OLD['emergency']['cum']:.0f} -> {m['cum']:.0f} J"
                      f" | 单台 {OLD['emergency']['per']:.1f} -> {m['cum']/max(m['nsel'],1e-9):.1f} J")
            else:
                print(f"\n[recovery] n={m['n']} acc {OLD['recovery']['acc'][0]:.2f} -> {m['acc'][0]:.2f}±{m['acc'][1]:.2f}"
                      f" | 末轮台数 {OLD['recovery']['nsel']} -> {m['nsel']:.1f}")

    print("\n提示：等预算口径与主实验对 Oort 配置逐位相同，数值同 main。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())