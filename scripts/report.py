# -*- coding: utf-8 -*-
"""报告生成入口：把 ``run_all.py`` 的结果渲染成论文表格与图数据。

用法
----
::

    # 生成全部表格与图数据
    python code/scripts/report.py --results results/runall_20261007-120000

    # 只生成表格 / 只生成图
    python code/scripts/report.py --results <dir> --only tables
    python code/scripts/report.py --results <dir> --only figures

    # 指定稀有类（默认 Spoofing + MQTT）
    python code/scripts/report.py --results <dir> --rare-classes Spoofing,MQTT

产物
----
``<results>/report/``::

    SUMMARY.md               全部表格的 Markdown 汇总（可直接贴进论文草稿）
    seed_coverage.json       各种子覆盖情况（确认「5 次重复」是否满足）
    tables/table2_main.md/.csv/.tex
    tables/table3_swarm.*  table4_ablation.*  table5_convergence.*
    tables/table6_energy.*  runtime.*  comm_detail.*
    figures/fig1_efficiency.dat + fig1.tex
    figures/fig2_convergence.dat + fig2_*.dat + fig2.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from _cli import banner

from fedcare.reporting import (
    build_all,
    check_seed_coverage,
    export_figures,
    export_tables,
    group_by,
    load_runs,
)
from fedcare.utils.common import ensure_dir, get_logger, save_json, setup_logging

logger = get_logger(__name__)


def write_summary(tables: Dict[str, object], out_dir: Path, *, warnings: Sequence[str],
                 n_runs: int) -> Path:
    """把所有表格拼成一份 ``SUMMARY.md``。"""
    lines = [
        "# FedCARE 实验结果汇总",
        "",
        f"- 运行记录数: **{n_runs}**",
        f"- 表格数量: **{len(tables)}**",
        "",
        "> 本文件由 `code/scripts/report.py` 自动生成。",
        "> 表格中的数值均来自真实运行结果；请在写论文前核对 `seed_coverage.json` 中的种子数。",
        "",
    ]
    if warnings:
        lines += ["## ⚠️ 检查项", ""]
        lines += [f"- {w}" for w in warnings]
        lines += [""]
    lines += ["## 目录", ""]
    for stem, table in tables.items():
        title = getattr(table, "title", stem)
        lines.append(f"- [{title}](#{stem})")
    lines += [""]
    for stem, table in tables.items():
        lines += [f'<a id="{stem}"></a>', ""]
        lines += [table.to_markdown(), ""]  # type: ignore[attr-defined]
    path = out_dir / "SUMMARY.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="FedCARE 报告生成（论文表格 + 图数据）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results", required=True,
                        help="run_all.py 的输出目录（含 runs/ 子目录）")
    parser.add_argument("--out", default=None, help="报告输出目录（默认 <results>/report）")
    parser.add_argument("--only", default="all", choices=["all", "tables", "figures"])
    parser.add_argument("--rare-classes", default="Spoofing,MQTT",
                        help="稀有类 F1 统计的类别名，逗号分隔")
    parser.add_argument("--expected-seeds", type=int, default=5,
                        help="期望的随机种子数（用于种子覆盖检查）")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    setup_logging(args.log_level)

    runs_dir = Path(args.results)
    out_dir = ensure_dir(Path(args.out) if args.out else runs_dir / "report")
    rare_classes = [c.strip() for c in str(args.rare_classes).split(",") if c.strip()]

    banner("FedCARE 报告生成")
    print(f"结果目录 : {runs_dir}")
    print(f"输出目录 : {out_dir}")
    print(f"稀有类   : {rare_classes}")
    print()

    runs = load_runs(runs_dir)
    if not runs:
        print("[错误] 未在结果目录中找到任何运行摘要（runs/<experiment>/*.json）。")
        return 2
    print(f"读取到 {len(runs)} 条运行摘要")

    groups = group_by(runs, "experiment")
    for key, group in sorted(groups.items()):
        seeds = sorted({r.seed for r in group})
        print(f"  {key[0]:10s} {len(group):3d} 次运行，种子 {seeds}")

    warnings: List[str] = []
    warnings += check_seed_coverage(group_by(runs, "method"), args.expected_seeds)

    result: Dict[str, object] = {}

    if args.only in ("all", "tables"):
        tables = build_all(runs, n_expected_seeds=args.expected_seeds, rare_classes=rare_classes)
        if not tables:
            print("[警告] 没有可生成的表格（结果目录可能为空）。")
        else:
            written = export_tables(tables, out_dir)
            print(f"\n[表格] 生成 {len(tables)} 张表 -> {out_dir / 'tables'}")
            for stem in tables:
                print(f"   - {stem}.md / .csv / .tex")
            result["tables"] = list(tables)
            summary_path = write_summary(tables, out_dir, warnings=warnings, n_runs=len(runs))
            print(f"\n[汇总] {summary_path}")

    if args.only in ("all", "figures"):
        figs = export_figures(runs, out_dir)
        print(f"\n[图数据] -> {out_dir / 'figures'}")
        for name, path in figs.items():
            print(f"   - {name}: {path if path else '（缺少所需实验，未生成）'}")
            if path is None:
                warnings.append(
                    f"{name} 未生成：请检查是否运行了对应实验"
                    "（图 1 需要 main，图 2 需要 converge）"
                )
        result["figures"] = {k: (str(v) if v else None) for k, v in figs.items()}

    save_json({"warnings": warnings, "n_runs": len(runs), "artifacts": result},
              out_dir / "report_manifest.json")

    if warnings:
        print("\n" + "!" * 78)
        print("检查项（请处理后再写论文）：")
        for w in warnings:
            print("  -", w)
        print("!" * 78)
    print(f"\n[完成] 报告已写入: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
