# -*- coding: utf-8 -*-
"""报告子包：结果聚合、论文表格与图数据生成。"""

from __future__ import annotations

from .aggregate import (  # noqa: F401
    MetricStats,
    RunSummary,
    aggregate,
    check_seed_coverage,
    collect_seeds,
    format_mean_std,
    group_by,
    load_runs,
    mean_std,
)
from .figures import export_all as export_figures  # noqa: F401
from .figures import export_figure1, export_figure2  # noqa: F401
from .tables import (  # noqa: F401
    Table,
    build_all,
    export_all as export_tables,
    table_ablation,
    table_communication,
    table_convergence,
    table_energy,
    table_main,
    table_runtime,
    table_swarm,
)

__all__ = [
    "MetricStats",
    "RunSummary",
    "aggregate",
    "check_seed_coverage",
    "collect_seeds",
    "format_mean_std",
    "group_by",
    "load_runs",
    "mean_std",
    "export_figures",
    "export_figure1",
    "export_figure2",
    "Table",
    "build_all",
    "export_tables",
    "table_ablation",
    "table_communication",
    "table_convergence",
    "table_energy",
    "table_main",
    "table_runtime",
    "table_swarm",
]
