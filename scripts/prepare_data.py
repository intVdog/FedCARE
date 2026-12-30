# -*- coding: utf-8 -*-
"""数据准备：CICIoMT2024 -> 特征工程 -> 设备级划分 -> 联邦切分 -> 缓存。

只读你本地的数据集，**不会下载任何文件**。

用法
----
::

    # 1) 官方目录结构（推荐）
    python code/scripts/prepare_data.py --data-root D:/CICIoMT2024

    # 2) 直接指定若干 CSV
    python code/scripts/prepare_data.py --set "data.csv_files=['a.csv','b.csv']"

    # 3) 先看一眼数据集结构/标签分布，不落盘
    python code/scripts/prepare_data.py --data-root D:/CICIoMT2024 --inspect-only

    # 4) 只改变集群规模 N，复用已有缓存（无需重读 CSV）
    python code/scripts/prepare_data.py --resplit --set sim.n_clients=20

产物
----
``<cache_dir>/`` （默认 ``<data.root>/prepared``）::

    meta.json                 # 类别名、特征名、划分统计、每台监护仪的类别分布
    global.npz                # 验证集 / 测试集
    clients/client_000.npz    # 每台监护仪的训练数据
    ...

训练脚本默认自动读取该缓存。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

from _cli import add_common_args, banner, build_config, setup_from_args, write_runinfo

from fedcare.data.loader import (
    _LabelMapper,
    _read_header,
    attack_name_from_path,
    discover_csv_files,
    find_label_column,
)
from fedcare.data.prepare import (
    client_file,
    load_cached_meta,
    load_cached_partition,
    prepare_dataset,
    resplit_from_cache,
    resolve_cache_dir,
    sanity_check,
    save_prepared,
)
from fedcare.utils.common import get_logger
from fedcare.utils.repro import seed_everything

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 数据集结构巡检
# --------------------------------------------------------------------------- #
def inspect_dataset(cfg, max_files: int = 0) -> int:
    """打印数据集结构、标签来源与原始标签分布，帮助确认配置是否正确。

    Parameters
    ----------
    max_files:
        最多统计多少个 CSV 的行数；``0``（默认）表示全部。
        文件名模式下行数统计是「数换行符」，对 1.6 GB / 72 个文件只需数十秒。

    这一步不写任何缓存，也不会修改数据，仅用于「先看清楚再准备」。
    """
    banner("数据集巡检（不写缓存）")
    try:
        files = discover_csv_files(cfg.data.root, cfg.data.csv_files)
    except FileNotFoundError as exc:
        print(f"[错误] {exc}")
        return 2
    print(f"数据集根目录: {cfg.data.root}")
    print(f"发现 CSV 文件: {len(files)} 个")

    from collections import Counter

    raw_counts: Counter = Counter()
    label_column: Optional[str] = None
    label_from_filename = False
    n_rows_total = 0
    n_scanned = 0
    limit = int(max_files) if max_files and max_files > 0 else len(files)

    for i, path in enumerate(files):
        header = _read_header(path)
        if i == 0:
            label_column = find_label_column(header, cfg.data.label_candidates)
            if label_column is None:
                if not cfg.data.label_from_filename:
                    print(f"[错误] 无法定位标签列；文件表头前 20 列: {header[:20]}")
                    print(f"       候选名: {list(cfg.data.label_candidates)}")
                    return 3
                label_from_filename = True
                print(f"标签来源: 文件名（CSV 内无标签列；表头 {len(header)} 列）")
                print("         例: 'Benign_train.pcap.csv' -> 'Benign'")
            else:
                print(f"标签列: '{label_column}'（共 {len(header)} 列）")
        if i >= limit:
            continue
        n_rows = _count_rows_fast(path)
        n_rows_total += n_rows
        n_scanned += 1
        if label_from_filename:
            raw_counts[attack_name_from_path(path, cfg.data.filename_label_strip)] += n_rows
            continue
        with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
            import csv

            reader = csv.DictReader(fh)
            for j, row in enumerate(reader):
                if j % 37:      # 抽样统计，避免大文件全量读取
                    continue
                raw_counts[str(row.get(label_column, "")).strip()] += 1

    mapper = _LabelMapper(cfg.data)
    mapped: Counter = Counter()
    for raw, n in raw_counts.items():
        idx = mapper(raw)
        mapped[cfg.data.target_classes[idx] if idx is not None else "<未映射>"] += n
    if mapper.unmapped:
        print(f"[警告] 抽样中存在未映射标签: {mapper.unmapped}")

    print(f"\n原始标签（{len(raw_counts)} 种，覆盖 {n_scanned} 个文件 / "
          f"{n_rows_total:,d} 行）:")
    for raw, n in sorted(raw_counts.items(), key=lambda kv: -kv[1]):
        idx = mapper(raw)
        cat = cfg.data.target_classes[idx] if idx is not None else "<未映射>"
        print(f"  {raw:38s} -> {cat:9s} {n:>12,d}")
    print(f"\n归并后的 6 分类分布:")
    total = sum(mapped.values()) or 1
    for cat in cfg.data.target_classes:
        n = mapped.get(cat, 0)
        print(f"  {cat:10s} {n:>12,d}  ({n / total * 100:5.2f}%)")
    if mapper.unmapped:
        print(f"\n[警告] 存在未映射标签: {mapper.unmapped}")
    print("\n[提示] 若某个目标类别的抽样计数为 0，请检查 data.label_keywords 配置。")
    return 0


def _count_rows_fast(path: str) -> int:
    """快速统计 CSV 行数（只数换行符）。"""
    total = 0
    last = b"\n"
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 22)
            if not chunk:
                break
            total += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":
        total += 1
    return max(0, total - 1)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="准备 CICIoMT2024 数据（读取本地数据集，不下载）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common_args(parser)
    parser.add_argument("--inspect-only", action="store_true",
                        help="只巡检数据集结构，不生成缓存")
    parser.add_argument("--resplit", action="store_true",
                        help="复用已有缓存，仅按当前 sim.n_clients 重新切分")
    parser.add_argument("--force", action="store_true", help="覆盖已有缓存")
    args = parser.parse_args(argv)

    cfg = build_config(args)
    setup_from_args(args, cfg)
    cache_dir = resolve_cache_dir(cfg.data)

    if args.inspect_only:
        return inspect_dataset(cfg)

    banner("数据准备")
    print(f"数据集根目录 : {cfg.data.root}")
    print(f"缓存目录     : {cache_dir}")
    print(f"集群规模 N   : {cfg.sim.n_clients}")
    print(f"本地样本范围 : [{cfg.data.client_min_samples}, {cfg.data.client_max_samples}]")
    print(f"Dirichlet α  : {cfg.data.dirichlet_alpha}")
    print(f"划分比例     : {cfg.data.split_ratio}（粒度: {cfg.data.split_granularity}）")
    print()

    if args.resplit:
        if not (cache_dir / "meta.json").exists():
            print(f"[错误] 缓存不存在，无法 --resplit: {cache_dir}")
            return 2
        rng = seed_everything(int(cfg.seeds[0]))
        shards, val, test, meta = resplit_from_cache(
            cache_dir, num_clients=int(cfg.sim.n_clients), cfg=cfg.data, rng=rng,
        )
        _report_and_check(shards, val, test, meta)
        return 0

    rng = seed_everything(int(cfg.seeds[0]))
    partition, meta = prepare_dataset(
        cfg.data, rng=rng, num_clients=int(cfg.sim.n_clients),
        num_classes=len(cfg.data.target_classes),
    )
    problems = _report_and_check(partition.shards, partition.global_val, partition.global_test, meta)
    if problems:
        print("\n[警告] 自检发现问题（缓存仍会写出，但请先确认是否影响实验）：")
        for p in problems:
            print("   -", p)

    save_prepared(partition, meta, cache_dir)
    write_runinfo(cache_dir, cfg, extra={"stage": "prepare_data"})
    print(f"\n[完成] 缓存已写入: {cache_dir}")
    print(f"       客户端分片: {len(partition.shards)} 个")
    print(f"       下一步: python code/scripts/train.py --method fedcare")
    return 0


def _report_and_check(shards, val, test, meta: Dict[str, object]) -> List[str]:
    """打印划分统计并执行自检。"""
    print("\n--- 类别分布（全局）---")
    for name, n in dict(meta.get("class_distribution", {})).items():
        print(f"  {name:10s} {int(n):>10,d}")
    print("\n--- 数据划分 ---")
    for name, n in dict(meta.get("split_sizes", {})).items():
        print(f"  {name:6s} {int(n):>10,d}")
    sizes = [int(v) for v in meta.get("client_sizes", [])]
    if sizes:
        import numpy as np

        arr = np.asarray(sizes)
        print("\n--- 每台监护仪本地样本数 ---")
        print(f"  最小 {arr.min():,d} / 中位 {int(np.median(arr)):,d} / "
              f"最大 {arr.max():,d} / 合计 {arr.sum():,d}")
    counts = meta.get("client_class_counts")
    if counts is not None:
        import numpy as np

        matrix = np.asarray(counts, dtype=np.int64)
        names = list(meta.get("class_names", []))
        print("\n--- 各类别覆盖情况（非 IID 证据）---")
        for c in range(matrix.shape[1]):
            col = matrix[:, c]
            name = names[c] if c < len(names) else f"class{c}"
            print(f"  {name:10s} 总数 {col.sum():>9,d} | "
                  f"覆盖 {int((col > 0).sum()):>2d}/{matrix.shape[0]} 台 | "
                  f"单台最大占比 {col.max() / max(col.sum(), 1) * 100:5.1f}%")
    problems = sanity_check(shards, val, test, meta)
    if not problems:
        print("\n[自检通过] 客户端分片、标签范围、特征维度、数值有限性均正常。")
    _check_paper_scale(shards, meta)
    return problems


def _check_paper_scale(shards, meta: Dict[str, object]) -> None:
    """检查数据规模是否落在论文口径附近，并给出可操作的调整建议。

    论文 5.1.1 规定「每台监护仪 5000~20000 条」（中点 12500），
    5.1.5 的设备档位与能耗常数隐含「每类约 12.5 万条」，两者共同指向

        ``|D_train| / N ∈ [5000, 20000]``，参考值约 15000。

    若实际均值偏离该范围，会连锁影响三件事：

    1. **能耗量级**：``E_comp ∝ |D_i|``，均值偏小会让 FedAvg 计算能耗低于
       论文表 6 的 172.4 J；
    2. **能耗节省幅度**：FedAvg 与 FedCARE 的设备数比为 ``N/N_sel``，
       但计算能耗比还取决于两者选中设备的样本量分布，
       因此当各设备样本量差异巨大时，节省幅度会偏离论文；
    3. **非 IID 强度**：Dirichlet(α=0.5) 下每个类别落在少数设备上，
       若某类总量太小（≪ N），大量设备会完全缺失该类。
    """
    import numpy as np

    n_clients = int(meta.get("n_clients", len(shards)))
    if n_clients <= 0:
        return
    n_train = int(sum(len(s.train) for s in shards))
    mean_per_client = n_train / n_clients
    counts = np.asarray(meta.get("client_class_counts", []), dtype=np.int64)
    class_names = [str(c) for c in meta.get("class_names", [])]

    print("\n--- 论文口径规模核对 ---")
    print(f"  训练集 {n_train:,d} 条 / {n_clients} 台 = {mean_per_client:,.0f} 条/台")
    print(f"  论文设定: 每台 5,000 ~ 20,000 条（参考值约 15,000）")

    if mean_per_client < 5000:
        print(f"  [提示] 均值偏低。建议把 data.max_samples_total 提高到约 "
              f"{int(n_clients * 15000 * 1.05):,d}，或把 sim.n_clients 降到 "
              f"{max(1, int(n_train / 15000))} 台。")
    elif mean_per_client > 20000:
        print(f"  [提示] 均值偏高。建议把 data.max_samples_total 降到约 "
              f"{int(n_clients * 15000):,d}，或提高 sim.n_clients。")
    else:
        print("  [OK] 均值落在论文区间内。")

    # 各类别规模：按 α=0.5 的 Dirichlet 性质，类总量 / N 决定了「有多少设备完全缺失该类」
    if counts.size:
        per_class_mean = counts.sum(axis=0) / n_clients
        worst = int(np.argmin(per_class_mean))
        missing = int((counts[:, worst] == 0).sum())
        name = class_names[worst] if worst < len(class_names) else f"class{worst}"
        print(f"  最小类别 '{name}': 平均 {per_class_mean[worst]:,.0f} 条/台，"
              f"当前有 {missing}/{n_clients} 台完全缺失该类")
        if per_class_mean[worst] < 2000:
            print("  [提示] 稀有类过小：覆盖感知选择的作用会被放大，"
                  "与论文「稀有攻击类别 F1」的量级可能不可比。"
                  "建议提高 data.class_cap（若已开启类别平衡）"
                  "或 data.max_samples_total。")


if __name__ == "__main__":
    raise SystemExit(main())
