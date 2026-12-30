# -*- coding: utf-8 -*-
"""合成一份「CICIoMT2024 风格」的 CSV 数据集，用于**离线自检**。

⚠️ 重要：本模块生成的**不是**真实数据，只用于在没有数据集的环境下
验证代码链路（读取 -> 特征工程 -> 联邦切分 -> 训练 -> 报告）是否连通。
任何论文结论都必须基于真实 CICIoMT2024 数据集。

合成数据的设计要点（尽量贴近真实数据的难点）
--------------------------------------------
* 40 台设备（25 台 "real" + 15 台 "simulated"），设备列名为 ``Device``；
* 6 个类别（Benign / DDoS / DoS / Recon / MQTT / Spoofing），
  类别分布**刻意做成重尾**：Benign 与 MQTT 占多数，DoS/Recon/Spoofing 属稀有类；
* 18 种攻击名 + Benign 的细粒度标签（如 ``DDOS_UDP_Flood``、``ARP_Spoofing``），
  用于验证 :class:`~fedcare.data.loader._LabelMapper` 的 6 分类归并规则；
* 特征列名与 CICIoMT2024 的 CICFlowMeter 风格一致（43 个常用特征 + 设备列 + 标签列）；
* 不同类别对应不同的特征均值（线性可分 + 噪声），保证模型能学到东西，
  同时稀有类样本少、部分设备完全缺失某些攻击类别（复现覆盖不足的困境）；
* 不同设备的数据分布不同（设备级偏移），复现非 IID。

用法::

    python code/scripts/synthetic_data.py --out data_synthetic/raw
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# 特征与标签模式
# --------------------------------------------------------------------------- #
#: CICFlowMeter 风格的特征列（与 CICIoMT2024 的 43 维常用特征基本对应）
FEATURE_COLUMNS: Tuple[str, ...] = (
    "Header-Length", "Protocol Type", "Duration", "Rate", "Srate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "rst_count",
    "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC",
    "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC",
    "Tot sum", "Min", "Max", "AVG", "Std", "Tot size",
    "IAT", "Number", "Magnitue", "Radius", "Covariance", "Variance", "Weight",
)

#: 细粒度攻击名 -> 6 分类目标类别。用于验证标签归并规则。
ATTACK_LABELS: Tuple[Tuple[str, str], ...] = (
    ("Benign", "Benign"),
    ("DDOS_SYN_Flood", "DDoS"),
    ("DDOS_TCP_Flood", "DDoS"),
    ("DDOS_ICMP_Flood", "DDoS"),
    ("DDOS_UDP_Flood", "DDoS"),
    ("DOS_SYN_Flood", "DoS"),
    ("DOS_TCP_Flood", "DoS"),
    ("DOS_ICMP_Flood", "DoS"),
    ("DOS_UDP_Flood", "DoS"),
    ("Recon_Ping_Sweep", "Recon"),
    ("Recon_Vulnerability_Scan", "Recon"),
    ("Recon_OS_Scan", "Recon"),
    ("Recon_Port_Scan", "Recon"),
    ("ARP_Spoofing", "Spoofing"),
    ("MQTT_Malformed_Data", "MQTT"),
    ("MQTT_DoS_Connect_Flood", "MQTT"),
    ("MQTT_DDoS_Connect_Flood", "MQTT"),
    ("MQTT_DoS_Publish_Flood", "MQTT"),
    ("MQTT_DDoS_Publish_Flood", "MQTT"),
)

#: 目标类别 -> 采样权重（重尾分布，贴近真实 CICIoMT2024：
#: Benign 与 MQTT 占大多数，DoS/Recon/Spoofing 属稀有类）
CATEGORY_WEIGHTS: Dict[str, float] = {
    "Benign": 0.42,
    "DDoS": 0.14,
    "DoS": 0.05,
    "Recon": 0.06,
    "MQTT": 0.30,
    "Spoofing": 0.03,
}

#: 目标类别的固定顺序（与 ``DataConfig.target_classes`` 一致）
CATEGORY_ORDER: Tuple[str, ...] = ("Benign", "DDoS", "DoS", "Recon", "MQTT", "Spoofing")


def _category_weights() -> Tuple[List[str], np.ndarray]:
    """返回 (类别名列表, 采样概率)，顺序与 ``DataConfig.target_classes`` 一致。"""
    cats = list(CATEGORY_ORDER)
    w = np.array([CATEGORY_WEIGHTS[c] for c in cats], dtype=np.float64)
    return cats, w / w.sum()


def _label_pool(category: str) -> List[str]:
    """返回某目标类别下的所有细粒度标签。"""
    return [name for name, cat in ATTACK_LABELS if cat == category]


def _category_centroids(n_features: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """为每个类别生成一个特征均值向量（线性可分 + 噪声）。"""
    cats, _ = _category_weights()
    centroids: Dict[str, np.ndarray] = {}
    for i, c in enumerate(cats):
        base = rng.normal(0.0, 1.0, size=n_features)
        # 让每个类别在若干维度上有显著偏移，其余维度接近 0
        shift = np.zeros(n_features)
        idx = rng.choice(n_features, size=max(4, n_features // 5), replace=False)
        shift[idx] = (i + 1) * 0.9
        centroids[c] = base * 0.5 + shift
    return centroids


def generate_synthetic_frames(
    *,
    num_devices: int,
    samples_per_device: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """生成合成特征矩阵与标签。

    每台设备有独立的类别分布（Dirichlet 扰动）与特征偏移，
    因此数据天然非 IID，且部分设备的某些类别样本数为 0。
    """
    cats, weights = _category_weights()
    n_features = len(FEATURE_COLUMNS)
    centroids = _category_centroids(n_features, rng)

    X_parts: List[np.ndarray] = []
    y_parts: List[str] = []
    d_parts: List[int] = []

    for dev in range(num_devices):
        # 1) 该设备的类别分布（Dirichlet 扰动 + 少量类别完全缺失）
        local_w = rng.dirichlet(np.maximum(weights * 12.0, 0.2))
        counts = rng.multinomial(samples_per_device, local_w)
        dev_shift = rng.normal(0.0, 0.35, size=n_features)

        for ci, c in enumerate(cats):
            n_c = int(counts[ci])
            if n_c <= 0:
                continue
            labels = _label_pool(c)
            # 2) 特征 = 类别中心 + 设备偏移 + 噪声
            noise = rng.normal(0.0, 0.8, size=(n_c, n_features))
            block = centroids[c][None, :] + dev_shift[None, :] + noise
            X_parts.append(block.astype(np.float32))
            # 3) 细粒度标签（同一类别内部随机）
            y_parts.extend(rng.choice(labels, size=n_c).tolist())
            d_parts.extend([dev] * n_c)

    X = np.vstack(X_parts)
    y = np.asarray(y_parts, dtype=object)
    dev = np.asarray(d_parts, dtype=np.int64)

    # 4) 后处理：让部分列看起来像真实流量特征
    col = {name: i for i, name in enumerate(FEATURE_COLUMNS)}
    X[:, col["Protocol Type"]] = rng.integers(0, 18, size=X.shape[0]).astype(np.float32)
    X[:, col["Duration"]] = np.abs(X[:, col["Duration"]]) * 10.0
    X[:, col["Rate"]] = np.abs(X[:, col["Rate"]]) * 100.0
    for flag in ("fin_flag_number", "syn_flag_number", "rst_flag_number",
                 "psh_flag_number", "ack_flag_number"):
        X[:, col[flag]] = (rng.random(X.shape[0]) < 0.3).astype(np.float32)
    X[:, col["Weight"]] = 1.0 + np.abs(X[:, col["Weight"]])
    return {"X": X, "y": y, "device": dev}


def write_synthetic_csvs(
    out_dir: str,
    *,
    num_devices: int = 40,
    samples_per_device: int = 4_000,
    rng: Optional[np.random.Generator] = None,
    n_files: int = 4,
    split: str = "train",
) -> List[str]:
    """生成合成 CSV 文件（模拟官方目录结构 ``<out>/WiFi_and_MQTT/attacks/csv``）。

    Returns
    -------
    list of str
        生成的文件路径列表。
    """
    rng = rng or np.random.default_rng(0)
    out_root = Path(out_dir) / "WiFi_and_MQTT" / "attacks" / "csv" / split
    out_root.mkdir(parents=True, exist_ok=True)

    frames = generate_synthetic_frames(
        num_devices=int(num_devices),
        samples_per_device=int(samples_per_device),
        rng=rng,
    )
    X, y, dev = frames["X"], frames["y"], frames["device"]

    order = rng.permutation(X.shape[0])
    chunks = np.array_split(order, int(n_files))
    #: 输出列 = 设备列 + 43 个特征列 + 类别列 + 细粒度标签列
    #: （贴近 CICIoMT2024 CSV 的表头结构）
    header = ["Device", *FEATURE_COLUMNS, "Category", "Label"]
    label_to_category = {name: cat for name, cat in ATTACK_LABELS}
    files: List[str] = []
    for i, idx in enumerate(chunks):
        path = out_root / f"synthetic_part{i}.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for j in idx:
                raw_label = str(y[j])
                writer.writerow(
                    [f"device_{int(dev[j]):02d}"]
                    + [f"{v:.6g}" for v in X[j]]
                    + [label_to_category.get(raw_label, "Unknown"), raw_label]
                )
        files.append(str(path))
    return files


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="生成合成 CICIoMT2024 风格 CSV（仅用于自检）")
    parser.add_argument("--out", default="data_synthetic/raw", help="输出根目录")
    parser.add_argument("--devices", type=int, default=40, help="设备数量")
    parser.add_argument("--samples-per-device", type=int, default=4_000, help="每设备样本数")
    parser.add_argument("--files", type=int, default=4, help="切分为几个 CSV 文件")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    files = write_synthetic_csvs(
        args.out,
        num_devices=args.devices,
        samples_per_device=args.samples_per_device,
        rng=rng,
        n_files=args.files,
    )
    print(f"已生成 {len(files)} 个文件（{args.devices} 台设备 × {args.samples_per_device} 条）：")
    for f in files:
        print("  -", f)
    print("\n注意：这是合成数据，仅用于代码自检，不能用于论文实验。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
