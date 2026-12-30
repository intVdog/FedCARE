# -*- coding: utf-8 -*-
"""单元测试：标签归并规则（CICIoMT2024 的 18 种攻击 -> 论文 6 分类）。

这是数据接口中最容易出错、也最影响结论的一环，因此单独测试。
运行::

    python code/tests/test_label_mapping.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedcare.config import DataConfig  # noqa: E402
from fedcare.data.loader import _LabelMapper, _norm, _tokens, find_label_column  # noqa: E402

#: (原始标签, 期望的 6 分类类别)。覆盖 CICIoMT2024 的 18 种攻击与 Benign。
CASES: List[Tuple[str, str]] = [
    # ---- Benign / Profiling ----
    ("Benign", "Benign"),
    ("benign", "Benign"),
    ("BenignTraffic", "Benign"),
    ("Profiling-Idle", "Benign"),
    ("profiling_power", "Benign"),
    # ---- MQTT（5 种）----
    ("MQTT_Malformed_Data", "MQTT"),
    ("MQTT_DoS_Connect_Flood", "MQTT"),
    ("MQTT_DDoS_Connect_Flood", "MQTT"),
    ("MQTT_DoS_Publish_Flood", "MQTT"),
    ("MQTT_DDoS_Publish_Flood", "MQTT"),
    ("mqtt_dos_publish_flood", "MQTT"),
    ("MQTT-Malformed", "MQTT"),
    ("MQTT", "MQTT"),
    # ---- DDoS（4 种）----
    ("DDOS_SYN_Flood", "DDoS"),
    ("DDOS_TCP_Flood", "DDoS"),
    ("DDOS_ICMP_Flood", "DDoS"),
    ("DDOS_UDP_Flood", "DDoS"),
    ("DDoS-ICMP_Flood", "DDoS"),
    ("DDoS", "DDoS"),
    # ---- DoS（4 种）----
    ("DOS_SYN_Flood", "DoS"),
    ("DOS_TCP_Flood", "DoS"),
    ("DOS_ICMP_Flood", "DoS"),
    ("DOS_UDP_Flood", "DoS"),
    ("DoS_UDP_Flood", "DoS"),
    # ---- Recon（4 种）----
    ("Recon_Ping_Sweep", "Recon"),
    ("Recon_Vulnerability_Scan", "Recon"),
    ("Recon_OS_Scan", "Recon"),
    ("Recon_Port_Scan", "Recon"),
    # ---- Spoofing（1 种）----
    ("ARP_Spoofing", "Spoofing"),
    ("Spoofing", "Spoofing"),
]


def test_normalization() -> int:
    """``_norm`` 与 ``_tokens`` 的基本行为。"""
    failures = 0
    assert _norm("MQTT_DoS_Connect_Flood") == "mqttdosconnectflood", _norm("MQTT_DoS_Connect_Flood")
    assert _tokens("DDoS-ICMP_Flood") == ["ddos", "icmp", "flood"], _tokens("DDoS-ICMP_Flood")
    assert _tokens("MQTT_DoS_Connect_Flood") == ["mqtt", "dos", "connect", "flood"]
    assert _tokens("Recon_Port_Scan") == ["recon", "port", "scan"]
    print("[OK ] _norm / _tokens 行为正确")
    return failures


def test_label_mapping() -> int:
    """全部 18 种攻击 + Benign 的归并结果。"""
    mapper = _LabelMapper(DataConfig())
    names = mapper.target_classes
    failures = 0
    for raw, expected in CASES:
        got_idx = mapper(raw)
        got = names[got_idx] if got_idx is not None else None
        if got != expected:
            failures += 1
            print(f"[BAD] {raw!r}: 得到 {got!r}，期望 {expected!r}")
    if mapper.unmapped:
        failures += 1
        print(f"[BAD] 存在未映射标签: {mapper.unmapped}")
    print(f"[{'OK ' if failures == 0 else 'BAD'}] 标签归并: {len(CASES) - failures}/{len(CASES)} 通过")
    return failures


def test_label_column_detection() -> int:
    """标签列探测应兼容多种表头写法。"""
    failures = 0
    candidates = DataConfig().label_candidates
    headers = [
        (["Device", "Header-Length", "Label"], "Label"),
        (["device", "feature", "Category"], "Category"),
        (["a", "b", "Class"], "Class"),
        (["x", "Attack Type"], "Attack Type"),
    ]
    for cols, expected in headers:
        got = find_label_column(cols, candidates)
        if got != expected:
            failures += 1
            print(f"[BAD] 表头 {cols}: 得到 {got!r}，期望 {expected!r}")
    print(f"[{'OK ' if failures == 0 else 'BAD'}] 标签列探测: {len(headers) - failures}/{len(headers)} 通过")
    return failures


def test_ddos_not_confused_with_dos() -> int:
    """DDoS 与 DoS 的区分（子串匹配最易出错之处）。"""
    mapper = _LabelMapper(DataConfig())
    names = mapper.target_classes
    failures = 0
    pairs = [
        ("DDOS_UDP_Flood", "DDoS"), ("DOS_UDP_Flood", "DoS"),
        ("ddos_icmp_flood", "DDoS"), ("dos_icmp_flood", "DoS"),
    ]
    for raw, expected in pairs:
        got = names[mapper(raw)]
        if got != expected:
            failures += 1
            print(f"[BAD] {raw!r}: 得到 {got!r}，期望 {expected!r}")
    print(f"[{'OK ' if failures == 0 else 'BAD'}] DDoS/DoS 区分: {len(pairs) - failures}/{len(pairs)} 通过")
    return failures


def main() -> int:
    total = 0
    total += test_normalization()
    total += test_label_mapping()
    total += test_label_column_detection()
    total += test_ddos_not_confused_with_dos()
    print("-" * 60)
    if total:
        print(f"[失败] 共 {total} 项未通过")
        return 1
    print("[通过] 标签映射相关测试全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
