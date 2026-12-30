# -*- coding: utf-8 -*-
"""一键自检：把项目自带的全部测试按顺序跑一遍。

用法::

    python code/scripts/run_checks.py            # 全部检查
    python code/scripts/run_checks.py --quick    # 跳过端到端冒烟（更快）

包含
----
1. **编译检查**：所有 ``.py`` 能编译；
2. **导入检查**：``fedcare`` 下全部子模块能导入（能发现循环依赖）；
3. **单元测试**：``tests/test_label_mapping.py``（标签归并）
4. **单元测试**：``tests/test_core.py``（压缩/选择/能耗/指标/梯度）
5. **链路自检**：``scripts/smoke_test.py``（合成数据端到端）
6. **CLI 检查**：全部入口脚本的 ``--help`` 能正常输出。
"""

from __future__ import annotations

import argparse
import compileall
import importlib
import pkgutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

PY = sys.executable


def run(cmd: List[str], *, cwd: Optional[Path] = None, timeout: int = 3600) -> Tuple[int, str]:
    """执行子进程并返回 ``(returncode, 合并输出)``。"""
    proc = subprocess.run(
        cmd, cwd=str(cwd or REPO_ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


# --------------------------------------------------------------------------- #
# 各项检查
# --------------------------------------------------------------------------- #
def check_compile() -> Tuple[bool, str]:
    """所有 Python 文件能编译。"""
    ok = compileall.compile_dir(str(CODE_ROOT), quiet=1, force=True)
    return bool(ok), "compileall 全部通过" if ok else "存在语法错误"


def check_imports() -> Tuple[bool, str]:
    """``fedcare`` 下全部子模块能导入（可发现循环依赖与拼写错误）。"""
    import fedcare

    names = [m.name for m in pkgutil.walk_packages(fedcare.__path__, "fedcare.")]
    bad = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{name}: {type(exc).__name__}: {exc}")
    if bad:
        return False, f"{len(bad)}/{len(names)} 个模块导入失败:\n    " + "\n    ".join(bad)
    return True, f"{len(names)} 个模块全部导入成功"


def check_script_help() -> Tuple[bool, str]:
    """全部入口脚本的 ``--help`` 能正常输出。"""
    scripts = [
        "scripts/prepare_data.py", "scripts/train.py", "scripts/run_all.py",
        "scripts/report.py", "scripts/check_paper_numbers.py",
        "scripts/smoke_test.py", "scripts/synthetic_data.py", "scripts/run_checks.py",
    ]
    bad: List[str] = []
    for rel in scripts:
        path = CODE_ROOT / rel
        if not path.exists():
            bad.append(f"{rel}: 文件不存在")
            continue
        rc, out = run([PY, "-X", "utf8", str(path), "--help"], timeout=120)
        if rc != 0 or "usage" not in out.lower():
            bad.append(f"{rel}: rc={rc}, 输出前缀={out[:120]!r}")
    if bad:
        return False, "\n    ".join(bad)
    return True, f"{len(scripts)} 个入口脚本的 --help 均正常"


def check_test(rel_path: str, name: str) -> Tuple[bool, str]:
    """运行一个测试脚本。"""
    path = CODE_ROOT / rel_path
    if not path.exists():
        return False, f"{rel_path} 不存在"
    rc, out = run([PY, "-X", "utf8", str(path)], timeout=3600)
    tail = "\n    ".join(out.strip().splitlines()[-3:])
    return rc == 0, f"{name}: {'通过' if rc == 0 else '失败'}\n    {tail}"


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="FedCARE 一键自检")
    parser.add_argument("--quick", action="store_true", help="跳过端到端冒烟测试（更快）")
    args = parser.parse_args(argv)

    print("=" * 78)
    print("FedCARE 项目自检")
    print("=" * 78)
    print(f"解释器 : {PY}")
    print(f"代码根 : {CODE_ROOT}")
    print()

    checks: List[Tuple[str, callable]] = [
        ("1. 编译检查", check_compile),
        ("2. 导入检查（循环依赖）", check_imports),
        ("3. CLI --help 检查", check_script_help),
        ("4. 标签归并单元测试", lambda: check_test("tests/test_label_mapping.py", "标签归并")),
        ("5. 核心算法单元测试", lambda: check_test("tests/test_core.py", "核心算法")),
    ]
    if not args.quick:
        checks.append((
            "6. 端到端链路自检（合成数据）",
            lambda: check_test("scripts/smoke_test.py", "端到端冒烟"),
        ))

    results: List[Tuple[str, bool, str, float]] = []
    for name, fn in checks:
        print(f"[运行] {name} ...", flush=True)
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - t0
        results.append((name, bool(ok), detail, elapsed))
        print(f"[{'通过' if ok else '失败'}] {name}  ({elapsed:.1f} s)")
        if not ok:
            print(f"    {detail}")
        print()

    print("=" * 78)
    n_ok = sum(1 for _, ok, _, _ in results if ok)
    print(f"结果: {n_ok}/{len(results)} 项通过")
    for name, ok, _, elapsed in results:
        print(f"  [{'✓' if ok else '✗'}] {name:34s} {elapsed:6.1f} s")
    print("=" * 78)

    if n_ok < len(results):
        print("\n失败项明细:")
        for name, ok, detail, _ in results:
            if not ok:
                print(f"\n--- {name} ---\n    {detail}")
        return 1

    print("\n全部自检通过。可以进入正式实验：")
    print("  python code/scripts/prepare_data.py --data-root <CICIoMT2024 路径>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
