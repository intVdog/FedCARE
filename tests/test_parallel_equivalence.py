# -*- coding: utf-8 -*-
"""验收测试：客户端并行必须与串行**逐位一致**。

为什么必须有这个测试
--------------------
:func:`~fedcare.federated.client.client_round` 会改写三类跨轮持久状态
（压缩器的误差反馈残差、参与次数、累计能耗）。并行实现若处理不当，
这些状态会静默丢失或错位——**不会报错，只会让结果悄悄变掉**
（例如误差反馈失效后退化成 ``no_error_feedback`` 消融版）。

因此并行实现唯一的验收标准是：**同一配置、同一种子下，串行与并行的
每一轮指标逐位相同。** 本测试同时检查：

1. 每轮 ``RoundMetrics`` 的全部数值字段（含能耗分解、通信量、压缩率）；
2. 最终全局模型参数（逐元素 bitwise 相同，而非"近似相等"）；
3. 参与次数分布与误差反馈残差规模。

用法::

    python code/tests/test_parallel_equivalence.py            # 合成数据，快速
    python code/tests/test_parallel_equivalence.py --real     # 真实数据缓存
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fedcare.config import ExperimentConfig  # noqa: E402
from fedcare.federated.server import build_server  # noqa: E402
from fedcare.utils.common import setup_logging  # noqa: E402
from fedcare.utils.repro import seed_everything  # noqa: E402

from synthetic_data import write_synthetic_csvs  # noqa: E402


def _bitwise_same(a: np.ndarray, b: np.ndarray) -> bool:
    """逐位相同（含 NaN 位置与符号位）。"""
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def _round_signature(metric: Any) -> Dict[str, Any]:
    """取一轮的全部可比较字段。"""
    out: Dict[str, Any] = {}
    for key, value in sorted(metric.to_dict().items()):
        out[key] = value
    return out


def _run(cfg: ExperimentConfig, *, n_workers: int, method: str, seed: int):
    """跑一次训练，返回 (每轮签名, 模型参数, 参与次数, 误差反馈字节数)。"""
    cfg = cfg.clone()
    cfg.train.parallel_clients = int(n_workers)
    server = build_server(cfg, method=method, seed=seed)
    result = server.run(log_every=0)
    params = {k: np.array(v, copy=True) for k, v in server.global_params.items()}
    parts = np.array([s.participations for s in server.states], dtype=np.int64)
    if int(n_workers) > 0:
        # 并行：压缩器状态在 worker 内，由 worker 上报
        ef_bytes = int(server.worker_error_feedback_bytes)
    else:
        # 串行：压缩器状态就在服务器自留副本上
        ef_bytes = int(sum(s.compressor.state_bytes() for s in server.states))
    server.close_pool()
    return [_round_signature(m) for m in result.per_round], params, parts, ef_bytes


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="串行 vs 并行 等价性验收测试")
    parser.add_argument("--real", action="store_true", help="用真实数据缓存（较慢）")
    parser.add_argument("--rounds", type=int, default=5, help="轮数（默认 5）")
    parser.add_argument("--workers", type=int, default=4, help="并行 worker 数")
    parser.add_argument("--method", default="fedcare", help="方法名")
    parser.add_argument("--keep", action="store_true", help="保留临时目录")
    args = parser.parse_args(argv)

    setup_logging("ERROR")
    problems: List[str] = []

    if args.real:
        cfg = ExperimentConfig()
        cfg.data.root = str(Path(__file__).resolve().parents[1] / "fedcare" / "data" / "Dataset")
        cfg.data.cache_dir = str(Path(__file__).resolve().parents[3] / "data" / "prepared")
        tmp_dir = None
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="fedcare_par_"))
        cfg = ExperimentConfig()
        cfg.name = "par_equiv"
        cfg.data.root = str(tmp_dir / "raw")
        cfg.data.cache_dir = str(tmp_dir / "prepared")
        cfg.data.max_samples_per_file = 8_000
        cfg.data.max_samples_total = 40_000
        cfg.data.client_min_samples = 400
        cfg.data.client_max_samples = 2_000
        cfg.train.eval_max_samples = 8_000
        cfg.train.test_eval_every = 0
        cfg.sim.n_clients = 10
        cfg.model.hidden_dims = (24, 12)
        cfg.seeds = (0,)
        seed_everything(0)
        write_synthetic_csvs(cfg.data.root, num_devices=8, rng=np.random.default_rng(0),
                             samples_per_device=2_000)

    cfg.train.rounds = int(args.rounds)
    cfg.train.clients_per_round = 4
    cfg.output_dir = str((tmp_dir or Path(".")) / "results")

    print("=" * 76)
    print("串行 vs 并行 等价性验收")
    print("=" * 76)
    print(f"数据源 : {'真实缓存' if args.real else '合成数据'}")
    print(f"方法   : {args.method} | 轮数: {cfg.train.rounds} | "
          f"N={cfg.sim.n_clients} | 每轮选 {cfg.train.clients_per_round} 台")

    try:
        print("\n[1/3] 串行运行 ...")
        s_rounds, s_params, s_parts, s_ef = _run(cfg, n_workers=0,
                                                 method=args.method, seed=0)
        print(f"      完成，{len(s_rounds)} 轮")

        print(f"[2/3] 并行运行（{args.workers} workers）...")
        p_rounds, p_params, p_parts, p_ef = _run(cfg, n_workers=int(args.workers),
                                                 method=args.method, seed=0)
        print(f"      完成，{len(p_rounds)} 轮")

        print("[3/3] 逐位比对 ...")

        # ---- 1. 每轮指标 ----
        # 「seconds」是墙钟耗时，并行的意义就是让它变小，不参与等价性比对。
        _SKIP = {"seconds"}
        if len(s_rounds) != len(p_rounds):
            problems.append(f"轮数不一致: 串行 {len(s_rounds)} vs 并行 {len(p_rounds)}")
        else:
            for r, (a, b) in enumerate(zip(s_rounds, p_rounds)):
                for key in sorted(set(a) | set(b)):
                    if key in _SKIP:
                        continue
                    va, vb = a.get(key), b.get(key)
                    if isinstance(va, float) and isinstance(vb, float):
                        if not (va == vb or (np.isnan(va) and np.isnan(vb))):
                            problems.append(
                                f"轮 {r+1} 字段 {key} 不同: 串行={va!r} 并行={vb!r}")
                    elif va != vb:
                        problems.append(
                            f"轮 {r+1} 字段 {key} 不同: 串行={va!r} 并行={vb!r}")

        # ---- 2. 模型参数（逐位） ----
        if set(s_params) != set(p_params):
            problems.append(f"参数名不一致: {set(s_params) ^ set(p_params)}")
        else:
            for name in sorted(s_params):
                if not _bitwise_same(np.asarray(s_params[name]),
                                     np.asarray(p_params[name])):
                    a, b = np.asarray(s_params[name]), np.asarray(p_params[name])
                    diff = int((a.view(np.uint32) != b.view(np.uint32)).sum())
                    problems.append(
                        f"参数 {name} 非逐位相同（{diff}/{a.size} 个元素不同，"
                        f"最大绝对差 {float(np.max(np.abs(a - b))):.3e}）")

        # ---- 3. 参与次数与误差反馈 ----
        if not np.array_equal(s_parts, p_parts):
            problems.append(f"参与次数分布不同: 串行={s_parts.tolist()} 并行={p_parts.tolist()}")
        if s_ef <= 0:
            problems.append(f"串行路径误差反馈残差为 0（{s_ef}），配置可能未启用误差反馈")
        if p_ef != s_ef:
            problems.append(
                f"误差反馈残差规模不同: 串行={s_ef} 并行={p_ef}"
                "（并行侧偏小说明部分客户端在 worker 内未累积残差，算法已静默退化）")

    finally:
        if tmp_dir is not None and not args.keep:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print("-" * 76)
    if problems:
        print(f"[失败] 发现 {len(problems)} 处不一致：")
        for p in problems[:25]:
            print("   -", p)
        if len(problems) > 25:
            print(f"   ... 另有 {len(problems) - 25} 处")
        return 1

    print("[通过] 串行与并行结果逐位一致：")
    print(f"       - {cfg.train.rounds} 轮全部指标字段相同")
    print(f"       - 全局模型 {len(s_params)} 个参数张量逐位相同")
    print(f"       - 参与次数分布相同，误差反馈残差规模相同（{s_ef} 字节）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
