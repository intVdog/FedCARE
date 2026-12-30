# -*- coding: utf-8 -*-
"""客户端级并行：把「本地训练 + 压缩」分摊到多个常驻进程。

为什么需要这个模块
------------------
一轮联邦训练里 **93% 以上的时间**花在 ``for cid in selected_ids`` 这个串行循环上，
而各客户端的本地训练彼此独立、天然可并行。但**不能简单地套一个进程池**：
:func:`~fedcare.federated.client.client_round` 会改写三类**跨轮持久状态**——

1. ``state.compressor._error``：误差反馈的累积残差（``compression.py``）。
   它决定 FedCARE 压缩是否真的带误差反馈。若任务被动态派发到不同进程，
   残差就会丢失，算法**静默退化**为 ``no_error_feedback`` 消融版；
2. ``state.participations``：公平性调度（``selection.fairness_boost``）要读它；
3. ``state.cumulative_energy_j`` / ``last_round`` / ``local_loss``：记账。

因此本模块采用**客户端固定绑定**：每个 worker 进程永久持有一组 ``ClientState``，
跨轮状态始终留在同一进程内，不搬运、不丢失。

一致性保证
----------
* **聚合顺序**：:meth:`ClientWorkerPool.run_round` 按 ``selected_ids`` 原顺序
  重排返回的更新，因此服务器端求和顺序与串行版完全一致（浮点加法不满足
  结合律，顺序必须固定）。
* **随机数**：``client_round`` 内部用
  ``child_seed(base_seed, "client", cid, round_idx)`` 派生种子，只依赖
  客户端编号与轮次，与执行顺序无关。
* **状态写回**：worker 把被改写的标量随更新一起回传，服务器写回自己的
  ``self.states``，使服务器端视图与串行版逐字段相同。

因此并行结果应与串行版**逐位一致**；这一点由
:mod:`tests.test_parallel_equivalence` 做回归验证。
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CompressionConfig, EnergyConfig, ExperimentConfig, TrainConfig
from ..models.mlp import MLP, ModelSpec, ParamDict
from ..utils.common import get_logger
from .client import ClientState, ClientUpdate, client_round
from .energy import EnergyAccountant

logger = get_logger(__name__)

#: worker 回传的状态变更字段（服务器据此写回自留副本）。
_STATE_FIELDS = ("participations", "last_round", "local_loss", "cumulative_energy_j")


@dataclass
class _WorkerPayload:
    """建立 worker 时一次性传入的静态上下文（之后不再重传）。"""

    states: List[ClientState]
    model: MLP
    model_spec: ModelSpec
    train_cfg: TrainConfig
    compression_cfg: CompressionConfig
    energy_cfg: EnergyConfig
    sim_cfg: Any
    base_seed: int
    cycles: float
    use_prox: bool
    local_epochs: int


def _worker_main(conn, payload: _WorkerPayload) -> None:
    """worker 主循环：只处理自己名下的客户端。"""
    import traceback

    try:
        by_id: Dict[int, ClientState] = {s.client_id: s for s in payload.states}
        accountant = EnergyAccountant(payload.energy_cfg, payload.sim_cfg, cycles=payload.cycles)
        # 必须在首次 local_energy 之前 begin_round：计算能耗 ∝ local_epochs，
        # 漏掉这一步会让 E_comp 少算 (local_epochs - 1)/local_epochs（3 epoch 时差 3 倍）。
        accountant.begin_round(local_epochs=int(payload.local_epochs))

        while True:
            msg = conn.recv()
            if msg is None:                     # 关闭信号
                break
            # 消息元组可能带有第 6 项 label_flip（对抗实验）；缺省为 None，
            # 以保持与旧调用方（以及串行路径）的完全兼容。
            label_flip = None
            if len(msg) >= 6:
                round_idx, client_ids, global_params, downlink_bytes, batteries, label_flip = msg[:6]
            else:
                round_idx, client_ids, global_params, downlink_bytes, batteries = msg
            # 服务器每轮会扣减电量，而 worker 手里是建池那一刻的副本：必须同步，
            # 否则 compression.use_energy_adaptation=True 时并行与串行不一致。
            for cid, battery_j in (batteries or {}).items():
                st = by_id.get(int(cid))
                if st is not None:
                    st.profile.battery_j = float(battery_j)

            updates: List[ClientUpdate] = []
            patches: Dict[int, Dict[str, float]] = {}
            for cid in client_ids:
                state = by_id[int(cid)]
                upd = client_round(
                    state=state,
                    model=payload.model,
                    global_params=global_params,
                    model_spec=payload.model_spec,
                    round_idx=int(round_idx),
                    local_epochs=int(payload.local_epochs),
                    train_cfg=payload.train_cfg,
                    compression_cfg=payload.compression_cfg,
                    energy_cfg=payload.energy_cfg,
                    sim_cfg=payload.sim_cfg,
                    energy_accountant=accountant,
                    base_seed=int(payload.base_seed),
                    downlink_bytes=int(downlink_bytes),
                    use_prox=bool(payload.use_prox),
                    label_flip=label_flip,
                )
                updates.append(upd)
                patches[int(cid)] = {
                    "participations": int(state.participations),
                    "last_round": int(state.last_round),
                    "local_loss": float(state.local_loss),
                    "cumulative_energy_j": float(state.cumulative_energy_j),
                }
            # 诊断：本 worker 名下**全部**客户端（不止本轮选中的）的误差反馈
            # 残差总量，口径对齐串行路径的 sum(state.compressor.state_bytes())。
            total_ef = int(sum(s.compressor.state_bytes() for s in by_id.values()))
            conn.send((updates, patches, total_ef))
    except Exception:                            # noqa: BLE001 - 必须回传，否则主进程会死等
        conn.send(("__error__", traceback.format_exc()))
    finally:
        try:
            conn.close()
        except Exception:                        # pragma: no cover
            pass


class ClientWorkerPool:
    """客户端固定绑定的常驻进程池。

    Parameters
    ----------
    states:
        全部客户端状态（与服务器 ``self.states`` 是**不同的对象**，
        服务器保留自留副本用于选择与记账）。
    n_workers:
        worker 进程数。``<=0`` 表示用 ``min(cpu, len(states))``。
    """

    def __init__(
        self,
        *,
        states: Sequence[ClientState],
        model: MLP,
        model_spec: ModelSpec,
        cfg: ExperimentConfig,
        seed: int,
        cycles: float,
        use_prox: bool = False,
        n_workers: int = 0,
    ) -> None:
        n = int(n_workers) if int(n_workers) > 0 else (os.cpu_count() or 1)
        n = max(1, min(n, len(states)))
        self.n_workers = n
        #: 最近一轮 worker 侧误差反馈残差总字节数（等价性验收用）。
        self.last_error_feedback_bytes = 0

        # 轮转分配：worker i 负责 states[i::n]
        groups: List[List[ClientState]] = [[] for _ in range(n)]
        for i, st in enumerate(states):
            groups[i % n].append(st)
        self._groups: List[List[int]] = [[s.client_id for s in g] for g in groups]

        ctx = mp.get_context("spawn")
        self._procs: List[Any] = []
        self._conns: List[Any] = []
        for group in groups:
            parent, child = ctx.Pipe()
            payload = _WorkerPayload(
                states=group, model=model, model_spec=model_spec,
                train_cfg=cfg.train, compression_cfg=cfg.compression,
                energy_cfg=cfg.energy, sim_cfg=cfg.sim,
                base_seed=int(seed), cycles=float(cycles),
                use_prox=bool(use_prox), local_epochs=int(cfg.train.local_epochs),
            )
            proc = ctx.Process(target=_worker_main, args=(child, payload), daemon=True)
            proc.start()
            child.close()
            self._procs.append(proc)
            self._conns.append(parent)
        logger.info(
            "客户端并行已启用：%d 个 worker 进程，绑定 %d 台设备",
            n, len(states),
        )

    # ------------------------------------------------------------------ #
    def run_round(
        self,
        *,
        round_idx: int,
        selected_ids: Sequence[int],
        global_params: ParamDict,
        downlink_bytes: int,
        batteries: Optional[Dict[int, float]] = None,
        label_flip: Optional[Sequence[int]] = None,
    ) -> Tuple[List[ClientUpdate], Dict[int, Dict[str, float]]]:
        """并行执行本轮全部被选客户端的本地训练 + 压缩。

        Parameters
        ----------
        label_flip:
            可选的 ``(target, flip_to, fraction)``，转交给 ``client_round``。
            只有恶意客户端会真正翻转标签，串行与并行路径因此保持一致。

        Returns
        -------
        (updates, patches)
            ``updates`` 已按 ``selected_ids`` 原顺序排列（保证聚合顺序一致）；
            ``patches`` 为各客户端被改写的跨轮状态，供服务器写回自留副本。
        """
        selected = [int(c) for c in selected_ids]
        chosen = set(selected)
        per_worker = [[cid for cid in g if cid in chosen] for g in self._groups]

        flip = tuple(label_flip) if label_flip is not None else None
        for conn, cids in zip(self._conns, per_worker):
            conn.send(
                (int(round_idx), cids, global_params, int(downlink_bytes), batteries, flip)
            )

        updates: List[ClientUpdate] = []
        patches: Dict[int, Dict[str, float]] = {}
        ef_total = 0
        for conn in self._conns:
            got = conn.recv()
            # worker 异常时回传 ("__error__", traceback)，必须优先识别，
            # 否则会被当成正常结果解包。
            if isinstance(got, tuple) and got and got[0] == "__error__":
                self.close()
                raise RuntimeError("并行 worker 执行失败：\n" + str(got[1]))
            part_updates, part_patches, part_ef = got
            updates.extend(part_updates)
            patches.update(part_patches)
            ef_total += int(part_ef)

        # 关键：恢复 selected_ids 顺序，使服务器端聚合顺序与串行版完全一致
        by_cid = {int(u.client_id): u for u in updates}
        missing = [c for c in selected if c not in by_cid]
        if missing:
            self.close()
            raise RuntimeError(f"并行 worker 未返回以下客户端的结果: {missing}")
        # worker 侧误差反馈残差总量（诊断用；串行路径对应
        # sum(s.compressor.state_bytes() for s in server.states)）
        self.last_error_feedback_bytes = int(ef_total)
        return [by_cid[c] for c in selected], patches

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """关闭全部 worker（幂等）。"""
        for conn in self._conns:
            try:
                conn.send(None)
            except Exception:                    # pragma: no cover
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():                  # pragma: no cover
                proc.terminate()
        for conn in self._conns:
            try:
                conn.close()
            except Exception:                    # pragma: no cover
                pass
        self._conns.clear()
        self._procs.clear()

    def __enter__(self) -> "ClientWorkerPool":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def apply_state_patches(
    states: Sequence[ClientState],
    patches: Dict[int, Dict[str, float]],
) -> None:
    """把 worker 回传的跨轮状态写回服务器自留副本。

    与串行版逐字段等价：串行时这些字段由 :func:`client_round` 就地修改，
    并行时改在 worker 内发生，必须显式回写。
    """
    by_id = {int(s.client_id): s for s in states}
    for cid, patch in patches.items():
        state = by_id.get(int(cid))
        if state is None:                        # pragma: no cover
            continue
        for field in _STATE_FIELDS:
            if field in patch:
                setattr(state, field, patch[field])
