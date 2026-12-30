# -*- coding: utf-8 -*-
"""纯 numpy 实现的轻量级多层感知机（检测模型）与 SGD 优化器。

为什么不用 PyTorch
------------------
1. 论文中的检测模型是隐藏层为 ``[64, 32, 16]`` 的轻量 MLP，
   总参数量约 4 KB（float32），前向/反向手写实现完全可控且足够快；
2. 联邦学习实验的瓶颈在「轮数 × 客户端 × 数据量」的模拟循环，
   而非单次矩阵乘法的绝对速度；
3. 只依赖 ``numpy`` 可以让实验环境最小化、结果最可复现
   （浮点运算顺序固定，不受第三方框架版本与非确定性 kernel 影响）。
   对 PowerSGD / 误差反馈这类**逐元素**的压缩算子尤为重要——
   在自动微分框架下，压缩算子极易被优化器内部状态或 fused kernel 干扰。

约定
----
* 参数以 ``OrderedDict`` 保存：``fc0.W`` / ``fc0.b`` / ... / ``fcL.W`` / ``fcL.b``。
* 权重初始化：``W ~ N(0, 2/fan_in)``（He 初始化，配合 ReLU）；
  输出层缩放 ``1/sqrt(fan_in)``（配合 softmax 交叉熵）。
* 损失：softmax 交叉熵（内部做 max 平移保证数值稳定）。
* 正则：L2 权重衰减 ``weight_decay * w``，作用于全部参数（与论文描述一致）。
* Dropout：inverted dropout（训练时缩放），仅训练模式生效、且**只在前向时采样一次**，
  反向复用同一掩码——这是 dropout 正确反传的关键。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import ModelConfig

#: 参数字典类型：名称 -> float32 数组
ParamDict = "OrderedDict[str, np.ndarray]"


# --------------------------------------------------------------------------- #
# 模型结构
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    """网络结构描述：输入维度、隐藏层、类别数、dropout。"""

    input_dim: int
    hidden_dims: Tuple[int, ...]
    num_classes: int
    dropout: float = 0.0
    init_scale: float = 2.0

    @property
    def n_param_groups(self) -> int:
        """参数组数 ``L``（论文压缩模块中的层数）。"""
        return len(self.hidden_dims) + 1

    @classmethod
    def from_config(
        cls,
        cfg: ModelConfig,
        input_dim: int,
        num_classes: int,
    ) -> "ModelSpec":
        """由 :class:`~fedcare.config.ModelConfig` 与数据维度构造结构。"""
        return cls(
            input_dim=int(input_dim),
            hidden_dims=tuple(int(h) for h in cfg.hidden_dims),
            num_classes=int(num_classes),
            dropout=float(cfg.dropout),
            init_scale=float(cfg.init_scale),
        )

    def layer_param_names(self) -> List[List[str]]:
        """按「层」分组返回参数名，供压缩模块做层级预算分配。"""
        return [[f"fc{i}.W", f"fc{i}.b"] for i in range(self.n_param_groups)]

    def param_shapes(self) -> List[Tuple[str, Tuple[int, ...]]]:
        """返回 ``[(参数名, 形状), ...]``，顺序为 ``fc0.W, fc0.b, fc1.W, ...``。"""
        shapes: List[Tuple[str, Tuple[int, ...]]] = []
        prev = self.input_dim
        for i, h in enumerate(self.hidden_dims):
            shapes.append((f"fc{i}.W", (h, prev)))
            shapes.append((f"fc{i}.b", (h,)))
            prev = h
        out = len(self.hidden_dims)
        shapes.append((f"fc{out}.W", (self.num_classes, prev)))
        shapes.append((f"fc{out}.b", (self.num_classes,)))
        return shapes

    def total_params(self) -> int:
        """参数元素总数。"""
        return int(sum(int(np.prod(shape)) for _, shape in self.param_shapes()))

    def macs_per_sample(self) -> int:
        """单样本前向传播的乘加次数（MAC），用于能耗解析模型。"""
        prev = self.input_dim
        macs = 0
        for h in list(self.hidden_dims) + [self.num_classes]:
            macs += prev * h
            prev = h
        return int(macs)


# --------------------------------------------------------------------------- #
# 参数工具
# --------------------------------------------------------------------------- #
def init_params(spec: ModelSpec, rng: np.random.Generator) -> "OrderedDict[str, np.ndarray]":
    """按 He 初始化生成参数。"""
    params: "OrderedDict[str, np.ndarray]" = OrderedDict()
    prev = spec.input_dim
    n_layers = spec.n_param_groups
    for i, h in enumerate(list(spec.hidden_dims) + [spec.num_classes]):
        is_last = i == n_layers - 1
        scale = (1.0 if is_last else spec.init_scale) / max(prev, 1)
        params[f"fc{i}.W"] = (rng.standard_normal((h, prev)) * np.sqrt(scale)).astype(np.float32)
        params[f"fc{i}.b"] = np.zeros((h,), dtype=np.float32)
        prev = h
    return params


def clone_params(params: "OrderedDict[str, np.ndarray]") -> "OrderedDict[str, np.ndarray]":
    """深拷贝参数（用于保存轮初状态以计算模型更新 ``Δw``）。"""
    return OrderedDict((k, v.copy()) for k, v in params.items())


def params_l2_norm(params: "OrderedDict[str, np.ndarray]") -> float:
    """参数整体 L2 范数（用于日志与收敛性监控）。"""
    return float(np.sqrt(sum(float(np.sum(v.astype(np.float64) ** 2)) for v in params.values())))


def params_bytes(params: "OrderedDict[str, np.ndarray]") -> int:
    """参数字节数（float32 口径，即 FedAvg 单客户端上行模型更新大小）。"""
    return int(sum(v.size * 4 for v in params.values()))


def params_numel(params: "OrderedDict[str, np.ndarray]") -> int:
    """参数元素总数。"""
    return int(sum(v.size for v in params.values()))


def param_dict_delta(
    after: "OrderedDict[str, np.ndarray]",
    before: "OrderedDict[str, np.ndarray]",
) -> "OrderedDict[str, np.ndarray]":
    """计算模型更新 ``Δw = after - before``（float32）。"""
    if set(after) != set(before):
        raise ValueError("两个参数字典的键不一致")
    return OrderedDict((k, (after[k] - before[k]).astype(np.float32, copy=False)) for k in after)


def zeros_like_params(
    reference: "OrderedDict[str, np.ndarray]",
) -> "OrderedDict[str, np.ndarray]":
    """构造与 ``reference`` 同结构的全零参数字典。"""
    return OrderedDict((k, np.zeros_like(v)) for k, v in reference.items())


# --------------------------------------------------------------------------- #
# 前向 / 反向
# --------------------------------------------------------------------------- #
class MLP:
    """轻量 MLP 的显式前向/反向实现。

    该类无内部状态（参数由外部传入），因此同一实例可同时用于
    「全局模型」与「客户端本地模型」，也便于压缩/聚合模块直接操作参数字典。
    """

    def __init__(self, spec: ModelSpec):
        self.spec = spec

    # ---------------- 前向 ---------------- #
    def forward(
        self,
        params: "OrderedDict[str, np.ndarray]",
        X: np.ndarray,
        *,
        training: bool = False,
        rng: Optional[np.random.Generator] = None,
        cache: Optional[Dict[str, object]] = None,
    ) -> np.ndarray:
        """前向传播，返回 logits（形状 ``(batch, num_classes)``）。

        Parameters
        ----------
        training:
            是否处于训练模式（决定是否施加 dropout）。
        rng:
            dropout 随机源；``training=True`` 且 ``dropout>0`` 时必填。
        cache:
            若提供，则写入 ``activations`` 与 ``masks`` 供反向传播复用。
        """
        h = np.asarray(X, dtype=np.float32)
        if h.ndim == 1:
            h = h[None, :]
        activations: List[np.ndarray] = []
        masks: List[Optional[np.ndarray]] = []
        n_layers = self.spec.n_param_groups
        use_dropout = bool(training and self.spec.dropout > 0.0)
        if use_dropout and rng is None:
            raise ValueError("training=True 且 dropout>0 时必须提供 rng")

        for i in range(n_layers):
            activations.append(h)
            z = h @ params[f"fc{i}.W"].T + params[f"fc{i}.b"]
            if i == n_layers - 1:
                h = z
                masks.append(None)
            else:
                a = np.maximum(z, 0.0)
                if use_dropout:
                    keep = 1.0 - self.spec.dropout
                    mask = (rng.random(a.shape) < keep).astype(np.float32) / np.float32(keep)
                    a = a * mask
                    masks.append(mask)
                else:
                    masks.append(None)
                h = a

        if cache is not None:
            cache["activations"] = activations
            cache["masks"] = masks
        return np.ascontiguousarray(h, dtype=np.float32)

    # ---------------- 反向 ---------------- #
    def backward(
        self,
        params: "OrderedDict[str, np.ndarray]",
        cache: Dict[str, object],
        dlogits: np.ndarray,
    ) -> "OrderedDict[str, np.ndarray]":
        """由输出层梯度反传，返回与 ``params`` 同结构的梯度字典。

        Parameters
        ----------
        dlogits:
            softmax+交叉熵对 logits 的梯度，形状 ``(batch, C)``。

        数学形式（第 ``i`` 层）::

            dW_i = d_i^T @ a_i                       # (out, in)
            db_i = sum_batch(d_i)                    # (out,)
            d_{i-1} = (d_i @ W_i) * mask_{i-1} * 1[a_{i-1} > 0]
        """
        if "activations" not in cache or "masks" not in cache:
            raise KeyError("backward 需要由 forward(cache=...) 填充的 activations/masks")
        grads: "OrderedDict[str, np.ndarray]" = OrderedDict()
        masks: List[Optional[np.ndarray]] = cache["masks"]  # type: ignore[assignment]
        activations: List[np.ndarray] = cache["activations"]  # type: ignore[assignment]
        d = np.asarray(dlogits, dtype=np.float32)

        for i in reversed(range(self.spec.n_param_groups)):
            a_in = activations[i]
            grads[f"fc{i}.W"] = np.ascontiguousarray(d.T @ a_in, dtype=np.float32)
            grads[f"fc{i}.b"] = np.ascontiguousarray(d.sum(axis=0), dtype=np.float32)
            if i > 0:
                d = d @ params[f"fc{i}.W"]
                mask = masks[i - 1]
                if mask is not None:
                    d = d * mask
                # ReLU 反传：上一层输出 <= 0 处梯度置零
                d = d * (activations[i] > 0).astype(np.float32)
        return grads

    # ---------------- 组合接口 ---------------- #
    def loss_and_grads(
        self,
        params: "OrderedDict[str, np.ndarray]",
        X: np.ndarray,
        y: np.ndarray,
        *,
        weight_decay: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        prox_anchor: Optional["OrderedDict[str, np.ndarray]"] = None,
        prox_mu: float = 0.0,
        cache: Optional[Dict[str, object]] = None,
    ) -> Tuple[float, "OrderedDict[str, np.ndarray]"]:
        """一次前向 + 反向，返回 ``(平均损失, 平均梯度)``。

        Parameters
        ----------
        weight_decay:
            L2 权重衰减系数（梯度中加 ``wd * w``）。
        prox_anchor:
            FedProx 的近端锚点（该轮开始时的全局模型）；
            提供时梯度追加 ``μ * (w - w0)``。
        prox_mu:
            FedProx 系数 ``μ``。
        """
        buf: Dict[str, object] = {}
        logits = self.forward(params, X, training=True, rng=rng, cache=buf)
        loss, dlogits = softmax_cross_entropy(logits, y)
        grads = self.backward(params, buf, dlogits)

        if weight_decay:
            wd = np.float32(weight_decay)
            for k in grads:
                grads[k] = np.ascontiguousarray(grads[k] + wd * params[k], dtype=np.float32)
        if prox_anchor is not None and prox_mu:
            mu = np.float32(prox_mu)
            for k in grads:
                grads[k] = np.ascontiguousarray(
                    grads[k] + mu * (params[k] - prox_anchor[k]), dtype=np.float32
                )
        if cache is not None:
            cache.update(buf)
        return loss, grads

    # ---------------- 推理 ---------------- #
    def predict_logits(
        self,
        params: "OrderedDict[str, np.ndarray]",
        X: np.ndarray,
        *,
        batch_size: int = 8192,
    ) -> np.ndarray:
        """分批推理，返回 logits（避免一次性构造巨大中间矩阵）。"""
        n = int(X.shape[0])
        out: Optional[np.ndarray] = None
        for start in range(0, n, max(1, int(batch_size))):
            chunk = np.asarray(X[start:start + batch_size], dtype=np.float32)
            logits = self.forward(params, chunk, training=False)
            if out is None:
                out = np.empty((n, logits.shape[1]), dtype=np.float32)
            out[start:start + logits.shape[0]] = logits
        if out is None:
            out = np.zeros((0, self.spec.num_classes), dtype=np.float32)
        return out

    def predict(
        self,
        params: "OrderedDict[str, np.ndarray]",
        X: np.ndarray,
        *,
        batch_size: int = 8192,
    ) -> np.ndarray:
        """分批推理，返回预测类别（``argmax``）。"""
        logits = self.predict_logits(params, X, batch_size=batch_size)
        if logits.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        return np.argmax(logits, axis=1).astype(np.int64)

    def predict_proba(
        self,
        params: "OrderedDict[str, np.ndarray]",
        X: np.ndarray,
        *,
        batch_size: int = 8192,
    ) -> np.ndarray:
        """分批推理，返回 softmax 概率。"""
        return softmax(self.predict_logits(params, X, batch_size=batch_size))

    def evaluate_loss(
        self,
        params: "OrderedDict[str, np.ndarray]",
        X: np.ndarray,
        y: np.ndarray,
        *,
        batch_size: int = 8192,
    ) -> float:
        """在给定数据上计算平均交叉熵损失（不含正则项）。"""
        n = int(X.shape[0])
        if n == 0:
            return float("nan")
        total = 0.0
        for start in range(0, n, max(1, int(batch_size))):
            logits = self.forward(params, X[start:start + batch_size], training=False)
            loss, _ = softmax_cross_entropy(logits, y[start:start + batch_size])
            total += loss * (logits.shape[0])
        return float(total / n)


# --------------------------------------------------------------------------- #
# softmax / 交叉熵
# --------------------------------------------------------------------------- #
def softmax(logits: np.ndarray) -> np.ndarray:
    """数值稳定的 softmax（按最后一维，float64 内部计算）。"""
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    np.exp(z, out=z)
    z /= np.sum(z, axis=-1, keepdims=True)
    return z.astype(np.float32, copy=False)


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """softmax + 交叉熵，返回 ``(平均损失, 对 logits 的平均梯度)``。

    梯度为 ``(p - onehot(y)) / batch``，即已按 batch 平均，
    与 :class:`SGD` 的「使用平均梯度」约定一致。
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if z.shape[0] != y.shape[0]:
        raise ValueError(f"logits 与标签数量不一致: {z.shape[0]} vs {y.shape[0]}")
    n = z.shape[0]
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)

    eps = 1e-12
    true_prob = probs[np.arange(n), y]
    loss = float(-np.mean(np.log(np.clip(true_prob, eps, 1.0))))

    probs[np.arange(n), y] -= 1.0
    return loss, np.ascontiguousarray(probs / n, dtype=np.float32)


# --------------------------------------------------------------------------- #
# 优化器
# --------------------------------------------------------------------------- #
class SGD:
    """带动量与权重衰减的 SGD。

    ``v <- momentum * v + g``；``w <- w - lr * v``。
    ``nesterov=True`` 时使用 Nesterov 加速形式，默认关闭以严格对齐论文
    「SGD with momentum 0.9」的描述。
    """

    def __init__(self, lr: float, *, momentum: float = 0.0, nesterov: bool = False) -> None:
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self._velocity: Dict[str, np.ndarray] = {}

    def step(
        self,
        params: "OrderedDict[str, np.ndarray]",
        grads: "OrderedDict[str, np.ndarray]",
        *,
        lr: Optional[float] = None,
    ) -> None:
        """就地更新参数（学习率可逐轮覆盖）。"""
        lr_eff = np.float32(self.lr if lr is None else lr)
        for k, g in grads.items():
            if self.momentum > 0.0:
                v = self._velocity.get(k)
                if v is None:
                    v = np.zeros_like(g)
                v = self.momentum * v + g
                self._velocity[k] = v
                direction = (g + self.momentum * v) if self.nesterov else v
            else:
                direction = g
            params[k] = (params[k] - lr_eff * direction).astype(np.float32, copy=False)

    def state_dict(self) -> Dict[str, np.ndarray]:
        """导出动量缓存（若希望跨轮保持客户端动量，可自行存取）。"""
        return {k: v.copy() for k, v in self._velocity.items()}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        """载入动量缓存。"""
        self._velocity = {k: np.asarray(v).copy() for k, v in state.items()}


# --------------------------------------------------------------------------- #
# Mini-batch 迭代
# --------------------------------------------------------------------------- #
def iterate_minibatches(
    n_samples: int,
    batch_size: int,
    rng: np.random.Generator,
    *,
    drop_last: bool = False,
) -> List[np.ndarray]:
    """返回一个 epoch 的 mini-batch 索引列表（先整体打乱，再切分）。"""
    n_samples = int(n_samples)
    perm = rng.permutation(n_samples)
    bs = max(1, int(batch_size))
    n_batches = n_samples // bs if drop_last else int(np.ceil(n_samples / bs))
    batches: List[np.ndarray] = []
    for b in range(n_batches):
        idx = perm[b * bs:(b + 1) * bs]
        if idx.size:
            batches.append(idx)
    return batches


# --------------------------------------------------------------------------- #
# 学习率调度
# --------------------------------------------------------------------------- #
def lr_schedule(
    round_idx: int,
    *,
    base_lr: float,
    warmup_rounds: int,
    cosine_end_round: int,
    min_lr: float,
    total_rounds: Optional[int] = None,
) -> float:
    """论文表 1 的学习率调度：线性预热 + 余弦衰减。

    * ``round < warmup_rounds``：``η = η0 * (round + 1) / warmup_rounds``
      （加 1 保证第 0 轮非零，避免空转）；
    * ``warmup <= round <= cosine_end_round``：从 ``η0`` 余弦衰减到 ``min_lr``；
    * ``round > cosine_end_round``：保持 ``min_lr``。
    """
    r = int(round_idx)
    warm = max(0, int(warmup_rounds))
    end = int(cosine_end_round)
    if total_rounds is not None:
        end = min(end, int(total_rounds))
    if warm > 0 and r < warm:
        return float(base_lr) * float(r + 1) / float(warm)
    if r >= end:
        return float(min_lr)
    span = max(1, end - warm)
    progress = min(1.0, max(0.0, (r - warm) / span))
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return float(min_lr + (base_lr - min_lr) * cosine)
