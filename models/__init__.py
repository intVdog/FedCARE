# -*- coding: utf-8 -*-
"""检测模型子包（纯 numpy 实现）。"""

from __future__ import annotations

from .mlp import (  # noqa: F401
    MLP,
    SGD,
    ModelSpec,
    clone_params,
    init_params,
    iterate_minibatches,
    lr_schedule,
    param_dict_delta,
    params_bytes,
    params_l2_norm,
    params_numel,
    softmax,
    softmax_cross_entropy,
    zeros_like_params,
)

__all__ = [
    "MLP",
    "SGD",
    "ModelSpec",
    "clone_params",
    "init_params",
    "iterate_minibatches",
    "lr_schedule",
    "param_dict_delta",
    "params_bytes",
    "params_l2_norm",
    "params_numel",
    "softmax",
    "softmax_cross_entropy",
    "zeros_like_params",
]
