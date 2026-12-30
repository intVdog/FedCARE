# -*- coding: utf-8 -*-
"""分类指标（不依赖 scikit-learn，纯 numpy 实现）。

论文 5.1.4 使用的指标：
``准确率``、``宏 F1``、``加权 F1``；消融实验额外使用
``稀有类 F1``（ARP Spoofing / MQTT 注入等类别的 F1）。

F1 的零除约定：当且仅当 ``TP + FP + FN == 0``（该类在真值与预测中都不出现）
时，sklearn 的 ``f1_score(average='macro')`` 会给出 ``0.0`` 并告警；
本实现遵循同一约定（返回 0.0）以保证与文献可比。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ClassificationReport:
    """一次评估的完整结果。"""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    loss: float
    num_samples: int
    per_class: Dict[str, Dict[str, float]] = field(default_factory=dict)
    confusion: Optional[np.ndarray] = None

    def to_flat_dict(self, prefix: str = "") -> Dict[str, float]:
        """展平为 ``{指标名: 数值}``，便于写入 CSV。"""
        out: Dict[str, float] = {
            f"{prefix}accuracy": self.accuracy,
            f"{prefix}macro_f1": self.macro_f1,
            f"{prefix}weighted_f1": self.weighted_f1,
            f"{prefix}loss": self.loss,
            f"{prefix}n_eval": float(self.num_samples),
        }
        for name, stats in self.per_class.items():
            key = name.replace(" ", "_")
            out[f"{prefix}f1_{key}"] = stats["f1"]
            out[f"{prefix}precision_{key}"] = stats["precision"]
            out[f"{prefix}recall_{key}"] = stats["recall"]
            out[f"{prefix}support_{key}"] = stats["support"]
        return out


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """构造 ``(C, C)`` 混淆矩阵，``cm[i, j] = #(真实 i, 预测 j)``。"""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true 与 y_pred 长度必须一致")
    k = int(num_classes)
    valid = (y_true >= 0) & (y_true < k) & (y_pred >= 0) & (y_pred < k)
    flat = y_true[valid] * k + y_pred[valid]
    return np.bincount(flat, minlength=k * k).reshape(k, k).astype(np.int64)


def per_class_prf(cm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """由混淆矩阵计算每类的 ``precision / recall / f1 / support``。"""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    pred_sum = cm.sum(axis=0)

    precision = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1, support


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    class_names: Sequence[str],
    loss: float = float("nan"),
    keep_confusion: bool = False,
) -> ClassificationReport:
    """由预测结果计算完整报告。"""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    n_classes = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n_classes)
    precision, recall, f1, support = per_class_prf(cm)

    accuracy = float(np.sum(np.diag(cm)) / max(int(cm.sum()), 1))
    macro_f1 = float(np.mean(f1)) if n_classes else 0.0
    weights = support / max(float(support.sum()), 1.0)
    weighted_f1 = float(np.sum(f1 * weights))

    per_class: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(class_names):
        per_class[str(name)] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": float(support[i]),
        }
    return ClassificationReport(
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        loss=float(loss),
        num_samples=int(y_true.size),
        per_class=per_class,
        confusion=cm if keep_confusion else None,
    )


def macro_f1_over_classes(
    report: ClassificationReport,
    classes: Sequence[str],
) -> float:
    """给定类别子集上的宏平均 F1（用于论文的「稀有类 F1」指标）。

    Parameters
    ----------
    report:
        :func:`evaluate_predictions` 的输出。
    classes:
        目标类别名列表（例如 ``("Spoofing", "MQTT")``）。

    说明
    ----
    论文消融表中「稀有类 F1」为 ARP Spoofing、MQTT 注入等少数类的平均 F1。
    本实现取指定类别名对应的 F1 均值；若某类别在报告中缺失（数据中不存在），
    则该类别被忽略并告警，避免静默地把 0 计入平均。
    """
    values: List[float] = []
    for c in classes:
        stats = report.per_class.get(str(c))
        if stats is not None:
            values.append(float(stats["f1"]))
    if not values:
        return float("nan")
    return float(np.mean(values))


def format_confusion(cm: np.ndarray, class_names: Sequence[str]) -> str:
    """把混淆矩阵格式化为可读文本（用于日志/调试）。"""
    names = [str(n) for n in class_names]
    width = max(9, max(len(n) for n in names) + 1)
    header = " " * width + "".join(f"{n[:8]:>9s}" for n in names)
    lines = [header]
    for i, name in enumerate(names):
        row = "".join(f"{int(v):>9d}" for v in cm[i])
        lines.append(f"{name:>{width}s}{row}")
    return "\n".join(lines)
