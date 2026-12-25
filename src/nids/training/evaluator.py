"""现代入侵检测多维评估引擎（涵盖二分类安全指标、多分类 Macro-F1、延迟吞吐与混淆矩阵）。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


@dataclass
class EvaluationReport:
    """结构化多维评估报告对象。"""

    model_name: str
    dataset_name: str
    num_samples: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    binary_detection_rate: float   # 攻击检出率 (TPR / Recall on Attack vs Benign)
    binary_false_positive_rate: float  # 误报率 (FPR on Benign)
    binary_f1: float
    binary_roc_auc: float
    binary_pr_auc: float
    inference_latency_ms_per_1k: float
    throughput_flows_per_sec: float
    per_class: dict[str, dict[str, float | int]] = field(default_factory=dict)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    active_classes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
            "num_samples": self.num_samples,
            "accuracy": round(self.accuracy, 6),
            "macro_f1": round(self.macro_f1, 6),
            "weighted_f1": round(self.weighted_f1, 6),
            "binary_detection_rate": round(self.binary_detection_rate, 6),
            "binary_false_positive_rate": round(self.binary_false_positive_rate, 6),
            "binary_f1": round(self.binary_f1, 6),
            "binary_roc_auc": round(self.binary_roc_auc, 6),
            "binary_pr_auc": round(self.binary_pr_auc, 6),
            "inference_latency_ms_per_1k": round(self.inference_latency_ms_per_1k, 4),
            "throughput_flows_per_sec": round(self.throughput_flows_per_sec, 2),
            "active_classes": self.active_classes,
            "per_class": self.per_class,
            "confusion_matrix": self.confusion_matrix,
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    model_name: str,
    dataset_name: str,
    elapsed_sec: float,
) -> EvaluationReport:
    """根据真实标签与预测概率计算全套网络安全入侵检测核心评估指标。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(probs, axis=1)

    present_ids = sorted(set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist()))
    active_names = [class_names[i] if i < len(class_names) else f"class_{i}" for i in present_ids]

    acc = float(accuracy_score(y_true, y_pred))
    true_present = sorted(set(np.unique(y_true).tolist()))
    macro_f1 = float(f1_score(y_true, y_pred, labels=true_present, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=true_present, average="weighted", zero_division=0))

    # 安全运维核心指标：攻击 vs 正常（Benign = 0）二分类检出率 (DR) 与误报率 (FPR)
    y_bin_true = (y_true != 0).astype(np.int64)
    y_bin_pred = (y_pred != 0).astype(np.int64)
    attack_score = 1.0 - np.clip(probs[:, 0], 0.0, 1.0)

    tp = int(np.sum((y_bin_true == 1) & (y_bin_pred == 1)))
    fn = int(np.sum((y_bin_true == 1) & (y_bin_pred == 0)))
    fp = int(np.sum((y_bin_true == 0) & (y_bin_pred == 1)))
    tn = int(np.sum((y_bin_true == 0) & (y_bin_pred == 0)))

    dr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    bin_f1 = float(f1_score(y_bin_true, y_bin_pred, zero_division=0))

    if len(np.unique(y_bin_true)) == 2:
        roc_auc = float(roc_auc_score(y_bin_true, attack_score))
        pr_auc = float(average_precision_score(y_bin_true, attack_score))
    else:
        roc_auc = 1.0
        pr_auc = 1.0

    prec, rec, f1s, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=present_ids, average=None, zero_division=0
    )
    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_id in enumerate(present_ids):
        name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        per_class[name] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1s[idx]), 4),
            "support": int(supp[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=present_ids).tolist()
    n = len(y_true)
    safe_sec = max(elapsed_sec, 1e-6)
    latency_per_1k = (safe_sec * 1000.0) * (1000.0 / max(n, 1))
    throughput = n / safe_sec

    return EvaluationReport(
        model_name=model_name,
        dataset_name=dataset_name,
        num_samples=n,
        accuracy=acc,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        binary_detection_rate=float(dr),
        binary_false_positive_rate=float(fpr),
        binary_f1=bin_f1,
        binary_roc_auc=roc_auc,
        binary_pr_auc=pr_auc,
        inference_latency_ms_per_1k=float(latency_per_1k),
        throughput_flows_per_sec=float(throughput),
        per_class=per_class,
        confusion_matrix=cm,
        active_classes=active_names,
    )


def measure_inference_time(fn, *args, **kwargs) -> tuple[Any, float]:
    """高精度计时包装器。"""
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    return res, time.perf_counter() - t0
