"""Split Conformal Prediction 分布无关零日安全拒识护栏 (v2.0)。

数学保证：
  在独立可交换校准集 {(x_i, y_i)}_{i=1}^n 上计算非一致性分 s_i = 1 - p(y_i | x_i)，
  取有限样本分位数 q_hat = Quantile(s, ceil((n+1)*(1-alpha))/n)。
  对任意新流 x，保形预测集 C(x) = {k : 1 - p(k | x) <= q_hat} 满足：
    P(Y_true in C(x)) >= 1 - alpha （无需假设数据服从高斯或特定分布！）。

安全实战价值：
  - 当 C(x) 为空集（没有任何已知类别满足保形置信边界）或预测集同时跨正常与攻击且
    Deep-DFC 几何异常分越界时，果断触发 `ZeroDay_Abstain` 安全拒识；
  - 彻底消灭传统闭集 Softmax 在未知 0-day 攻击上盲目输出“99% 置信 Benign”的致命盲区。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ConformalDecision:
    """单批流量的保形预测与零日安全拒识输出。"""

    prediction_sets: list[list[int]]
    set_sizes: np.ndarray           # |C(x)| (B,)
    nonconformity_scores: np.ndarray  # 1 - max_k p(k|x) (B,)
    is_abstained: np.ndarray        # 是否触发 ZeroDay_Abstain (B,) bool
    is_ambiguous: np.ndarray        # |C(x)| > 1 存在多类模糊交界 (B,) bool


class SplitConformalGuardrail:
    """支持全局与按类 (Mondrian) 有限样本保形校准的零日安全拒识护栏。"""

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = float(alpha)
        self.q_hat: float = 0.95
        self.class_q_hat: dict[int, float] = {}
        self.geo_ood_q_hat: float = 3.0
        self.num_calibration_samples: int = 0
        self.fitted: bool = False

    @staticmethod
    def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 1.0 - alpha
        level = min(math.ceil((n + 1) * (1.0 - alpha)) / float(n), 1.0)
        return float(np.quantile(scores, level, method="higher"))

    def fit(
        self,
        probs_cal: np.ndarray,
        y_cal: np.ndarray,
        ood_scores_cal: np.ndarray | None = None,
    ) -> SplitConformalGuardrail:
        """在独立验证/校准集上完成分布无关有限样本保形分位数校准。"""
        probs = np.asarray(probs_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.int64)
        n = len(y)
        if n == 0:
            return self

        row_idx = np.arange(n)
        true_probs = np.clip(probs[row_idx, y], 0.0, 1.0)
        nonconf = 1.0 - true_probs

        self.q_hat = self._finite_sample_quantile(nonconf, self.alpha)
        self.class_q_hat = {}
        for cls_id in np.unique(y):
            mask = y == cls_id
            if int(mask.sum()) >= 20:
                self.class_q_hat[int(cls_id)] = self._finite_sample_quantile(
                    nonconf[mask], self.alpha
                )

        if ood_scores_cal is not None and len(ood_scores_cal) == n:
            benign_mask = y == 0
            ref = ood_scores_cal[benign_mask] if np.any(benign_mask) else ood_scores_cal
            # 对几何 OOD 采用更严苛的尾部 alpha/2，防止日常正常波动产生过多误拒识
            self.geo_ood_q_hat = self._finite_sample_quantile(
                np.asarray(ref, dtype=np.float64), max(self.alpha * 0.2, 0.005)
            )

        self.num_calibration_samples = n
        self.fitted = True
        return self

    def evaluate(
        self,
        probs: np.ndarray,
        ood_scores: np.ndarray | None = None,
    ) -> ConformalDecision:
        """对一批概率预测执行保形集合构造与零日安全拒识判定。"""
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        n, k = p.shape

        nonconf_matrix = 1.0 - np.clip(p, 0.0, 1.0)
        min_nonconf = np.min(nonconf_matrix, axis=1).astype(np.float32)

        # 每类采用自身 Mondrian 阈值与全局阈值的保守折中，既防稀缺类过严又防正常类过松
        thresholds = np.array(
            [
                min(self.class_q_hat.get(c, self.q_hat), max(self.q_hat, 0.995))
                for c in range(k)
            ],
            dtype=np.float64,
        )

        in_set = nonconf_matrix <= thresholds[None, :]
        pred_sets: list[list[int]] = []
        set_sizes = np.zeros(n, dtype=np.int64)
        is_abstained = np.zeros(n, dtype=bool)
        is_ambiguous = np.zeros(n, dtype=bool)

        for i in range(n):
            members = np.flatnonzero(in_set[i]).tolist()
            pred_sets.append(members)
            sz = len(members)
            set_sizes[i] = sz
            is_ambiguous[i] = sz > 1
            # 触发安全拒识的两种严谨条件：
            # 1) 预测集为空（所有已知类均被保形统计拒绝 -> 强分布外未知流）；
            # 2) 几何 OOD 越界且模型对 Benign 并非绝对确信（防止 0-day 落入 Benign 盲区）。
            empty_set = sz == 0
            geo_breach = (
                ood_scores is not None
                and float(ood_scores[i]) > self.geo_ood_q_hat
                and (0 in members and float(p[i, 0]) < 0.96)
            )
            is_abstained[i] = bool(empty_set or geo_breach)

        return ConformalDecision(
            prediction_sets=pred_sets,
            set_sizes=set_sizes,
            nonconformity_scores=min_nonconf,
            is_abstained=is_abstained,
            is_ambiguous=is_ambiguous,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        if out.is_dir():
            out = out / "conformal.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "alpha": self.alpha,
            "q_hat": self.q_hat,
            "class_q_hat": {str(k): v for k, v in self.class_q_hat.items()},
            "geo_ood_q_hat": self.geo_ood_q_hat,
            "num_calibration_samples": self.num_calibration_samples,
            "fitted": self.fitted,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> SplitConformalGuardrail:
        src = Path(path)
        if src.is_dir():
            src = src / "conformal.json"
        payload = json.loads(src.read_text(encoding="utf-8"))
        guard = cls(alpha=float(payload.get("alpha", 0.05)))
        guard.q_hat = float(payload.get("q_hat", 0.95))
        guard.class_q_hat = {int(k): float(v) for k, v in payload.get("class_q_hat", {}).items()}
        guard.geo_ood_q_hat = float(payload.get("geo_ood_q_hat", 3.0))
        guard.num_calibration_samples = int(payload.get("num_calibration_samples", 0))
        guard.fitted = bool(payload.get("fitted", True))
        return guard
