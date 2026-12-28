"""Split Conformal Prediction 分布无关不确定样本拒识模块 (v2.0)。

数学构造（标准 Split Conformal）：
  在全程未参与训练、早停与融合的独立校准集 {(x_i, y_i)}_{i=1}^n 上计算非一致性分
  s_i = 1 - p(y_i | x_i)，取有限样本分位数：
    q_hat = Quantile(s, ceil((n + 1) * (1 - alpha)) / n, method="higher")
  对新流 x 构造预测集 C(x) = {k : 1 - p(k | x) <= q_hat}。
  当测试流与校准流满足可交换性 (exchangeability / i.i.d.) 时，覆盖率满足
  P(Y_true in C(x)) >= 1 - alpha；存在真实分布漂移时覆盖率会相应下降。

模式说明：
  - mode="global"（默认）：使用纯全局分位数 q_hat，不混用部分类别阈值，也不做人工 0.995 截断；
  - mode="mondrian"：使用完整逐类分位数 class_q_hat[c]（仅当某类在校准集无样本时回退全局 q_hat）。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


@dataclass
class ConformalDecision:
    """单批流量的保形集合构造与拒识判定输出（严格区分集合覆盖与 OOD 触发）。"""

    prediction_sets: list[list[int]]
    set_sizes: np.ndarray               # |C(x)| (B,)
    nonconformity_scores: np.ndarray    # 1 - max_k p(k|x) (B,)
    is_abstained: np.ndarray            # 综合拒识标记：empty_set | geo_ood (B,) bool
    is_ambiguous: np.ndarray            # |C(x)| > 1 多类模糊交界 (B,) bool
    empty_set_abstained: np.ndarray     # 纯 Conformal 空集拒识 (B,) bool
    geo_ood_abstained: np.ndarray       # 几何/输入 OOD 触发的额外拒识 (B,) bool


class SplitConformalGuardrail:
    """支持纯全局 (global) 或完整逐类 (mondrian) 有限样本 Split Conformal 校准。"""

    def __init__(
        self,
        alpha: float = 0.05,
        mode: Literal["global", "mondrian"] = "global",
    ) -> None:
        self.alpha = float(alpha)
        self.mode: Literal["global", "mondrian"] = mode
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
        """在独立校准集上计算全局与逐类有限样本非一致性分位数。"""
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
            if int(mask.sum()) >= 1:
                self.class_q_hat[int(cls_id)] = self._finite_sample_quantile(
                    nonconf[mask], self.alpha
                )

        if ood_scores_cal is not None and len(ood_scores_cal) == n:
            benign_mask = y == 0
            ref = ood_scores_cal[benign_mask] if np.any(benign_mask) else ood_scores_cal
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
        """对一批概率预测执行 Split Conformal 集合构造与拒识判定（无人工 0.995 截断）。"""
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        n, k = p.shape

        nonconf_matrix = 1.0 - np.clip(p, 0.0, 1.0)
        min_nonconf = np.min(nonconf_matrix, axis=1).astype(np.float32)

        if self.mode == "mondrian":
            thresholds = np.array(
                [self.class_q_hat.get(c, self.q_hat) for c in range(k)],
                dtype=np.float64,
            )
        else:
            # 默认纯全局 Split Conformal：所有类别统一采用无截断的有限样本全局分位数 q_hat
            thresholds = np.full(k, self.q_hat, dtype=np.float64)

        in_set = nonconf_matrix <= thresholds[None, :]
        pred_sets: list[list[int]] = []
        set_sizes = np.zeros(n, dtype=np.int64)
        empty_abstained = np.zeros(n, dtype=bool)
        geo_abstained = np.zeros(n, dtype=bool)
        is_abstained = np.zeros(n, dtype=bool)
        is_ambiguous = np.zeros(n, dtype=bool)

        for i in range(n):
            members = np.flatnonzero(in_set[i]).tolist()
            pred_sets.append(members)
            sz = len(members)
            set_sizes[i] = sz
            is_ambiguous[i] = sz > 1

            empty_set = sz == 0
            geo_breach = bool(
                ood_scores is not None
                and float(ood_scores[i]) > self.geo_ood_q_hat
                and (0 in members and float(p[i, 0]) < 0.96)
            )
            empty_abstained[i] = empty_set
            geo_abstained[i] = geo_breach
            is_abstained[i] = bool(empty_set or geo_breach)

        return ConformalDecision(
            prediction_sets=pred_sets,
            set_sizes=set_sizes,
            nonconformity_scores=min_nonconf,
            is_abstained=is_abstained,
            is_ambiguous=is_ambiguous,
            empty_set_abstained=empty_abstained,
            geo_ood_abstained=geo_abstained,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        if out.is_dir():
            out = out / "conformal.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "alpha": self.alpha,
            "mode": self.mode,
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
        raw_mode = str(payload.get("mode", "global"))
        mode: Literal["global", "mondrian"] = "mondrian" if raw_mode == "mondrian" else "global"
        guard = cls(alpha=float(payload.get("alpha", 0.05)), mode=mode)
        guard.q_hat = float(payload.get("q_hat", 0.95))
        guard.class_q_hat = {int(k): float(v) for k, v in payload.get("class_q_hat", {}).items()}
        guard.geo_ood_q_hat = float(payload.get("geo_ood_q_hat", 3.0))
        guard.num_calibration_samples = int(payload.get("num_calibration_samples", 0))
        guard.fitted = bool(payload.get("fitted", True))
        return guard
