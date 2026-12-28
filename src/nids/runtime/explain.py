"""告警特征解释模块：TreeSHAP 特征贡献 + Deep-DFC 原型偏离证据 + MITRE ATT&CK 静态映射。

设计原则：
  - 仅在触发告警或拒识的流上按需执行 TreeSHAP（正常流不执行归因计算）；
  - 优先使用 `shap.TreeExplainer(lgbm_booster)` 解释 LightGBM 分支输出；
  - 明确区分依赖缺失 (`missing_dependency`)、初始化异常 (`init_error`) 与计算异常 (`runtime_error`)，
    发生降级时记录原因与计数并通过 `health_status()` 暴露给 `/api/health`，不在静默中被忽略。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from nids.features.schema import CLASS_MITRE_ATTCK

logger = logging.getLogger(__name__)

_ZERODAY_MITRE: dict[str, str] = {
    "tactic_id": "TA0005",
    "tactic_name": "Defense Evasion / Unknown Zero-Day",
    "technique_id": "T1027",
    "technique_name": "Obfuscated or Novel Unseen Attack Vector",
}


class ThreatExplainer:
    """集成 TreeSHAP、Deep-DFC 原型偏离证据与 MITRE ATT&CK 映射的告警解释器。"""

    def __init__(
        self,
        feature_names: list[str] | tuple[str, ...],
        lgbm_booster: Any | None = None,
        active_classes: list[int] | None = None,
        num_benign_prototypes: int = 6,
    ) -> None:
        self.feature_names = list(feature_names)
        self.lgbm_booster = lgbm_booster
        self.active_classes = list(active_classes) if active_classes else []
        self.num_benign_prototypes = int(num_benign_prototypes)
        self._shap_explainer: Any | None = None

        self.shap_status: str = "disabled_no_booster"
        self.last_fallback_reason: str | None = None
        self.fallback_count: int = 0

        if lgbm_booster is not None:
            try:
                import shap
            except ImportError as exc:
                self.shap_status = "missing_dependency"
                self.last_fallback_reason = f"missing_dependency: {exc}"
                logger.warning("TreeSHAP 不可用（缺少 shap 依赖），将回退 FeatureDeviation: %s", exc)
            else:
                try:
                    self._shap_explainer = shap.TreeExplainer(lgbm_booster)
                    self.shap_status = "ready"
                except Exception as exc:  # noqa: BLE001
                    self._shap_explainer = None
                    self.shap_status = "init_error"
                    self.last_fallback_reason = f"init_error: {type(exc).__name__}: {exc}"
                    logger.warning(
                        "TreeSHAP 初始化失败，将回退 FeatureDeviation: %s: %s",
                        type(exc).__name__,
                        exc,
                    )

    def health_status(self) -> dict[str, Any]:
        """返回解释器健康状态与降级观测指标，供 `/api/health` 暴露。"""
        return {
            "shap_status": self.shap_status,
            "shap_ready": self._shap_explainer is not None,
            "fallback_count": self.fallback_count,
            "last_fallback_reason": self.last_fallback_reason,
        }

    @staticmethod
    def map_mitre_attck(predicted_class: str) -> dict[str, str]:
        """根据预测类别返回静态查表的 MITRE ATT&CK 战术与技术参考编号。"""
        if "ZeroDay" in predicted_class or "Abstain" in predicted_class:
            return dict(_ZERODAY_MITRE)
        return dict(CLASS_MITRE_ATTCK.get(predicted_class, _ZERODAY_MITRE))

    def explain_alerts(
        self,
        x_gbdt_alerts: np.ndarray,
        x_scaled_alerts: np.ndarray,
        pred_class_ids: np.ndarray,
        pred_class_names: list[str],
        proto_deviation_sigma: np.ndarray,
        fuzzy_entropy: np.ndarray,
        nearest_proto_idx: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """批量为告警流生成 Top-K 特征归因、原型偏离证据、MITRE 映射与可读摘要。"""
        n = len(pred_class_names)
        if n == 0:
            return []

        shap_matrix, fallback_reason = self._compute_shap_contributions(
            x_gbdt_alerts, pred_class_ids
        )
        if shap_matrix is None:
            self.fallback_count += 1
            if fallback_reason:
                self.last_fallback_reason = fallback_reason

        explanations: list[dict[str, Any]] = []
        for i in range(n):
            cls_name = pred_class_names[i]
            mitre = self.map_mitre_attck(cls_name)
            row_raw = x_gbdt_alerts[i]

            if shap_matrix is not None:
                contrib = shap_matrix[i]
                method = "TreeSHAP"
                reason_out = None
            else:
                contrib = x_scaled_alerts[i]
                method = "FeatureDeviation"
                reason_out = fallback_reason or self.last_fallback_reason or self.shap_status

            order = np.argsort(np.abs(contrib))[::-1][:top_k]
            top_feats: list[dict[str, Any]] = []
            for idx in order:
                j = int(idx)
                fname = self.feature_names[j] if j < len(self.feature_names) else f"f_{j}"
                raw_val = float(row_raw[j]) if np.isfinite(row_raw[j]) else None
                top_feats.append(
                    {
                        "feature": fname,
                        "value": round(raw_val, 4) if raw_val is not None else None,
                        "contribution": round(float(contrib[j]), 4),
                    }
                )

            sigma = float(proto_deviation_sigma[i])
            f_ent = float(fuzzy_entropy[i])
            p_idx = int(nearest_proto_idx[i])
            proto_role = (
                f"正常原型 #{p_idx}"
                if p_idx < self.num_benign_prototypes
                else f"攻击原型 #{p_idx - self.num_benign_prototypes}"
            )

            top_names_str = ", ".join(
                f"{item['feature']}({item['contribution']:+.2f})" for item in top_feats[:3]
            )
            summary = (
                f"[{mitre['tactic_id']}/{mitre['technique_id']}] {cls_name}: "
                f"偏离正常原型 {sigma:.2f}σ (模糊熵 {f_ent:.2f}, 最近归属 {proto_role}); "
                f"主驱动特征({method}): {top_names_str}"
            )

            exp_entry: dict[str, Any] = {
                "method": method,
                "mitre_attck": mitre,
                "top_features": top_feats,
                "prototype_evidence": {
                    "deviation_sigma": round(sigma, 3),
                    "fuzzy_entropy": round(f_ent, 4),
                    "nearest_prototype": proto_role,
                },
                "summary": summary,
            }
            if reason_out is not None:
                exp_entry["fallback_reason"] = reason_out
            explanations.append(exp_entry)
        return explanations

    def _compute_shap_contributions(
        self,
        x_gbdt: np.ndarray,
        pred_class_ids: np.ndarray,
    ) -> tuple[np.ndarray | None, str | None]:
        """提取每条样本针对其预测类别的 TreeSHAP 向量 (B, D)，异常时返回明确降级原因。"""
        if self._shap_explainer is None:
            return None, self.last_fallback_reason or self.shap_status
        if len(x_gbdt) == 0:
            return None, None
        try:
            raw_sv = self._shap_explainer.shap_values(x_gbdt)
        except Exception as exc:  # noqa: BLE001
            reason = f"runtime_error: {type(exc).__name__}: {exc}"
            self.shap_status = "runtime_error"
            logger.warning("TreeSHAP 计算异常，已降级为 FeatureDeviation: %s", reason)
            return None, reason

        n, d = x_gbdt.shape
        out = np.zeros((n, d), dtype=np.float32)

        if isinstance(raw_sv, list):
            n_cls = len(raw_sv)
            for i in range(n):
                local_c = self._map_to_local_class(int(pred_class_ids[i]), n_cls)
                out[i] = np.asarray(raw_sv[local_c][i], dtype=np.float32)
            return out, None

        arr = np.asarray(raw_sv, dtype=np.float32)
        if arr.ndim == 2:
            return arr, None
        if arr.ndim == 3:
            n_cls = arr.shape[2]
            for i in range(n):
                local_c = self._map_to_local_class(int(pred_class_ids[i]), n_cls)
                out[i] = arr[i, :, local_c]
            return out, None
        return None, f"unexpected_shap_shape: ndim={arr.ndim}"

    def _map_to_local_class(self, global_cls_id: int, num_local: int) -> int:
        if global_cls_id in self.active_classes:
            idx = self.active_classes.index(global_cls_id)
            if 0 <= idx < num_local:
                return idx
        return min(max(global_cls_id, 0), max(num_local - 1, 0))
