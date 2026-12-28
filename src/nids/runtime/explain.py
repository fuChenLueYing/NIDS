"""毫秒级 TreeSHAP 特征归因 + Deep-DFC 原型偏离证据 + MITRE ATT&CK 自动化研判引擎。

设计原则：
  - 仅在触发告警或零日拒识的流上按需触发 TreeSHAP（正常放行流 0 归因开销），保证线速吞吐；
  - 优先采用 `shap.TreeExplainer(lgbm_booster)` 精确多项式时间计算局部特征贡献，
    自动兼容二分类与多分类（含不连续 active_classes 映射）；
  - 结合 Deep-DFC 原型偏离 σ 倍数、模糊隶属熵与 MITRE ATT&CK v15+ 映射生成 SOC 一线可读研判结论。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nids.features.schema import CLASS_MITRE_ATTCK

_ZERODAY_MITRE: dict[str, str] = {
    "tactic_id": "TA0005",
    "tactic_name": "Defense Evasion / Unknown Zero-Day",
    "technique_id": "T1027",
    "technique_name": "Obfuscated or Novel Unseen Attack Vector",
}


class ThreatExplainer:
    """集成 TreeSHAP、Deep-DFC 几何偏离证据与 MITRE ATT&CK 战术映射的实时研判器。"""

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

        if lgbm_booster is not None:
            try:
                import shap

                self._shap_explainer = shap.TreeExplainer(lgbm_booster)
            except Exception:
                self._shap_explainer = None

    @staticmethod
    def map_mitre_attck(predicted_class: str) -> dict[str, str]:
        """根据预测威胁类别返回标准 MITRE ATT&CK 战术与技术编码。"""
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
        """批量为告警流生成 Top-K 特征归因、原型偏离证据、MITRE 映射与中文摘要。"""
        n = len(pred_class_names)
        if n == 0:
            return []

        shap_matrix = self._compute_shap_contributions(x_gbdt_alerts, pred_class_ids)

        explanations: list[dict[str, Any]] = []
        for i in range(n):
            cls_name = pred_class_names[i]
            mitre = self.map_mitre_attck(cls_name)
            row_raw = x_gbdt_alerts[i]

            if shap_matrix is not None:
                contrib = shap_matrix[i]
                method = "TreeSHAP"
            else:
                # 兜底方案（v1.0 模型或 TreeSHAP 不可用时）：按标准化绝对偏离度排序
                contrib = x_scaled_alerts[i]
                method = "FeatureDeviation"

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
                f"正常业务原型 #{p_idx}"
                if p_idx < self.num_benign_prototypes
                else f"攻击行为原型 #{p_idx - self.num_benign_prototypes}"
            )

            top_names_str = ", ".join(
                f"{item['feature']}({item['contribution']:+.2f})" for item in top_feats[:3]
            )
            summary = (
                f"[{mitre['tactic_id']}/{mitre['technique_id']}] {cls_name}: "
                f"偏离正常原型 {sigma:.2f}σ (模糊熵 {f_ent:.2f}, 最近归属 {proto_role}); "
                f"主驱动特征({method}): {top_names_str}"
            )

            explanations.append(
                {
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
            )
        return explanations

    def _compute_shap_contributions(
        self,
        x_gbdt: np.ndarray,
        pred_class_ids: np.ndarray,
    ) -> np.ndarray | None:
        """提取每条样本针对其预测类别的精确 TreeSHAP 向量 (B, D)。"""
        if self._shap_explainer is None or len(x_gbdt) == 0:
            return None
        try:
            raw_sv = self._shap_explainer.shap_values(x_gbdt)
        except Exception:
            return None

        n, d = x_gbdt.shape
        out = np.zeros((n, d), dtype=np.float32)

        # shap>=0.46 对多分类通常返回 3D ndarray (N, D, C_active)，旧版返回 list[ndarray]
        if isinstance(raw_sv, list):
            n_cls = len(raw_sv)
            for i in range(n):
                local_c = self._map_to_local_class(int(pred_class_ids[i]), n_cls)
                out[i] = np.asarray(raw_sv[local_c][i], dtype=np.float32)
            return out

        arr = np.asarray(raw_sv, dtype=np.float32)
        if arr.ndim == 2:
            # 二分类 LightGBM：直接返回攻击类对数几率贡献 (N, D)
            return arr
        if arr.ndim == 3:
            n_cls = arr.shape[2]
            for i in range(n):
                local_c = self._map_to_local_class(int(pred_class_ids[i]), n_cls)
                out[i] = arr[i, :, local_c]
            return out
        return None

    def _map_to_local_class(self, global_cls_id: int, num_local: int) -> int:
        if global_cls_id in self.active_classes:
            idx = self.active_classes.index(global_cls_id)
            if 0 <= idx < num_local:
                return idx
        return min(max(global_cls_id, 0), max(num_local - 1, 0))
