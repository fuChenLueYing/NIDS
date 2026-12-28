"""实时多模态入侵检测推理器（优先 ONNX Runtime 亚毫秒推理，自动回退 PyTorch）。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nids.features.preprocessor import FlowFeaturePreprocessor
from nids.features.schema import CLASS_SEVERITY
from nids.features.zeek_extractor import FlowMetadata, ZeekStreamExtractor
from nids.models.afcm_moe import AfcmMoeModel, OodCalibration
from nids.models.onnx_export import OnnxNidsSession


@dataclass(slots=True)
class DetectionResult:
    """单条网络流的完整检测结果与 ECS 告警结构。"""

    timestamp: str
    uid: str
    orig_h: str
    orig_p: int
    resp_h: str
    resp_p: int
    proto: str
    service: str
    conn_state: str
    predicted_class: str
    confidence: float
    severity: str
    is_attack: bool
    is_zero_day_anomaly: bool
    ood_score: float
    dominant_cluster: int
    min_kernel_distance: float
    inference_us: float
    top_probabilities: dict[str, float]

    def to_ecs_dict(self) -> dict[str, Any]:
        """转换为 Elastic Common Schema (ECS) 兼容结构，可直接接入 ELK / Wazuh / Splunk。"""
        return {
            "@timestamp": self.timestamp,
            "event": {
                "kind": "alert" if (self.is_attack or self.is_zero_day_anomaly) else "event",
                "category": ["network", "intrusion_detection"],
                "severity_label": self.severity,
                "module": "modern_nids_afcm_moe",
            },
            "source": {"ip": self.orig_h, "port": self.orig_p},
            "destination": {"ip": self.resp_h, "port": self.resp_p},
            "network": {
                "transport": self.proto,
                "protocol": self.service,
                "community_uid": self.uid,
                "conn_state": self.conn_state,
            },
            "threat": {
                "classification": self.predicted_class,
                "confidence": round(self.confidence, 4),
                "is_attack": self.is_attack,
                "is_zero_day_anomaly": self.is_zero_day_anomaly,
                "ood_score": round(self.ood_score, 4),
            },
            "afcm_moe": {
                "dominant_cluster": self.dominant_cluster,
                "min_kernel_distance": round(self.min_kernel_distance, 5),
                "inference_us": round(self.inference_us, 2),
                "top_probabilities": self.top_probabilities,
            },
        }


class RealtimeNidsDetector:
    """支持 Zeek JSON 实时流输入的端到端检测引擎。"""

    def __init__(
        self,
        model_dir: str | Path,
        prefer_onnx: bool = True,
        alert_confidence_threshold: float = 0.55,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.alert_confidence_threshold = alert_confidence_threshold

        self.preprocessor = FlowFeaturePreprocessor.load(self.model_dir / "preprocessor.json")
        self.meta = json.loads((self.model_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.class_names: list[str] = list(self.meta["class_names"])
        self.ood_cal = OodCalibration.from_dict(self.meta.get("ood_calibration", {}))
        self.extractor = ZeekStreamExtractor()

        onnx_file = self.model_dir / "nids_afcm_moe.onnx"
        pt_file = self.model_dir / "afcm_moe.pt"
        self.onnx_session: OnnxNidsSession | None = None
        self.torch_model: AfcmMoeModel | None = None

        if prefer_onnx and onnx_file.exists():
            self.onnx_session = OnnxNidsSession(onnx_file)
            self.backend = "onnxruntime"
        else:
            if not pt_file.exists():
                raise FileNotFoundError(
                    f"模型目录 {self.model_dir} 缺少可用权重: "
                    f"需要 {onnx_file.name} 或 {pt_file.name}；"
                    "请先运行 `nids train` 生成检查点（仓库仅提交元数据）。"
                )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.torch_model, _ = AfcmMoeModel.load_checkpoint(self.model_dir, device=device)
            self.backend = f"pytorch-{device}"

    def _infer_matrix(
        self,
        x_scaled: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.onnx_session is not None:
            _, probs, memberships, min_dk = self.onnx_session.predict(x_scaled)
            return probs, memberships, min_dk

        assert self.torch_model is not None
        device = next(self.torch_model.parameters()).device
        with torch.no_grad():
            xb = torch.from_numpy(x_scaled).to(device=device, dtype=torch.float32)
            _, probs, memberships, min_dk = self.torch_model(xb)
        return (
            probs.cpu().numpy(),
            memberships.cpu().numpy(),
            min_dk.cpu().numpy(),
        )

    def detect_zeek_batch(self, records: list[dict[str, Any]]) -> list[DetectionResult]:
        """批量检测一组 Zeek JSON 连接记录，返回完整告警列表。"""
        if not records:
            return []

        raw_feats: list[np.ndarray] = []
        metas: list[FlowMetadata] = []
        for rec in records:
            vec, meta = self.extractor.extract_record(rec)
            raw_feats.append(vec)
            metas.append(meta)

        x_raw = np.vstack(raw_feats)
        t0 = time.perf_counter()
        x_scaled = self.preprocessor.transform(x_raw)
        probs, memberships, min_dk = self._infer_matrix(x_scaled)
        total_us = (time.perf_counter() - t0) * 1e6
        per_flow_us = total_us / max(len(records), 1)

        entropies = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
        ood_scores = self.ood_cal.score(min_dk, entropies)

        results: list[DetectionResult] = []
        for i, meta in enumerate(metas):
            p_row = probs[i]
            pred_idx = int(np.argmax(p_row))
            conf = float(p_row[pred_idx])
            cls_name = self.class_names[pred_idx] if pred_idx < len(self.class_names) else f"class_{pred_idx}"
            ood_val = float(ood_scores[i])
            is_ood = bool(ood_val > self.ood_cal.threshold)

            # 相比旧版 `keras_test.py` 低于 0.90 就静默判 Normal 的严重隐患：
            # 若预测为 Benign 但 OOD 分值突破阈值，主动升级为零日未知威胁预警！
            if cls_name == "Benign" and is_ood:
                cls_name = "ZeroDay_Anomaly"
                is_attack = True
                severity = "high"
            elif cls_name != "Benign" and conf >= self.alert_confidence_threshold:
                is_attack = True
                severity = CLASS_SEVERITY.get(cls_name, "medium")
            else:
                is_attack = cls_name != "Benign"
                severity = CLASS_SEVERITY.get(cls_name, "info") if is_attack else "info"

            top_idx = np.argsort(p_row)[::-1][:3]
            top_probs = {
                (self.class_names[int(k)] if int(k) < len(self.class_names) else f"class_{int(k)}"): round(
                    float(p_row[int(k)]), 4
                )
                for k in top_idx
            }
            ts_iso = (
                datetime.fromtimestamp(meta.ts, tz=UTC).isoformat()
                if meta.ts > 0
                else datetime.now(tz=UTC).isoformat()
            )
            results.append(
                DetectionResult(
                    timestamp=ts_iso,
                    uid=meta.uid,
                    orig_h=meta.orig_h,
                    orig_p=meta.orig_p,
                    resp_h=meta.resp_h,
                    resp_p=meta.resp_p,
                    proto=meta.proto,
                    service=meta.service,
                    conn_state=meta.conn_state,
                    predicted_class=cls_name,
                    confidence=conf,
                    severity=severity,
                    is_attack=is_attack,
                    is_zero_day_anomaly=is_ood,
                    ood_score=ood_val,
                    dominant_cluster=int(np.argmax(memberships[i])),
                    min_kernel_distance=float(min_dk[i]),
                    inference_us=per_flow_us,
                    top_probabilities=top_probs,
                )
            )
        return results

    def detect_zeek_record(self, record: dict[str, Any]) -> DetectionResult:
        """单条实时检测快捷接口。"""
        return self.detect_zeek_batch([record])[0]
