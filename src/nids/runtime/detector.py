"""实时多模态入侵检测推理器 (v2.x Deep-DFC Hybrid Cascade + Conformal + TreeSHAP + Drift，向下兼容 v1.0)。"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nids.features.preprocessor import FlowFeaturePreprocessor
from nids.features.schema import CLASS_SEVERITY
from nids.features.zeek_extractor import FlowMetadata, ZeekStreamExtractor
from nids.models.afcm_moe import AfcmMoeModel, OodCalibration
from nids.models.cascade_hybrid import DeepDfcHybridCascade
from nids.models.onnx_export import OnnxNidsSession, is_valid_onnx_artifact
from nids.runtime.conformal import SplitConformalGuardrail
from nids.runtime.drift import OnlineDriftMonitor
from nids.runtime.explain import ThreatExplainer

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DetectionResult:
    """单条网络流的完整检测结果、可解释归因与 ECS 告警结构 (v2.0)。"""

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
    # v2.0 实战增强字段
    stage0_exited: bool = False
    is_conformal_abstain: bool = False
    conformal_set_size: int = 1
    proto_deviation_sigma: float = 0.0
    fuzzy_entropy: float = 0.0
    benign_pool_mass: float = 1.0
    ja4: str = ""
    mitre_attck: dict[str, str] = field(default_factory=dict)
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_ecs_dict(self) -> dict[str, Any]:
        """转换为 Elastic Common Schema (ECS) 兼容结构，可直接接入 ELK / Wazuh / Splunk。"""
        is_alert = self.is_attack or self.is_zero_day_anomaly or self.is_conformal_abstain
        return {
            "@timestamp": self.timestamp,
            "event": {
                "kind": "alert" if is_alert else "event",
                "category": ["network", "intrusion_detection"],
                "severity_label": self.severity,
                "module": "modern_nids_deep_dfc_v2",
            },
            "source": {"ip": self.orig_h, "port": self.orig_p},
            "destination": {"ip": self.resp_h, "port": self.resp_p},
            "network": {
                "transport": self.proto,
                "protocol": self.service,
                "community_uid": self.uid,
                "conn_state": self.conn_state,
                "ja4": self.ja4,
            },
            "threat": {
                "classification": self.predicted_class,
                "confidence": round(self.confidence, 4),
                "is_attack": self.is_attack,
                "is_zero_day_anomaly": self.is_zero_day_anomaly,
                "is_conformal_abstain": self.is_conformal_abstain,
                "conformal_set_size": self.conformal_set_size,
                "ood_score": round(self.ood_score, 4),
                "mitre_attck": self.mitre_attck,
            },
            "deep_dfc": {
                "stage0_exited": self.stage0_exited,
                "nearest_prototype": self.dominant_cluster,
                "min_benign_distance": round(self.min_kernel_distance, 5),
                "proto_deviation_sigma": round(self.proto_deviation_sigma, 3),
                "fuzzy_entropy": round(self.fuzzy_entropy, 4),
                "benign_pool_mass": round(self.benign_pool_mass, 4),
                "inference_us": round(self.inference_us, 2),
                "top_probabilities": self.top_probabilities,
            },
            "explain": self.explanation,
            # 向下兼容 v1.0 SIEM 解析键
            "afcm_moe": {
                "dominant_cluster": self.dominant_cluster,
                "min_kernel_distance": round(self.min_kernel_distance, 5),
                "inference_us": round(self.inference_us, 2),
                "top_probabilities": self.top_probabilities,
            },
        }


CHECKPOINT_CHECKSUM_FILENAME = "checkpoint_sha256.json"
CHECKPOINT_CHECKSUM_SCHEMA_VERSION = "1.0"
_CHECKPOINT_HASHED_FILES = (
    "model_meta.json",
    "preprocessor.json",
    "meta_fusion.json",
    "gbdt_meta.json",
    "stage0_meta.json",
    "conformal.json",
    "drift_baseline.json",
    "stage0_lgbm.txt",
    "lgbm_multiclass.txt",
    "catboost_multiclass.cbm",
    "deep_dfc.onnx",
    "deep_dfc.onnx.data",
    "deep_dfc.pt",
    "nids_afcm_moe.onnx",
    "nids_afcm_moe.onnx.data",
    "afcm_moe.pt",
)
_V2_REQUIRED_MANIFEST_FILES = (
    "model_meta.json",
    "preprocessor.json",
    "meta_fusion.json",
    "gbdt_meta.json",
    "stage0_meta.json",
    "stage0_lgbm.txt",
    "lgbm_multiclass.txt",
)
_V2_NEURAL_BACKEND_FILES = ("deep_dfc.onnx", "deep_dfc.pt")
_V1_NEURAL_BACKEND_FILES = ("nids_afcm_moe.onnx", "afcm_moe.pt")
_OPTIONAL_ALT_BACKEND_FILES = {
    "deep_dfc.pt",
    "deep_dfc.onnx",
    "deep_dfc.onnx.data",
    "afcm_moe.pt",
    "nids_afcm_moe.onnx",
    "nids_afcm_moe.onnx.data",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_single_file_entry(ckpt: Path, fname: str, expected: Any) -> None:
    """校验单条清单记录的文件名安全性、字节长度与 SHA-256 哈希。"""
    if not isinstance(expected, dict):
        raise ValueError(f"检查点校验清单条目 {fname!r} 格式无效（需为对象）。")
    if Path(fname).name != fname or fname in (".", ".."):
        raise ValueError(f"检查点校验清单包含非法路径项: {fname!r}")
    if "size_bytes" not in expected or "sha256" not in expected:
        raise ValueError(f"检查点校验清单条目 {fname!r} 缺少 size_bytes 或 sha256。")
    fp = ckpt / fname
    if not fp.is_file():
        raise ValueError(f"检查点完整性校验失败：清单要求的权重/元数据文件缺失 ({fname})。")
    exp_size = int(expected["size_bytes"])
    exp_hash = str(expected["sha256"]).lower()
    if len(exp_hash) != 64 or any(c not in "0123456789abcdef" for c in exp_hash):
        raise ValueError(f"检查点校验清单条目 {fname!r} 的 sha256 格式非法。")
    actual_size = int(fp.stat().st_size)
    actual_hash = _sha256_file(fp)
    if actual_size != exp_size or actual_hash != exp_hash:
        raise ValueError(
            f"检查点完整性校验失败：{fname} 哈希或字节长度不匹配"
            f"（期望 size={exp_size}, sha256={exp_hash[:16]}...；"
            f"实际 size={actual_size}, sha256={actual_hash[:16]}...），已拒绝加载。"
        )


def write_checkpoint_checksums(
    directory: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """为检查点目录中已存在的模型与元数据文件生成 SHA-256 完整性清单。

    安全提示：默认写入检查点目录内的 `checkpoint_sha256.json`；生产高安全部署建议传入独立的
    只读外部路径 `output_path`，并在启动时通过 `--checksum-manifest` 指定该外部受保护清单。
    """
    ckpt = Path(directory)
    files_manifest: dict[str, dict[str, Any]] = {}
    for fname in _CHECKPOINT_HASHED_FILES:
        fp = ckpt / fname
        if fp.is_file():
            files_manifest[fname] = {
                "size_bytes": int(fp.stat().st_size),
                "sha256": _sha256_file(fp),
            }
    payload = {
        "schema_version": CHECKPOINT_CHECKSUM_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "files": files_manifest,
    }
    out = Path(output_path) if output_path is not None else (ckpt / CHECKPOINT_CHECKSUM_FILENAME)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def verify_checkpoint_checksums(
    directory: str | Path,
    require_manifest: bool = False,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """在解析任何 ONNX/PyTorch/LightGBM/CatBoost 文件前校验检查点 SHA-256 清单与完整覆盖范围。

    强约束：
      1. 严格校验 `schema_version == "1.0"`；
      2. 必须先验证 `model_meta.json` 哈希后再解析其 `engine_version`；
      3. 清单必须覆盖当前引擎的全部核心文件、至少一个有效神经后端，以及磁盘上实际存在的全部
         模型与元数据文件（防止通过仅含单文件的残缺清单绕过权重校验）；
      4. 支持通过 `manifest_path` 读取目录外只读受保护清单（不能仅依赖可写目录内同名 JSON 单独证明可信性）。
    """
    ckpt = Path(directory)
    resolved_manifest = (
        Path(manifest_path) if manifest_path is not None else (ckpt / CHECKPOINT_CHECKSUM_FILENAME)
    )
    strict = bool(require_manifest or manifest_path is not None)
    if not resolved_manifest.is_file():
        if strict:
            raise FileNotFoundError(
                f"检查点完整性校验失败：未找到校验清单 {resolved_manifest}。"
                "请使用可信构建来源的外部只读清单（--checksum-manifest）或检查点目录清单。"
            )
        return {"status": "no_manifest", "verified_files": 0, "manifest_source": None}

    try:
        payload = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("清单根节点必须为 JSON 对象")
        schema_ver = payload.get("schema_version")
        if schema_ver != CHECKPOINT_CHECKSUM_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version={schema_ver!r} 非法（要求 {CHECKPOINT_CHECKSUM_SCHEMA_VERSION!r}）"
            )
        files_map = payload.get("files")
        if not isinstance(files_map, dict) or not files_map:
            raise ValueError("files 清单为空或格式无效")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"检查点校验清单 {resolved_manifest} 解析或格式校验失败: {exc}") from exc

    # 1. 先校验 model_meta.json 哈希，再读取其内容确定引擎版本与必需覆盖集
    if "model_meta.json" not in files_map:
        raise ValueError("检查点校验清单不完整：缺少必需项 'model_meta.json'。")
    _verify_single_file_entry(ckpt, "model_meta.json", files_map["model_meta.json"])

    try:
        meta = json.loads((ckpt / "model_meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"检查点 model_meta.json 解析失败: {exc}") from exc

    engine_ver = str(meta.get("engine_version", "1.0"))

    # 2. 校验清单必须覆盖磁盘上存在的全部受控模型与元数据文件（拦截残缺清单绕过）
    present_tracked = {
        fname for fname in _CHECKPOINT_HASHED_FILES if (ckpt / fname).is_file()
    }
    uncovered = sorted(present_tracked - set(files_map.keys()))
    if uncovered:
        raise ValueError(
            f"检查点校验清单不完整：未覆盖目录中已存在的模型/元数据文件 {uncovered}，已拒绝加载。"
        )

    # 3. 校验清单必须覆盖当前引擎必需文件集及至少一个神经后端权重
    if engine_ver.startswith("2."):
        missing_req = [f for f in _V2_REQUIRED_MANIFEST_FILES if f not in files_map]
        if missing_req:
            raise ValueError(
                f"检查点校验清单不完整：v2.x 引擎缺少必需覆盖项 {missing_req}。"
            )
        if not any(f in files_map for f in _V2_NEURAL_BACKEND_FILES):
            raise ValueError(
                "检查点校验清单不完整：v2.x 引擎必须至少覆盖 deep_dfc.onnx 或 deep_dfc.pt。"
            )
    else:
        if not any(f in files_map for f in _V1_NEURAL_BACKEND_FILES):
            raise ValueError(
                "检查点校验清单不完整：v1.0 引擎必须至少覆盖 nids_afcm_moe.onnx 或 afcm_moe.pt。"
            )

    # 4. 逐项验证全部文件大小与 SHA-256（在任何 ONNX/LightGBM/PyTorch 解析之前完成）
    verified = 1  # model_meta.json 已完成校验
    skipped_optional: list[str] = []
    verified_names: set[str] = {"model_meta.json"}
    for fname, expected in files_map.items():
        if fname == "model_meta.json":
            continue
        fp = ckpt / fname
        if not fp.is_file():
            if not strict and fname in _OPTIONAL_ALT_BACKEND_FILES:
                logger.warning(
                    "检查点校验提示：可选替代后端文件 %s 缺失（按精简部署跳过；严格模式请启用 --verify-checksum 并重新生成清单）。",
                    fname,
                )
                skipped_optional.append(fname)
                continue
            raise ValueError(f"检查点完整性校验失败：清单要求的权重/元数据文件缺失 ({fname})。")
        _verify_single_file_entry(ckpt, fname, expected)
        verified += 1
        verified_names.add(fname)

    # 确保跳过可选替代后端后，至少仍有一个已验证的神经权重文件存在于磁盘
    neural_candidates = (
        _V2_NEURAL_BACKEND_FILES if engine_ver.startswith("2.") else _V1_NEURAL_BACKEND_FILES
    )
    if not any(f in verified_names for f in neural_candidates):
        raise ValueError(
            f"检查点完整性校验失败：没有任何已通过校验的神经权重文件存在于磁盘（需要 {neural_candidates} 之一）。"
        )

    return {
        "status": "verified_partial" if skipped_optional else "verified",
        "verified_files": verified,
        "skipped_optional_files": skipped_optional,
        "manifest_source": "external" if manifest_path is not None else "in_directory",
    }


def is_complete_checkpoint(
    directory: str | Path,
    verify_checksum: bool = False,
    manifest_path: str | Path | None = None,
) -> bool:
    """检查模型目录是否包含元数据与推理所需权重文件；若存在校验清单则先校验哈希再解析 ONNX。"""
    ckpt = Path(directory)
    has_manifest = (
        manifest_path is not None
        or verify_checksum
        or (ckpt / CHECKPOINT_CHECKSUM_FILENAME).is_file()
    )
    # 严格顺序：在执行 onnx.load_model() 或任何模型解析前先完成 SHA-256 校验
    if has_manifest:
        verify_checkpoint_checksums(
            ckpt,
            require_manifest=verify_checksum,
            manifest_path=manifest_path,
        )

    meta_path = ckpt / "model_meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    engine_ver = str(meta.get("engine_version", "1.0"))
    if engine_ver.startswith("2."):
        has_trees = (ckpt / "stage0_lgbm.txt").is_file() and (
            ckpt / "lgbm_multiclass.txt"
        ).is_file()
        has_neural = is_valid_onnx_artifact(ckpt / "deep_dfc.onnx") or (
            ckpt / "deep_dfc.pt"
        ).is_file()
        return has_trees and has_neural
    return is_valid_onnx_artifact(ckpt / "nids_afcm_moe.onnx") or (
        ckpt / "afcm_moe.pt"
    ).is_file()


class RealtimeNidsDetector:
    """支持 Zeek JSON 实时流输入的端到端检测引擎（自动识别 v2.x Deep-DFC 与 v1.0 AFCM-MoE）。"""

    def __init__(
        self,
        model_dir: str | Path,
        prefer_onnx: bool = True,
        alert_confidence_threshold: float = 0.55,
        enable_early_exit: bool = True,
        enable_ema_adaptation: bool = False,
        enable_treeshap: bool = True,
        verify_checksum: bool = False,
        checksum_manifest: str | Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.alert_confidence_threshold = alert_confidence_threshold
        self.enable_early_exit = enable_early_exit
        self.enable_ema_adaptation = enable_ema_adaptation
        self.enable_treeshap = enable_treeshap

        # 在解析任何 LightGBM/CatBoost/ONNX/PyTorch 模型文件前先执行 SHA-256 完整性校验
        self.checkpoint_integrity: dict[str, Any] = verify_checkpoint_checksums(
            self.model_dir,
            require_manifest=verify_checksum,
            manifest_path=checksum_manifest,
        )

        self.meta = json.loads((self.model_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.engine_version = str(self.meta.get("engine_version", "1.0"))
        self.class_names: list[str] = list(self.meta["class_names"])
        self.extractor = ZeekStreamExtractor()

        self.cascade_v2: DeepDfcHybridCascade | None = None
        self.conformal_guard: SplitConformalGuardrail | None = None
        self.drift_monitor: OnlineDriftMonitor | None = None
        self.explainer: ThreatExplainer | None = None
        self.last_ema_report: dict[str, Any] | None = None

        self.onnx_session: OnnxNidsSession | None = None
        self.torch_model: AfcmMoeModel | None = None
        self.ood_cal: OodCalibration = OodCalibration()

        if self.engine_version.startswith("2."):
            device = "cuda" if (not prefer_onnx and torch.cuda.is_available()) else "cpu"
            self.cascade_v2 = DeepDfcHybridCascade.load(
                self.model_dir, prefer_onnx=prefer_onnx, device=device
            )
            if self.enable_ema_adaptation and not self.cascade_v2.has_pytorch_weights:
                raise RuntimeError(
                    "无法以 enable_ema_adaptation=True 启动：当前检查点未包含 PyTorch 权重 (deep_dfc.pt)，"
                    "ONNX-only 模式下静态原型不可在线更新。"
                )
            self.preprocessor = self.cascade_v2.preprocessor
            self.backend = self.cascade_v2.backend

            if (self.model_dir / "conformal.json").exists():
                self.conformal_guard = SplitConformalGuardrail.load(self.model_dir)
            if (self.model_dir / "drift_baseline.json").exists():
                self.drift_monitor = OnlineDriftMonitor.load(self.model_dir)

            num_benign_protos = int(
                self.meta.get("deep_dfc_arch", {}).get("num_benign_prototypes", 6)
            )
            self.explainer = ThreatExplainer(
                feature_names=self.preprocessor.feature_names,
                lgbm_booster=(
                    self.cascade_v2.gbdt_branch.lgbm_booster if self.enable_treeshap else None
                ),
                active_classes=self.cascade_v2.gbdt_branch.active_classes_,
                num_benign_prototypes=num_benign_protos,
            )
        else:
            # v1.0 AFCM-MoE 向下兼容加载路径（ONNX 损坏或缺少 sidecar 时自动回退至 afcm_moe.pt）
            self.preprocessor = FlowFeaturePreprocessor.load(self.model_dir / "preprocessor.json")
            self.ood_cal = OodCalibration.from_dict(self.meta.get("ood_calibration", {}))
            onnx_file = self.model_dir / "nids_afcm_moe.onnx"
            pt_file = self.model_dir / "afcm_moe.pt"
            loaded_onnx = False
            if prefer_onnx and onnx_file.is_file():
                try:
                    if not is_valid_onnx_artifact(onnx_file):
                        raise RuntimeError(
                            f"ONNX 文件损坏或缺少外部权重 sidecar 文件: {onnx_file}"
                        )
                    self.onnx_session = OnnxNidsSession(onnx_file)
                    self.backend = "onnxruntime"
                    loaded_onnx = True
                except Exception as exc:  # noqa: BLE001
                    if pt_file.is_file():
                        logger.warning(
                            "加载 v1 ONNX 模型 '%s' 失败（%s），自动回退至 PyTorch 权重 '%s'。",
                            onnx_file,
                            exc,
                            pt_file,
                        )
                    else:
                        raise RuntimeError(
                            f"加载 v1 ONNX 模型 '{onnx_file}' 失败且缺少 PyTorch 权重 '{pt_file}'：{exc}"
                        ) from exc
            if not loaded_onnx:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self.torch_model, _ = AfcmMoeModel.load_checkpoint(self.model_dir, device=device)
                self.backend = f"pytorch-{device}"
            self.explainer = ThreatExplainer(feature_names=self.preprocessor.feature_names)

    def get_num_prototypes(self) -> int:
        if self.engine_version.startswith("2."):
            arch = self.meta.get("deep_dfc_arch", {})
            return int(arch.get("num_benign_prototypes", 6)) + int(
                arch.get("num_attack_prototypes", 12)
            )
        return int(self.meta.get("arch_config", {}).get("num_clusters", 0))

    def get_drift_status(self) -> dict[str, Any]:
        if self.drift_monitor is None:
            return {"status": "disabled", "observed_flows": 0}
        return self.drift_monitor.status()

    def set_ema_adaptation(self, enabled: bool) -> dict[str, Any]:
        if enabled:
            if not self.engine_version.startswith("2.") or self.cascade_v2 is None:
                raise RuntimeError("仅 v2.0 Deep-DFC 引擎支持在线 EMA 原型微调。")
            if not self.cascade_v2.has_pytorch_weights:
                raise RuntimeError(
                    "无法启用在线 EMA：当前检查点未加载 PyTorch 权重 (deep_dfc.pt)，"
                    "ONNX-only 模式下静态原型不可在线更新。"
                )
        self.enable_ema_adaptation = bool(enabled)
        return {
            "enable_ema_adaptation": self.enable_ema_adaptation,
            "engine_version": self.engine_version,
            "has_pytorch_weights": (
                self.cascade_v2.has_pytorch_weights if self.cascade_v2 is not None else False
            ),
            "backend": self.cascade_v2.backend if self.cascade_v2 is not None else self.backend,
        }

    def reset_ema_anchors(self) -> dict[str, Any]:
        if self.cascade_v2 is not None and self.cascade_v2.neural_branch is not None:
            self.cascade_v2.neural_branch.dfc.reset_ema_to_anchor()
            self.last_ema_report = None
            self.backend = self.cascade_v2.backend
            return {"status": "reset_to_training_anchors", "backend": self.backend}
        return {"status": "not_applicable"}

    def _infer_v1_matrix(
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
        return probs.cpu().numpy(), memberships.cpu().numpy(), min_dk.cpu().numpy()

    def _detect_v2_batch(
        self,
        x_raw: np.ndarray,
        metas: list[FlowMetadata],
    ) -> list[DetectionResult]:
        assert self.cascade_v2 is not None
        t0 = time.perf_counter()
        pred = self.cascade_v2.predict_batch(
            x_raw,
            enable_early_exit=self.enable_early_exit,
            enable_ema_adaptation=self.enable_ema_adaptation,
        )
        total_us = (time.perf_counter() - t0) * 1e6
        per_flow_us = total_us / max(len(metas), 1)

        if pred.ema_report is not None:
            self.backend = self.cascade_v2.backend
            self.last_ema_report = {
                "total_seen": pred.ema_report.total_seen,
                "accepted_count": pred.ema_report.accepted_count,
                "rejected_low_confidence": pred.ema_report.rejected_low_confidence,
                "rejected_high_entropy": pred.ema_report.rejected_high_entropy,
                "rejected_out_of_radius": pred.ema_report.rejected_out_of_radius,
                "max_anchor_drift": round(pred.ema_report.max_anchor_drift, 4),
            }

        # Split Conformal 拒识与 OOD 检查统一覆盖全部流（不再对 Stage-0 放行流屏蔽告警）
        n = len(metas)
        is_abstained = np.zeros(n, dtype=bool)
        set_sizes = np.ones(n, dtype=np.int64)
        if self.conformal_guard is not None:
            conf_dec = self.conformal_guard.evaluate(pred.probs, ood_scores=pred.ood_score)
            is_abstained = conf_dec.is_abstained
            set_sizes = conf_dec.set_sizes

        # 在线 PSI + 双路均值突变漂移监测（同时监测拒识率与原型偏离度）
        x_scaled = self.preprocessor.transform(x_raw)
        if self.drift_monitor is not None:
            self.drift_monitor.update(x_scaled, is_abstained, pred.proto_deviation_sigma)

        # 确定每条流的最终判定标签并收集告警索引，仅对告警流计算 TreeSHAP 归因
        final_names: list[str] = []
        final_is_attack: list[bool] = []
        final_severity: list[str] = []
        alert_indices: list[int] = []

        for i in range(n):
            p_row = pred.probs[i]
            pred_idx = int(pred.preds[i])
            conf = float(p_row[pred_idx])
            cls_name = (
                self.class_names[pred_idx]
                if pred_idx < len(self.class_names)
                else f"class_{pred_idx}"
            )
            is_ood = bool(pred.is_ood_suspect[i])
            abstain = bool(is_abstained[i])

            if abstain or (cls_name == "Benign" and is_ood):
                cls_name = "ZeroDay_Abstain" if abstain else "ZeroDay_Anomaly"
                is_att = True
                sev = "high"
            elif cls_name != "Benign" and conf >= self.alert_confidence_threshold:
                is_att = True
                sev = CLASS_SEVERITY.get(cls_name, "medium")
            else:
                is_att = cls_name != "Benign"
                sev = CLASS_SEVERITY.get(cls_name, "info") if is_att else "info"

            final_names.append(cls_name)
            final_is_attack.append(is_att)
            final_severity.append(sev)
            if is_att or is_ood or abstain:
                alert_indices.append(i)

        # 仅对告警流执行 TreeSHAP + 原型偏离证据 + MITRE ATT&CK 归因（正常流 0 归因开销）
        explanations_by_idx: dict[int, dict[str, Any]] = {}
        if alert_indices and self.explainer is not None:
            idx_arr = np.asarray(alert_indices, dtype=np.int64)
            x_gbdt_alerts = self.preprocessor.transform_for_gbdt(x_raw[idx_arr])
            alert_exps = self.explainer.explain_alerts(
                x_gbdt_alerts=x_gbdt_alerts,
                x_scaled_alerts=x_scaled[idx_arr],
                pred_class_ids=pred.preds[idx_arr],
                pred_class_names=[final_names[j] for j in alert_indices],
                proto_deviation_sigma=pred.proto_deviation_sigma[idx_arr],
                fuzzy_entropy=pred.fuzzy_entropy[idx_arr],
                nearest_proto_idx=pred.nearest_proto_idx[idx_arr],
                top_k=5,
            )
            for j, exp in zip(alert_indices, alert_exps, strict=True):
                explanations_by_idx[j] = exp

        results: list[DetectionResult] = []
        for i, meta in enumerate(metas):
            p_row = pred.probs[i]
            pred_idx = int(pred.preds[i])
            conf = float(p_row[pred_idx])
            cls_name = final_names[i]
            top_idx = np.argsort(p_row)[::-1][:3]
            top_probs = {
                (
                    self.class_names[int(k)]
                    if int(k) < len(self.class_names)
                    else f"class_{int(k)}"
                ): round(float(p_row[int(k)]), 4)
                for k in top_idx
            }
            ts_iso = (
                datetime.fromtimestamp(meta.ts, tz=UTC).isoformat()
                if meta.ts > 0
                else datetime.now(tz=UTC).isoformat()
            )
            exp = explanations_by_idx.get(i, {})
            mitre = exp.get("mitre_attck") or ThreatExplainer.map_mitre_attck(cls_name)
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
                    severity=final_severity[i],
                    is_attack=final_is_attack[i],
                    is_zero_day_anomaly=bool(pred.is_ood_suspect[i] or is_abstained[i]),
                    ood_score=float(pred.ood_score[i]),
                    dominant_cluster=int(pred.nearest_proto_idx[i]),
                    min_kernel_distance=float(pred.min_benign_dist[i]),
                    inference_us=per_flow_us,
                    top_probabilities=top_probs,
                    stage0_exited=bool(pred.stage0_exited[i]),
                    is_conformal_abstain=bool(is_abstained[i]),
                    conformal_set_size=int(set_sizes[i]),
                    proto_deviation_sigma=float(pred.proto_deviation_sigma[i]),
                    fuzzy_entropy=float(pred.fuzzy_entropy[i]),
                    benign_pool_mass=float(pred.benign_pool_mass[i]),
                    ja4=meta.ja4,
                    mitre_attck=mitre,
                    explanation=exp,
                )
            )
        return results

    def detect_zeek_batch(self, records: list[dict[str, Any]]) -> list[DetectionResult]:
        """批量检测一组 Zeek JSON 连接记录，返回完整告警与可解释归因列表。"""
        if not records:
            return []

        raw_feats: list[np.ndarray] = []
        metas: list[FlowMetadata] = []
        for rec in records:
            vec, meta = self.extractor.extract_record(rec)
            raw_feats.append(vec)
            metas.append(meta)

        x_raw = np.vstack(raw_feats)
        if self.engine_version.startswith("2."):
            return self._detect_v2_batch(x_raw, metas)

        # v1.0 AFCM-MoE 推理路径
        t0 = time.perf_counter()
        x_scaled = self.preprocessor.transform(x_raw)
        probs, memberships, min_dk = self._infer_v1_matrix(x_scaled)
        total_us = (time.perf_counter() - t0) * 1e6
        per_flow_us = total_us / max(len(records), 1)

        entropies = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
        ood_scores = self.ood_cal.score(min_dk, entropies)

        results: list[DetectionResult] = []
        for i, meta in enumerate(metas):
            p_row = probs[i]
            pred_idx = int(np.argmax(p_row))
            conf = float(p_row[pred_idx])
            cls_name = (
                self.class_names[pred_idx]
                if pred_idx < len(self.class_names)
                else f"class_{pred_idx}"
            )
            ood_val = float(ood_scores[i])
            is_ood = bool(ood_val > self.ood_cal.threshold)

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
                (
                    self.class_names[int(k)]
                    if int(k) < len(self.class_names)
                    else f"class_{int(k)}"
                ): round(float(p_row[int(k)]), 4)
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
                    ja4=meta.ja4,
                    mitre_attck=ThreatExplainer.map_mitre_attck(cls_name),
                )
            )
        return results

    def detect_zeek_record(self, record: dict[str, Any]) -> DetectionResult:
        """单条实时检测快捷接口。"""
        return self.detect_zeek_batch([record])[0]
