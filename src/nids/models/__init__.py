"""NIDS 核心模型子模块导出（同时涵盖 v2.0 Deep-DFC Hybrid Cascade 与 v1.0 AFCM-MoE）。"""

from nids.models.afcm import AfcmClusterer, AfcmLayer, AfcmQualityMetrics
from nids.models.afcm_moe import AfcmMoeModel, LegacyShallowAnn, OodCalibration
from nids.models.cascade_hybrid import (
    CalibratedMetaFusion,
    CascadePrediction,
    DeepDfcHybridCascade,
)
from nids.models.deep_dfc import (
    DeepDfcLoss,
    DeepDfcOutput,
    DeepDfcPrototypeLayer,
    EmaUpdateReport,
)
from nids.models.deep_dfc_net import (
    DeepDfcArchConfig,
    DeepDfcNeuralBranch,
    OnnxDeepDfcSession,
    compute_deep_dfc_training_loss,
    export_deep_dfc_to_onnx,
)
from nids.models.experts import SEResTabularExpert
from nids.models.fusion import FuzzyGatedMetaFusion
from nids.models.gbdt_branch import (
    GbdtEnsembleBranch,
    GbdtHyperConfig,
    Stage0Config,
    Stage0FastGate,
)
from nids.models.losses import WeightedFocalLoss, compute_class_weights
from nids.models.onnx_export import OnnxNidsSession, export_model_to_onnx
from nids.models.plr_tabm import (
    BatchEnsembleLinear,
    PeriodicNumericalEmbedding,
    PlrTabMBackbone,
)
from nids.models.temporal_ssm import FeatureGroupSelectiveSsm, SelectiveSsmBlock

__all__ = [
    # v2.0 Deep-DFC Hybrid Cascade
    "PeriodicNumericalEmbedding",
    "BatchEnsembleLinear",
    "PlrTabMBackbone",
    "DeepDfcOutput",
    "EmaUpdateReport",
    "DeepDfcPrototypeLayer",
    "DeepDfcLoss",
    "SelectiveSsmBlock",
    "FeatureGroupSelectiveSsm",
    "DeepDfcArchConfig",
    "DeepDfcNeuralBranch",
    "compute_deep_dfc_training_loss",
    "export_deep_dfc_to_onnx",
    "OnnxDeepDfcSession",
    "Stage0Config",
    "Stage0FastGate",
    "GbdtHyperConfig",
    "GbdtEnsembleBranch",
    "CalibratedMetaFusion",
    "CascadePrediction",
    "DeepDfcHybridCascade",
    # v1.0 AFCM-MoE 兼容保留
    "AfcmClusterer",
    "AfcmLayer",
    "AfcmQualityMetrics",
    "AfcmMoeModel",
    "LegacyShallowAnn",
    "OodCalibration",
    "SEResTabularExpert",
    "FuzzyGatedMetaFusion",
    "WeightedFocalLoss",
    "compute_class_weights",
    "OnnxNidsSession",
    "export_model_to_onnx",
]
