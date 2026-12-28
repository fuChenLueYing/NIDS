"""训练与评估子模块导出（包含 v2.0 Deep-DFC Hybrid Cascade 与 v1.0 AFCM-MoE 训练器）。"""

from nids.training.evaluator import EvaluationReport, evaluate_predictions
from nids.training.trainer import (
    AfcmMoeTrainer,
    TrainingArtifacts,
    resolve_device,
    set_global_seed,
    train_and_evaluate_legacy_baseline,
)
from nids.training.v2_trainer import DeepDfcCascadeTrainer, V2TrainingArtifacts

__all__ = [
    "EvaluationReport",
    "evaluate_predictions",
    "DeepDfcCascadeTrainer",
    "V2TrainingArtifacts",
    "AfcmMoeTrainer",
    "TrainingArtifacts",
    "resolve_device",
    "set_global_seed",
    "train_and_evaluate_legacy_baseline",
]
