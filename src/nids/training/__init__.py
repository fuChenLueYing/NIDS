"""训练与评估子模块导出。"""

from nids.training.evaluator import EvaluationReport, evaluate_predictions
from nids.training.trainer import (
    AfcmMoeTrainer,
    TrainingArtifacts,
    resolve_device,
    set_global_seed,
    train_and_evaluate_legacy_baseline,
)

__all__ = [
    "EvaluationReport",
    "evaluate_predictions",
    "AfcmMoeTrainer",
    "TrainingArtifacts",
    "resolve_device",
    "set_global_seed",
    "train_and_evaluate_legacy_baseline",
]
