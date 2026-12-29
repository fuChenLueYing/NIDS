"""基于 Pydantic 的强类型系统配置加载模块 (v2.0 Deep-DFC Hybrid Cascade)。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    """项目基础元数据与设备配置。"""

    name: str = "NIDS-Deep-DFC-Hybrid"
    version: str = "2.1.1"
    engine: Literal["deep_dfc_cascade", "afcm_moe"] = "deep_dfc_cascade"
    seed: int = 42
    device: Literal["auto", "cuda", "cpu"] = "auto"


class FeatureConfig(BaseModel):
    """特征提取与双模态预处理流水线配置（支持原生 NaN + 缺失掩码）。"""

    mode: Literal["canonical", "native"] = "canonical"
    log1p_skew_threshold: float = 2.0
    clip_quantile_low: float = 0.0005
    clip_quantile_high: float = 0.9995
    scaler: Literal["robust", "quantile", "standard"] = "robust"


class AfcmHyperConfig(BaseModel):
    """v1.0 兼容：AFCM++ 核模糊聚类超参数。"""

    num_clusters: int = Field(default=8, ge=2, le=64)
    fuzziness: float = Field(default=1.8, gt=1.0, le=5.0)
    max_iter: int = Field(default=150, ge=5)
    epsilon: float = Field(default=1e-5, gt=0.0)
    beta_strategy: Literal["median", "variance"] = "median"
    init_method: Literal["kmeans++", "random"] = "kmeans++"
    sample_size: int = Field(default=80000, ge=256)
    use_cpp_accelerator: bool = True


class DeepDfcCascadeConfig(BaseModel):
    """v2.0 重构版方案 B（Deep-DFC Hybrid Cascade）核心算法超参数。"""

    # Stage-0 极速早退闸门
    stage0_n_estimators: int = Field(default=90, ge=10)
    stage0_num_leaves: int = Field(default=31, ge=7)
    stage0_target_recall: float = Field(default=0.996, ge=0.90, le=0.9999)

    # Stage-1 原生 NaN 异构树分支 (LightGBM + CatBoost，方案 B：训练提权 + 验证同权 + 推理贝叶斯还原)
    lgbm_n_estimators: int = Field(default=500, ge=20)
    lgbm_num_leaves: int = Field(default=63, ge=7)
    lgbm_max_depth: int = Field(default=9, ge=-1)
    lgbm_learning_rate: float = Field(default=0.05, gt=0.0, le=0.5)
    lgbm_min_child_samples: int = Field(default=60, ge=5)
    lgbm_feature_fraction: float = Field(default=0.72, gt=0.1, le=1.0)
    lgbm_reg_lambda: float = Field(default=5.0, ge=0.0)
    use_catboost: bool = True
    catboost_iterations: int = Field(default=550, ge=20)
    catboost_depth: int = Field(default=6, ge=3, le=10)
    catboost_learning_rate: float = Field(default=0.07, gt=0.0, le=0.5)
    catboost_l2_leaf_reg: float = Field(default=6.0, ge=0.0)
    gbdt_apply_bayes_deweighting: bool = True

    # Stage-1 深度分支 (PLR-TabM + Selective-SSM + Deep-DFC 双池模糊原型)
    tabm_hidden_dim: int = Field(default=192, ge=32)
    tabm_num_blocks: int = Field(default=3, ge=1)
    tabm_ensemble_size: int = Field(default=8, ge=2, le=32)
    plr_num_frequencies: int = Field(default=8, ge=2, le=32)
    ssm_d_model: int = Field(default=64, ge=16)
    ssm_d_state: int = Field(default=16, ge=4)
    metric_dim: int = Field(default=64, ge=16)
    num_benign_prototypes: int = Field(default=8, ge=2, le=32)
    num_attack_prototypes: int = Field(default=12, ge=2, le=64)
    dropout: float = Field(default=0.15, ge=0.0, lt=0.7)

    # Deep-DFC 联合训练超参
    deep_epochs: int = Field(default=32, ge=1)
    deep_batch_size: int = Field(default=1024, ge=16)
    deep_learning_rate: float = Field(default=1.5e-3, gt=0.0)
    tabm_member_loss_weight: float = Field(default=0.35, ge=0.0)
    dfc_loss_weight: float = Field(default=0.12, ge=0.0)

    # Split Conformal 零日安全拒识与防投毒在线 EMA
    conformal_alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    enable_online_ema: bool = False
    ema_decay: float = Field(default=0.005, gt=0.0, lt=0.2)
    ema_min_benign_prob: float = Field(default=0.985, ge=0.8, le=1.0)
    ema_max_anchor_drift: float = Field(default=0.45, gt=0.0, le=2.0)


class ModelHyperConfig(BaseModel):
    """v1.0 兼容：残差注意力专家与模糊门控元融合网络结构参数。"""

    expert_hidden_dim: int = Field(default=192, ge=32)
    expert_num_blocks: int = Field(default=3, ge=1)
    expert_dropout: float = Field(default=0.20, ge=0.0, lt=0.8)
    fusion_hidden_dim: int = Field(default=128, ge=32)
    fusion_dropout: float = Field(default=0.15, ge=0.0, lt=0.8)
    use_global_skip: bool = True
    use_soft_cluster_weighting: bool = True


class TrainingConfig(BaseModel):
    """深度学习训练策略参数。"""

    expert_epochs: int = Field(default=25, ge=1)
    fusion_epochs: int = Field(default=25, ge=1)
    batch_size: int = Field(default=1024, ge=16)
    learning_rate: float = Field(default=1.5e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    focal_gamma: float = Field(default=2.0, ge=0.0)
    label_smoothing: float = Field(default=0.03, ge=0.0, lt=0.5)
    early_stopping_patience: int = Field(default=7, ge=1)
    use_amp: bool = True
    val_split: float = Field(default=0.15, gt=0.0, lt=0.5)


class OodConfig(BaseModel):
    """零日/未知攻击 (Out-of-Distribution) 检测配置。"""

    enabled: bool = True
    percentile_threshold: float = Field(default=99.0, gt=50.0, lt=100.0)
    entropy_weight: float = 0.35
    kernel_distance_weight: float = 0.65


class RuntimeConfig(BaseModel):
    """实时检测守护进程与 API 服务配置。"""

    host: str = "127.0.0.1"
    port: int = 8088
    zeek_log_dir: str = "logs/zeek"
    alert_log_path: str = "logs/alerts.ecs.jsonl"
    alert_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    batch_flush_interval_ms: int = 100
    max_alert_history: int = 2000
    enable_early_exit: bool = True
    enable_treeshap: bool = True
    enable_drift_monitor: bool = True


class NidsConfig(BaseModel):
    """Modern NIDS v2.0 顶层完整配置对象。"""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    afcm: AfcmHyperConfig = Field(default_factory=AfcmHyperConfig)
    v2: DeepDfcCascadeConfig = Field(default_factory=DeepDfcCascadeConfig)
    model: ModelHyperConfig = Field(default_factory=ModelHyperConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    ood: OodConfig = Field(default_factory=OodConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


def load_config(path: str | Path | None = None) -> NidsConfig:
    """从 YAML 文件加载并校验系统配置；未指定路径时回退默认配置。"""
    if path is None:
        default_path = Path("configs/default.yaml")
        if default_path.exists():
            path = default_path
        else:
            return NidsConfig()
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return NidsConfig.model_validate(raw)


def load_datasets_config(path: str | Path = "configs/datasets.yaml") -> dict:
    """读取多数据集镜像与分类体系配置字典。"""
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
