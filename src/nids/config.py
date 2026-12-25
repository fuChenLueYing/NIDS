"""基于 Pydantic 的强类型系统配置加载模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    """项目基础元数据与设备配置。"""

    name: str = "NIDS-AFCM-MoE"
    version: str = "1.0.0"
    seed: int = 42
    device: Literal["auto", "cuda", "cpu"] = "auto"


class FeatureConfig(BaseModel):
    """特征提取与预处理流水线配置。"""

    mode: Literal["canonical", "native"] = "canonical"
    log1p_skew_threshold: float = 2.0
    clip_quantile_low: float = 0.0005
    clip_quantile_high: float = 0.9995
    scaler: Literal["robust", "quantile", "standard"] = "robust"


class AfcmHyperConfig(BaseModel):
    """Stage I AFCM++ 核模糊聚类超参数。"""

    num_clusters: int = Field(default=8, ge=2, le=64)
    fuzziness: float = Field(default=1.8, gt=1.0, le=5.0)
    max_iter: int = Field(default=150, ge=5)
    epsilon: float = Field(default=1e-5, gt=0.0)
    beta_strategy: Literal["median", "variance"] = "median"
    init_method: Literal["kmeans++", "random"] = "kmeans++"
    sample_size: int = Field(default=80000, ge=256)
    use_cpp_accelerator: bool = True


class ModelHyperConfig(BaseModel):
    """Stage II 残差注意力专家与 Stage III 模糊门控元融合网络结构参数。"""

    expert_hidden_dim: int = Field(default=192, ge=32)
    expert_num_blocks: int = Field(default=3, ge=1)
    expert_dropout: float = Field(default=0.20, ge=0.0, lt=0.8)
    fusion_hidden_dim: int = Field(default=128, ge=32)
    fusion_dropout: float = Field(default=0.15, ge=0.0, lt=0.8)
    use_global_skip: bool = True
    use_soft_cluster_weighting: bool = True


class TrainingConfig(BaseModel):
    """深度学习训练策略参数。"""

    expert_epochs: int = Field(default=35, ge=1)
    fusion_epochs: int = Field(default=30, ge=1)
    batch_size: int = Field(default=512, ge=16)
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
    entropy_weight: float = 0.5
    kernel_distance_weight: float = 0.5


class RuntimeConfig(BaseModel):
    """实时检测守护进程与 API 服务配置。"""

    host: str = "127.0.0.1"
    port: int = 8088
    zeek_log_dir: str = "logs/zeek"
    alert_log_path: str = "logs/alerts.ecs.jsonl"
    alert_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    batch_flush_interval_ms: int = 100
    max_alert_history: int = 2000


class NidsConfig(BaseModel):
    """Modern NIDS 2.0 顶层完整配置对象。"""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    afcm: AfcmHyperConfig = Field(default_factory=AfcmHyperConfig)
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
