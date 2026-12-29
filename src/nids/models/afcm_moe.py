"""完整三阶段端到端 AFCM-MoE 混合入侵检测模型 + 旧版 AFCM-ANN 基线复现模型。

模型架构总览 (`AfcmMoeModel`):
  输入标准化 52 维流量特征 X (B, D)
    ├── Stage I   (`AfcmLayer`):           高斯核 AFCM++ 隶属度 U (B, C) + 核距离 D_K (B, C)
    ├── Stage II  (`SEResTabularExpert`×C): C 个独立模糊子空间残差注意力专家输出 (B, C, K)
    ├── Stage III (`FuzzyGatedMetaFusion`): 动态模糊门控元融合输出最终 logits (B, K)
    └── Zero-Day OOD Detector:             联合最小高斯核距离与预测香农熵识别未知零日攻击
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nids import __version__ as NIDS_VERSION
from nids.models.afcm import AfcmClusterer, AfcmLayer
from nids.models.experts import SEResTabularExpert
from nids.models.fusion import FuzzyGatedMetaFusion


@dataclass
class OodCalibration:
    """基于正常流量验证集校准的零日/未知攻击 (OOD) 异常评分参数。"""

    dist_mean: float = 0.0
    dist_std: float = 1.0
    entropy_mean: float = 0.0
    entropy_std: float = 1.0
    dist_weight: float = 0.5
    entropy_weight: float = 0.5
    threshold: float = 3.0

    def score(self, min_kernel_dist: np.ndarray, entropy: np.ndarray) -> np.ndarray:
        """计算综合 Z-Score OOD 异常分，高于 `threshold` 触发未知威胁预警。"""
        z_d = (min_kernel_dist - self.dist_mean) / max(self.dist_std, 1e-6)
        z_e = (entropy - self.entropy_mean) / max(self.entropy_std, 1e-6)
        return self.dist_weight * z_d + self.entropy_weight * z_e

    def to_dict(self) -> dict[str, float]:
        return {
            "dist_mean": self.dist_mean,
            "dist_std": self.dist_std,
            "entropy_mean": self.entropy_mean,
            "entropy_std": self.entropy_std,
            "dist_weight": self.dist_weight,
            "entropy_weight": self.entropy_weight,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> OodCalibration:
        return cls(**{k: float(v) for k, v in data.items()})


class AfcmMoeModel(nn.Module):
    """Modern NIDS 2.0 端到端三阶段 AFCM-MoE 入侵检测神经网络。"""

    def __init__(
        self,
        afcm_layer: AfcmLayer,
        in_features: int,
        num_classes: int,
        expert_hidden_dim: int = 192,
        expert_num_blocks: int = 3,
        expert_dropout: float = 0.20,
        fusion_hidden_dim: int = 128,
        fusion_dropout: float = 0.15,
        use_global_skip: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_clusters = int(afcm_layer.centers.shape[0])
        self.num_classes = num_classes
        self.arch_config = {
            "in_features": in_features,
            "num_clusters": self.num_clusters,
            "num_classes": num_classes,
            "expert_hidden_dim": expert_hidden_dim,
            "expert_num_blocks": expert_num_blocks,
            "expert_dropout": expert_dropout,
            "fusion_hidden_dim": fusion_hidden_dim,
            "fusion_dropout": fusion_dropout,
            "use_global_skip": use_global_skip,
        }

        self.afcm = afcm_layer
        self.experts = nn.ModuleList(
            [
                SEResTabularExpert(
                    in_features=in_features,
                    num_classes=num_classes,
                    hidden_dim=expert_hidden_dim,
                    num_blocks=expert_num_blocks,
                    dropout=expert_dropout,
                )
                for _ in range(self.num_clusters)
            ]
        )
        self.fusion = FuzzyGatedMetaFusion(
            in_features=in_features,
            num_clusters=self.num_clusters,
            num_classes=num_classes,
            hidden_dim=fusion_hidden_dim,
            dropout=fusion_dropout,
            use_global_skip=use_global_skip,
        )

    def forward_experts(self, x: torch.Tensor) -> torch.Tensor:
        """并行/依次运行全部 C 个 Stage II 专家，返回张量 (B, C, K)。"""
        return torch.stack([expert(x) for expert in self.experts], dim=1)

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """端到端前向推理（完全兼容 ONNX 单图导出）。

        Returns:
            logits:          最终融合类别 logits (B, K)
            probs:           Softmax 校准概率 (B, K)
            memberships:     AFCM++ 模糊隶属度 U (B, C)
            min_kernel_dist: 样本到最近聚类中心的高斯核距离 (B,)
        """
        memberships, kernel_dists = self.afcm(x)
        expert_logits = self.forward_experts(x)
        logits = self.fusion(x, expert_logits, memberships, kernel_dists)
        probs = F.softmax(logits, dim=-1)
        min_kernel_dist = torch.min(kernel_dists, dim=1).values
        return logits, probs, memberships, min_kernel_dist

    def save_checkpoint(
        self,
        directory: str | Path,
        afcm_clusterer: AfcmClusterer,
        class_names: list[str],
        feature_names: list[str],
        ood_calibration: OodCalibration | None = None,
    ) -> Path:
        """持久化完整模型权重、AFCM++ JSON 与元数据，便于跨环境加载与 ONNX 导出。"""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        afcm_clusterer.save_json(out_dir / "afcm.json")
        torch.save(self.state_dict(), out_dir / "afcm_moe.pt")

        meta = {
            "engine_version": "1.0",
            "version": NIDS_VERSION,
            "arch_config": self.arch_config,
            "class_names": class_names,
            "feature_names": feature_names,
            "ood_calibration": (ood_calibration or OodCalibration()).to_dict(),
        }
        (out_dir / "model_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return out_dir

    @classmethod
    def load_checkpoint(
        cls,
        directory: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple[AfcmMoeModel, dict]:
        """从检查点目录完整恢复 `AfcmMoeModel` 与元数据。"""
        ckpt_dir = Path(directory)
        meta = json.loads((ckpt_dir / "model_meta.json").read_text(encoding="utf-8"))
        afcm = AfcmClusterer.load_json(ckpt_dir / "afcm.json", device=device)
        cfg = meta["arch_config"]

        model = cls(
            afcm_layer=afcm.to_torch_layer(),
            in_features=int(cfg["in_features"]),
            num_classes=int(cfg["num_classes"]),
            expert_hidden_dim=int(cfg["expert_hidden_dim"]),
            expert_num_blocks=int(cfg["expert_num_blocks"]),
            expert_dropout=float(cfg["expert_dropout"]),
            fusion_hidden_dim=int(cfg["fusion_hidden_dim"]),
            fusion_dropout=float(cfg["fusion_dropout"]),
            use_global_skip=bool(cfg["use_global_skip"]),
        )
        state = torch.load(ckpt_dir / "afcm_moe.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model, meta


# =============================================================================
# 旧版论文基线复现 (Legacy AFCM + 3-Layer Bipolar-Sigmoid ANN + MSE/SGD)
# 用于在相同真实数据集划分上进行公平消融与革命性性能提升对比！
# =============================================================================
class BipolarSigmoid(nn.Module):
    """旧版 `keras_ann.py` 的自定义双极 Sigmoid: 2 * sigmoid(x) - 1。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.sigmoid(x) - 1.0


class LegacyShallowAnn(nn.Module):
    """旧版三层极浅 BP 神经网络（`input -> hidden(bipolar_sigmoid) -> out(linear)`）。"""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            BipolarSigmoid(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
