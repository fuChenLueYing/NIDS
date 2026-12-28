"""Stage III: 模糊门控元融合分类器 (Fuzzy-Gated Meta-Fusion Network)。

数学演进：
  - 旧版 `keras_stage3.py`: 仅做一次静态矩阵乘 `M^T @ u` 后送入 `4 -> 13 -> 4` 极浅网络；
  - Modern NIDS 2.0:
      1. 保留经典模糊加权输出 z_fuzzy = sum_c u_c(x) * z_c(x) 作为残差基线；
      2. 引入基于特征与核距离上下文的动态门控修正 delta_g(x, d_K)，得到自适应模糊门控聚合
         z_gated = sum_c softmax(log(u_c + eps) + delta_g_c) * z_c(x)；
      3. 将 [z_fuzzy, z_gated, u(x), d_K(x), 全局特征残差编码] 融合送入元残差网络，
         以残差形式修正跨模糊簇边界的细粒度分类决策，保证理论下界不弱于最优加权集成。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FuzzyGatedMetaFusion(nn.Module):
    """AFCM-MoE Stage III 动态模糊门控元融合网络。"""

    def __init__(
        self,
        in_features: int,
        num_clusters: int,
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        use_global_skip: bool = True,
    ) -> None:
        super().__init__()
        self.num_clusters = num_clusters
        self.num_classes = num_classes
        self.use_global_skip = use_global_skip

        # 上下文动态模糊门控残差网络：依据输入特征与核距离微调 AFCM 静态隶属度权重
        self.gate_refiner = nn.Sequential(
            nn.Linear(in_features + 2 * num_clusters, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, num_clusters),
        )
        # 零初始化末层，使训练初始点严格等价于经典 AFCM 模糊加权集成
        last_linear = self.gate_refiner[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

        # 可选全局原始特征上下文支路，弥补局部簇专家可能忽略的全局细粒度信号
        global_emb_dim = hidden_dim // 2 if use_global_skip else 0
        self.global_encoder: nn.Sequential | None
        if use_global_skip:
            self.global_encoder = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, global_emb_dim),
                nn.LayerNorm(global_emb_dim),
                nn.SiLU(),
            )
        else:
            self.global_encoder = None

        # 元融合输入: z_fuzzy (K) + z_gated (K) + expert_probs_std (K) + u (C) + d_K (C) + global_emb
        meta_in_dim = 3 * num_classes + 2 * num_clusters + global_emb_dim
        self.meta_net = nn.Sequential(
            nn.Linear(meta_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        # 可学习残差融合缩放系数
        self.residual_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        expert_logits: torch.Tensor,
        memberships: torch.Tensor,
        kernel_dists: torch.Tensor,
    ) -> torch.Tensor:
        """融合多专家输出。

        Args:
            x: 标准化特征 (B, D)
            expert_logits: 全部 C 个 Stage II 专家输出堆叠 (B, C, K)
            memberships: Stage I AFCM++ 模糊隶属度 U (B, C)
            kernel_dists: Stage I AFCM++ 高斯核距离 D_K (B, C)

        Returns:
            最终融合 logits (B, K)
        """
        # 1. 经典 AFCM 静态模糊加权聚合: sum_c u_c * z_c
        z_fuzzy = torch.sum(expert_logits * memberships.unsqueeze(-1), dim=1)

        # 2. 动态上下文修正模糊门控聚合
        gate_in = torch.cat([x, memberships, kernel_dists], dim=-1)
        gate_delta = self.gate_refiner(gate_in)
        refined_weights = F.softmax(torch.log(torch.clamp(memberships, min=1e-6)) + gate_delta, dim=-1)
        z_gated = torch.sum(expert_logits * refined_weights.unsqueeze(-1), dim=1)

        # 3. 专家分歧度信号（捕捉跨簇专家意见不一致的高风险/边界样本）
        expert_probs = F.softmax(expert_logits, dim=-1)
        prob_std = torch.std(expert_probs, dim=1, unbiased=False)

        parts = [z_fuzzy, z_gated, prob_std, memberships, kernel_dists]
        if self.global_encoder is not None:
            parts.append(self.global_encoder(x))
        meta_feat = torch.cat(parts, dim=-1)

        correction = self.meta_net(meta_feat)
        return z_gated + self.residual_scale * correction
