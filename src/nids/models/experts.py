"""Stage II: 面向表格型网络流特征的残差通道注意力专家网络 (SE-ResMLP Expert)。

相比旧版 `keras_stage2.py`（单隐层 14 神经元 + bipolar_sigmoid + MSE 回归），
每个 AFCM 模糊簇专家均升级为深度残差特征注意力网络：
  - LayerNorm + SiLU 激活（无梯度消失，适配异构流量特征尺度）；
  - Squeeze-and-Excitation (SE) 特征重标定门控（自动聚焦当前簇最具判别力的特征子集）；
  - 残差跳连 + Dropout 正则化，支持稳定训练深层表征且推理耗时亚毫秒级。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEResTabularBlock(nn.Module):
    """表格特征残差 + Squeeze-and-Excitation 通道注意力模块。"""

    def __init__(self, hidden_dim: int, dropout: float = 0.2, se_reduction: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        bottleneck = max(hidden_dim // se_reduction, 16)
        self.se = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop(self.act(self.fc1(h)))
        h = self.fc2(h)
        # 逐样本特征通道注意力加权
        gate = self.se(h)
        return x + h * gate


class SEResTabularExpert(nn.Module):
    """AFCM-MoE Stage II 单个模糊子空间专家网络。"""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 192,
        num_blocks: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [SEResTabularBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回类别 logits，形状 (B, num_classes)。"""
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        h = self.head_norm(h)
        return self.classifier(h)
