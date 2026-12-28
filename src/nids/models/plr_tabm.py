"""PLR 周期数值嵌入与 ICLR 2025 TabM 参数共享集成骨干网络。

核心参考理论：
  - Periodic Numerical Embeddings (Gorishniy et al., NeurIPS 2022): 将每维连续流量数值特征
    映射到高频周期基 [sin(2*pi*w*x), cos(2*pi*w*x)]，大幅增强神经网络对协议硬阈值（端口/TTL/窗口）的敏感度；
  - TabM (ICLR 2025): 参数高效 BatchEnsemble 架构，利用共享权重矩阵 + K 组轻量化 Rank-1 缩放适配器
    并行产出 K 路多样化隐表示与集成不确定性，几乎不增加显存与推理延迟。
  - 原生缺失掩码融合：显式接收二值 missing_mask，使深度分支感知跨库/跨传感器缺失边界而不被假填值误导。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PeriodicNumericalEmbedding(nn.Module):
    """面向网络流重尾连续特征与显式缺失掩码的周期数值嵌入层 (PLR-Mask)。"""

    def __init__(
        self,
        in_features: int,
        num_frequencies: int = 8,
        embed_dim: int = 192,
        freq_init_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.num_frequencies = int(num_frequencies)
        self.embed_dim = int(embed_dim)

        # 每维特征独立可学习周期频率 (D, F)
        self.frequencies = nn.Parameter(
            torch.randn(in_features, num_frequencies) * freq_init_scale
        )
        # 将每维的 [sin, cos] (2F) 压缩为局部低维表示，再与原始特征和缺失掩码融合
        self.per_feat_proj = nn.Linear(in_features * (2 * num_frequencies), embed_dim)
        self.raw_and_mask_proj = nn.Linear(in_features * 2, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 标准化后的连续特征 (B, D)
            missing_mask: 二值缺失掩码 (B, D)，1.0 表示原始缺失
        Returns:
            嵌入表示 (B, embed_dim)
        """
        # 缺失位置在进入周期映射前保持 0，防止噪声相位干扰
        x_clean = x * (1.0 - missing_mask)
        angles = (2.0 * math.pi) * x_clean.unsqueeze(-1) * self.frequencies.unsqueeze(0)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        # 缺失槽位的周期响应清零，由 missing_mask 支路显式表达缺失态
        periodic = periodic * (1.0 - missing_mask).unsqueeze(-1)
        periodic_flat = periodic.reshape(x.size(0), -1)

        h_periodic = self.act(self.per_feat_proj(periodic_flat))
        h_linear = self.raw_and_mask_proj(torch.cat([x_clean, missing_mask], dim=-1))
        return self.norm(h_periodic + h_linear)


class BatchEnsembleLinear(nn.Module):
    """TabM 参数高效 BatchEnsemble 线性层：共享主权重 W + K 组轻量化 Rank-1 缩放向量 (R, S)。"""

    def __init__(self, in_dim: int, out_dim: int, ensemble_size: int = 8) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.ensemble_size = int(ensemble_size)

        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, out_dim))
        # Rank-1 乘法适配器：围绕 1.0 小扰动初始化以维持多样化但稳健的初始视角
        self.r = nn.Parameter(torch.ones(ensemble_size, in_dim) + 0.08 * torch.randn(ensemble_size, in_dim))
        self.s = nn.Parameter(torch.ones(ensemble_size, out_dim) + 0.08 * torch.randn(ensemble_size, out_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, K, in_dim)
        Returns:
            (B, K, out_dim)
        """
        scaled_in = x * self.r.unsqueeze(0)
        out = F.linear(scaled_in, self.weight)
        return out * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMResBlock(nn.Module):
    """TabM 残差块（BatchEnsembleLinear + LayerNorm + SiLU + Dropout）。"""

    def __init__(self, dim: int, ensemble_size: int = 8, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = BatchEnsembleLinear(dim, dim, ensemble_size=ensemble_size)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = BatchEnsembleLinear(dim, dim, ensemble_size=ensemble_size)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.act(self.fc1(self.norm1(x))))
        h = self.dropout(self.fc2(self.norm2(h)))
        return x + h


class PlrTabMBackbone(nn.Module):
    """完整的 PLR + TabM 参数共享深度集成骨干网络。"""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 192,
        num_blocks: int = 3,
        ensemble_size: int = 8,
        num_frequencies: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.ensemble_size = int(ensemble_size)

        self.plr = PeriodicNumericalEmbedding(
            in_features=in_features,
            num_frequencies=num_frequencies,
            embed_dim=hidden_dim,
        )
        # 为每个集成成员注入轻量化视角偏移，打破初始对称性
        self.member_bias = nn.Parameter(0.05 * torch.randn(1, ensemble_size, hidden_dim))
        self.blocks = nn.ModuleList(
            [
                TabMResBlock(hidden_dim, ensemble_size=ensemble_size, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head = BatchEnsembleLinear(hidden_dim, num_classes, ensemble_size=ensemble_size)

    def forward(
        self,
        x: torch.Tensor,
        missing_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播。

        Returns:
            pooled_repr: 集成平均隐表示 (B, hidden_dim)
            member_logits: K 路独立成员 logits (B, K_ens, num_classes)
            ensemble_disagreement: 集成成员预测分歧度（认知不确定性代理）(B,)
        """
        base = self.plr(x, missing_mask)
        h = base.unsqueeze(1).expand(-1, self.ensemble_size, -1) + self.member_bias
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)

        member_logits = self.head(h)  # (B, K_ens, num_classes)
        member_probs = F.softmax(member_logits, dim=-1)
        # 成员间概率方差作为 Epistemic Uncertainty 信号（对抗/OOD 样本成员分歧骤升）
        ens_var = torch.var(member_probs, dim=1, unbiased=False).mean(dim=-1)
        pooled_repr = h.mean(dim=1)
        return pooled_repr, member_logits, ens_var
