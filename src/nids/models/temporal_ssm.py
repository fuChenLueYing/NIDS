"""线性 O(L) 选择性状态空间模块 (Mamba-Inspired Selective-SSM)。

双模态协同设计：
  1. 跨协议层特征家族状态空间扫描 (`FeatureGroupSelectiveSsm`)：
     将 76 维特征按 7 大语义家族（基础流 -> 体量 -> 速率 -> TCP标志 -> L7加密 -> 包长/RTT/TTL -> 归纳图谱）
     拆分为 L=7 的语义 Token 序列，通过输入依赖选择性状态衰减 (Delta_t, B_t, C_t) 捕捉跨协议层长程耦合，
     单条流即可零标签泄漏端到端推理且 100% 兼容 ONNX 静态图导出；
  2. 在线多流滑动窗口状态空间追踪器 (`OnlineFlowSequenceSsm`)：
     实时部署时对连续流窗口 (B, L, d) 做 O(L) 递推，专门捕捉低慢渗透 (Infiltration) 与周期性 C2 心跳。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nids.features.schema import CANONICAL_FEATURE_DIM, FEATURE_GROUP_SLICES


class SelectiveSsmBlock(nn.Module):
    """纯 PyTorch / ONNX 兼容的选择性状态空间块 (Selective State-Space Model)。

    状态更新方程：
      decay_t = exp(-softplus(W_delta x_t) * exp(A_log))
      h_t     = decay_t * h_{t-1} + (1 - decay_t) * (B_t * u_t)
      y_t     = C_t * h_t + D * u_t
    """

    def __init__(self, d_model: int, d_state: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.delta_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_state)
        self.c_proj = nn.Linear(d_model, d_state)

        # 对角稳定状态衰减参数 A > 0
        self.a_log = nn.Parameter(torch.linspace(-1.5, 0.5, d_state))
        self.skip_d = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            (B, L, d_model)
        """
        bsz, seq_len, _ = x.shape
        x_norm = self.norm(x)
        u, gate = self.in_proj(x_norm).chunk(2, dim=-1)
        u = F.silu(u)
        gate = F.silu(gate)

        # 输入依赖选择性门控参数
        delta = F.softplus(self.delta_proj(u))        # (B, L, d_model)
        b_gate = torch.tanh(self.b_proj(u))           # (B, L, d_state)
        c_gate = self.c_proj(u)                       # (B, L, d_state)
        a_rate = torch.exp(self.a_log).view(1, 1, self.d_state)  # (1, 1, d_state)

        # 线性 O(L) 选择性状态递推（固定长度短序列展开完全 ONNX 友好）
        state = x.new_zeros((bsz, self.d_model, self.d_state))
        outputs: list[torch.Tensor] = []
        for t in range(seq_len):
            u_t = u[:, t, :]                                      # (B, d_model)
            dt_t = delta[:, t, :].unsqueeze(-1)                   # (B, d_model, 1)
            decay = torch.exp(-dt_t * a_rate)                     # (B, d_model, d_state)
            inp = u_t.unsqueeze(-1) * b_gate[:, t, :].unsqueeze(1)
            state = decay * state + (1.0 - decay) * inp
            y_t = torch.sum(state * c_gate[:, t, :].unsqueeze(1), dim=-1) + self.skip_d * u_t
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1) * gate
        return x + self.dropout(self.out_proj(y))


class FeatureGroupSelectiveSsm(nn.Module):
    """跨 7 大协议特征家族的选择性状态空间编码器（兼容任意输入维度，76 维时自动按 7 家族切片）。"""

    def __init__(
        self,
        in_features: int,
        d_model: int = 64,
        d_state: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.d_model = int(d_model)

        if in_features == CANONICAL_FEATURE_DIM:
            self.group_slices: tuple[tuple[int, int], ...] = tuple(FEATURE_GROUP_SLICES.values())
        else:
            # 对 native 模式或单元测试任意特征维度自动均匀切分为 4 组 Token
            num_groups = min(4, max(2, in_features))
            step = max(1, in_features // num_groups)
            slices: list[tuple[int, int]] = []
            start = 0
            for g in range(num_groups):
                end = in_features if g == num_groups - 1 else min(in_features, start + step)
                if start < end:
                    slices.append((start, end))
                start = end
            self.group_slices = tuple(slices)

        self.num_tokens = len(self.group_slices)
        # 每组接收 [组内标准化特征, 组内缺失掩码] 双倍维度
        self.group_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear((end - start) * 2, d_model),
                    nn.LayerNorm(d_model),
                    nn.SiLU(),
                )
                for start, end in self.group_slices
            ]
        )
        self.pos_embed = nn.Parameter(0.02 * torch.randn(1, self.num_tokens, d_model))
        self.ssm_fwd = SelectiveSsmBlock(d_model=d_model, d_state=d_state, dropout=dropout)
        self.ssm_bwd = SelectiveSsmBlock(d_model=d_model, d_state=d_state, dropout=dropout)
        self.pool_norm = nn.LayerNorm(d_model * 2)

    def forward(self, x: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, D)
            missing_mask: (B, D)
        Returns:
            跨协议层状态空间聚合表征 (B, d_model * 2)
        """
        tokens: list[torch.Tensor] = []
        for (start, end), proj in zip(self.group_slices, self.group_projs, strict=True):
            xg = x[:, start:end] * (1.0 - missing_mask[:, start:end])
            mg = missing_mask[:, start:end]
            tokens.append(proj(torch.cat([xg, mg], dim=-1)))

        seq = torch.stack(tokens, dim=1) + self.pos_embed  # (B, L, d_model)
        h_fwd = self.ssm_fwd(seq)
        # 反向扫描：输入翻转后 [L-1 -> 0]，out_rev[:, -1] 聚合全部反向历史；再翻转对齐原位置则 h_bwd[:, 0] 为完整反向终态
        h_bwd_rev = self.ssm_bwd(torch.flip(seq, dims=[1]))
        h_bwd = torch.flip(h_bwd_rev, dims=[1])

        # 融合前向/反向全序列均值与完整终端隐藏态，避免局部位置偏差并保证双向全视野覆盖
        fwd_summary = 0.5 * (h_fwd.mean(dim=1) + h_fwd[:, -1, :])
        bwd_summary = 0.5 * (h_bwd.mean(dim=1) + h_bwd_rev[:, -1, :])
        pooled = torch.cat([fwd_summary, bwd_summary], dim=-1)
        return self.pool_norm(pooled)
