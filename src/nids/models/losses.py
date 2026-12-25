"""针对网络安全严重类别不平衡问题的现代损失函数（Focal Loss + Class-Balanced + Soft Weighting）。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_weights(
    y: np.ndarray,
    num_classes: int,
    beta: float = 0.999,
    max_weight: float = 12.0,
) -> torch.Tensor:
    """计算基于有效样本数 (Effective Number of Samples, CVPR 2019) 的平滑类别权重。

    相比朴素反频率加权（会导致极少数攻击类梯度爆炸），有效样本数权重在提升稀缺类
    （如 Shellcode / Worms / Backdoor / WebAttack）召回率的同时保持整体误报率极低。
    """
    counts = np.bincount(y.astype(np.int64), minlength=num_classes).astype(np.float64)
    weights = np.ones(num_classes, dtype=np.float64)
    present = counts > 0
    if np.any(present):
        effective_num = 1.0 - np.power(beta, np.minimum(counts[present], 1e6))
        raw = (1.0 - beta) / np.maximum(effective_num, 1e-12)
        # 温和平方根阻尼 + 均值归一化，平衡 Precision 与 Macro-F1
        raw = np.sqrt(raw)
        raw = raw / np.mean(raw)
        weights[present] = np.clip(raw, 0.25, max_weight)
        weights[~present] = 0.0
    return torch.tensor(weights, dtype=torch.float32)


class WeightedFocalLoss(nn.Module):
    """支持类别权重、标签平滑与 AFCM 模糊样本加权的 Multi-Class Focal Loss。"""

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.03,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.to(torch.float32))
        else:
            self.class_weights = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """计算加权 Focal Loss。

        Args:
            logits: 模型原始输出 (B, K)
            targets: 整数类别标签 (B,)
            sample_weights: 可选模糊隶属度样本权重 (B,)
        """
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        # 真实类别对应的预测概率 p_t，用于计算聚焦因子 (1 - p_t)^gamma
        pt = probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        focal_factor = torch.pow(torch.clamp(1.0 - pt, min=1e-6), self.gamma)

        # 带标签平滑的交叉熵
        if self.label_smoothing > 0.0:
            with torch.no_grad():
                smooth_target = torch.full_like(
                    log_probs, self.label_smoothing / max(num_classes - 1, 1)
                )
                smooth_target.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
            ce_loss = -torch.sum(smooth_target * log_probs, dim=-1)
        else:
            ce_loss = F.nll_loss(log_probs, targets, reduction="none")

        loss = focal_factor * ce_loss

        if self.class_weights is not None:
            alpha_t = self.class_weights.to(logits.device)[targets]
            loss = loss * alpha_t

        if sample_weights is not None:
            w = torch.clamp(sample_weights.to(logits.dtype), min=1e-4)
            return torch.sum(loss * w) / torch.clamp(torch.sum(w), min=1e-6)

        return torch.mean(loss)
