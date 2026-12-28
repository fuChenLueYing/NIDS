"""Deep-DFC: 可微深度度量双池各向异性模糊原型聚类引擎 (v2.0.1)。

核心机制：
  1. 保留径向范数的深度度量投影 + **原型级逐维各向异性精度矩阵** (Per-Prototype Diagonal Precision):
     d_ik^2 = sum_m gamma_{k,m} * (z_{i,m} - p_{k,m})^2，彻底告别固定各向同性欧氏距离与超球面归一化导致的 OOD 折叠；
  2. 语义解耦双池可学习原型：正常业务多原型池 P_benign (默认 6) + 攻击行为多原型池 P_attack (默认 12)，
     配原型级可学习 Student-t 重尾自由度 nu_k >= 1；
  3. 防坍缩双池分离正则损失 (`DeepDfcLoss`)：Pull/Push Margin + 池内负载均衡 KL + 原型分离；
  4. **数据驱动四重防投毒在线 EMA 自适应**：在独立验证集上自动校准每原型半径、自适应模糊熵门限与
     正常置信度门限，实现「温和正常业务漂移有效吸收」与「攻击投毒极高拒绝」的实战平衡。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DeepDfcOutput:
    """Deep-DFC 前向传播输出的结构化模糊原型与异常几何信号。"""

    embedding: torch.Tensor          # 度量空间表示 z: (B, metric_dim)
    memberships: torch.Tensor        # 全体原型各向异性 Student-t 软模糊隶属度 u: (B, P)
    squared_dists: torch.Tensor      # 到全体原型的各向异性加权平方距离 d_M^2: (B, P)
    min_benign_dist: torch.Tensor    # 到最近正常业务原型的各向异性距离: (B,)
    min_attack_dist: torch.Tensor    # 到最近攻击原型的各向异性距离: (B,)
    fuzzy_entropy: torch.Tensor      # 归一化模糊隶属香农熵 H(u)/log(P) in [0, 1]: (B,)
    benign_pool_mass: torch.Tensor   # 归属正常业务原型池的总模糊隶属度: (B,)
    nearest_proto_idx: torch.Tensor  # 最近原型索引: (B,)
    proto_context: torch.Tensor      # 模糊加权原型残差上下文特征: (B, metric_dim + P)


@dataclass
class EmaUpdateReport:
    """在线无标注 EMA 原型自适应单批防投毒审计报告。"""

    total_seen: int
    accepted_count: int
    rejected_low_confidence: int
    rejected_high_entropy: int
    rejected_out_of_radius: int
    max_anchor_drift: float


class DeepDfcPrototypeLayer(nn.Module):
    """端到端可微双池各向异性 Student-t 深度度量模糊原型层（支持在线防投毒 EMA 自适应）。"""

    anchor_prototypes: torch.Tensor
    benign_proto_radius: torch.Tensor
    benign_entropy_p90: torch.Tensor
    benign_prob_threshold: torch.Tensor
    ema_updates_applied: torch.Tensor

    def __init__(
        self,
        in_dim: int,
        metric_dim: int = 64,
        num_benign_prototypes: int = 6,
        num_attack_prototypes: int = 12,
        init_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.metric_dim = int(metric_dim)
        self.num_benign = int(num_benign_prototypes)
        self.num_attack = int(num_attack_prototypes)
        self.num_prototypes = self.num_benign + self.num_attack

        # 深度度量投影头：使用线性 + SiLU + 温和残差缩放，不强行球面归一以保留分布外样本的径向偏离信号
        self.projector = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, metric_dim),
            nn.SiLU(),
            nn.Linear(metric_dim, metric_dim),
        )

        # 双池可学习原型中心：[0 .. num_benign-1] 为正常业务池，[num_benign .. P-1] 为攻击行为池
        init_protos = torch.randn(self.num_prototypes, metric_dim) * init_scale
        self.prototypes = nn.Parameter(init_protos)

        # 原型级逐维各向异性精度参数 (P, metric_dim): gamma_{k,m} = softplus(raw_diag_prec) + 0.1
        # 每个原型可针对不同隐维度学习独立椭圆度量权重（真各向异性马氏核）
        self.raw_diag_prec = nn.Parameter(torch.zeros(self.num_prototypes, metric_dim))

        # 每个原型独立可学习的 Student-t 重尾自由度 nu_k = softplus(raw_dof) + 1.0
        self.raw_dof = nn.Parameter(torch.full((self.num_prototypes,), 1.0))

        # 在线 EMA 防投毒状态缓冲区（训练后由校准步骤在验证集正常流上标定）
        self.register_buffer("anchor_prototypes", init_protos.detach().clone())
        self.register_buffer("benign_proto_radius", torch.full((self.num_benign,), 3.0))
        self.register_buffer("benign_entropy_p90", torch.tensor(0.95))
        self.register_buffer("benign_prob_threshold", torch.tensor(0.92))
        self.register_buffer("ema_updates_applied", torch.tensor(0, dtype=torch.long))

    def encode_metric(self, h: torch.Tensor) -> torch.Tensor:
        """将骨干隐特征投影到保留径向离群信号的紧致度量空间 z (B, metric_dim)。"""
        # 温和 tanh 软界在 [-6, 6] 防止梯度爆炸，同时保留充分的径向距离动态范围识别 OOD
        return 6.0 * torch.tanh(self.projector(h) / 4.0)

    def _anisotropic_sq_dists(self, z: torch.Tensor, prototypes: torch.Tensor | None = None) -> torch.Tensor:
        """计算逐原型、逐维各向异性加权平方距离 d_M^2(z_i, p_k) = sum_m gamma_{k,m} (z_{i,m} - p_{k,m})^2。"""
        protos = self.prototypes if prototypes is None else prototypes
        prec = F.softplus(self.raw_diag_prec[: protos.size(0)]) + 0.1  # (P, d) > 0
        # 向量化展开避免显式 (B, P, d) 巨型广播显存开销：
        # sum_m prec_{k,m} (z_{i,m}^2 - 2 z_{i,m} p_{k,m} + p_{k,m}^2)
        z_sq = z * z  # (B, d)
        term1 = torch.matmul(z_sq, prec.t())                           # (B, P)
        term2 = -2.0 * torch.matmul(z, (prec * protos).t())            # (B, P)
        term3 = torch.sum(prec * protos * protos, dim=-1).unsqueeze(0)  # (1, P)
        return torch.clamp(term1 + term2 + term3, min=0.0)

    def forward(self, h: torch.Tensor) -> DeepDfcOutput:
        """计算各向异性 Student-t 模糊隶属度、双池距离、模糊香农熵与原型残差上下文。"""
        z = self.encode_metric(h)  # (B, d)
        sq_dists = self._anisotropic_sq_dists(z)  # (B, P)

        # 原型级可学习各向异性 Student-t 重尾核软分配（按维度均值归一化防止高维距离坍缩）
        dof = F.softplus(self.raw_dof) + 1.0  # (P,) >= 1.0
        norm_sq = sq_dists / float(self.metric_dim) * 4.0
        kernel_q = torch.pow(1.0 + norm_sq / dof.unsqueeze(0), -0.5 * (dof.unsqueeze(0) + 1.0))
        memberships = kernel_q / torch.clamp(kernel_q.sum(dim=-1, keepdim=True), min=1e-12)

        # 双池几何异常信号（按 sqrt(metric_dim) 归一化使欧氏/马氏距离尺度与维度无关）
        dists = torch.sqrt(sq_dists / float(self.metric_dim) + 1e-8)
        benign_dists = dists[:, : self.num_benign]
        attack_dists = dists[:, self.num_benign :]
        min_benign_dist = torch.min(benign_dists, dim=-1).values
        min_attack_dist = torch.min(attack_dists, dim=-1).values
        nearest_proto_idx = torch.argmin(dists, dim=-1)

        # 归一化模糊隶属香农熵 H(u) / log(P) in [0, 1]
        log_p = math.log(float(self.num_prototypes))
        fuzzy_entropy = -torch.sum(
            memberships * torch.log(torch.clamp(memberships, min=1e-8)), dim=-1
        ) / max(log_p, 1e-6)
        benign_pool_mass = torch.sum(memberships[:, : self.num_benign], dim=-1)

        # 模糊加权重构残差 + 软隶属度拼接作为下游模糊门控上下文
        weighted_proto = torch.matmul(memberships, self.prototypes)  # (B, d)
        residual = z - weighted_proto
        proto_context = torch.cat([residual, memberships], dim=-1)

        return DeepDfcOutput(
            embedding=z,
            memberships=memberships,
            squared_dists=sq_dists,
            min_benign_dist=min_benign_dist,
            min_attack_dist=min_attack_dist,
            fuzzy_entropy=fuzzy_entropy,
            benign_pool_mass=benign_pool_mass,
            nearest_proto_idx=nearest_proto_idx,
            proto_context=proto_context,
        )

    @torch.no_grad()
    def calibrate_benign_anchors(
        self,
        z_benign: torch.Tensor,
        fuzzy_entropy_benign: torch.Tensor | None = None,
        benign_probs_val: torch.Tensor | None = None,
        percentile: float = 95.0,
    ) -> None:
        """训练收敛后，在验证集正常流量上锁定正常原型锚点、每原型各向异性安全半径与自适应 EMA 门限。"""
        self.anchor_prototypes.copy_(self.prototypes.detach())
        if z_benign.numel() == 0:
            return
        device = self.prototypes.device
        zb = z_benign.to(device)
        sq_b = self._anisotropic_sq_dists(zb, self.prototypes[: self.num_benign].detach())
        dists = torch.sqrt(sq_b / float(self.metric_dim) + 1e-8)  # (N, P_b)
        nearest = torch.argmin(dists, dim=-1)
        min_d = dists.gather(1, nearest.unsqueeze(1)).squeeze(1)
        global_r = float(torch.quantile(min_d, percentile / 100.0).item()) if len(min_d) > 0 else 2.0

        radii = torch.full((self.num_benign,), max(global_r, 0.25), device=device)
        for k in range(self.num_benign):
            mask_k = nearest == k
            if int(mask_k.sum().item()) >= 16:
                radii[k] = max(float(torch.quantile(min_d[mask_k], percentile / 100.0).item()), 0.20)
        self.benign_proto_radius.copy_(radii)

        if fuzzy_entropy_benign is not None and fuzzy_entropy_benign.numel() > 0:
            ent_q = float(torch.quantile(fuzzy_entropy_benign.to(device), 0.90).item())
            self.benign_entropy_p90.fill_(min(max(ent_q, 0.45), 0.99))

        if benign_probs_val is not None and benign_probs_val.numel() > 0:
            # 保护门槛至少 0.90，取验证集正常流中位置信与 0.92 的稳健界，既允许温和正常漂移吸收又严防攻击混入
            p_q = float(torch.quantile(benign_probs_val.to(device), 0.35).item())
            self.benign_prob_threshold.fill_(min(max(p_q, 0.90), 0.985))

        self.ema_updates_applied.zero_()

    @torch.no_grad()
    def update_benign_prototypes_ema(
        self,
        z_batch: torch.Tensor,
        benign_probs: torch.Tensor,
        fuzzy_entropy: torch.Tensor,
        *,
        ema_decay: float = 0.005,
        min_benign_prob: float | None = None,
        max_fuzzy_entropy: float | None = None,
        max_radius_multiplier: float = 1.25,
        max_anchor_drift: float = 0.45,
        conformal_accepted: torch.Tensor | None = None,
    ) -> EmaUpdateReport:
        """带严格四重防投毒护栏的在线无标注流式 EMA 正常原型自适应更新。

        护栏 1：双高置信 Benign 门限（默认采用验证集标定的 `benign_prob_threshold >= 0.90`）
        护栏 2：自适应低模糊熵门限（默认采用验证集 90 分位 `benign_entropy_p90`）+ 可选 Conformal 校验
        护栏 3：各向异性安全扩张半径校验 (`d <= max_radius_multiplier * r_k`)
        护栏 4：单步微幅 EMA + 相对训练锚点最大漂移硬球投影 (`<= max_anchor_drift`)
        """
        device = self.prototypes.device
        z = z_batch.detach().to(device)
        p_b = benign_probs.detach().to(device)
        ent = fuzzy_entropy.detach().to(device)
        total = int(z.size(0))
        if total == 0:
            return EmaUpdateReport(0, 0, 0, 0, 0, 0.0)

        prob_thr = (
            float(min_benign_prob)
            if min_benign_prob is not None
            else float(self.benign_prob_threshold.item())
        )
        ent_thr = (
            float(max_fuzzy_entropy)
            if max_fuzzy_entropy is not None
            else float(self.benign_entropy_p90.item())
        )

        benign_protos = self.prototypes.data[: self.num_benign]
        sq_b = self._anisotropic_sq_dists(z, benign_protos)
        dists = torch.sqrt(sq_b / float(self.metric_dim) + 1e-8)  # (B, P_b)
        min_d, nearest_k = torch.min(dists, dim=-1)
        radii_per_sample = self.benign_proto_radius[nearest_k]

        pass_conf = p_b >= prob_thr
        if conformal_accepted is not None:
            pass_conf = pass_conf & conformal_accepted.detach().to(device).bool()
        pass_ent = pass_conf & (ent <= ent_thr)
        pass_rad = pass_ent & (min_d <= radii_per_sample * max_radius_multiplier)

        rej_conf = int((~pass_conf).sum().item())
        rej_ent = int((pass_conf & (~pass_ent)).sum().item())
        rej_rad = int((pass_ent & (~pass_rad)).sum().item())
        accepted = int(pass_rad.sum().item())

        if accepted > 0:
            z_acc = z[pass_rad]
            k_acc = nearest_k[pass_rad]
            d_acc = min_d[pass_rad]
            for k in range(self.num_benign):
                mask_k = k_acc == k
                cnt_k = int(mask_k.sum().item())
                if cnt_k == 0:
                    continue
                mean_z = z_acc[mask_k].mean(dim=0)
                eff_lr = min(ema_decay * math.sqrt(cnt_k), ema_decay * 5.0)
                candidate = (1.0 - eff_lr) * benign_protos[k] + eff_lr * mean_z

                # 硬锚点漂移限幅球投影：||p_k - anchor_k||_2 <= max_anchor_drift
                anchor_k = self.anchor_prototypes[k]
                delta = candidate - anchor_k
                drift_norm = torch.norm(delta, p=2)
                if drift_norm > max_anchor_drift:
                    candidate = anchor_k + delta * (max_anchor_drift / (drift_norm + 1e-8))
                benign_protos[k].copy_(candidate)

                mean_d = float(d_acc[mask_k].mean().item())
                new_r = (1.0 - eff_lr) * float(self.benign_proto_radius[k].item()) + eff_lr * (
                    mean_d * 1.35
                )
                self.benign_proto_radius[k] = max(min(new_r, 6.0), 0.25)

            self.ema_updates_applied += accepted

        current_drift = float(
            torch.norm(
                self.prototypes.data[: self.num_benign] - self.anchor_prototypes[: self.num_benign],
                p=2,
                dim=-1,
            )
            .max()
            .item()
        )
        return EmaUpdateReport(
            total_seen=total,
            accepted_count=accepted,
            rejected_low_confidence=rej_conf,
            rejected_high_entropy=rej_ent,
            rejected_out_of_radius=rej_rad,
            max_anchor_drift=current_drift,
        )

    @torch.no_grad()
    def reset_ema_to_anchor(self) -> None:
        """一键将在线 EMA 微调过的正常原型回滚至训练锁定锚点。"""
        self.prototypes.data.copy_(self.anchor_prototypes)
        self.ema_updates_applied.zero_()

    def export_ema_state(self) -> dict[str, Any]:
        """导出可 JSON 序列化的原型锚点、逐维各向异性精度摘要与在线自适应状态。"""
        return {
            "num_benign": self.num_benign,
            "num_attack": self.num_attack,
            "metric_dim": self.metric_dim,
            "prototypes": self.prototypes.detach().cpu().tolist(),
            "anchor_prototypes": self.anchor_prototypes.detach().cpu().tolist(),
            "benign_proto_radius": self.benign_proto_radius.detach().cpu().tolist(),
            "benign_entropy_p90": float(self.benign_entropy_p90.item()),
            "benign_prob_threshold": float(self.benign_prob_threshold.item()),
            "ema_updates_applied": int(self.ema_updates_applied.item()),
        }


class DeepDfcLoss(nn.Module):
    """Deep-DFC 防原型坍缩、双池分离与逐维精度正则损失。"""

    def __init__(
        self,
        margin: float = 0.85,
        pull_weight: float = 0.25,
        push_weight: float = 0.35,
        balance_weight: float = 0.15,
        sep_weight: float = 0.05,
        min_proto_sep: float = 0.75,
        prec_reg_weight: float = 0.02,
    ) -> None:
        super().__init__()
        self.margin = float(margin)
        self.pull_weight = float(pull_weight)
        self.push_weight = float(push_weight)
        self.balance_weight = float(balance_weight)
        self.sep_weight = float(sep_weight)
        self.min_proto_sep = float(min_proto_sep)
        self.prec_reg_weight = float(prec_reg_weight)

    def forward(
        self,
        dfc_out: DeepDfcOutput,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
        num_benign: int,
        raw_diag_prec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        is_benign = targets == 0
        is_attack = ~is_benign
        zero = dfc_out.min_benign_dist.new_tensor(0.0)

        pull_loss = zero
        push_loss = zero
        if bool(is_benign.any()):
            d_b_to_b = dfc_out.min_benign_dist[is_benign]
            d_b_to_a = dfc_out.min_attack_dist[is_benign]
            pull_loss = pull_loss + torch.mean(d_b_to_b)
            push_loss = push_loss + torch.mean(F.relu(self.margin - (d_b_to_a - d_b_to_b)))

        if bool(is_attack.any()):
            d_a_to_a = dfc_out.min_attack_dist[is_attack]
            d_a_to_b = dfc_out.min_benign_dist[is_attack]
            pull_loss = pull_loss + torch.mean(d_a_to_a)
            push_loss = push_loss + torch.mean(F.relu(self.margin - (d_a_to_b - d_a_to_a)))

        balance_loss = zero
        if bool(is_benign.any()) and num_benign > 1:
            u_b = dfc_out.memberships[is_benign, :num_benign]
            u_b_norm = u_b / torch.clamp(u_b.sum(dim=-1, keepdim=True), min=1e-8)
            avg_u_b = torch.clamp(u_b_norm.mean(dim=0), min=1e-6)
            balance_loss = balance_loss + torch.sum(
                avg_u_b * torch.log(avg_u_b * float(num_benign))
            )

        num_attack = prototypes.size(0) - num_benign
        if bool(is_attack.any()) and num_attack > 1:
            u_a = dfc_out.memberships[is_attack, num_benign:]
            u_a_norm = u_a / torch.clamp(u_a.sum(dim=-1, keepdim=True), min=1e-8)
            avg_u_a = torch.clamp(u_a_norm.mean(dim=0), min=1e-6)
            balance_loss = balance_loss + torch.sum(
                avg_u_a * torch.log(avg_u_a * float(num_attack))
            )

        p_dists = torch.cdist(prototypes, prototypes, p=2)
        eye = torch.eye(prototypes.size(0), device=prototypes.device, dtype=torch.bool)
        off_diag = p_dists.masked_select(~eye)
        sep_loss = torch.mean(F.relu(self.min_proto_sep - off_diag))

        # 温和 L2 约束逐维精度参数，防止正常原型盆地在跨时段/协变量偏移下收缩过窄
        prec_reg = (
            torch.mean(raw_diag_prec * raw_diag_prec) if raw_diag_prec is not None else zero
        )

        return (
            self.pull_weight * pull_loss
            + self.push_weight * push_loss
            + self.balance_weight * balance_loss
            + self.sep_weight * sep_loss
            + self.prec_reg_weight * prec_reg
        )
