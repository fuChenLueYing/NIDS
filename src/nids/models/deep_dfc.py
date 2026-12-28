"""Deep-DFC: 可微深度度量双池模糊原型聚类引擎（重构版方案 B 核心原创算法）。

设计哲学：
  彻底摒弃传统两阶段固定欧氏距离 AFCM 的时代局限，仅保留「网络流量行为流形具有重叠模糊性、
  每条流以软隶属度归属多个行为原型、远离全部正常原型即为未知异常」这一核心思想，
  用 2025-2026 深度度量学习与重尾 Student-t 核进行端到端重构：
    1. 端到端深度度量隐空间编码 + 原型级可学习各向异性自由度 nu_k（Student-t 重尾核天然抗 DDoS 极值）；
    2. 语义解耦双池原型：正常业务多原型池 P_benign（覆盖 HTTPS/DNS/QUIC/长连接/大下载等正常基线）
       与攻击行为多原型池 P_attack（覆盖 DDoS/扫描/渗透/WebAttack/C2 等攻击流形）；
    3. 三位一体原生零日与对抗逃逸几何防线：最近正常原型距离 d_min^benign + 归一化模糊隶属熵 H(u)
       + 正常原型池质量 mass_benign；
    4. 防原型坍缩组合正则损失（Supervised Dual-Pool Margin + Batch 负载均衡 KL + 原型间距分离）；
    5. 带严格四重防投毒护栏的在线无标注流式 EMA 正常原型自适应（攻克跨网段冷启动与业务概念漂移）。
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

    embedding: torch.Tensor          # 紧致度量空间表示 z: (B, metric_dim)
    memberships: torch.Tensor        # 全体原型 Student-t 软模糊隶属度 u: (B, P)
    squared_dists: torch.Tensor      # 到全体原型的欧氏平方距离 d^2: (B, P)
    min_benign_dist: torch.Tensor    # 到最近正常业务原型的距离: (B,)
    min_attack_dist: torch.Tensor    # 到最近攻击原型的距离: (B,)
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
    """端到端可微双池 Student-t 深度度量模糊原型层（支持在线防投毒 EMA 自适应）。"""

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

        # 深度度量投影头：映射至紧致归一化度量空间，彻底消除高维距离坍缩
        self.projector = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, metric_dim),
            nn.SiLU(),
            nn.Linear(metric_dim, metric_dim),
        )
        # 可学习球面半径尺度（使嵌入分布在可控超球面上，距离几何稳定）
        self.log_embed_radius = nn.Parameter(torch.tensor(math.log(2.5)))

        # 双池可学习原型中心：[0 .. num_benign-1] 为正常业务池，[num_benign .. P-1] 为攻击行为池
        init_protos = torch.randn(self.num_prototypes, metric_dim) * init_scale
        init_protos = F.normalize(init_protos, p=2, dim=-1) * 2.0
        self.prototypes = nn.Parameter(init_protos)

        # 每个原型独立可学习的 Student-t 自由度 nu_k 与核锐度尺度 scale_k（防止高维隶属度平坦化）
        self.raw_dof = nn.Parameter(torch.full((self.num_prototypes,), 1.0))
        self.raw_kernel_scale = nn.Parameter(torch.full((self.num_prototypes,), -1.2))

        # 在线 EMA 防投毒状态缓冲区（训练后由校准步骤写入正常原型的安全锚点与半径）
        self.register_buffer("anchor_prototypes", init_protos.detach().clone())
        self.register_buffer("benign_proto_radius", torch.full((self.num_benign,), 2.0))
        self.register_buffer("ema_updates_applied", torch.tensor(0, dtype=torch.long))

    def encode_metric(self, h: torch.Tensor) -> torch.Tensor:
        """将骨干隐特征投影到有界紧致度量空间 z (B, metric_dim)。"""
        z_raw = self.projector(h)
        radius = torch.clamp(torch.exp(self.log_embed_radius), min=1.0, max=6.0)
        return F.normalize(z_raw, p=2, dim=-1) * radius

    def forward(self, h: torch.Tensor) -> DeepDfcOutput:
        """计算 Student-t 模糊隶属度、双池距离、模糊香农熵与原型残差上下文。"""
        z = self.encode_metric(h)  # (B, d)
        # 向量化计算欧氏平方距离 ||z_i - p_k||^2，数值稳定避免负值
        z_sq = torch.sum(z * z, dim=-1, keepdim=True)  # (B, 1)
        p_sq = torch.sum(self.prototypes * self.prototypes, dim=-1).unsqueeze(0)  # (1, P)
        sq_dists = torch.clamp(z_sq + p_sq - 2.0 * torch.matmul(z, self.prototypes.t()), min=0.0)

        # 原型级可学习各向异性 Student-t 重尾核软分配（带锐度尺度防止模糊熵平坦）
        dof = F.softplus(self.raw_dof) + 1.0  # (P,) >= 1.0
        scale = F.softplus(self.raw_kernel_scale) + 0.08  # (P,) 初始 ~0.34，形成清晰锐利原型簇
        scaled_sq = sq_dists / (dof * scale).unsqueeze(0)
        kernel_q = torch.pow(1.0 + scaled_sq, -0.5 * (dof.unsqueeze(0) + 1.0))
        memberships = kernel_q / torch.clamp(kernel_q.sum(dim=-1, keepdim=True), min=1e-12)

        # 双池几何异常信号
        dists = torch.sqrt(sq_dists + 1e-8)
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
        percentile: float = 95.0,
    ) -> None:
        """训练收敛后，在验证集正常流量上锁定正常原型锚点与每原型安全半径 r_k。"""
        self.anchor_prototypes.copy_(self.prototypes.detach())
        if z_benign.numel() == 0:
            return
        benign_protos = self.prototypes[: self.num_benign].detach()
        dists = torch.cdist(z_benign.to(benign_protos.device), benign_protos, p=2)  # (N, P_b)
        nearest = torch.argmin(dists, dim=-1)
        min_d = dists.gather(1, nearest.unsqueeze(1)).squeeze(1)
        global_r = float(torch.quantile(min_d, percentile / 100.0).item()) if len(min_d) > 0 else 2.0

        radii = torch.full((self.num_benign,), max(global_r, 0.25), device=benign_protos.device)
        for k in range(self.num_benign):
            mask_k = nearest == k
            if int(mask_k.sum().item()) >= 16:
                radii[k] = max(float(torch.quantile(min_d[mask_k], percentile / 100.0).item()), 0.20)
        self.benign_proto_radius.copy_(radii)
        self.ema_updates_applied.zero_()

    @torch.no_grad()
    def update_benign_prototypes_ema(
        self,
        z_batch: torch.Tensor,
        benign_probs: torch.Tensor,
        fuzzy_entropy: torch.Tensor,
        *,
        ema_decay: float = 0.005,
        min_benign_prob: float = 0.985,
        max_fuzzy_entropy: float = 0.65,
        max_radius_multiplier: float = 1.25,
        max_anchor_drift: float = 0.45,
        conformal_accepted: torch.Tensor | None = None,
    ) -> EmaUpdateReport:
        """带严格四重防投毒护栏的在线无标注流式 EMA 正常原型自适应更新。

        防投毒护栏：
          1. 仅吸收双高置信 Benign 样本 (benign_probs >= min_benign_prob)；
          2. 仅吸收低模糊熵样本 (fuzzy_entropy <= max_fuzzy_entropy) 及通过 Conformal 检验的样本；
          3. 仅吸收落入现有正常原型安全扩张半径内 (d <= max_radius_multiplier * r_k) 的流；
          4. 单步微幅 EMA 更新 + 相对训练锚点的最大漂移硬限幅 (<= max_anchor_drift)，杜绝慢速投毒漂移。
        """
        device = self.prototypes.device
        z = z_batch.detach().to(device)
        p_b = benign_probs.detach().to(device)
        ent = fuzzy_entropy.detach().to(device)
        total = int(z.size(0))
        if total == 0:
            return EmaUpdateReport(0, 0, 0, 0, 0, 0.0)

        benign_protos = self.prototypes.data[: self.num_benign]
        dists = torch.cdist(z, benign_protos, p=2)  # (B, P_b)
        min_d, nearest_k = torch.min(dists, dim=-1)
        radii_per_sample = self.benign_proto_radius[nearest_k]

        pass_conf = p_b >= min_benign_prob
        if conformal_accepted is not None:
            pass_conf = pass_conf & conformal_accepted.detach().to(device).bool()
        pass_ent = pass_conf & (ent <= max_fuzzy_entropy)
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
                # 按批次有效样本数温和缩放步长，但封顶在 5*ema_decay 防单批剧烈偏移
                eff_lr = min(ema_decay * math.sqrt(cnt_k), ema_decay * 5.0)
                candidate = (1.0 - eff_lr) * benign_protos[k] + eff_lr * mean_z

                # 硬锚点漂移限幅球投影：||p_k - anchor_k||_2 <= max_anchor_drift
                anchor_k = self.anchor_prototypes[k]
                delta = candidate - anchor_k
                drift_norm = torch.norm(delta, p=2)
                if drift_norm > max_anchor_drift:
                    candidate = anchor_k + delta * (max_anchor_drift / (drift_norm + 1e-8))
                benign_protos[k].copy_(candidate)

                # 同步温和更新正常原型半径（保持下限防止收缩过度引发误报）
                mean_d = float(d_acc[mask_k].mean().item())
                new_r = (1.0 - eff_lr) * float(self.benign_proto_radius[k].item()) + eff_lr * (
                    mean_d * 1.35
                )
                self.benign_proto_radius[k] = max(min(new_r, 4.0), 0.25)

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
        """导出可 JSON 序列化的原型锚点与在线自适应状态。"""
        return {
            "num_benign": self.num_benign,
            "num_attack": self.num_attack,
            "metric_dim": self.metric_dim,
            "prototypes": self.prototypes.detach().cpu().tolist(),
            "anchor_prototypes": self.anchor_prototypes.detach().cpu().tolist(),
            "benign_proto_radius": self.benign_proto_radius.detach().cpu().tolist(),
            "ema_updates_applied": int(self.ema_updates_applied.item()),
        }


class DeepDfcLoss(nn.Module):
    """Deep-DFC 防原型坍缩与双池分离组合正则损失。

    组成：
      1. Dual-Pool Pull/Push Margin Loss：正常流紧贴正常原型超球且远离攻击池；攻击流远离全部正常原型并贴近攻击子原型；
      2. Load-Balance KL Regularizer：防止正常池或攻击池内所有样本塌缩至单一原型；
      3. Prototype Separation Loss：鼓励同池内不同原型保持最小欧氏间距，形成清晰细粒度行为簇。
    """

    def __init__(
        self,
        margin: float = 1.0,
        pull_weight: float = 0.25,
        push_weight: float = 0.35,
        balance_weight: float = 0.15,
        sep_weight: float = 0.05,
        min_proto_sep: float = 0.75,
    ) -> None:
        super().__init__()
        self.margin = float(margin)
        self.pull_weight = float(pull_weight)
        self.push_weight = float(push_weight)
        self.balance_weight = float(balance_weight)
        self.sep_weight = float(sep_weight)
        self.min_proto_sep = float(min_proto_sep)

    def forward(
        self,
        dfc_out: DeepDfcOutput,
        targets: torch.Tensor,
        prototypes: torch.Tensor,
        num_benign: int,
    ) -> torch.Tensor:
        is_benign = targets == 0
        is_attack = ~is_benign
        zero = dfc_out.min_benign_dist.new_tensor(0.0)

        # 1. 双池 Pull / Push Margin Loss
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
            # 强力将攻击流量推离正常原型超球，直接拉高 OOD / 零日分离度
            push_loss = push_loss + torch.mean(F.relu(self.margin - (d_a_to_b - d_a_to_a)))

        # 2. 池内负载均衡防坍缩正则（均匀分布 KL 散度）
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

        # 3. 原型几何分离正则，防止任意两个原型重合
        p_dists = torch.cdist(prototypes, prototypes, p=2)
        eye = torch.eye(prototypes.size(0), device=prototypes.device, dtype=torch.bool)
        off_diag = p_dists.masked_select(~eye)
        sep_loss = torch.mean(F.relu(self.min_proto_sep - off_diag))

        return (
            self.pull_weight * pull_loss
            + self.push_weight * push_loss
            + self.balance_weight * balance_loss
            + self.sep_weight * sep_loss
        )
