"""DeepDfcNeuralBranch: 重构版方案 B 端到端深度分支网络 + ONNX 单图导出封装。

整合：
  - PLR-TabM 参数共享深度集成骨干 (`PlrTabMBackbone`)
  - 跨 7 大协议家族的选择性状态空间分支 (`FeatureGroupSelectiveSsm`)
  - 可微双池 Student-t 深度度量模糊原型层 (`DeepDfcPrototypeLayer`)
  - 模糊原型门控精判融合头（输出分类 Logits、校准概率、软模糊隶属度、最近正常原型距离、模糊熵与正常池质量）

支持端到端导出为单文件 ONNX (`deep_dfc.onnx`)，在 ONNX Runtime 下亚毫秒级推理且数值严格对齐。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from nids.models.deep_dfc import DeepDfcLoss, DeepDfcOutput, DeepDfcPrototypeLayer
from nids.models.plr_tabm import PlrTabMBackbone
from nids.models.temporal_ssm import FeatureGroupSelectiveSsm


@dataclass
class DeepDfcArchConfig:
    """DeepDfcNeuralBranch 完整超参配置（可无损 JSON 序列化）。"""

    in_features: int
    num_classes: int
    tabm_hidden_dim: int = 192
    tabm_num_blocks: int = 3
    tabm_ensemble_size: int = 8
    plr_num_frequencies: int = 8
    ssm_d_model: int = 64
    ssm_d_state: int = 16
    metric_dim: int = 64
    num_benign_prototypes: int = 6
    num_attack_prototypes: int = 12
    dropout: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_features": self.in_features,
            "num_classes": self.num_classes,
            "tabm_hidden_dim": self.tabm_hidden_dim,
            "tabm_num_blocks": self.tabm_num_blocks,
            "tabm_ensemble_size": self.tabm_ensemble_size,
            "plr_num_frequencies": self.plr_num_frequencies,
            "ssm_d_model": self.ssm_d_model,
            "ssm_d_state": self.ssm_d_state,
            "metric_dim": self.metric_dim,
            "num_benign_prototypes": self.num_benign_prototypes,
            "num_attack_prototypes": self.num_attack_prototypes,
            "dropout": self.dropout,
        }


class DeepDfcNeuralBranch(nn.Module):
    """重构版方案 B 的端到端深度精判与模糊原型引擎。"""

    benign_dist_mean: torch.Tensor
    benign_dist_std: torch.Tensor

    def __init__(self, arch: DeepDfcArchConfig) -> None:
        super().__init__()
        self.arch = arch
        self.in_features = arch.in_features
        self.num_classes = arch.num_classes

        self.tabm = PlrTabMBackbone(
            in_features=arch.in_features,
            num_classes=arch.num_classes,
            hidden_dim=arch.tabm_hidden_dim,
            num_blocks=arch.tabm_num_blocks,
            ensemble_size=arch.tabm_ensemble_size,
            num_frequencies=arch.plr_num_frequencies,
            dropout=arch.dropout,
        )
        self.ssm = FeatureGroupSelectiveSsm(
            in_features=arch.in_features,
            d_model=arch.ssm_d_model,
            d_state=arch.ssm_d_state,
            dropout=arch.dropout,
        )

        joint_dim = arch.tabm_hidden_dim + arch.ssm_d_model * 2
        self.dfc = DeepDfcPrototypeLayer(
            in_dim=joint_dim,
            metric_dim=arch.metric_dim,
            num_benign_prototypes=arch.num_benign_prototypes,
            num_attack_prototypes=arch.num_attack_prototypes,
        )

        # 模糊原型门控融合精判头：整合 TabM 隐特征 + SSM 跨层特征 + 原型残差上下文 + 隶属度
        fusion_in = joint_dim + arch.metric_dim + self.dfc.num_prototypes
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fusion_in),
            nn.Linear(fusion_in, arch.tabm_hidden_dim),
            nn.SiLU(),
            nn.Dropout(arch.dropout),
            nn.Linear(arch.tabm_hidden_dim, arch.num_classes),
        )
        # 残差融合系数（结合 TabM 集成均值 logits 与原型门控融合 logits）
        self.tabm_logit_mix = nn.Parameter(torch.tensor(0.35))

        # 推理期 OOD 几何归一化统计量（训练后在验证集正常流量上校准）
        self.register_buffer("benign_dist_mean", torch.tensor(0.5))
        self.register_buffer("benign_dist_std", torch.tensor(0.5))

    def forward_detailed(
        self,
        x: torch.Tensor,
        missing_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor | DeepDfcOutput]:
        """训练与深度诊断用完整前向传播（返回 TabM 成员 logits 与全部 Deep-DFC 几何细节）。"""
        h_tabm, member_logits, ens_var = self.tabm(x, missing_mask)
        h_ssm = self.ssm(x, missing_mask)
        h_joint = torch.cat([h_tabm, h_ssm], dim=-1)

        dfc_out = self.dfc(h_joint)
        fusion_in = torch.cat([h_joint, dfc_out.proto_context], dim=-1)
        proto_logits = self.fusion_head(fusion_in)

        mix = torch.sigmoid(self.tabm_logit_mix)
        tabm_mean_logits = member_logits.mean(dim=1)
        logits = (1.0 - mix) * proto_logits + mix * tabm_mean_logits
        probs = F.softmax(logits, dim=-1)

        return {
            "logits": logits,
            "probs": probs,
            "member_logits": member_logits,
            "ensemble_var": ens_var,
            "dfc_out": dfc_out,
        }

    def forward(
        self,
        x: torch.Tensor,
        missing_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """ONNX 友好标准前向接口。

        Returns:
            logits: (B, K)
            probs: (B, K)
            memberships: (B, P)
            min_benign_dist: (B,)
            fuzzy_entropy: (B,)
            benign_pool_mass: (B,)
            embedding: (B, metric_dim)
        """
        out = self.forward_detailed(x, missing_mask)
        dfc_out = out["dfc_out"]
        logits = out["logits"]
        probs = out["probs"]
        assert isinstance(dfc_out, DeepDfcOutput)
        assert isinstance(logits, torch.Tensor)
        assert isinstance(probs, torch.Tensor)
        return (
            logits,
            probs,
            dfc_out.memberships,
            dfc_out.min_benign_dist,
            dfc_out.fuzzy_entropy,
            dfc_out.benign_pool_mass,
            dfc_out.embedding,
        )

    @torch.no_grad()
    def calibrate_benign_geometry(
        self,
        x_val_benign: torch.Tensor,
        mask_val_benign: torch.Tensor,
    ) -> None:
        """在验证集正常流量上校准 Deep-DFC 正常原型安全锚点、各向异性半径、自适应熵门限与距离 Z-Score 基准。"""
        if x_val_benign.numel() == 0:
            return
        self.eval()
        device = next(self.parameters()).device
        zs: list[torch.Tensor] = []
        ds: list[torch.Tensor] = []
        es: list[torch.Tensor] = []
        pbs: list[torch.Tensor] = []
        bs = 2048
        for i in range(0, x_val_benign.size(0), bs):
            xb = x_val_benign[i : i + bs].to(device)
            mb = mask_val_benign[i : i + bs].to(device)
            _, probs, _, min_bd, f_ent, _, z = self(xb, mb)
            zs.append(z.cpu())
            ds.append(min_bd.cpu())
            es.append(f_ent.cpu())
            pbs.append(probs[:, 0].cpu())
        z_all = torch.cat(zs, dim=0)
        d_all = torch.cat(ds, dim=0)
        e_all = torch.cat(es, dim=0)
        pb_all = torch.cat(pbs, dim=0)
        self.dfc.calibrate_benign_anchors(
            z_all,
            fuzzy_entropy_benign=e_all,
            benign_probs_val=pb_all,
            percentile=95.0,
        )
        self.benign_dist_mean.copy_(d_all.mean().to(device))
        self.benign_dist_std.copy_(torch.clamp(d_all.std(unbiased=False), min=1e-4).to(device))

    def compute_proto_deviation_sigma(self, min_benign_dist: np.ndarray) -> np.ndarray:
        """将到最近正常原型的欧氏距离换算为直观的业务偏离 σ 倍数（供 SOC 可解释展示）。"""
        mu = float(self.benign_dist_mean.item())
        sd = max(float(self.benign_dist_std.item()), 1e-4)
        return np.maximum((min_benign_dist - mu) / sd, 0.0)


def compute_deep_dfc_training_loss(
    out: dict[str, Any],
    targets: torch.Tensor,
    cls_criterion: nn.Module,
    dfc_criterion: DeepDfcLoss,
    model: DeepDfcNeuralBranch,
    tabm_member_weight: float = 0.35,
    dfc_loss_weight: float = 0.12,
    plr_freq_reg_weight: float = 1e-3,
) -> torch.Tensor:
    """联合优化：主融合分类损失 + TabM 独立成员监督损失 + Deep-DFC 几何正则 + PLR 频率平滑正则。"""
    main_loss = cls_criterion(out["logits"], targets)

    # TabM 论文核心：每个集成成员单独计算损失再求均值，确保 K 个成员保持视角多样性
    member_logits: torch.Tensor = out["member_logits"]  # (B, K_ens, C)
    k_ens = member_logits.size(1)
    flat_logits = member_logits.reshape(-1, member_logits.size(-1))
    flat_targets = targets.unsqueeze(1).expand(-1, k_ens).reshape(-1)
    member_loss = cls_criterion(flat_logits, flat_targets)

    dfc_out: DeepDfcOutput = out["dfc_out"]
    dfc_loss = dfc_criterion(
        dfc_out=dfc_out,
        targets=targets,
        prototypes=model.dfc.prototypes,
        num_benign=model.dfc.num_benign,
        raw_diag_prec=model.dfc.raw_diag_prec,
    )
    # 抑制 PLR 高频周期权重在协变量偏移下发生剧烈震荡
    plr_freq_reg = torch.mean(model.tabm.plr.frequencies * model.tabm.plr.frequencies)
    return (
        main_loss
        + tabm_member_weight * member_loss
        + dfc_loss_weight * dfc_loss
        + plr_freq_reg_weight * plr_freq_reg
    )


def export_deep_dfc_to_onnx(
    model: DeepDfcNeuralBranch,
    onnx_path: str | Path,
    opset_version: int = 18,
    verify: bool = True,
) -> tuple[Path, float]:
    """将完整 DeepDfcNeuralBranch (PLR-TabM + Selective-SSM + Deep-DFC) 导出为真正单文件 ONNX（内嵌权重）。"""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stale_sidecar = out_path.with_name(out_path.name + ".data")
    if stale_sidecar.exists():
        stale_sidecar.unlink()

    model_cpu = model.to("cpu").eval()
    dummy_x = torch.randn(4, model_cpu.in_features, dtype=torch.float32)
    dummy_m = (torch.rand(4, model_cpu.in_features) > 0.85).to(torch.float32)

    batch_dim = torch.export.Dim("batch_size", min=1, max=65536)
    torch.onnx.export(
        model_cpu,
        (dummy_x, dummy_m),
        str(out_path),
        opset_version=opset_version,
        input_names=["features", "missing_mask"],
        output_names=[
            "logits",
            "probs",
            "memberships",
            "min_benign_dist",
            "fuzzy_entropy",
            "benign_pool_mass",
            "embedding",
        ],
        dynamic_shapes=({0: batch_dim}, {0: batch_dim}),
        dynamo=True,
        external_data=False,
    )

    max_diff = 0.0
    if verify:
        with torch.no_grad():
            pt_outs = model_cpu(dummy_x, dummy_m)
        session = OnnxDeepDfcSession(out_path, providers=["CPUExecutionProvider"])
        ort_outs = session.predict(dummy_x.numpy(), dummy_m.numpy())
        diffs = [
            float(np.max(np.abs(pt.numpy() - ort_arr)))
            for pt, ort_arr in zip(pt_outs, ort_outs, strict=True)
        ]
        max_diff = max(diffs)
        if max_diff > 1e-3:
            raise RuntimeError(f"Deep-DFC ONNX 导出数值偏差过大: max_diff={max_diff:.6f}")

    return out_path, max_diff


class OnnxDeepDfcSession:
    """Deep-DFC 深度分支高性能 ONNX Runtime 生产推理会话。"""

    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None) -> None:
        self.onnx_path = Path(onnx_path)
        if providers is None:
            avail = ort.get_available_providers()
            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=providers
        )

    def predict(
        self,
        features: np.ndarray,
        missing_mask: np.ndarray,
        batch_size: int = 4096,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """分块批量推理，避免超大批量一次性触发 ONNX Runtime 中间缓冲区 OOM，同时提升 L3 缓存命中率。

        Returns:
            (logits, probs, memberships, min_benign_dist, fuzzy_entropy, benign_pool_mass, embedding)
        """
        x = np.asarray(features, dtype=np.float32)
        m = np.asarray(missing_mask, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if m.ndim == 1:
            m = m.reshape(1, -1)
        n = x.shape[0]
        if n <= batch_size:
            outs = self.session.run(None, {"features": x, "missing_mask": m})
            arrs = [np.asarray(o) for o in outs]
            return (arrs[0], arrs[1], arrs[2], arrs[3], arrs[4], arrs[5], arrs[6])

        chunks: list[list[np.ndarray]] = [[] for _ in range(7)]
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            outs = self.session.run(
                None,
                {"features": np.ascontiguousarray(x[start:end]), "missing_mask": np.ascontiguousarray(m[start:end])},
            )
            for k in range(7):
                chunks[k].append(np.asarray(outs[k]))
        merged = [np.concatenate(c, axis=0) for c in chunks]
        return (merged[0], merged[1], merged[2], merged[3], merged[4], merged[5], merged[6])
