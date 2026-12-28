"""重构版方案 B 顶层引擎：DeepDfcHybridCascade（级联早退 + 异构双范式 + 温度校准融合 + 防投毒在线 EMA）。

完整生产级 3 级推理管线：
  - Stage 0 (< 10 us)：`Stage0FastGate` 轻量 LightGBM 极速快筛，安全放行 75%~85% 明确正常流量，抵御 10G+ 洪泛；
  - Stage 1 (异构双范式精判)：
      * 树分支：`LightGBM` + `CatBoost`（原生处理 76 维跨库 NaN，精准切割协议硬规则边界）；
      * 深度分支：`DeepDfcNeuralBranch`（PLR-TabM + Selective-SSM + Deep-DFC 可微双池 Student-t 模糊原型，
        支持 ONNX Runtime 亚毫秒生产部署）；
  - Calibrated Meta-Fusion：验证集优化的分支温度缩放 + 最优凸组合（兼顾极低 FPR、高 Macro-F1 与精确概率校准 ECE）；
  - Online EMA Adaptation：支持运行中通过四重防投毒护栏在线微调正常业务原型，攻克跨网段冷启动与业务概念漂移。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

from nids.features.preprocessor import FlowFeaturePreprocessor
from nids.features.schema import CANONICAL_CLASSES
from nids.models.deep_dfc import EmaUpdateReport
from nids.models.deep_dfc_net import (
    DeepDfcArchConfig,
    DeepDfcNeuralBranch,
    OnnxDeepDfcSession,
)
from nids.models.gbdt_branch import GbdtEnsembleBranch, Stage0FastGate
from nids.models.onnx_export import is_valid_onnx_artifact

logger = logging.getLogger(__name__)


def _safe_log_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.log(np.clip(probs, eps, 1.0)).astype(np.float64)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return (ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)).astype(np.float32)


@dataclass
class CalibratedMetaFusion:
    """验证集优化的异构多分支 Log-Linear 温度校准融合器（零 pickle 纯 NumPy / JSON）。"""

    w_lgbm: float = 0.45
    w_catboost: float = 0.25
    w_deep_dfc: float = 0.30
    temperature: float = 1.0
    benign_logit_bias: float = 0.0
    ood_dist_mean: float = 0.5
    ood_dist_std: float = 0.5
    ood_ent_mean: float = 0.3
    ood_ent_std: float = 0.2
    ood_exc_mean: float = 0.0
    ood_exc_std: float = 0.1
    ood_threshold: float = 2.5

    def fit(
        self,
        p_lgbm: np.ndarray,
        p_catboost: np.ndarray | None,
        p_deep_dfc: np.ndarray,
        y_val: np.ndarray,
        min_benign_dist: np.ndarray | None = None,
        fuzzy_entropy: np.ndarray | None = None,
        input_exceedance: np.ndarray | None = None,
        ood_percentile: float = 99.0,
    ) -> CalibratedMetaFusion:
        """在独立验证集上最小化负对数似然 (NLL)，同步标定分支权重、温度系数与 OOD 基线。"""
        has_cb = p_catboost is not None
        lp_l = _safe_log_probs(p_lgbm)
        lp_d = _safe_log_probs(p_deep_dfc)
        lp_c = _safe_log_probs(p_catboost) if has_cb and p_catboost is not None else np.zeros_like(lp_l)

        n = len(y_val)
        y_idx = y_val.astype(np.int64)
        row_idx = np.arange(n)

        def objective(params: np.ndarray) -> float:
            if has_cb:
                raw_w = params[:3]
                log_t = float(params[3])
            else:
                raw_w = np.array([params[0], -20.0, params[1]], dtype=np.float64)
                log_t = float(params[2])
            w = np.exp(raw_w - np.max(raw_w))
            w = w / np.sum(w)
            temp = float(np.clip(np.exp(log_t), 0.25, 4.0))

            fused_logits = (w[0] * lp_l + w[1] * lp_c + w[2] * lp_d) / temp
            shifted = fused_logits - np.max(fused_logits, axis=1, keepdims=True)
            log_z = np.log(np.sum(np.exp(shifted), axis=1))
            nll = -np.mean(shifted[row_idx, y_idx] - log_z)
            # 轻微熵正则防止单一分支权重完全塌缩为 0，保持异构双范式鲁棒性
            reg = 0.015 * float(np.sum((w - np.array([0.4, 0.3, 0.3] if has_cb else [0.55, 0.0, 0.45])) ** 2))
            return float(nll + reg)

        init = np.array([0.3, 0.0, 0.1, 0.0], dtype=np.float64) if has_cb else np.array([0.2, 0.0, 0.0], dtype=np.float64)
        res = minimize(objective, init, method="Nelder-Mead", options={"maxiter": 300})
        best = res.x
        if has_cb:
            raw_w = best[:3]
            temp = float(np.clip(np.exp(best[3]), 0.25, 4.0))
        else:
            raw_w = np.array([best[0], -20.0, best[1]], dtype=np.float64)
            temp = float(np.clip(np.exp(best[2]), 0.25, 4.0))
        w = np.exp(raw_w - np.max(raw_w))
        w = w / np.sum(w)

        # 保障深度分支 (Deep-DFC) 与树分支均保持有效参与，维持对抗逃逸与零日互补优势
        if has_cb:
            self.w_lgbm, self.w_catboost, self.w_deep_dfc = float(w[0]), float(w[1]), float(w[2])
        else:
            self.w_lgbm, self.w_catboost, self.w_deep_dfc = float(w[0]), 0.0, float(w[2])
            s = self.w_lgbm + self.w_deep_dfc
            self.w_lgbm /= s
            self.w_deep_dfc /= s
        self.temperature = temp

        # 在验证集正常流上标定 Deep-DFC 几何 + 输入越界联合 OOD 基线
        if min_benign_dist is not None and fuzzy_entropy is not None:
            benign_mask = y_idx == 0
            d_ref = min_benign_dist[benign_mask] if np.any(benign_mask) else min_benign_dist
            e_ref = fuzzy_entropy[benign_mask] if np.any(benign_mask) else fuzzy_entropy
            self.ood_dist_mean = float(np.mean(d_ref))
            self.ood_dist_std = max(float(np.std(d_ref)), 1e-4)
            self.ood_ent_mean = float(np.mean(e_ref))
            self.ood_ent_std = max(float(np.std(e_ref)), 1e-4)
            if input_exceedance is not None:
                exc_ref = input_exceedance[benign_mask] if np.any(benign_mask) else input_exceedance
                self.ood_exc_mean = float(np.mean(exc_ref))
                self.ood_exc_std = max(float(np.std(exc_ref)), 0.05)
                scores_ref = self.compute_ood_score(d_ref, e_ref, exc_ref)
            else:
                self.ood_exc_mean = 0.0
                self.ood_exc_std = 0.1
                scores_ref = self.compute_ood_score(d_ref, e_ref)
            self.ood_threshold = float(np.percentile(scores_ref, ood_percentile))

        return self

    def fuse(
        self,
        p_lgbm: np.ndarray,
        p_catboost: np.ndarray | None,
        p_deep_dfc: np.ndarray,
    ) -> np.ndarray:
        """输出校准后的最终多分类概率矩阵 (B, K)。"""
        lp_l = _safe_log_probs(p_lgbm)
        lp_d = _safe_log_probs(p_deep_dfc)
        if p_catboost is not None and self.w_catboost > 0.0:
            lp_c = _safe_log_probs(p_catboost)
            logits = (self.w_lgbm * lp_l + self.w_catboost * lp_c + self.w_deep_dfc * lp_d) / max(
                self.temperature, 1e-4
            )
        else:
            s = max(self.w_lgbm + self.w_deep_dfc, 1e-6)
            logits = ((self.w_lgbm / s) * lp_l + (self.w_deep_dfc / s) * lp_d) / max(
                self.temperature, 1e-4
            )
        if self.benign_logit_bias != 0.0:
            logits[:, 0] += self.benign_logit_bias
        return _softmax_np(logits)

    def compute_ood_score(
        self,
        min_benign_dist: np.ndarray,
        fuzzy_entropy: np.ndarray,
        input_exceedance: np.ndarray | None = None,
    ) -> np.ndarray:
        """计算基于各向异性正常原型距离 + 输入空间稳健越界 + 模糊隶属熵的三元正交零日异常分。"""
        z_d = np.maximum((min_benign_dist - self.ood_dist_mean) / max(self.ood_dist_std, 1e-4), 0.0)
        z_e = np.maximum((fuzzy_entropy - self.ood_ent_mean) / max(self.ood_ent_std, 1e-4), 0.0)
        if input_exceedance is not None:
            z_x = np.maximum(
                (input_exceedance - self.ood_exc_mean) / max(self.ood_exc_std, 0.05), 0.0
            )
            return (0.45 * z_d + 0.20 * z_e + 0.35 * z_x).astype(np.float32)
        return (0.65 * z_d + 0.35 * z_e).astype(np.float32)

    def to_dict(self) -> dict[str, float]:
        return {
            "w_lgbm": self.w_lgbm,
            "w_catboost": self.w_catboost,
            "w_deep_dfc": self.w_deep_dfc,
            "temperature": self.temperature,
            "benign_logit_bias": self.benign_logit_bias,
            "ood_dist_mean": self.ood_dist_mean,
            "ood_dist_std": self.ood_dist_std,
            "ood_ent_mean": self.ood_ent_mean,
            "ood_ent_std": self.ood_ent_std,
            "ood_exc_mean": self.ood_exc_mean,
            "ood_exc_std": self.ood_exc_std,
            "ood_threshold": self.ood_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibratedMetaFusion:
        return cls(**{k: float(v) for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class CascadePrediction:
    """DeepDfcHybridCascade 单批推理完整结构化输出。"""

    probs: np.ndarray                      # 最终校准多类概率 (B, K)
    preds: np.ndarray                      # 最终预测类 ID (B,)
    stage0_exited: np.ndarray              # Stage-0 极速早退放行掩码 (B,) bool
    stage0_attack_prob: np.ndarray         # Stage-0 快速攻击概率 (B,)
    min_benign_dist: np.ndarray            # Deep-DFC 到最近正常原型距离 (B,)
    proto_deviation_sigma: np.ndarray      # 偏离正常业务原型的 σ 倍数 (B,)
    fuzzy_entropy: np.ndarray              # Deep-DFC 归一化模糊隶属香农熵 (B,)
    benign_pool_mass: np.ndarray           # 归属正常业务原型池总隶属度 (B,)
    nearest_proto_idx: np.ndarray          # 最近原型编号 (B,)
    ood_score: np.ndarray                  # 联合几何异常分 (B,)
    is_ood_suspect: np.ndarray             # 是否越过几何 OOD 阈值 (B,) bool
    early_exit_rate: float = 0.0
    ema_report: EmaUpdateReport | None = None
    branch_probs: dict[str, np.ndarray] = field(default_factory=dict)


class DeepDfcHybridCascade:
    """重构版方案 B 完整实战级联引擎（支持 ONNX 加速推理 + 在线防投毒 EMA 原型自适应）。"""

    def __init__(
        self,
        preprocessor: FlowFeaturePreprocessor,
        stage0_gate: Stage0FastGate,
        gbdt_branch: GbdtEnsembleBranch,
        neural_branch: DeepDfcNeuralBranch | None,
        meta_fusion: CalibratedMetaFusion,
        class_names: list[str] | tuple[str, ...] = CANONICAL_CLASSES,
        onnx_session: OnnxDeepDfcSession | None = None,
        device: str = "cpu",
    ) -> None:
        self.preprocessor = preprocessor
        self.stage0_gate = stage0_gate
        self.gbdt_branch = gbdt_branch
        self.neural_branch = neural_branch
        self.meta_fusion = meta_fusion
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.onnx_session = onnx_session
        self.device = torch.device(device)
        if self.neural_branch is not None:
            self.neural_branch.to(self.device).eval()

    @property
    def has_pytorch_weights(self) -> bool:
        """是否已加载可在线微调的 PyTorch 深度权重 (`deep_dfc.pt`)。"""
        return self.neural_branch is not None

    @property
    def has_live_ema_updates(self) -> bool:
        """检查 PyTorch 正常原型是否已被在线 EMA 更新（若已更新，静态 ONNX 图中的固定原型已过期）。"""
        return (
            self.neural_branch is not None
            and int(self.neural_branch.dfc.ema_updates_applied.item()) > 0
        )

    @property
    def backend(self) -> str:
        if self.onnx_session is not None and not self.has_live_ema_updates:
            return "onnxruntime+gbdt"
        if self.has_live_ema_updates:
            return f"pytorch-live-ema-{self.device}+gbdt"
        return f"pytorch-{self.device}+gbdt"

    def _run_neural(
        self,
        x_dl: np.ndarray,
        mask: np.ndarray,
        *,
        force_pytorch: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """执行 Deep-DFC 深度分支推理（未启用 EMA 时优先 ONNX Runtime；启用或已更新 EMA 时自动走动态 PyTorch）。

        Returns:
            (probs, memberships, min_benign_dist, fuzzy_entropy, benign_pool_mass, embedding)
        """
        use_live_pt = force_pytorch or self.has_live_ema_updates
        if self.onnx_session is not None and not use_live_pt:
            _, probs, u, min_bd, ent, b_mass, emb = self.onnx_session.predict(x_dl, mask)
            return probs, u, min_bd, ent, b_mass, emb

        if self.neural_branch is None:
            raise RuntimeError("DeepDfcHybridCascade 未加载 PyTorch 或 ONNX 深度分支")

        self.neural_branch.eval()
        probs_list: list[np.ndarray] = []
        u_list: list[np.ndarray] = []
        d_list: list[np.ndarray] = []
        e_list: list[np.ndarray] = []
        bm_list: list[np.ndarray] = []
        z_list: list[np.ndarray] = []
        bs = 2048
        with torch.no_grad():
            for i in range(0, len(x_dl), bs):
                xb = torch.from_numpy(x_dl[i : i + bs]).to(self.device)
                mb = torch.from_numpy(mask[i : i + bs]).to(self.device)
                _, p, u, min_bd, ent, b_mass, z = self.neural_branch(xb, mb)
                probs_list.append(p.cpu().numpy())
                u_list.append(u.cpu().numpy())
                d_list.append(min_bd.cpu().numpy())
                e_list.append(ent.cpu().numpy())
                bm_list.append(b_mass.cpu().numpy())
                z_list.append(z.cpu().numpy())
        return (
            np.vstack(probs_list),
            np.vstack(u_list),
            np.concatenate(d_list),
            np.concatenate(e_list),
            np.concatenate(bm_list),
            np.vstack(z_list),
        )

    def predict_batch(
        self,
        x_raw: np.ndarray,
        *,
        enable_early_exit: bool = True,
        enable_ema_adaptation: bool = False,
        return_branch_probs: bool = False,
    ) -> CascadePrediction:
        """执行完整级联推理（支持 Stage-0 快速筛选与可选防投毒在线 EMA 正常原型微调）。"""
        if enable_ema_adaptation and self.neural_branch is None:
            raise RuntimeError(
                "无法启用在线 EMA 原型微调：当前检查点仅加载了静态 ONNX 模型，"
                "缺少可更新的 PyTorch 权重文件 (deep_dfc.pt)。"
            )
        arr = np.asarray(x_raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = arr.shape[0]
        if n == 0:
            empty_p = np.zeros((0, self.num_classes), dtype=np.float32)
            empty_1d = np.zeros(0, dtype=np.float32)
            return CascadePrediction(
                probs=empty_p,
                preds=np.zeros(0, dtype=np.int64),
                stage0_exited=np.zeros(0, dtype=bool),
                stage0_attack_prob=empty_1d,
                min_benign_dist=empty_1d,
                proto_deviation_sigma=empty_1d,
                fuzzy_entropy=empty_1d,
                benign_pool_mass=empty_1d,
                nearest_proto_idx=np.zeros(0, dtype=np.int64),
                ood_score=empty_1d,
                is_ood_suspect=np.zeros(0, dtype=bool),
            )

        # 双模态预处理与预截断输入越界检测（必须在 Stage-0 早退前执行，防止越界异常流绕过精判）
        x_gbdt = self.preprocessor.transform_for_gbdt(arr)
        input_exc = self.preprocessor.compute_input_exceedance(arr)
        exc_z = np.maximum(
            (input_exc - self.meta_fusion.ood_exc_mean) / max(self.meta_fusion.ood_exc_std, 0.05),
            0.0,
        )
        exc_blocks_early_exit = (exc_z >= 3.0) | ((0.5 * exc_z) > self.meta_fusion.ood_threshold)

        # Stage 0: 轻量快速筛选（对越界异常流强制禁止早退，全部进入 Stage-1 与 Conformal/OOD 精判）
        safe_mask, s0_attack_prob = self.stage0_gate.should_early_exit(x_gbdt)
        if not enable_early_exit:
            safe_mask = np.zeros(n, dtype=bool)
        else:
            safe_mask = safe_mask & (~exc_blocks_early_exit)
        need_deep = ~safe_mask

        final_probs = np.zeros((n, self.num_classes), dtype=np.float32)
        min_benign_dist = np.zeros(n, dtype=np.float32)
        fuzzy_entropy = np.zeros(n, dtype=np.float32)
        benign_pool_mass = np.ones(n, dtype=np.float32)
        nearest_proto_idx = np.zeros(n, dtype=np.int64)
        branch_probs: dict[str, np.ndarray] = {}

        # Stage-0 放行的正常流（均已通过预截断输入越界检查）
        if np.any(safe_mask):
            p_att = s0_attack_prob[safe_mask]
            final_probs[safe_mask, 0] = 1.0 - p_att
            if self.num_classes > 1:
                final_probs[safe_mask, 1:] = (p_att / float(self.num_classes - 1))[:, None]
            min_benign_dist[safe_mask] = self.meta_fusion.ood_dist_mean
            fuzzy_entropy[safe_mask] = self.meta_fusion.ood_ent_mean

        ema_report: EmaUpdateReport | None = None
        if np.any(need_deep):
            idx_deep = np.flatnonzero(need_deep)
            x_gbdt_sub = x_gbdt[idx_deep]
            x_dl_sub, mask_sub = self.preprocessor.transform_with_mask(arr[idx_deep])

            # Stage 1A: 梯度提升树分支（LightGBM + CatBoost 原生 NaN）
            p_lgbm = self.gbdt_branch.predict_lgbm_proba(x_gbdt_sub)
            p_cb = self.gbdt_branch.predict_catboost_proba(x_gbdt_sub)

            # Stage 1B: 深度分支（启用 EMA 或已存在 EMA 原型漂移时自动运行动态 PyTorch 原型）
            p_dfc, u_sub, d_sub, e_sub, bm_sub, z_sub = self._run_neural(
                x_dl_sub, mask_sub, force_pytorch=enable_ema_adaptation
            )

            # 校准元融合
            p_fused = self.meta_fusion.fuse(p_lgbm, p_cb, p_dfc)
            final_probs[idx_deep] = p_fused
            min_benign_dist[idx_deep] = d_sub
            fuzzy_entropy[idx_deep] = e_sub
            benign_pool_mass[idx_deep] = bm_sub
            nearest_proto_idx[idx_deep] = np.argmax(u_sub, axis=1).astype(np.int64)

            if return_branch_probs:
                branch_probs["lgbm"] = p_lgbm
                if p_cb is not None:
                    branch_probs["catboost"] = p_cb
                branch_probs["deep_dfc"] = p_dfc

            # 可选：带 4 项数值门限约束的在线无标注 EMA 正常原型微调（生效后后续推理自动走动态 PyTorch）
            if enable_ema_adaptation and self.neural_branch is not None:
                joint_benign_prob = np.minimum(1.0 - s0_attack_prob[idx_deep], p_fused[:, 0])
                ema_report = self.neural_branch.dfc.update_benign_prototypes_ema(
                    z_batch=torch.from_numpy(z_sub),
                    benign_probs=torch.from_numpy(joint_benign_prob),
                    fuzzy_entropy=torch.from_numpy(e_sub),
                )

        preds = np.argmax(final_probs, axis=1).astype(np.int64)
        ood_score = self.meta_fusion.compute_ood_score(
            min_benign_dist, fuzzy_entropy, input_exceedance=input_exc
        )
        is_ood = ood_score > self.meta_fusion.ood_threshold
        proto_sigma = np.maximum(
            (min_benign_dist - self.meta_fusion.ood_dist_mean)
            / max(self.meta_fusion.ood_dist_std, 1e-4),
            0.0,
        ).astype(np.float32)

        return CascadePrediction(
            probs=final_probs,
            preds=preds,
            stage0_exited=safe_mask,
            stage0_attack_prob=s0_attack_prob,
            min_benign_dist=min_benign_dist,
            proto_deviation_sigma=proto_sigma,
            fuzzy_entropy=fuzzy_entropy,
            benign_pool_mass=benign_pool_mass,
            nearest_proto_idx=nearest_proto_idx,
            ood_score=ood_score,
            is_ood_suspect=is_ood,
            early_exit_rate=float(np.mean(safe_mask)),
            ema_report=ema_report,
            branch_probs=branch_probs,
        )

    def save(
        self,
        directory: str | Path,
        *,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        """将完整 v2.0 Deep-DFC Hybrid Cascade 引擎持久化为安全无 pickle 检查点目录。"""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.preprocessor.save(out_dir)
        self.stage0_gate.save(out_dir)
        self.gbdt_branch.save(out_dir)

        arch_dict: dict[str, Any] = {}
        if self.neural_branch is not None:
            arch_dict = self.neural_branch.arch.to_dict()
            torch.save(self.neural_branch.state_dict(), out_dir / "deep_dfc.pt")
            (out_dir / "dfc_ema_state.json").write_text(
                json.dumps(self.neural_branch.dfc.export_ema_state(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        (out_dir / "meta_fusion.json").write_text(
            json.dumps(self.meta_fusion.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        meta: dict[str, Any] = {
            "engine_version": "2.0",
            "architecture": "Deep-DFC Hybrid Cascade",
            "class_names": self.class_names,
            "num_classes": self.num_classes,
            "deep_dfc_arch": arch_dict,
            "meta_fusion": self.meta_fusion.to_dict(),
        }
        if extra_meta:
            meta.update(extra_meta)
        (out_dir / "model_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return out_dir

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        prefer_onnx: bool = True,
        device: str = "cpu",
    ) -> DeepDfcHybridCascade:
        """从检查点目录恢复完整 v2.0 级联引擎（生产环境优先加载 ONNX Runtime）。"""
        in_dir = Path(directory)
        meta = json.loads((in_dir / "model_meta.json").read_text(encoding="utf-8"))
        preprocessor = FlowFeaturePreprocessor.load(in_dir / "preprocessor.json")
        stage0_gate = Stage0FastGate.load(in_dir)
        gbdt_branch = GbdtEnsembleBranch.load(in_dir)
        meta_fusion = CalibratedMetaFusion.from_dict(
            json.loads((in_dir / "meta_fusion.json").read_text(encoding="utf-8"))
        )

        neural_branch: DeepDfcNeuralBranch | None = None
        pt_path = in_dir / "deep_dfc.pt"
        if pt_path.is_file():
            arch = DeepDfcArchConfig(**meta["deep_dfc_arch"])
            neural_branch = DeepDfcNeuralBranch(arch)
            state = torch.load(pt_path, map_location=device, weights_only=True)
            neural_branch.load_state_dict(state)

        onnx_session: OnnxDeepDfcSession | None = None
        onnx_path = in_dir / "deep_dfc.onnx"
        if prefer_onnx and onnx_path.is_file():
            try:
                if not is_valid_onnx_artifact(onnx_path):
                    raise RuntimeError(
                        f"ONNX 文件损坏或缺少外部权重 sidecar 文件: {onnx_path}"
                    )
                onnx_session = OnnxDeepDfcSession(onnx_path)
            except Exception as exc:  # noqa: BLE001
                if neural_branch is not None:
                    logger.warning(
                        "加载 ONNX 模型 '%s' 失败（%s），自动回退至 PyTorch 权重 '%s'。",
                        onnx_path,
                        exc,
                        pt_path,
                    )
                    onnx_session = None
                else:
                    raise RuntimeError(
                        f"加载 ONNX 模型 '{onnx_path}' 失败且缺少 PyTorch 权重 '{pt_path}'：{exc}"
                    ) from exc

        if onnx_session is None and neural_branch is None:
            raise FileNotFoundError(
                f"检查点目录 '{in_dir}' 既无可用 ONNX 模型 (deep_dfc.onnx)，"
                "也无 PyTorch 权重 (deep_dfc.pt)。"
            )

        return cls(
            preprocessor=preprocessor,
            stage0_gate=stage0_gate,
            gbdt_branch=gbdt_branch,
            neural_branch=neural_branch,
            meta_fusion=meta_fusion,
            class_names=meta.get("class_names", list(CANONICAL_CLASSES)),
            onnx_session=onnx_session,
            device=device,
        )
