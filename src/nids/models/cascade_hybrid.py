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
from scipy.optimize import minimize, minimize_scalar

from nids import __version__ as NIDS_VERSION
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


def _temp_scale_probs(probs: np.ndarray, temp: float) -> np.ndarray:
    """对单分支概率执行温度缩放（严格保持非活跃类的精确 0 概率，避免极小值泄漏）。"""
    p = np.asarray(probs, dtype=np.float64)
    if abs(temp - 1.0) <= 1e-6:
        row_s = np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        return (p / row_s).astype(np.float32)
    pos = p > 0.0
    logits = np.where(pos, np.log(np.clip(p, 1e-7, 1.0)) / max(temp, 1e-4), -1e9)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.where(pos, np.exp(shifted), 0.0)
    return (ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _fit_branch_temperature(probs: np.ndarray, y_idx: np.ndarray) -> float:
    """在验证集上为单个模型分支独立拟合最优 NLL 温度系数（对齐 GBDT 与深度分支量纲）。"""
    p = np.asarray(probs, dtype=np.float64)
    pos = p > 0.0
    raw_lp = np.where(pos, np.log(np.clip(p, 1e-7, 1.0)), -1e9)
    row_idx = np.arange(len(y_idx))

    def _nll(t: float) -> float:
        scaled = np.where(pos, raw_lp / t, -1e9)
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        ex = np.where(pos, np.exp(shifted), 0.0)
        log_z = np.log(np.maximum(np.sum(ex, axis=1), 1e-12))
        return float(-np.mean(shifted[row_idx, y_idx] - log_z))

    res = minimize_scalar(_nll, bounds=(0.10, 6.0), method="bounded")
    return float(np.clip(res.x, 0.10, 6.0))


@dataclass
class CalibratedMetaFusion:
    """逐分支独立温度校准 + 校准概率凸组合融合器（兼容历史 log_linear 检查点，零 pickle）。"""

    w_lgbm: float = 0.40
    w_catboost: float = 0.25
    w_deep_dfc: float = 0.35
    t_lgbm: float = 1.0
    t_catboost: float = 1.0
    t_deep_dfc: float = 1.0
    temperature: float = 1.0
    benign_logit_bias: float = 0.0
    fusion_mode: str = "calibrated_linear_prob"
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
        """在独立验证集上先为各分支独立标定温度，再优化校准概率混合权重与 OOD 基线。"""
        has_cb = p_catboost is not None
        n = len(y_val)
        y_idx = y_val.astype(np.int64)
        row_idx = np.arange(n)

        # 1. 逐分支独立温度缩放：消除无平滑 GBDT 与 Focal/Label-Smoothed Deep-DFC 的概率跨度失衡
        self.t_lgbm = _fit_branch_temperature(p_lgbm, y_idx)
        self.t_deep_dfc = _fit_branch_temperature(p_deep_dfc, y_idx)
        self.t_catboost = (
            _fit_branch_temperature(p_catboost, y_idx)
            if has_cb and p_catboost is not None
            else 1.0
        )

        pc_l = _temp_scale_probs(p_lgbm, self.t_lgbm).astype(np.float64)
        pc_d = _temp_scale_probs(p_deep_dfc, self.t_deep_dfc).astype(np.float64)
        pc_c = (
            _temp_scale_probs(p_catboost, self.t_catboost).astype(np.float64)
            if has_cb and p_catboost is not None
            else np.zeros_like(pc_l)
        )

        # 2. 在对齐量纲后的概率空间优化凸组合权重（贝叶斯模型平均，抗单分支分布偏移硬否决）
        prior_w = np.array([0.35, 0.30, 0.35] if has_cb else [0.50, 0.0, 0.50], dtype=np.float64)

        def objective(params: np.ndarray) -> float:
            if has_cb:
                raw_w = params[:3]
            else:
                raw_w = np.array([params[0], -20.0, params[1]], dtype=np.float64)
            w = np.exp(raw_w - np.max(raw_w))
            w = w / np.sum(w)

            p_mix = w[0] * pc_l + w[1] * pc_c + w[2] * pc_d
            nll = -float(np.mean(np.log(np.clip(p_mix[row_idx, y_idx], 1e-7, 1.0))))
            reg = 0.008 * float(np.sum((w - prior_w) ** 2))
            return nll + reg

        init = np.zeros(3, dtype=np.float64) if has_cb else np.zeros(2, dtype=np.float64)
        res = minimize(objective, init, method="Nelder-Mead", options={"maxiter": 300})
        best = res.x
        raw_w = best[:3] if has_cb else np.array([best[0], -20.0, best[1]], dtype=np.float64)
        w = np.exp(raw_w - np.max(raw_w))
        w = w / np.sum(w)

        if has_cb:
            self.w_lgbm, self.w_catboost, self.w_deep_dfc = float(w[0]), float(w[1]), float(w[2])
        else:
            self.w_lgbm, self.w_catboost, self.w_deep_dfc = float(w[0]), 0.0, float(w[2])
            s = max(self.w_lgbm + self.w_deep_dfc, 1e-8)
            self.w_lgbm /= s
            self.w_deep_dfc /= s

        # 3. 混合后再拟合温和后置温度（一般接近 1.0），保持概率精确校准
        p_mix_val = self.w_lgbm * pc_l + self.w_catboost * pc_c + self.w_deep_dfc * pc_d
        self.temperature = float(np.clip(_fit_branch_temperature(p_mix_val, y_idx), 0.5, 2.5))
        self.fusion_mode = "calibrated_linear_prob"

        # 4. 在验证集正常流上标定 Deep-DFC 几何 + 输入越界联合 OOD 基线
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
        if self.fusion_mode == "calibrated_linear_prob":
            pc_l = _temp_scale_probs(p_lgbm, self.t_lgbm).astype(np.float64)
            pc_d = _temp_scale_probs(p_deep_dfc, self.t_deep_dfc).astype(np.float64)
            if p_catboost is not None and self.w_catboost > 0.0:
                pc_c = _temp_scale_probs(p_catboost, self.t_catboost).astype(np.float64)
                p_mix = self.w_lgbm * pc_l + self.w_catboost * pc_c + self.w_deep_dfc * pc_d
            else:
                s = max(self.w_lgbm + self.w_deep_dfc, 1e-6)
                p_mix = (self.w_lgbm / s) * pc_l + (self.w_deep_dfc / s) * pc_d

            if abs(self.temperature - 1.0) <= 1e-4 and self.benign_logit_bias == 0.0:
                row_s = np.maximum(p_mix.sum(axis=1, keepdims=True), 1e-12)
                return (p_mix / row_s).astype(np.float32)

            pos = p_mix > 0.0
            logits = np.where(
                pos, np.log(np.clip(p_mix, 1e-7, 1.0)) / max(self.temperature, 1e-4), -1e9
            )
            if self.benign_logit_bias != 0.0:
                logits[:, 0] += self.benign_logit_bias
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.where(pos, np.exp(shifted), 0.0)
            return (ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)).astype(np.float32)

        # 兼容历史 v2.0.x log_linear 检查点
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "w_lgbm": self.w_lgbm,
            "w_catboost": self.w_catboost,
            "w_deep_dfc": self.w_deep_dfc,
            "t_lgbm": self.t_lgbm,
            "t_catboost": self.t_catboost,
            "t_deep_dfc": self.t_deep_dfc,
            "temperature": self.temperature,
            "benign_logit_bias": self.benign_logit_bias,
            "fusion_mode": self.fusion_mode,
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
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            if k not in cls.__dataclass_fields__:
                continue
            if k == "fusion_mode":
                kwargs[k] = str(v)
            else:
                kwargs[k] = float(v)
        # 历史 v2.0.x 检查点无 fusion_mode 键，自动回退 log_linear 保持加载一致
        if "fusion_mode" not in kwargs:
            kwargs["fusion_mode"] = "log_linear"
        return cls(**kwargs)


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
            "version": NIDS_VERSION,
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
