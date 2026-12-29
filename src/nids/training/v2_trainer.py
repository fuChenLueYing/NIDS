"""NIDS v2.1 (Deep-DFC Hybrid Cascade) 端到端 GPU 混合精度训练引擎。

完整无泄漏 4 阶段训练与校准管线：
  Phase 1 : 双模态特征预处理器仅在训练子集拟合（输出原生 NaN 矩阵给树模型 + 标准化与缺失掩码给深度模型）；
  Phase 2 : Stage-0 极速早退闸门 (LightGBM) + Stage-1A 原生 NaN 异构双树 (LightGBM + CatBoost)；
  Phase 3 : Stage-1B 深度分支 (PLR-TabM + Selective-SSM + Deep-DFC 双池可微模糊原型) GPU FP16 AMP 联合训练，
            带 TabM 独立成员监督损失与 Deep-DFC 双池分离防坍缩正则；
  Phase 4 : 独立校准集上标定 Stage-0 阈值、Deep-DFC 正常原型安全锚点/半径、温度校准异构元融合权重，
            导出单图 ONNX 并验证 PyTorch / ONNX Runtime 数值一致，在测试集上输出完整基准报告与分支消融诊断。
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from nids.config import NidsConfig
from nids.datasets.base import DatasetBundle
from nids.features.preprocessor import FlowFeaturePreprocessor
from nids.models.cascade_hybrid import CalibratedMetaFusion, DeepDfcHybridCascade
from nids.models.deep_dfc import DeepDfcLoss
from nids.models.deep_dfc_net import (
    DeepDfcArchConfig,
    DeepDfcNeuralBranch,
    OnnxDeepDfcSession,
    compute_deep_dfc_training_loss,
    export_deep_dfc_to_onnx,
)
from nids.models.gbdt_branch import (
    GbdtEnsembleBranch,
    GbdtHyperConfig,
    Stage0Config,
    Stage0FastGate,
)
from nids.models.losses import WeightedFocalLoss, compute_class_weights
from nids.runtime.conformal import SplitConformalGuardrail
from nids.runtime.detector import write_checkpoint_checksums
from nids.runtime.drift import OnlineDriftMonitor
from nids.training.evaluator import EvaluationReport, evaluate_predictions
from nids.training.trainer import resolve_device, set_global_seed

console = Console()


@dataclass
class V2TrainingArtifacts:
    """v2.x Deep-DFC Hybrid Cascade 训练、校准与测试产物容器。"""

    cascade: DeepDfcHybridCascade
    eval_report: EvaluationReport
    eval_report_early_exit: EvaluationReport
    early_exit_rate: float
    branch_reports: dict[str, dict[str, float]] = field(default_factory=dict)
    checkpoint_dir: Path | None = None
    onnx_path: Path | None = None
    onnx_max_diff: float = 0.0
    train_seconds: float = 0.0
    conformal_test_audit: dict[str, Any] = field(default_factory=dict)
    val_calibration_bundle: dict[str, np.ndarray] = field(default_factory=dict)


def _wilson_ci(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """计算二项比例（如 Conformal 经验覆盖率）的 95% Wilson 置信区间。"""
    if total <= 0:
        return (0.0, 1.0)
    p = successes / float(total)
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def audit_conformal_path(
    conformal_guard: SplitConformalGuardrail,
    pred_obj: Any,
    y_te: np.ndarray,
    class_names: list[str] | tuple[str, ...],
    *,
    calibration_samples: int,
) -> dict[str, Any]:
    """在留出测试集上统一审计 Split Conformal 覆盖率、拒识率与早退攻击分流指标。

    明确拆分三项早退攻击指标，避免将“被 Stage-0 路由”与“最终漏检”混为一谈：
      - `attack_early_routed_rate`：攻击流被 Stage-0 路由为早退的比例；
      - `attack_early_routed_rescued_by_guard_rate`：被早退路由但仍被 OOD 或 Conformal 护栏挽救拦截的比例；
      - `attack_final_missed_via_early_exit_rate`：被早退路由、最终预测仍为 Benign(0) 且未被 OOD/Conformal 拦截的真实漏检比例。
    """
    dec = conformal_guard.evaluate(pred_obj.probs, ood_scores=pred_obj.ood_score)
    cov = sum(1 for i in range(len(y_te)) if int(y_te[i]) in dec.prediction_sets[i])
    c_rate = cov / max(len(y_te), 1)
    c_lo, c_hi = _wilson_ci(cov, len(y_te))
    per_cls: dict[str, float] = {}
    for cls_id in sorted(int(c) for c in np.unique(y_te)):
        mask_c = y_te == cls_id
        cname = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        per_cls[cname] = round(float(np.mean(dec.is_abstained[mask_c])), 6)

    attack_mask = y_te != 0
    if np.any(attack_mask):
        early_routed_att = pred_obj.stage0_exited & attack_mask
        guard_hit = pred_obj.is_ood_suspect | dec.is_abstained
        attack_early_routed_rate = float(np.mean(pred_obj.stage0_exited[attack_mask]))
        attack_early_routed_rescued_by_guard_rate = float(
            np.mean((early_routed_att & guard_hit)[attack_mask])
        )
        attack_final_missed_via_early_exit_rate = float(
            np.mean((early_routed_att & (pred_obj.preds == 0) & (~guard_hit))[attack_mask])
        )
    else:
        attack_early_routed_rate = 0.0
        attack_early_routed_rescued_by_guard_rate = 0.0
        attack_final_missed_via_early_exit_rate = 0.0

    return {
        "mode": conformal_guard.mode,
        "alpha": conformal_guard.alpha,
        "target_coverage": round(1.0 - conformal_guard.alpha, 4),
        "calibration_samples": int(calibration_samples),
        "test_samples": int(len(y_te)),
        "empirical_coverage": round(c_rate, 6),
        "coverage_wilson_95ci": [round(c_lo, 6), round(c_hi, 6)],
        "avg_prediction_set_size": round(float(np.mean(dec.set_sizes)), 4),
        "empty_set_abstain_rate": round(float(np.mean(dec.empty_set_abstained)), 6),
        "geo_ood_abstain_rate": round(float(np.mean(dec.geo_ood_abstained)), 6),
        "overall_abstain_rate": round(float(np.mean(dec.is_abstained)), 6),
        "ood_suspect_rate": round(float(np.mean(pred_obj.is_ood_suspect)), 6),
        "early_exit_rate": round(float(pred_obj.early_exit_rate), 6),
        "attack_early_routed_rate": round(attack_early_routed_rate, 6),
        "attack_early_routed_rescued_by_guard_rate": round(
            attack_early_routed_rescued_by_guard_rate, 6
        ),
        "attack_final_missed_via_early_exit_rate": round(
            attack_final_missed_via_early_exit_rate, 6
        ),
        "per_class_abstain_rate": per_cls,
    }


class DeepDfcCascadeTrainer:
    """重构版方案 B（Deep-DFC Hybrid Cascade）多阶段 GPU 训练器。"""

    def __init__(self, config: NidsConfig) -> None:
        self.config = config
        self.device = resolve_device(config.project.device)

    def _train_deep_dfc_branch(
        self,
        x_tr_dl: np.ndarray,
        m_tr: np.ndarray,
        y_tr: np.ndarray,
        x_va_dl: np.ndarray,
        m_va: np.ndarray,
        y_va: np.ndarray,
        num_classes: int,
    ) -> DeepDfcNeuralBranch:
        v2 = self.config.v2
        tr_cfg = self.config.training
        arch = DeepDfcArchConfig(
            in_features=x_tr_dl.shape[1],
            num_classes=num_classes,
            tabm_hidden_dim=v2.tabm_hidden_dim,
            tabm_num_blocks=v2.tabm_num_blocks,
            tabm_ensemble_size=v2.tabm_ensemble_size,
            plr_num_frequencies=v2.plr_num_frequencies,
            ssm_d_model=v2.ssm_d_model,
            ssm_d_state=v2.ssm_d_state,
            metric_dim=v2.metric_dim,
            num_benign_prototypes=v2.num_benign_prototypes,
            num_attack_prototypes=v2.num_attack_prototypes,
            dropout=v2.dropout,
        )
        model = DeepDfcNeuralBranch(arch).to(self.device)

        # 保先验温和类别权重（确保正常类权重 >= 1.0，防止过度偏置推高 FPR）
        class_weights = compute_class_weights(y_tr, num_classes=num_classes, max_weight=3.5)
        if class_weights[0] > 0:
            class_weights = class_weights / torch.clamp(class_weights[0], min=1e-4)
            class_weights = torch.clamp(class_weights, min=0.0, max=3.5)
        class_weights = class_weights.to(self.device)
        cls_criterion = WeightedFocalLoss(
            gamma=1.5,
            class_weights=class_weights,
            label_smoothing=tr_cfg.label_smoothing,
        )
        dfc_criterion = DeepDfcLoss()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=v2.deep_learning_rate,
            weight_decay=tr_cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(v2.deep_epochs, 1)
        )
        use_amp = bool(tr_cfg.use_amp and self.device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        use_gpu_resident = (
            self.device.type == "cuda"
            and (x_tr_dl.nbytes + m_tr.nbytes + x_va_dl.nbytes + m_va.nbytes) < 600 * 1024 * 1024
        )
        if use_gpu_resident:
            x_tr_gpu = torch.from_numpy(x_tr_dl).to(self.device)
            m_tr_gpu = torch.from_numpy(m_tr).to(self.device)
            y_tr_gpu = torch.from_numpy(y_tr).to(self.device)
            x_va_gpu = torch.from_numpy(x_va_dl).to(self.device)
            m_va_gpu = torch.from_numpy(m_va).to(self.device)
            n_tr_gpu = x_tr_gpu.size(0)
            n_va_gpu = x_va_gpu.size(0)
            val_bs = max(v2.deep_batch_size * 2, 2048)
        else:
            train_ds = TensorDataset(
                torch.from_numpy(x_tr_dl),
                torch.from_numpy(m_tr),
                torch.from_numpy(y_tr),
            )
            val_ds = TensorDataset(
                torch.from_numpy(x_va_dl),
                torch.from_numpy(m_va),
                torch.from_numpy(y_va),
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=v2.deep_batch_size,
                shuffle=True,
                drop_last=False,
                pin_memory=(self.device.type == "cuda"),
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=max(v2.deep_batch_size * 2, 2048),
                shuffle=False,
            )

        best_val_score = -1.0
        best_state = copy.deepcopy(model.state_dict())
        stale_epochs = 0

        for _epoch in range(v2.deep_epochs):
            model.train()
            if use_gpu_resident:
                perm = torch.randperm(n_tr_gpu, device=self.device)
                for start in range(0, n_tr_gpu, v2.deep_batch_size):
                    idx_b = perm[start : start + v2.deep_batch_size]
                    xb = x_tr_gpu[idx_b]
                    mb = m_tr_gpu[idx_b]
                    yb = y_tr_gpu[idx_b]

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        out = model.forward_detailed(xb, mb)
                        loss = compute_deep_dfc_training_loss(
                            out=out,
                            targets=yb,
                            cls_criterion=cls_criterion,
                            dfc_criterion=dfc_criterion,
                            model=model,
                            tabm_member_weight=v2.tabm_member_loss_weight,
                            dfc_loss_weight=v2.dfc_loss_weight,
                        )
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
            else:
                for xb, mb, yb in train_loader:
                    xb = xb.to(self.device, non_blocking=True)
                    mb = mb.to(self.device, non_blocking=True)
                    yb = yb.to(self.device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        out = model.forward_detailed(xb, mb)
                        loss = compute_deep_dfc_training_loss(
                            out=out,
                            targets=yb,
                            cls_criterion=cls_criterion,
                            dfc_criterion=dfc_criterion,
                            model=model,
                            tabm_member_weight=v2.tabm_member_loss_weight,
                            dfc_loss_weight=v2.dfc_loss_weight,
                        )
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()

            scheduler.step()

            # 验证集早停：综合 Macro-F1 与 Weighted-F1，兼顾稀缺类与低误报
            model.eval()
            val_preds: list[np.ndarray] = []
            with torch.no_grad():
                if use_gpu_resident:
                    for start in range(0, n_va_gpu, val_bs):
                        xb = x_va_gpu[start : start + val_bs]
                        mb = m_va_gpu[start : start + val_bs]
                        logits, _, _, _, _, _, _ = model(xb, mb)
                        val_preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
                else:
                    for xb, mb, _ in val_loader:
                        xb = xb.to(self.device, non_blocking=True)
                        mb = mb.to(self.device, non_blocking=True)
                        logits, _, _, _, _, _, _ = model(xb, mb)
                        val_preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
            y_va_hat = np.concatenate(val_preds)
            mf1 = float(f1_score(y_va, y_va_hat, average="macro", zero_division=0))
            wf1 = float(f1_score(y_va, y_va_hat, average="weighted", zero_division=0))
            score = 0.65 * mf1 + 0.35 * wf1

            if score > best_val_score + 1e-4:
                best_val_score = score
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= tr_cfg.early_stopping_patience:
                    break

        model.load_state_dict(best_state)
        model.eval()

        # 锁定正常业务原型安全锚点与安全半径 r_k（供在线防投毒 EMA 与零日偏离 σ 使用）
        benign_mask = y_va == 0
        if np.any(benign_mask):
            model.calibrate_benign_geometry(
                torch.from_numpy(x_va_dl[benign_mask]),
                torch.from_numpy(m_va[benign_mask]),
            )
        return model

    def _infer_deep_numpy(
        self,
        model: DeepDfcNeuralBranch,
        x_dl: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        probs_list: list[np.ndarray] = []
        dist_list: list[np.ndarray] = []
        ent_list: list[np.ndarray] = []
        bs = 2048
        with torch.no_grad():
            for i in range(0, len(x_dl), bs):
                xb = torch.from_numpy(x_dl[i : i + bs]).to(self.device)
                mb = torch.from_numpy(mask[i : i + bs]).to(self.device)
                _, p, _, d_min, f_ent, _, _ = model(xb, mb)
                probs_list.append(p.cpu().numpy())
                dist_list.append(d_min.cpu().numpy())
                ent_list.append(f_ent.cpu().numpy())
        return np.vstack(probs_list), np.concatenate(dist_list), np.concatenate(ent_list)

    def fit_and_evaluate(
        self,
        bundle: DatasetBundle,
        save_dir: str | Path | None = None,
        export_onnx: bool = True,
        verbose: bool = True,
    ) -> V2TrainingArtifacts:
        """在给定 DatasetBundle 上完整执行 v2.0 重构版方案 B 训练、校准、导出与评估。"""
        t0 = time.perf_counter()
        seed = self.config.project.seed
        set_global_seed(seed)

        # 1. 自适应严格四划分：保证 Split Conformal 校准集 100% 独立，同时在大数据集上恢复训练样本量
        #   - fit_idx (~82%–89%) : 仅用于预处理器拟合、Stage-0、GBDT 与 Deep-DFC 权重训练
        #   - val_idx (~8%–10%)  : 仅用于早停选模、Stage-0 阈值、逐分支温度与 Meta-Fusion 权重及原型锚点校准
        #   - cal_idx (<=20,000) : 训练与模型选择全程完全不可见的独立校准集，专用于 Split Conformal
        n_total = len(bundle.y_train)
        indices = np.arange(n_total)
        _, counts = np.unique(bundle.y_train, return_counts=True)
        strat_all = bundle.y_train if np.all(counts >= 4) and len(counts) > 1 else None
        if n_total >= 4000:
            val_target = min(int(round(0.10 * n_total)), 50000)
            cal_target = min(int(round(0.08 * n_total)), 20000)
        else:
            val_target = max(int(round(0.12 * n_total)), len(counts) * 2)
            cal_target = max(int(round(0.10 * n_total)), len(counts) * 2)
        holdout_size = min(val_target + cal_target, int(0.34 * n_total))
        cal_frac_of_hold = min(max(cal_target / max(holdout_size, 1), 0.25), 0.6)

        tr_idx, hold_idx = train_test_split(
            indices, test_size=holdout_size, random_state=seed, stratify=strat_all
        )
        y_hold = bundle.y_train[hold_idx]
        _, h_counts = np.unique(y_hold, return_counts=True)
        strat_hold = y_hold if np.all(h_counts >= 2) and len(h_counts) > 1 else None
        va_idx, cal_idx = train_test_split(
            hold_idx, test_size=cal_frac_of_hold, random_state=seed + 1, stratify=strat_hold
        )

        x_tr_raw = bundle.x_train[tr_idx]
        y_tr = bundle.y_train[tr_idx]
        x_va_raw = bundle.x_train[va_idx]
        y_va = bundle.y_train[va_idx]
        x_cal_raw = bundle.x_train[cal_idx]
        y_cal = bundle.y_train[cal_idx]
        x_te_raw = bundle.x_test
        y_te = bundle.y_test

        if verbose:
            console.rule(
                f"[bold cyan]NIDS v2.1 Deep-DFC Hybrid Cascade 训练启动 "
                f"({bundle.dataset_name} | device={self.device})[/bold cyan]"
            )

        # 2. 双模态预处理器（仅在 tr_idx 拟合）
        preprocessor = FlowFeaturePreprocessor(
            feature_names=bundle.feature_names,
            scaler_type=self.config.features.scaler,
            log1p_skew_threshold=self.config.features.log1p_skew_threshold,
            clip_quantile_low=self.config.features.clip_quantile_low,
            clip_quantile_high=self.config.features.clip_quantile_high,
        ).fit(x_tr_raw)

        x_tr_gbdt = preprocessor.transform_for_gbdt(x_tr_raw)
        x_va_gbdt = preprocessor.transform_for_gbdt(x_va_raw)
        x_cal_gbdt = preprocessor.transform_for_gbdt(x_cal_raw)
        x_tr_dl, m_tr = preprocessor.transform_with_mask(x_tr_raw)
        x_va_dl, m_va = preprocessor.transform_with_mask(x_va_raw)
        x_cal_dl, m_cal = preprocessor.transform_with_mask(x_cal_raw)

        v2 = self.config.v2

        # 3. Stage-0 极速早退闸门
        if verbose:
            console.print("[bold yellow]Phase 1/4[/bold yellow] 训练 Stage-0 极速早退闸门 (LightGBM Fast Gate)...")
        stage0_gate = Stage0FastGate(
            Stage0Config(
                n_estimators=v2.stage0_n_estimators,
                num_leaves=v2.stage0_num_leaves,
                target_attack_recall=v2.stage0_target_recall,
                seed=seed,
            )
        ).fit(x_tr_gbdt, y_tr, x_va_gbdt, y_va)
        if verbose:
            console.print(
                f"  Stage-0 安全阈值={stage0_gate.safe_attack_prob_threshold:.4f} | "
                f"验证集攻击召回={stage0_gate.val_attack_recall:.4%} | "
                f"验证集早退放行率={stage0_gate.val_early_exit_rate:.2%}"
            )

        # 4. Stage-1A 原生 NaN 异构树分支 (LightGBM + CatBoost)
        if verbose:
            console.print(
                "[bold yellow]Phase 2/4[/bold yellow] 训练 Stage-1A 原生 NaN 异构双树 (LightGBM + CatBoost)..."
            )
        gbdt_branch = GbdtEnsembleBranch(
            num_classes=bundle.num_classes,
            cfg=GbdtHyperConfig(
                lgbm_n_estimators=v2.lgbm_n_estimators,
                lgbm_num_leaves=v2.lgbm_num_leaves,
                lgbm_max_depth=v2.lgbm_max_depth,
                lgbm_learning_rate=v2.lgbm_learning_rate,
                lgbm_min_child_samples=v2.lgbm_min_child_samples,
                lgbm_feature_fraction=v2.lgbm_feature_fraction,
                lgbm_reg_lambda=v2.lgbm_reg_lambda,
                use_catboost=v2.use_catboost,
                catboost_iterations=v2.catboost_iterations,
                catboost_depth=v2.catboost_depth,
                catboost_learning_rate=v2.catboost_learning_rate,
                catboost_l2_leaf_reg=v2.catboost_l2_leaf_reg,
                apply_bayes_deweighting=v2.gbdt_apply_bayes_deweighting,
                seed=seed,
            ),
        ).fit(x_tr_gbdt, y_tr, x_va_gbdt, y_va)

        # 5. Stage-1B 深度分支 (PLR-TabM + Selective-SSM + Deep-DFC 可微双池模糊原型)
        if verbose:
            console.print(
                f"[bold yellow]Phase 3/4[/bold yellow] 训练 Stage-1B Deep-DFC 深度分支 "
                f"(PLR-TabM K={v2.tabm_ensemble_size} + Selective-SSM + 双池模糊原型 P={v2.num_benign_prototypes}+{v2.num_attack_prototypes})..."
            )
        neural_branch = self._train_deep_dfc_branch(
            x_tr_dl=x_tr_dl,
            m_tr=m_tr,
            y_tr=y_tr,
            x_va_dl=x_va_dl,
            m_va=m_va,
            y_va=y_va,
            num_classes=bundle.num_classes,
        )

        # 6. 验证集 (val_idx) 拟合温度校准元融合与 OOD 基线；完全未见校准集 (cal_idx) 专门拟合 Split Conformal
        if verbose:
            console.print(
                "[bold yellow]Phase 4/4[/bold yellow] 验证集温度校准融合 + 独立校准集 Split Conformal + ONNX 导出..."
            )
        p_va_lgbm = gbdt_branch.predict_lgbm_proba(x_va_gbdt)
        p_va_cb = gbdt_branch.predict_catboost_proba(x_va_gbdt)
        p_va_dfc, d_va_dfc, e_va_dfc = self._infer_deep_numpy(neural_branch, x_va_dl, m_va)
        exc_va = preprocessor.compute_input_exceedance(x_va_raw)

        meta_fusion = CalibratedMetaFusion().fit(
            p_lgbm=p_va_lgbm,
            p_catboost=p_va_cb,
            p_deep_dfc=p_va_dfc,
            y_val=y_va,
            min_benign_dist=d_va_dfc,
            fuzzy_entropy=e_va_dfc,
            input_exceedance=exc_va,
            ood_percentile=self.config.ood.percentile_threshold,
        )

        # 在模型训练、早停与元融合全程绝对未见的独立 cal_idx 上计算 Split Conformal 分位数
        p_cal_lgbm = gbdt_branch.predict_lgbm_proba(x_cal_gbdt)
        p_cal_cb = gbdt_branch.predict_catboost_proba(x_cal_gbdt)
        p_cal_dfc, d_cal_dfc, e_cal_dfc = self._infer_deep_numpy(neural_branch, x_cal_dl, m_cal)
        exc_cal = preprocessor.compute_input_exceedance(x_cal_raw)
        p_cal_fused = meta_fusion.fuse(p_cal_lgbm, p_cal_cb, p_cal_dfc)
        ood_cal_scores = meta_fusion.compute_ood_score(d_cal_dfc, e_cal_dfc, input_exceedance=exc_cal)

        conformal_guard = SplitConformalGuardrail(alpha=v2.conformal_alpha).fit(
            probs_cal=p_cal_fused,
            y_cal=y_cal,
            ood_scores_cal=ood_cal_scores,
        )
        cal_conf_dec = conformal_guard.evaluate(p_cal_fused, ood_scores=ood_cal_scores)
        cal_sigmas = np.maximum(
            (d_cal_dfc - meta_fusion.ood_dist_mean) / max(meta_fusion.ood_dist_std, 1e-4),
            0.0,
        )
        drift_monitor = OnlineDriftMonitor(bundle.feature_names).fit_baseline(
            x_tr_dl,
            baseline_abstain_rate=float(np.mean(cal_conf_dec.is_abstained)),
            baseline_proto_sigma=float(np.mean(cal_sigmas)),
        )
        if verbose:
            console.print(
                f"  校准权重 ({meta_fusion.fusion_mode}): "
                f"LightGBM={meta_fusion.w_lgbm:.3f} (T={meta_fusion.t_lgbm:.2f}), "
                f"CatBoost={meta_fusion.w_catboost:.3f} (T={meta_fusion.t_catboost:.2f}), "
                f"Deep-DFC={meta_fusion.w_deep_dfc:.3f} (T={meta_fusion.t_deep_dfc:.2f}), "
                f"PostT={meta_fusion.temperature:.3f}, "
                f"独立 Conformal (n={len(y_cal)}) q_hat={conformal_guard.q_hat:.4f} (alpha={v2.conformal_alpha})"
            )

        # 7. 可选持久化与 ONNX 单图导出验证
        ckpt_dir: Path | None = None
        onnx_path: Path | None = None
        onnx_max_diff = 0.0
        onnx_session: OnnxDeepDfcSession | None = None

        cascade = DeepDfcHybridCascade(
            preprocessor=preprocessor,
            stage0_gate=stage0_gate,
            gbdt_branch=gbdt_branch,
            neural_branch=neural_branch,
            meta_fusion=meta_fusion,
            class_names=bundle.class_names,
            device=str(self.device),
        )

        if save_dir is not None:
            ckpt_dir = Path(save_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            if export_onnx:
                onnx_path, onnx_max_diff = export_deep_dfc_to_onnx(
                    neural_branch,
                    ckpt_dir / "deep_dfc.onnx",
                    verify=True,
                )
                # 导出会将模型移回 CPU，重新移回目标设备供评估
                neural_branch.to(self.device).eval()
                onnx_session = OnnxDeepDfcSession(onnx_path)
                cascade.onnx_session = onnx_session

        # 8. 在严格隔离测试集上完成全量融合评估 + 开启 Stage-0 实战早退评估 + 子分支消融诊断
        t_inf0 = time.perf_counter()
        full_pred = cascade.predict_batch(
            x_te_raw,
            enable_early_exit=False,
            return_branch_probs=True,
        )
        full_elapsed = max(time.perf_counter() - t_inf0, 1e-6)
        eval_report = evaluate_predictions(
            y_te,
            full_pred.probs,
            bundle.class_names,
            model_name="NIDS v2.1 Deep-DFC Hybrid Cascade (Full)",
            dataset_name=bundle.dataset_name,
            elapsed_sec=full_elapsed,
        )

        t_inf1 = time.perf_counter()
        fast_pred = cascade.predict_batch(
            x_te_raw,
            enable_early_exit=True,
            return_branch_probs=False,
        )
        fast_elapsed = max(time.perf_counter() - t_inf1, 1e-6)
        eval_report_fast = evaluate_predictions(
            y_te,
            fast_pred.probs,
            bundle.class_names,
            model_name="NIDS v2.1 Deep-DFC Hybrid Cascade (Early-Exit)",
            dataset_name=bundle.dataset_name,
            elapsed_sec=fast_elapsed,
        )

        branch_reports: dict[str, dict[str, float]] = {}
        for bname, bprobs in full_pred.branch_probs.items():
            brep = evaluate_predictions(
                y_te,
                bprobs,
                bundle.class_names,
                model_name=f"v2.1-branch-{bname}",
                dataset_name=bundle.dataset_name,
                elapsed_sec=full_elapsed,
            )
            branch_reports[bname] = {
                "accuracy": brep.accuracy,
                "macro_f1": brep.macro_f1,
                "weighted_f1": brep.weighted_f1,
                "binary_dr": brep.binary_detection_rate,
                "binary_fpr": brep.binary_false_positive_rate,
                "roc_auc": brep.binary_roc_auc,
                "pr_auc": brep.binary_pr_auc,
            }

        # 在严格留出测试集上分别审计 Full 路径与默认 Early-Exit 路径的 Split Conformal 覆盖率、拒识率与早退攻击分流指标
        conformal_test_audit = audit_conformal_path(
            conformal_guard,
            full_pred,
            y_te,
            bundle.class_names,
            calibration_samples=int(len(y_cal)),
        )
        conformal_test_audit["early_exit_path"] = audit_conformal_path(
            conformal_guard,
            fast_pred,
            y_te,
            bundle.class_names,
            calibration_samples=int(len(y_cal)),
        )
        cov_rate = float(conformal_test_audit["empirical_coverage"])
        cov_lo, cov_hi = conformal_test_audit["coverage_wilson_95ci"]

        train_seconds = time.perf_counter() - t0

        if ckpt_dir is not None:
            extra: dict[str, Any] = {
                "dataset": bundle.dataset_name,
                "feature_names": bundle.feature_names,
                "split_sizes": {
                    "fit": int(len(y_tr)),
                    "val": int(len(y_va)),
                    "conformal_cal": int(len(y_cal)),
                    "test": int(len(y_te)),
                },
                "onnx_max_diff": onnx_max_diff,
                "train_seconds": round(train_seconds, 2),
                "early_exit_rate_test": round(fast_pred.early_exit_rate, 6),
                "conformal_alpha": v2.conformal_alpha,
                "conformal_q_hat": round(conformal_guard.q_hat, 6),
                "conformal_test_audit": conformal_test_audit,
                "branch_ablation": branch_reports,
            }
            cascade.save(ckpt_dir, extra_meta=extra)
            conformal_guard.save(ckpt_dir / "conformal.json")
            drift_monitor.save(ckpt_dir / "drift_baseline.json")
            eval_report.save_json(ckpt_dir / "eval_report.json")
            eval_report_fast.save_json(ckpt_dir / "eval_report_early_exit.json")
            write_checkpoint_checksums(ckpt_dir)

        if verbose:
            console.print(
                f"[bold green]v2.1 训练完成 ({train_seconds:.1f}s)[/bold green] | "
                f"Acc={eval_report.accuracy:.4f} | Macro-F1={eval_report.macro_f1:.4f} | "
                f"Weighted-F1={eval_report.weighted_f1:.4f} | "
                f"DR={eval_report.binary_detection_rate:.4f} | "
                f"FPR={eval_report.binary_false_positive_rate:.4f} | "
                f"AUC={eval_report.binary_roc_auc:.4f} | "
                f"ConformalCov={cov_rate:.4f} [{cov_lo:.4f},{cov_hi:.4f}] | "
                f"Stage0-Exit={fast_pred.early_exit_rate:.1%} (Fast-F1={eval_report_fast.macro_f1:.4f})"
            )

        return V2TrainingArtifacts(
            cascade=cascade,
            eval_report=eval_report,
            eval_report_early_exit=eval_report_fast,
            early_exit_rate=fast_pred.early_exit_rate,
            branch_reports=branch_reports,
            checkpoint_dir=ckpt_dir,
            onnx_path=onnx_path,
            onnx_max_diff=onnx_max_diff,
            train_seconds=train_seconds,
            conformal_test_audit=conformal_test_audit,
            val_calibration_bundle={
                "y_cal": y_cal,
                "probs_cal": p_cal_fused,
                "min_benign_dist_cal": d_cal_dfc,
                "fuzzy_entropy_cal": e_cal_dfc,
                "input_exc_cal": exc_cal,
                "ood_scores_cal": ood_cal_scores,
            },
        )
