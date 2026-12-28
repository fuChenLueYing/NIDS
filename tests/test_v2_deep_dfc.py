"""NIDS v2.0 重构版方案 B (Deep-DFC Hybrid Cascade) 核心模型与端到端级联单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nids.config import NidsConfig
from nids.datasets.synthetic import build_synthetic_bundle
from nids.features import CANONICAL_FEATURE_DIM
from nids.models import (
    CalibratedMetaFusion,
    DeepDfcArchConfig,
    DeepDfcHybridCascade,
    DeepDfcLoss,
    DeepDfcNeuralBranch,
    DeepDfcPrototypeLayer,
    FeatureGroupSelectiveSsm,
    GbdtEnsembleBranch,
    GbdtHyperConfig,
    PlrTabMBackbone,
    export_deep_dfc_to_onnx,
)
from nids.training import DeepDfcCascadeTrainer


def test_plr_tabm_and_selective_ssm_shapes_and_missing_mask() -> None:
    """验证 PLR-TabM 与跨 7 家族 Selective-SSM 的输出维度、缺失掩码安全性及梯度畅通性。"""
    torch.manual_seed(42)
    x = torch.randn(16, CANONICAL_FEATURE_DIM)
    mask = (torch.rand(16, CANONICAL_FEATURE_DIM) > 0.75).float()

    tabm = PlrTabMBackbone(
        in_features=CANONICAL_FEATURE_DIM,
        num_classes=10,
        hidden_dim=64,
        num_blocks=2,
        ensemble_size=4,
        num_frequencies=4,
    )
    h_tabm, member_logits, ens_var = tabm(x, mask)
    assert h_tabm.shape == (16, 64)
    assert member_logits.shape == (16, 4, 10)
    assert ens_var.shape == (16,)
    assert torch.all(torch.isfinite(member_logits))

    ssm = FeatureGroupSelectiveSsm(in_features=CANONICAL_FEATURE_DIM, d_model=32, d_state=8)
    x_req = x.clone().requires_grad_(True)
    h_ssm = ssm(x_req, mask)
    assert h_ssm.shape == (16, 64)
    assert torch.all(torch.isfinite(h_ssm))

    # 验证双向 SSM 对首尾特征组均具有非零梯度（反向池化覆盖全序列）
    loss = member_logits.sum() + h_ssm.sum()
    loss.backward()
    assert tabm.plr.frequencies.grad is not None
    assert x_req.grad is not None
    assert float(x_req.grad[:, :12].abs().sum().item()) > 0.0
    assert float(x_req.grad[:, 69:].abs().sum().item()) > 0.0


def test_deep_dfc_dual_pool_and_anti_poisoning_ema_guard() -> None:
    """验证 Deep-DFC 双池 Student-t 模糊原型、防坍缩损失与四重防投毒在线 EMA 护栏。"""
    torch.manual_seed(7)
    layer = DeepDfcPrototypeLayer(
        in_dim=48, metric_dim=16, num_benign_prototypes=4, num_attack_prototypes=6
    )
    # 验证具备真正的逐原型逐维各向异性精度参数 (P, metric_dim)
    assert layer.raw_diag_prec.shape == (10, 16)
    h = torch.randn(32, 48)
    y = torch.zeros(32, dtype=torch.long)
    y[16:] = 1

    out = layer(h)
    assert out.memberships.shape == (32, 10)
    assert torch.allclose(out.memberships.sum(dim=-1), torch.ones(32), atol=1e-5)
    assert torch.all((out.fuzzy_entropy >= 0.0) & (out.fuzzy_entropy <= 1.0001))

    loss_fn = DeepDfcLoss()
    loss = loss_fn(out, y, layer.prototypes, layer.num_benign)
    assert torch.isfinite(loss) and float(loss.item()) >= 0.0

    # 校准正常锚点、各向异性安全半径与自适应门限
    z_clean = layer.prototypes[:4].detach().repeat(8, 1) + 0.05 * torch.randn(32, 16)
    layer.calibrate_benign_anchors(z_clean, percentile=95.0)
    anchor_before = layer.anchor_prototypes.clone()

    # 1. 构造高置信、低熵、位于安全半径内的温和漂移正常流 -> 应被 EMA 温和吸收且漂移受限
    z_drift_benign = layer.prototypes[0].detach().unsqueeze(0).repeat(12, 1) + 0.04
    rep_ok = layer.update_benign_prototypes_ema(
        z_batch=z_drift_benign,
        benign_probs=torch.full((12,), 0.995),
        fuzzy_entropy=torch.full((12,), 0.20),
        ema_decay=0.05,
        min_benign_prob=0.95,
        max_fuzzy_entropy=0.65,
        max_anchor_drift=0.30,
    )
    assert rep_ok.accepted_count > 0
    assert rep_ok.max_anchor_drift <= 0.3001

    # 2. 构造慢速投毒攻击（远端离群 / 低置信 / 高模糊熵）-> 必须被防投毒护栏 100% 拒绝
    z_poison = layer.prototypes[0].detach().unsqueeze(0).repeat(10, 1) + 12.0
    rep_poison = layer.update_benign_prototypes_ema(
        z_batch=z_poison,
        benign_probs=torch.cat([torch.full((4,), 0.70), torch.full((6,), 0.995)]),
        fuzzy_entropy=torch.cat([torch.full((4,), 0.20), torch.full((3,), 0.90), torch.full((3,), 0.15)]),
        min_benign_prob=0.95,
        max_fuzzy_entropy=0.65,
    )
    assert rep_poison.accepted_count == 0
    assert rep_poison.rejected_low_confidence == 4
    assert rep_poison.rejected_high_entropy == 3
    assert rep_poison.rejected_out_of_radius == 3

    # 3. 验证一键回滚至训练锁定锚点
    layer.reset_ema_to_anchor()
    assert torch.allclose(layer.prototypes.detach(), anchor_before)


def test_gbdt_native_nan_discontinuous_classes() -> None:
    """验证 LightGBM + CatBoost 原生处理 NaN 与不连续类别子集（如仅有类 0, 1, 6）无损还原 10 维概率。"""
    rng = np.random.default_rng(99)
    x = rng.normal(size=(360, CANONICAL_FEATURE_DIM)).astype(np.float32)
    # 注入大面积跨库原生缺失 NaN
    x[:, 4:10] = np.nan
    x[:180, 50:55] = np.nan
    y = np.array([0, 1, 6] * 120, dtype=np.int64)
    # 为 3 个类构造清晰信号
    x[y == 1, 0] += 4.0
    x[y == 6, 45] += 5.0

    branch = GbdtEnsembleBranch(
        num_classes=10,
        cfg=GbdtHyperConfig(
            lgbm_n_estimators=40,
            catboost_iterations=40,
            use_catboost=True,
            early_stopping_rounds=10,
        ),
    ).fit(x[:270], y[:270], x[270:], y[270:])

    p_l = branch.predict_lgbm_proba(x[270:])
    p_c = branch.predict_catboost_proba(x[270:])
    assert p_l.shape == (90, 10)
    assert p_c is not None and p_c.shape == (90, 10)
    # 未出现的类别概率应严格为 0
    assert np.all(p_l[:, 2] == 0.0) and np.all(p_c[:, 2] == 0.0)
    assert np.allclose(p_l.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(p_c.sum(axis=1), 1.0, atol=1e-5)
    assert float(np.mean(np.argmax(p_l, axis=1) == y[270:])) > 0.90


def test_deep_dfc_neural_branch_onnx_export_parity(tmp_path: Path) -> None:
    """验证完整 DeepDfcNeuralBranch 单图 ONNX 导出与 PyTorch 数值严格对齐。"""
    arch = DeepDfcArchConfig(
        in_features=CANONICAL_FEATURE_DIM,
        num_classes=10,
        tabm_hidden_dim=64,
        tabm_num_blocks=2,
        tabm_ensemble_size=4,
        plr_num_frequencies=4,
        ssm_d_model=32,
        ssm_d_state=8,
        metric_dim=32,
        num_benign_prototypes=4,
        num_attack_prototypes=6,
    )
    model = DeepDfcNeuralBranch(arch).eval()
    onnx_path, max_diff = export_deep_dfc_to_onnx(model, tmp_path / "deep_dfc.onnx", verify=True)
    assert onnx_path.exists()
    assert max_diff < 1e-4


def test_end_to_end_v2_deep_dfc_hybrid_cascade_training_and_reload(tmp_path: Path) -> None:
    """端到端跑通重构版方案 B 完整 4 阶段训练 -> 零 pickle 保存 -> ONNX 重新加载 -> 推理一致性验证。"""
    bundle = build_synthetic_bundle(num_records=1000, seed=42)
    cfg = NidsConfig()
    cfg.project.device = "cpu"
    cfg.v2.stage0_n_estimators = 30
    cfg.v2.lgbm_n_estimators = 45
    cfg.v2.catboost_iterations = 45
    cfg.v2.use_catboost = True
    cfg.v2.tabm_hidden_dim = 64
    cfg.v2.tabm_num_blocks = 1
    cfg.v2.tabm_ensemble_size = 4
    cfg.v2.plr_num_frequencies = 4
    cfg.v2.ssm_d_model = 32
    cfg.v2.metric_dim = 32
    cfg.v2.num_benign_prototypes = 4
    cfg.v2.num_attack_prototypes = 8
    cfg.v2.deep_epochs = 6
    cfg.v2.deep_batch_size = 128

    ckpt_dir = tmp_path / "v2_ckpt"
    artifacts = DeepDfcCascadeTrainer(cfg).fit_and_evaluate(
        bundle, save_dir=ckpt_dir, export_onnx=True, verbose=False
    )

    assert artifacts.eval_report.accuracy > 0.90
    assert artifacts.eval_report.binary_detection_rate > 0.90
    assert artifacts.eval_report_early_exit.accuracy > 0.88
    assert artifacts.onnx_path is not None and artifacts.onnx_path.exists()
    assert artifacts.onnx_max_diff < 1e-4
    assert "lgbm" in artifacts.branch_reports
    assert "catboost" in artifacts.branch_reports
    assert "deep_dfc" in artifacts.branch_reports
    # 验证严格四划分下的留出 Split Conformal 经验覆盖率审计与 95% Wilson CI
    audit = artifacts.conformal_test_audit
    assert audit["calibration_samples"] > 0
    assert 0.85 <= audit["empirical_coverage"] <= 1.0
    assert len(audit["coverage_wilson_95ci"]) == 2

    # 验证零 pickle 重新加载（ONNX 生产模式）与训练时预测严格一致
    reloaded = DeepDfcHybridCascade.load(ckpt_dir, prefer_onnx=True, device="cpu")
    assert reloaded.backend == "onnxruntime+gbdt"

    pred_orig = artifacts.cascade.predict_batch(bundle.x_test[:32], enable_early_exit=False)
    pred_reload = reloaded.predict_batch(bundle.x_test[:32], enable_early_exit=False)
    assert np.allclose(pred_orig.probs, pred_reload.probs, atol=1e-4)
    assert np.array_equal(pred_orig.preds, pred_reload.preds)
    assert np.allclose(pred_orig.min_benign_dist, pred_reload.min_benign_dist, atol=1e-4)
    assert np.allclose(pred_orig.fuzzy_entropy, pred_reload.fuzzy_entropy, atol=1e-4)

    # 验证开启在线防投毒 EMA 模式可平滑运行且返回审计报告
    pred_ema = reloaded.predict_batch(
        bundle.x_test[:32], enable_early_exit=False, enable_ema_adaptation=True
    )
    assert pred_ema.ema_report is not None
    assert pred_ema.ema_report.total_seen == 32


def test_gbdt_bayes_prior_restoration_and_per_branch_calibrated_fusion(tmp_path: Path) -> None:
    """验收方案 B 推理贝叶斯还原（含零非活跃类泄漏、持久化与旧版兼容）及逐分支独立温度融合。"""
    # 1. 验证精确贝叶斯还原数学恒等式：P_restored(c|x) ∝ P_weighted(c|x) / w_c
    branch = GbdtEnsembleBranch(num_classes=5)
    branch.active_classes_ = [0, 1, 4]
    branch.class_weights_ = {0: 1.0, 1: 2.0, 4: 2.5}
    branch.apply_bayes_deweighting_ = True

    p_weighted = np.array([[0.40, 0.40, 0.0, 0.0, 0.20]], dtype=np.float32)
    p_restored = branch._apply_bayes_prior_restore(p_weighted)
    # 理论值：[0.4/1.0, 0.4/2.0, 0, 0, 0.2/2.5] = [0.40, 0.20, 0, 0, 0.08] -> 归一化 [0.588235, 0.294118, 0, 0, 0.117647]
    expected = np.array([[0.40, 0.20, 0.0, 0.0, 0.08]], dtype=np.float64)
    expected /= expected.sum()
    assert np.allclose(p_restored, expected, atol=1e-6)
    assert p_restored[0, 2] == 0.0 and p_restored[0, 3] == 0.0

    # 2. 验证 GBDT 训练提权 + 验证同权早停 + 保存/重载 class_weights 往返一致
    rng = np.random.default_rng(17)
    x = rng.normal(size=(400, CANONICAL_FEATURE_DIM)).astype(np.float32)
    y = np.array([0] * 280 + [1] * 80 + [4] * 40, dtype=np.int64)
    x[y == 1, 0] += 3.5
    x[y == 4, 1] += 4.0
    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]

    gbdt = GbdtEnsembleBranch(
        num_classes=10,
        cfg=GbdtHyperConfig(
            lgbm_n_estimators=40,
            catboost_iterations=40,
            use_catboost=False,
            early_stopping_rounds=10,
            apply_bayes_deweighting=True,
        ),
    ).fit(x[:300], y[:300], x[300:], y[300:])
    assert gbdt.class_weights_[0] == 1.0
    assert gbdt.class_weights_[4] > gbdt.class_weights_[1] > 1.0
    gbdt.save(tmp_path / "gbdt_b")
    gbdt_reloaded = GbdtEnsembleBranch.load(tmp_path / "gbdt_b")
    assert gbdt_reloaded.apply_bayes_deweighting_ is True
    assert gbdt_reloaded.class_weights_ == gbdt.class_weights_
    assert np.allclose(
        gbdt.predict_lgbm_proba(x[300:]),
        gbdt_reloaded.predict_lgbm_proba(x[300:]),
        atol=1e-6,
    )

    # 3. 验证逐分支独立温度校准对齐尖锐 GBDT 与柔化深度分支，且兼容旧版 log_linear 检查点
    n_val = 600
    y_val = rng.integers(0, 3, size=n_val)
    # 构造 ~80% 准确率的真实含噪分数，使 *3.5 显著过自信、*0.35 显著欠自信
    base_logits = rng.normal(0.0, 1.4, size=(n_val, 3))
    base_logits[np.arange(n_val), y_val] += 1.8

    def _sm(lg: np.ndarray) -> np.ndarray:
        s = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(s)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    p_sharp = _sm(base_logits * 3.5)  # 模拟过自信 GBDT
    p_soft = _sm(base_logits * 0.35)  # 模拟 Focal+LabelSmoothing 柔化深度分支

    mf = CalibratedMetaFusion().fit(p_sharp, None, p_soft, y_val)
    assert mf.fusion_mode == "calibrated_linear_prob"
    assert mf.t_lgbm > 1.5  # 过自信分支应被升温软化
    assert mf.t_deep_dfc < 0.6  # 过柔分支应被降温拉齐
    assert 0.2 <= mf.w_lgbm <= 0.8 and 0.2 <= mf.w_deep_dfc <= 0.8

    fused_p = mf.fuse(p_sharp, None, p_soft)
    assert np.allclose(fused_p.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(CalibratedMetaFusion.from_dict(mf.to_dict()).fuse(p_sharp, None, p_soft), fused_p, atol=1e-6)

    # 旧版 JSON 无 fusion_mode 时自动回退 log_linear
    legacy_mf = CalibratedMetaFusion.from_dict(
        {"w_lgbm": 0.5, "w_catboost": 0.2, "w_deep_dfc": 0.3, "temperature": 0.85}
    )
    assert legacy_mf.fusion_mode == "log_linear"
