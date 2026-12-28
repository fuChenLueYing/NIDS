"""三阶段 AFCM-MoE 端到端训练、ONNX 导出数值对齐与旧版基线对比测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nids import __version__
from nids.config import NidsConfig
from nids.datasets.synthetic import build_synthetic_bundle
from nids.models import AfcmMoeModel, OnnxNidsSession
from nids.training import AfcmMoeTrainer, train_and_evaluate_legacy_baseline


def test_end_to_end_afcm_moe_training_and_onnx_parity(tmp_path: Path) -> None:
    """完整跑通 Stage I AFCM++ -> Stage II SE-ResMLP -> Stage III Fusion -> Checkpoint -> ONNX。"""
    bundle = build_synthetic_bundle(num_records=900, seed=42)
    cfg = NidsConfig()
    cfg.project.device = "cpu"
    cfg.afcm.num_clusters = 4
    cfg.afcm.use_cpp_accelerator = False
    cfg.model.expert_hidden_dim = 48
    cfg.model.expert_num_blocks = 1
    cfg.model.fusion_hidden_dim = 48
    cfg.training.expert_epochs = 4
    cfg.training.fusion_epochs = 4
    cfg.training.batch_size = 128

    ckpt_dir = tmp_path / "ckpt"
    artifacts = AfcmMoeTrainer(cfg).fit_and_evaluate(bundle, save_dir=ckpt_dir, export_onnx=True)

    assert artifacts.eval_report.accuracy > 0.85
    assert artifacts.eval_report.binary_detection_rate > 0.85
    assert artifacts.onnx_path is not None and artifacts.onnx_path.exists()
    assert artifacts.onnx_max_diff < 1e-3

    # 验证重新加载 PyTorch 检查点与 ONNX Runtime 推理严格一致
    reloaded_model, meta = AfcmMoeModel.load_checkpoint(ckpt_dir, device="cpu")
    assert meta["arch_config"]["num_clusters"] == 4
    assert meta["version"] == __version__

    x_sample = artifacts.preprocessor.transform(bundle.x_test[:16])
    ort_session = OnnxNidsSession(artifacts.onnx_path, providers=["CPUExecutionProvider"])
    _, ort_probs, ort_u, ort_dk = ort_session.predict(x_sample)

    import torch

    with torch.no_grad():
        _, pt_probs, pt_u, pt_dk = reloaded_model(torch.from_numpy(x_sample))

    assert np.allclose(pt_probs.numpy(), ort_probs, atol=1e-4)
    assert np.allclose(pt_u.numpy(), ort_u, atol=1e-4)
    assert np.allclose(pt_dk.numpy(), ort_dk, atol=1e-4)


def test_legacy_baseline_runs_cleanly() -> None:
    """确保旧版 AFCM-ANN (11维+4x14 MLP+SGD/MSE) 基线对照模块正常完成评估。"""
    bundle = build_synthetic_bundle(num_records=600, seed=7)
    report = train_and_evaluate_legacy_baseline(bundle, device_pref="cpu", epochs=5, seed=7)
    assert 0.0 <= report.accuracy <= 1.0
    assert 0.0 <= report.macro_f1 <= 1.0
    assert report.num_samples == len(bundle.y_test)
