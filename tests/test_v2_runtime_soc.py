"""NIDS v2.0 生产闭环测试：Split Conformal 零日拒识、TreeSHAP + MITRE ATT&CK、PSI 概念漂移与 SOC v2.0 API。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from nids.config import NidsConfig
from nids.datasets.synthetic import (
    build_synthetic_bundle,
    generate_zeek_records,
    write_sample_zeek_jsonl,
)
from nids.runtime import (
    OnlineDriftMonitor,
    RealtimeNidsDetector,
    SplitConformalGuardrail,
    create_app,
    replay_zeek_jsonl,
)
from nids.training import DeepDfcCascadeTrainer


def test_split_conformal_coverage_and_ood_abstention(tmp_path: Path) -> None:
    """验证 Split Conformal 分布无关有限样本覆盖率与极端分布外空集安全拒识。"""
    rng = np.random.default_rng(7)
    n_cal = 400
    y_cal = rng.integers(0, 4, size=n_cal)
    probs_cal = np.full((n_cal, 4), 0.02, dtype=np.float32)
    probs_cal[np.arange(n_cal), y_cal] = 0.94
    ood_cal = rng.uniform(0.0, 1.0, size=n_cal).astype(np.float32)

    guard = SplitConformalGuardrail(alpha=0.05).fit(probs_cal, y_cal, ood_scores_cal=ood_cal)
    guard.save(tmp_path)
    reloaded = SplitConformalGuardrail.load(tmp_path)

    # 1. 清晰高置信内分布样本不应拒识且真实类在预测集内
    dec_in = reloaded.evaluate(probs_cal[:20], ood_scores=ood_cal[:20])
    assert not np.any(dec_in.is_abstained)
    assert all(int(y_cal[i]) in dec_in.prediction_sets[i] for i in range(20))

    # 2. 均匀高不确定性分布外零日样本 -> 触发空集安全拒识 (ZeroDay_Abstain)
    probs_ood = np.full((5, 4), 0.25, dtype=np.float32)
    dec_ood = reloaded.evaluate(probs_ood, ood_scores=np.full(5, 5.0, dtype=np.float32))
    assert np.all(dec_ood.is_abstained)


def test_online_drift_monitor_detects_distribution_shift(tmp_path: Path) -> None:
    """验证 PSI + ADWIN 漂移监测器在稳定流量下报 stable，分布剧烈偏移时触发 drifting 预警。"""
    rng = np.random.default_rng(12)
    feat_names = [f"f_{i}" for i in range(16)]
    x_ref = rng.normal(0.0, 1.0, size=(500, 16)).astype(np.float32)

    mon = OnlineDriftMonitor(feat_names, window_size=200).fit_baseline(
        x_ref, baseline_abstain_rate=0.01, baseline_proto_sigma=0.6
    )
    mon.save(tmp_path)
    loaded = OnlineDriftMonitor.load(tmp_path)

    # 注入稳定分布
    loaded.update(
        rng.normal(0.0, 1.0, size=(120, 16)).astype(np.float32),
        abstain_flags=np.zeros(120, dtype=bool),
        proto_sigmas=np.full(120, 0.5, dtype=np.float32),
    )
    st_ok = loaded.status()
    assert st_ok["status"] in ("stable", "warning")
    assert st_ok["max_psi"] < 0.25

    # 注入强烈概念漂移 + 拒识率骤升
    loaded.update(
        rng.normal(3.5, 1.0, size=(200, 16)).astype(np.float32),
        abstain_flags=np.ones(200, dtype=bool),
        proto_sigmas=np.full(200, 4.5, dtype=np.float32),
    )
    st_drift = loaded.status()
    assert st_drift["status"] == "drifting"
    assert st_drift["max_psi"] >= 0.25
    assert st_drift["adwin_abstain_drift"] is True


def test_v2_realtime_detector_treeshap_mitre_and_soc_api(tmp_path: Path) -> None:
    """端到端验收 v2.0 Deep-DFC 实时推理、TreeSHAP 归因、MITRE 映射、漂移接口与 EMA 切换。"""
    bundle = build_synthetic_bundle(num_records=800, seed=21)
    cfg = NidsConfig()
    cfg.project.device = "cpu"
    cfg.v2.stage0_n_estimators = 25
    cfg.v2.lgbm_n_estimators = 35
    cfg.v2.catboost_iterations = 35
    cfg.v2.use_catboost = True
    cfg.v2.tabm_hidden_dim = 48
    cfg.v2.tabm_num_blocks = 1
    cfg.v2.tabm_ensemble_size = 4
    cfg.v2.plr_num_frequencies = 4
    cfg.v2.ssm_d_model = 24
    cfg.v2.metric_dim = 24
    cfg.v2.num_benign_prototypes = 4
    cfg.v2.num_attack_prototypes = 6
    cfg.v2.deep_epochs = 4
    cfg.v2.deep_batch_size = 128

    ckpt_dir = tmp_path / "v2_ckpt"
    DeepDfcCascadeTrainer(cfg).fit_and_evaluate(
        bundle, save_dir=ckpt_dir, export_onnx=True, verbose=False
    )

    # 1. 验证 Zeek 回放、ECS v2.0 告警结构、TreeSHAP Top-5 与 MITRE ATT&CK 映射
    zeek_log = write_sample_zeek_jsonl(tmp_path / "zeek.jsonl", num_records=90, seed=88)
    alert_log = tmp_path / "alerts.ecs.jsonl"
    detector = RealtimeNidsDetector(ckpt_dir, prefer_onnx=True)
    assert detector.engine_version == "2.0"
    assert detector.backend == "onnxruntime+gbdt"

    summary = replay_zeek_jsonl(detector, input_path=zeek_log, alert_log_path=alert_log)
    assert summary["total_flows"] == 90
    assert summary["attack_flows"] > 0
    assert alert_log.exists()
    first_alert = json.loads(alert_log.read_text(encoding="utf-8").splitlines()[0])
    assert "deep_dfc" in first_alert and "explain" in first_alert
    assert "mitre_attck" in first_alert["threat"]
    assert len(first_alert["explain"].get("top_features", [])) == 5

    # 2. 验证 FastAPI SOC v2.0 全部端点（含 /api/drift, /api/ema/toggle, /api/ema/reset, WebSocket）
    app = create_app(model_dir=ckpt_dir, alert_log_path=tmp_path / "soc_alerts.ecs.jsonl")
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "NIDS v2.0" in r_home.text and "TreeSHAP" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["engine_version"] == "2.0"
    assert h["num_features"] == 76
    assert h["num_clusters"] == 10

    r_toggle = client.post("/api/ema/toggle", json={"enabled": True})
    assert r_toggle.status_code == 200 and r_toggle.json()["enable_ema_adaptation"] is True

    records, _ = generate_zeek_records(num_records=40, seed=101)
    r_det = client.post("/api/detect/zeek", json={"records": records})
    assert r_det.status_code == 200 and r_det.json()["processed"] == 40

    r_drift = client.get("/api/drift")
    assert r_drift.status_code == 200
    assert "drift" in r_drift.json() and r_drift.json()["ema_enabled"] is True

    r_reset_ema = client.post("/api/ema/reset")
    assert r_reset_ema.status_code == 200

    with client.websocket_connect("/ws/alerts") as ws:
        init_msg = json.loads(ws.receive_text())
        assert init_msg["type"] == "init"
        assert "drift" in init_msg
