"""NIDS v2.0 生产闭环严格验收测试：独立留出 Conformal 覆盖率、TreeSHAP、真 ADWIN、XSS 防御与 API/WS 鉴权。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nids.config import NidsConfig
from nids.datasets.synthetic import (
    build_synthetic_bundle,
    generate_zeek_records,
    write_sample_zeek_jsonl,
)
from nids.runtime import (
    AdwinDetector,
    OnlineDriftMonitor,
    RealtimeNidsDetector,
    SplitConformalGuardrail,
    create_app,
    replay_zeek_jsonl,
)
from nids.training import DeepDfcCascadeTrainer


def test_split_conformal_heldout_empirical_coverage_and_ood_abstention(tmp_path: Path) -> None:
    """在完全独立未见留出测试集 (n=600) 上验证 Split Conformal 经验覆盖率 >= 1 - alpha 及 OOD 拒识。"""
    rng = np.random.default_rng(7)

    def _sample_exchangeable(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = rng.integers(0, 4, size=n)
        # 模拟带噪声的真实分类器概率输出（约 8% 样本边界模糊）
        logits = rng.normal(0.0, 0.8, size=(n, 4))
        logits[np.arange(n), y] += 2.6
        ex = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)
        ood = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        return probs, y, ood

    # 严格独立的两批可交换数据：校准集 vs 完全未见的留出测试集
    probs_cal, y_cal, ood_cal = _sample_exchangeable(500)
    probs_test, y_test, ood_test = _sample_exchangeable(600)

    alpha = 0.05
    guard = SplitConformalGuardrail(alpha=alpha).fit(probs_cal, y_cal, ood_scores_cal=ood_cal)
    guard.save(tmp_path)
    reloaded = SplitConformalGuardrail.load(tmp_path)

    # 1. 严格留出测试集经验覆盖率必须满足统计界 (>= 1 - alpha - 0.03)
    dec_test = reloaded.evaluate(probs_test, ood_scores=ood_test)
    empirical_cov = float(
        np.mean([int(y_test[i]) in dec_test.prediction_sets[i] for i in range(len(y_test))])
    )
    assert empirical_cov >= 1.0 - alpha - 0.03

    # 2. 均匀高不确定性分布外零日样本 -> 触发空集安全拒识 (ZeroDay_Abstain)
    probs_ood = np.full((10, 4), 0.25, dtype=np.float32)
    dec_ood = reloaded.evaluate(probs_ood, ood_scores=np.full(10, 6.0, dtype=np.float32))
    assert np.all(dec_ood.is_abstained)


def test_true_adwin_shrinking_window_and_psi_drift_monitor(tmp_path: Path) -> None:
    """验证真多切分点 ADWIN 在突变后自动收缩旧窗以及 PSI + ADWIN 漂移监测预警。"""
    adwin = AdwinDetector(delta=0.01, max_window=300, min_subwindow=24)
    # 稳定低值流：不触发漂移
    assert adwin.update(np.zeros(100, dtype=np.float64)) is False
    width_before = adwin.width
    assert width_before == 100
    # 突跃到高值流：ADWIN 必须触发漂移并丢弃旧子窗（窗口长度显著收缩！）
    assert adwin.update(np.ones(80, dtype=np.float64)) is True
    assert adwin.total_drifts >= 1
    assert adwin.width < width_before + 80

    rng = np.random.default_rng(12)
    feat_names = [f"f_{i}" for i in range(16)]
    x_ref = rng.normal(0.0, 1.0, size=(500, 16)).astype(np.float32)

    mon = OnlineDriftMonitor(feat_names, window_size=240).fit_baseline(
        x_ref, baseline_abstain_rate=0.01, baseline_proto_sigma=0.6
    )
    mon.save(tmp_path)
    loaded = OnlineDriftMonitor.load(tmp_path)

    loaded.update(
        rng.normal(0.0, 1.0, size=(100, 16)).astype(np.float32),
        abstain_flags=np.zeros(100, dtype=bool),
        proto_sigmas=np.full(100, 0.5, dtype=np.float32),
    )
    st_ok = loaded.status()
    assert st_ok["status"] in ("stable", "warning")
    assert st_ok["max_psi"] < 0.25

    loaded.update(
        rng.normal(3.5, 1.0, size=(120, 16)).astype(np.float32),
        abstain_flags=np.ones(120, dtype=bool),
        proto_sigmas=np.full(120, 4.5, dtype=np.float32),
    )
    st_drift = loaded.status()
    assert st_drift["status"] == "drifting"
    assert st_drift["max_psi"] >= 0.25
    assert st_drift["adwin_abstain_drift"] is True
    assert st_drift["adwin_total_drifts"] >= 1


def test_v2_realtime_detector_treeshap_security_xss_and_auth(tmp_path: Path) -> None:
    """端到端验收 v2.0 真实 TreeSHAP（绝非静默降级）、防存储型 XSS、API Key 鉴权与 WebSocket Origin 校验。"""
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

    # 1. 验证 Zeek 回放与真实 TreeSHAP 归因（强制断言 method == "TreeSHAP"，防止静默降级！）
    zeek_log = write_sample_zeek_jsonl(tmp_path / "zeek.jsonl", num_records=90, seed=88)
    alert_log = tmp_path / "alerts.ecs.jsonl"
    detector = RealtimeNidsDetector(ckpt_dir, prefer_onnx=True)
    assert detector.engine_version == "2.0"
    assert detector.backend == "onnxruntime+gbdt"

    summary = replay_zeek_jsonl(detector, input_path=zeek_log, alert_log_path=alert_log)
    assert summary["total_flows"] == 90
    assert summary["attack_flows"] > 0
    first_alert = json.loads(alert_log.read_text(encoding="utf-8").splitlines()[0])
    assert first_alert["explain"]["method"] == "TreeSHAP"
    assert len(first_alert["explain"]["top_features"]) == 5

    # 2. 验证带 API Key 鉴权与 WebSocket Origin 校验的 SOC v2.0 应用安全加固
    secret = "nids-test-secret-token-2026"
    app = create_app(
        model_dir=ckpt_dir,
        alert_log_path=tmp_path / "soc_alerts.ecs.jsonl",
        api_key=secret,
    )
    client = TestClient(app)

    # 首页安全头与防 XSS 转义函数校验
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "escapeHtml" in r_home.text
    assert r_home.headers.get("x-content-type-options") == "nosniff"
    assert r_home.headers.get("x-frame-options") == "DENY"
    assert "content-security-policy" in {k.lower() for k in r_home.headers}

    # 无凭据请求写接口与检测接口必须返回 401
    records, _ = generate_zeek_records(num_records=10, seed=101)
    assert client.post("/api/detect/zeek", json={"records": records}).status_code == 401
    assert client.post("/api/ema/toggle", json={"enabled": True}).status_code == 401

    # 携带正确 X-API-Key 后正常放行，且校验注入 XSS 载荷控制字符被安全处理
    headers = {"X-API-Key": secret}
    xss_rec = dict(records[0])
    xss_rec["orig_h"] = '<img src=x onerror=alert(1)>\r\n'
    r_det = client.post("/api/detect/zeek", json={"records": [xss_rec]}, headers=headers)
    assert r_det.status_code == 200
    returned_ip = r_det.json()["results"][0]["source"]["ip"]
    assert "\r" not in returned_ip and "\n" not in returned_ip

    # WebSocket 恶意跨站 Origin 必须被拒绝 (1008)
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            f"/ws/alerts?token={secret}",
            headers={"Origin": "https://evil-attacker.example"},
        ),
    ):
        pass

    # WebSocket 错误 token 必须被拒绝 (1008)
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            "/ws/alerts?token=wrong-key",
            headers={"Origin": "http://127.0.0.1:8088"},
        ),
    ):
        pass

    # WebSocket 合法本机 Origin + 合法 token 正常连通
    with client.websocket_connect(
        f"/ws/alerts?token={secret}",
        headers={"Origin": "http://127.0.0.1:8088"},
    ) as ws:
        init_msg = json.loads(ws.receive_text())
        assert init_msg["type"] == "init"
        assert "drift" in init_msg


def test_clean_clone_metadata_only_checkpoint_fails_gracefully(tmp_path: Path) -> None:
    """验证干净克隆场景：检查点仅有 model_meta.json 而无二进制权重时，API 正常启动并返回 503 而非崩溃。"""
    meta_only = tmp_path / "meta_only_ckpt"
    meta_only.mkdir()
    (meta_only / "model_meta.json").write_text(
        json.dumps({"engine_version": "2.0", "class_names": ["Benign", "DoS_DDoS"]}),
        encoding="utf-8",
    )

    app = create_app(model_dir=meta_only, alert_log_path=tmp_path / "alerts.jsonl")
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "model_not_loaded"

    records, _ = generate_zeek_records(num_records=5, seed=7)
    r_det = client.post("/api/detect/zeek", json={"records": records})
    assert r_det.status_code == 503
