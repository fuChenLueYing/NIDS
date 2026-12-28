"""FastAPI 实时监测接口、SOC 看板页面与 Zeek JSONL 流式回放测试。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from nids.config import NidsConfig
from nids.datasets.synthetic import (
    build_synthetic_bundle,
    generate_zeek_records,
    write_sample_zeek_jsonl,
)
from nids.runtime import RealtimeNidsDetector, create_app, replay_zeek_jsonl
from nids.training import AfcmMoeTrainer


def _train_tiny_checkpoint(ckpt_dir: Path) -> Path:
    bundle = build_synthetic_bundle(num_records=700, seed=11)
    cfg = NidsConfig()
    cfg.project.device = "cpu"
    cfg.afcm.num_clusters = 4
    cfg.afcm.use_cpp_accelerator = False
    cfg.model.expert_hidden_dim = 32
    cfg.model.expert_num_blocks = 1
    cfg.model.fusion_hidden_dim = 32
    cfg.training.expert_epochs = 3
    cfg.training.fusion_epochs = 3
    cfg.training.batch_size = 128
    AfcmMoeTrainer(cfg).fit_and_evaluate(bundle, save_dir=ckpt_dir, export_onnx=True)
    return ckpt_dir


def test_realtime_detector_replay_and_fastapi_endpoints(tmp_path: Path) -> None:
    ckpt_dir = _train_tiny_checkpoint(tmp_path / "ckpt")

    # 1. 验证 Zeek JSONL 离线回放 + ECS 告警日志落盘
    zeek_log = write_sample_zeek_jsonl(tmp_path / "zeek.jsonl", num_records=80, seed=55)
    alert_log = tmp_path / "alerts.ecs.jsonl"
    detector = RealtimeNidsDetector(ckpt_dir, prefer_onnx=True)
    assert detector.backend == "onnxruntime"

    summary = replay_zeek_jsonl(detector, input_path=zeek_log, alert_log_path=alert_log)
    assert summary["total_flows"] == 80
    assert summary["attack_flows"] > 0
    assert alert_log.exists()
    first_alert = json.loads(alert_log.read_text(encoding="utf-8").splitlines()[0])
    assert "threat" in first_alert and "afcm_moe" in first_alert

    # 2. 验证 FastAPI SOC 看板、健康检查、单批检测、演示回放与 WebSocket 推送
    app = create_app(model_dir=ckpt_dir, alert_log_path=tmp_path / "api_alerts.ecs.jsonl")
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "NIDS v1.0" in r_home.text
    assert r_home.headers["x-content-type-options"] == "nosniff"
    assert "escapeHtml(a.source.ip)" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["backend"] == "onnxruntime"

    records, _ = generate_zeek_records(num_records=25, seed=99)
    r_detect = client.post("/api/detect/zeek", json={"records": records})
    assert r_detect.status_code == 200
    assert r_detect.json()["processed"] == 25

    r_demo = client.post("/api/replay/demo", json={"num_records": 40, "seed": 101})
    assert r_demo.status_code == 200
    assert r_demo.json()["replayed"] == 40

    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["total_flows"] == 65

    with client.websocket_connect("/ws/alerts") as ws:
        init_msg = json.loads(ws.receive_text())
        assert init_msg["type"] == "init"
        assert init_msg["metrics"]["total_flows"] == 65


def test_api_rejects_malformed_records_before_model_inference(tmp_path: Path) -> None:
    app = create_app(model_dir=tmp_path / "missing-model")
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "model_not_loaded"

    bad_ip = client.post(
        "/api/detect/zeek",
        json={"records": [{"orig_h": "<img src=x onerror=alert(1)>"}]},
    )
    assert bad_ip.status_code == 422

    bad_port = client.post(
        "/api/detect/zeek",
        json={"records": [{"orig_h": "192.0.2.1", "orig_p": 70000}]},
    )
    assert bad_port.status_code == 422

    oversized = client.post(
        "/api/detect/zeek",
        json={"records": [{}] * 4097},
    )
    assert oversized.status_code == 422

    valid = client.post(
        "/api/detect/zeek",
        json={"records": [{"ts": 1.0, "orig_h": "192.0.2.1", "resp_h": "198.51.100.1"}]},
    )
    assert valid.status_code == 503
