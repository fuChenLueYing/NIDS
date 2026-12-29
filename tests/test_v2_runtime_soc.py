"""NIDS v2.0 生产闭环严格验收测试：独立留出 Conformal 覆盖率、TreeSHAP、真 ADWIN、XSS 防御与 API/WS 鉴权。"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx.external_data_helper import convert_model_to_external_data
from starlette.websockets import WebSocketDisconnect
from typer.testing import CliRunner

from nids.cli import app as cli_app
from nids.config import NidsConfig
from nids.datasets.synthetic import (
    build_synthetic_bundle,
    generate_zeek_records,
    write_sample_zeek_jsonl,
)
from nids.models.cascade_hybrid import DeepDfcHybridCascade
from nids.models.onnx_export import is_valid_onnx_artifact
from nids.runtime import (
    AdwinDetector,
    OnlineDriftMonitor,
    RealtimeNidsDetector,
    SplitConformalGuardrail,
    ThreatExplainer,
    create_app,
    replay_zeek_jsonl,
)
from nids.runtime.detector import is_complete_checkpoint
from nids.runtime.stream import TailCursor, tail_zeek_log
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

    # 1. 严格留出测试集经验覆盖率必须满足统计界 (>= 1 - alpha - 0.03) 且无 0.995 人工截断
    assert reloaded.mode == "global"
    dec_test = reloaded.evaluate(probs_test, ood_scores=ood_test)
    empirical_cov = float(
        np.mean([int(y_test[i]) in dec_test.prediction_sets[i] for i in range(len(y_test))])
    )
    assert empirical_cov >= 1.0 - alpha - 0.03
    assert dec_test.empty_set_abstained.shape == (len(y_test),)
    assert dec_test.geo_ood_abstained.shape == (len(y_test),)

    # 2. 均匀高不确定性分布外零日样本 -> 触发空集拒识 (ZeroDay_Abstain)
    probs_ood = np.full((10, 4), 0.25, dtype=np.float32)
    dec_ood = reloaded.evaluate(probs_ood, ood_scores=np.full(10, 6.0, dtype=np.float32))
    assert np.all(dec_ood.is_abstained)
    assert np.all(dec_ood.empty_set_abstained)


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
    assert st_drift["adwin_sigma_drift"] is True
    assert st_drift["adwin_total_drifts"] >= 1
    assert st_drift["adwin_sigma_total_drifts"] >= 1

    # 流量恢复正常分布后，状态机必须自动从 drifting 恢复为 stable（不得被历史累计漂移永久锁死）
    for _ in range(4):
        loaded.update(
            rng.normal(0.0, 1.0, size=(80, 16)).astype(np.float32),
            abstain_flags=np.zeros(80, dtype=bool),
            proto_sigmas=np.full(80, 0.5, dtype=np.float32),
        )
    st_recovered = loaded.status()
    assert st_recovered["status"] in ("stable", "warning")
    assert st_recovered["adwin_abstain_drift"] is False
    assert st_recovered["adwin_sigma_drift"] is False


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

    # 首页安全头、防 XSS 转义与鉴权前端支持校验
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "escapeHtml" in r_home.text
    assert "apiFetch" in r_home.text
    assert "sessionStorage" in r_home.text
    assert "type: 'auth'" in r_home.text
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
            "/ws/alerts",
            headers={"Origin": "https://evil-attacker.example", "X-API-Key": secret},
        ),
    ):
        pass

    # WebSocket 首帧认证：错误密钥必须被关闭 (1008)
    with client.websocket_connect(
        "/ws/alerts",
        headers={"Origin": "http://127.0.0.1:8088"},
    ) as ws_bad:
        ws_bad.send_text(json.dumps({"type": "auth", "api_key": "wrong-key"}))
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws_bad.receive_text()
        assert exc_info.value.code == 1008

    # WebSocket 首帧认证：合法密钥连通并收到 init
    with client.websocket_connect(
        "/ws/alerts",
        headers={"Origin": "http://127.0.0.1:8088"},
    ) as ws_ok:
        ws_ok.send_text(json.dumps({"type": "auth", "api_key": secret}))
        init_msg = json.loads(ws_ok.receive_text())
        assert init_msg["type"] == "init"
        assert "drift" in init_msg

    # WebSocket X-API-Key 请求头方式同样连通（面向非浏览器客户端）
    with client.websocket_connect(
        "/ws/alerts",
        headers={"Origin": "http://127.0.0.1:8088", "X-API-Key": secret},
    ) as ws_hdr:
        init_msg = json.loads(ws_hdr.receive_text())
        assert init_msg["type"] == "init"

    # 3. 回归验证：极端越界 OOD 样本禁止 Stage-0 早退，且启用 EMA 时自动切换动态 PyTorch 并改变推理输出
    assert detector.cascade_v2 is not None
    x_extreme = bundle.x_test[:12].copy()
    x_extreme[:, 12] = 1e11  # 极端 orig_bytes 越界
    x_extreme[:, 24] = 1e11  # 极端 bytes_per_sec 越界
    pred_extreme = detector.cascade_v2.predict_batch(x_extreme, enable_early_exit=True)
    assert not np.any(pred_extreme.stage0_exited), "极端越界样本不应绕过 Stage-1 而被早退放行"

    x_ben = bundle.x_test[bundle.y_test == 0][:64].copy()
    if len(x_ben) >= 16:
        assert detector.cascade_v2.backend == "onnxruntime+gbdt"
        before_ema = detector.cascade_v2.predict_batch(
            x_ben[:16], enable_early_exit=False, enable_ema_adaptation=False
        )
        # 放宽原型门槛确保至少有一批样本触发 EMA 更新以验证动态 PyTorch 切换生效
        assert detector.cascade_v2.neural_branch is not None
        detector.cascade_v2.neural_branch.dfc.benign_prob_threshold.fill_(0.5)
        detector.cascade_v2.neural_branch.dfc.benign_entropy_p90.fill_(0.999)
        detector.cascade_v2.neural_branch.dfc.benign_proto_radius.fill_(50.0)
        res_ema = detector.cascade_v2.predict_batch(
            x_ben, enable_early_exit=False, enable_ema_adaptation=True
        )
        assert res_ema.ema_report is not None and res_ema.ema_report.accepted_count > 0
        assert detector.cascade_v2.backend.startswith("pytorch-live-ema-")
        after_ema = detector.cascade_v2.predict_batch(
            x_ben[:16], enable_early_exit=False, enable_ema_adaptation=False
        )
        assert float(np.max(np.abs(after_ema.min_benign_dist - before_ema.min_benign_dist))) > 0.0
        detector.reset_ema_anchors()
        assert detector.backend == "onnxruntime+gbdt"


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
    assert "zeek_watcher" in r_health.json()

    records, _ = generate_zeek_records(num_records=5, seed=7)
    r_det = client.post("/api/detect/zeek", json={"records": records})
    assert r_det.status_code == 503


def test_v1_pytorch_only_checkpoint_and_shap_fallback_observability(tmp_path: Path) -> None:
    """验证 v1 检查点识别 afcm_moe.pt 以及 SHAP 异常降级原因可观测。"""
    v1_dir = tmp_path / "v1_pt_only"
    v1_dir.mkdir()
    (v1_dir / "model_meta.json").write_text(
        json.dumps({"engine_version": "1.0", "class_names": ["Benign", "DoS_DDoS"]}),
        encoding="utf-8",
    )
    assert not is_complete_checkpoint(v1_dir)
    (v1_dir / "afcm_moe.pt").write_bytes(b"placeholder")
    assert is_complete_checkpoint(v1_dir)

    # 传入非法 booster 触发 TreeSHAP init_error，确认状态与降级原因被记录而非静默丢失
    exp = ThreatExplainer(feature_names=["f0", "f1", "f2"], lgbm_booster=object())
    health = exp.health_status()
    assert health["shap_status"] == "init_error"
    assert health["shap_ready"] is False
    assert health["last_fallback_reason"] is not None

    out = exp.explain_alerts(
        x_gbdt_alerts=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        x_scaled_alerts=np.array([[0.1, 2.5, -0.3]], dtype=np.float32),
        pred_class_ids=np.array([1], dtype=np.int64),
        pred_class_names=["DoS_DDoS"],
        proto_deviation_sigma=np.array([2.0], dtype=np.float32),
        fuzzy_entropy=np.array([0.4], dtype=np.float32),
        nearest_proto_idx=np.array([6], dtype=np.int64),
        top_k=2,
    )
    assert out[0]["method"] == "FeatureDeviation"
    assert "fallback_reason" in out[0]
    assert exp.health_status()["fallback_count"] == 1


def test_cli_serve_fail_closed_on_non_loopback_without_api_key(tmp_path: Path) -> None:
    """验证非回环地址未设置 API Key 时默认拒绝启动 (fail-closed)。"""
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["serve", "--model-dir", str(tmp_path), "--host", "0.0.0.0", "--port", "8099"],
        env={"NIDS_API_KEY": "", "NIDS_ALLOW_INSECURE_NO_AUTH": "false"},
    )
    assert res.exit_code == 2


@pytest.mark.asyncio
async def test_zeek_log_tailer_late_creation_partial_line_malformed_and_truncation(
    tmp_path: Path,
) -> None:
    """验证 Zeek 日志监听：后创建文件不丢首批、半行补全、损坏行跳过、截断重读。"""
    log_path = tmp_path / "nids_features.log"
    received: list[dict[str, object]] = []

    async def _consumer() -> None:
        async for rec in tail_zeek_log(log_path, poll_interval_sec=0.05, from_end=True):
            received.append(rec)
            if len(received) >= 6:
                break

    task = asyncio.create_task(_consumer())
    await asyncio.sleep(0.12)

    # 1. 启动时尚不存在的文件被创建并立刻批量写入 3 条，必须全部读到（0 丢失）
    with log_path.open("wb") as fh:
        fh.write(b'{"uid":"u1","ts":1.0}\n{"uid":"u2","ts":2.0}\n{"uid":"u3","ts":3.0}\n')
    await asyncio.sleep(0.15)
    assert [r["uid"] for r in received[:3]] == ["u1", "u2", "u3"]

    # 2. 先写入半行（无换行），稍后再补全后半行 + 换行
    with log_path.open("ab") as fh:
        fh.write(b'{"uid":"u4",')
    await asyncio.sleep(0.12)
    assert len(received) == 3
    with log_path.open("ab") as fh:
        fh.write(b'"ts":4.0}\n{malformed_json_line\n{"uid":"u5","ts":5.0}\n')
    await asyncio.sleep(0.15)
    assert [r["uid"] for r in received[:5]] == ["u1", "u2", "u3", "u4", "u5"]

    # 3. 截断重写文件（模拟轮转/清空），必须重置偏移读取新记录
    with log_path.open("wb") as fh:
        fh.write(b'{"uid":"u6","ts":6.0}\n')
    await asyncio.wait_for(task, timeout=2.0)
    assert [r["uid"] for r in received] == ["u1", "u2", "u3", "u4", "u5", "u6"]


def _train_tiny_v2_ckpt(ckpt_dir: Path, seed: int = 33) -> tuple[Path, object]:
    bundle = build_synthetic_bundle(num_records=500, seed=seed)
    cfg = NidsConfig()
    cfg.project.device = "cpu"
    cfg.v2.stage0_n_estimators = 20
    cfg.v2.lgbm_n_estimators = 25
    cfg.v2.catboost_iterations = 25
    cfg.v2.use_catboost = False
    cfg.v2.tabm_hidden_dim = 32
    cfg.v2.tabm_num_blocks = 1
    cfg.v2.tabm_ensemble_size = 4
    cfg.v2.plr_num_frequencies = 4
    cfg.v2.ssm_d_model = 16
    cfg.v2.metric_dim = 16
    cfg.v2.num_benign_prototypes = 3
    cfg.v2.num_attack_prototypes = 4
    cfg.v2.deep_epochs = 3
    cfg.v2.deep_batch_size = 128
    art = DeepDfcCascadeTrainer(cfg).fit_and_evaluate(
        bundle, save_dir=ckpt_dir, export_onnx=True, verbose=False
    )
    return ckpt_dir, art


def test_single_file_onnx_missing_sidecar_fallback_and_onnx_only_ema_guard(
    tmp_path: Path,
) -> None:
    """验收：真正单文件 ONNX 无 .onnx.data、缺失外部数据检测与回退、ONNX-only 禁止随机权重 EMA。"""
    ckpt_dir, art = _train_tiny_v2_ckpt(tmp_path / "ckpt_full", seed=33)

    # 1. 新导出为真正单文件 ONNX，不得生成 .onnx.data sidecar
    onnx_file = ckpt_dir / "deep_dfc.onnx"
    assert onnx_file.is_file()
    assert not (ckpt_dir / "deep_dfc.onnx.data").exists()
    assert is_valid_onnx_artifact(onnx_file)
    assert is_complete_checkpoint(ckpt_dir)

    # 校验新的三项早退攻击分流指标均已落盘且满足 routed == rescued + final_missed
    ee_audit = art.conformal_test_audit["early_exit_path"]  # type: ignore[attr-defined]
    assert "attack_early_routed_rate" in ee_audit
    assert "attack_early_routed_rescued_by_guard_rate" in ee_audit
    assert "attack_final_missed_via_early_exit_rate" in ee_audit
    assert "attack_escaped_via_early_exit_rate" not in ee_audit
    assert np.isclose(
        ee_audit["attack_early_routed_rate"],
        ee_audit["attack_early_routed_rescued_by_guard_rate"]
        + ee_audit["attack_final_missed_via_early_exit_rate"],
        atol=1e-5,
    )

    # 2. 构造无校验清单的旧版外部权重 .onnx + .onnx.data 后删除 .onnx.data：验证完整性检测与 PyTorch 回退
    sidecar_dir = tmp_path / "ckpt_broken_sidecar"
    shutil.copytree(ckpt_dir, sidecar_dir)
    (sidecar_dir / "checkpoint_sha256.json").unlink(missing_ok=True)
    ext_model = onnx.load_model(str(sidecar_dir / "deep_dfc.onnx"))
    convert_model_to_external_data(
        ext_model,
        all_tensors_to_one_file=True,
        location="deep_dfc.onnx.data",
        size_threshold=0,
    )
    onnx.save_model(ext_model, str(sidecar_dir / "deep_dfc.onnx"))
    assert (sidecar_dir / "deep_dfc.onnx.data").is_file()
    assert is_valid_onnx_artifact(sidecar_dir / "deep_dfc.onnx")

    (sidecar_dir / "deep_dfc.onnx.data").unlink()
    assert not is_valid_onnx_artifact(sidecar_dir / "deep_dfc.onnx")
    # 存在 deep_dfc.pt 时应自动回退至 PyTorch 而非崩溃
    assert is_complete_checkpoint(sidecar_dir)
    fallback_cascade = DeepDfcHybridCascade.load(sidecar_dir, prefer_onnx=True, device="cpu")
    assert fallback_cascade.onnx_session is None
    assert fallback_cascade.has_pytorch_weights
    assert fallback_cascade.backend.startswith("pytorch-")

    # 同时删除 deep_dfc.pt 后，完整性检查必须返回 False 且加载报错
    (sidecar_dir / "deep_dfc.pt").unlink()
    assert not is_complete_checkpoint(sidecar_dir)
    with pytest.raises(RuntimeError):
        DeepDfcHybridCascade.load(sidecar_dir, prefer_onnx=True, device="cpu")

    # 3. ONNX-only 检查点（仅含单文件 deep_dfc.onnx，不含 deep_dfc.pt）：推理正常，EMA 必须被拒绝
    onnx_only_dir = tmp_path / "ckpt_onnx_only"
    shutil.copytree(ckpt_dir, onnx_only_dir)
    (onnx_only_dir / "deep_dfc.pt").unlink()
    assert is_complete_checkpoint(onnx_only_dir)

    det = RealtimeNidsDetector(onnx_only_dir, prefer_onnx=True)
    assert det.cascade_v2 is not None
    assert det.cascade_v2.neural_branch is None
    assert det.cascade_v2.has_pytorch_weights is False
    recs, _ = generate_zeek_records(num_records=6, seed=44)
    res_list = det.detect_zeek_batch(recs)
    assert len(res_list) == 6

    with pytest.raises(RuntimeError, match="deep_dfc.pt"):
        det.set_ema_adaptation(True)
    with pytest.raises(RuntimeError, match="deep_dfc.pt"):
        det.cascade_v2.predict_batch(
            np.zeros((2, 76), dtype=np.float32),
            enable_early_exit=False,
            enable_ema_adaptation=True,
        )

    app = create_app(model_dir=onnx_only_dir, alert_log_path=tmp_path / "onnx_only_alerts.jsonl")
    client = TestClient(app)
    assert client.get("/api/health").json()["has_pytorch_weights"] is False
    r_toggle = client.post("/api/ema/toggle", json={"enabled": True})
    assert r_toggle.status_code == 400
    assert "deep_dfc.pt" in r_toggle.json()["detail"]


def test_early_exit_ood_and_conformal_keep_zero_day_flag_consistent(tmp_path: Path) -> None:
    """验收：早退流命中 Conformal 拒识或 OOD 时，is_zero_day_anomaly 必须为 True，与标签和 ECS 一致。"""
    ckpt_dir, _ = _train_tiny_v2_ckpt(tmp_path / "ckpt_ee_flag", seed=55)
    det = RealtimeNidsDetector(ckpt_dir, prefer_onnx=True, enable_early_exit=True)
    assert det.cascade_v2 is not None
    assert det.conformal_guard is not None

    # 构造一条保证走 Stage-0 早退的记录（将 Stage-0 阈值调高至 1.0 确保早退触发）
    det.cascade_v2.stage0_gate.safe_attack_prob_threshold = 1.0
    recs, _ = generate_zeek_records(num_records=5, seed=56)

    # Case 1: 早退流触发 Conformal 空集拒识（q_hat = -1.0 使任何概率都拒识）
    orig_q = det.conformal_guard.q_hat
    det.conformal_guard.q_hat = -1.0
    out_conf = det.detect_zeek_batch(recs[:2])
    assert any(r.stage0_exited for r in out_conf)
    for r in out_conf:
        if r.stage0_exited:
            assert r.predicted_class == "ZeroDay_Abstain"
            assert r.is_conformal_abstain is True
            assert r.is_attack is True
            assert r.is_zero_day_anomaly is True
            assert r.to_ecs_dict()["threat"]["is_zero_day_anomaly"] is True

    # Case 2: 关闭 Conformal，直接模拟 Stage-0 早退流同时命中 OOD（检验 detector.py 标志位一致性）
    det.conformal_guard.q_hat = orig_q
    det.conformal_guard = None
    orig_predict = det.cascade_v2.predict_batch

    def _predict_with_early_exit_ood(x_raw: np.ndarray, **kwargs: object):
        pred = orig_predict(x_raw, **kwargs)  # type: ignore[arg-type]
        pred.stage0_exited[:] = True
        pred.preds[:] = 0
        pred.is_ood_suspect[:] = True
        pred.ood_score[:] = det.cascade_v2.meta_fusion.ood_threshold + 1.0  # type: ignore[union-attr]
        return pred

    det.cascade_v2.predict_batch = _predict_with_early_exit_ood  # type: ignore[method-assign]
    try:
        out_ood = det.detect_zeek_batch(recs[2:4])
        assert all(r.stage0_exited for r in out_ood)
        for r in out_ood:
            assert r.predicted_class == "ZeroDay_Anomaly"
            assert r.is_attack is True
            assert r.is_zero_day_anomaly is True
            assert r.to_ecs_dict()["threat"]["is_zero_day_anomaly"] is True
    finally:
        det.cascade_v2.predict_batch = orig_predict  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_zeek_watcher_cursor_restart_and_per_record_error_isolation(
    tmp_path: Path,
) -> None:
    """验收：同块多行中处理首行抛异常或重启 tail_zeek_log 时，后续合法记录绝不丢失。"""
    # 1. TailCursor 逐行字节偏移恢复：一次写入 u1/u2，消费 u1 后中断重启，u2 必须可读到
    log_path = tmp_path / "cursor_test.log"
    cursor = TailCursor()
    log_path.write_bytes(b'{"uid":"u1","ts":1.0}\n{"uid":"u2","ts":2.0}\n')

    first_batch: list[str] = []
    async for rec in tail_zeek_log(log_path, poll_interval_sec=0.02, from_end=False, cursor=cursor):
        first_batch.append(str(rec["uid"]))
        break  # 模拟处理 u1 后抛异常中断

    second_batch: list[str] = []
    async for rec in tail_zeek_log(log_path, poll_interval_sec=0.02, from_end=True, cursor=cursor):
        second_batch.append(str(rec["uid"]))
        break

    assert first_batch == ["u1"]
    assert second_batch == ["u2"]

    # 2. FastAPI 后台监听器：同块写入 u1/u2，模拟 u1 检测抛异常，u2 仍须成功入库且不触发重启
    ckpt_dir, _ = _train_tiny_v2_ckpt(tmp_path / "ckpt_watch", seed=66)
    watch_log = tmp_path / "live_zeek.log"
    app = create_app(
        model_dir=ckpt_dir,
        alert_log_path=tmp_path / "watch_alerts.jsonl",
        zeek_log_path=watch_log,
    )

    recs, _ = generate_zeek_records(num_records=2, seed=67)
    recs[0]["uid"] = "bad_u1"
    recs[1]["uid"] = "good_u2"

    # 通过 monkeypatch 注入仅针对 bad_u1 的运行时异常
    orig_detect = RealtimeNidsDetector.detect_zeek_record

    def _flaky_detect(self: RealtimeNidsDetector, record: dict[str, object]):
        if record.get("uid") == "bad_u1":
            raise ValueError("simulated single-record failure")
        return orig_detect(self, record)

    RealtimeNidsDetector.detect_zeek_record = _flaky_detect  # type: ignore[method-assign]
    try:
        with TestClient(app) as client:
            watch_log.write_text(
                json.dumps(recs[0]) + "\n" + json.dumps(recs[1]) + "\n",
                encoding="utf-8",
            )
            # 轮询等待后台任务消费完毕（poll_interval_sec=0.25）
            import time

            deadline = time.monotonic() + 3.0
            health_watcher: dict[str, object] = {}
            while time.monotonic() < deadline:
                health_watcher = client.get("/api/health").json()["zeek_watcher"]
                if int(health_watcher.get("lines_processed", 0)) >= 1:  # type: ignore[arg-type]
                    break
                time.sleep(0.1)

            assert health_watcher["record_errors"] == 1
            assert health_watcher["lines_processed"] == 1
            assert health_watcher["restarts"] == 0
            assert client.get("/api/metrics").json()["total_flows"] == 1
    finally:
        RealtimeNidsDetector.detect_zeek_record = orig_detect  # type: ignore[method-assign]


def test_cli_benchmark_eval_only_fails_without_checkpoints(tmp_path: Path) -> None:
    """验收：nids benchmark --eval-only 在缺少已有检查点时必须快速失败而非触发训练。"""
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "benchmark",
            "--data-dir",
            str(tmp_path),
            "--checkpoints-root",
            str(tmp_path / "empty_ckpts"),
            "--eval-only",
        ],
    )
    assert res.exit_code == 2
    assert "--eval-only" in res.output or "缺失" in res.output


def test_default_yaml_matches_code_defaults_and_cli_runs_outside_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验收：configs/default.yaml 与代码内置 NidsConfig 默认值完全一致，且 CLI 在仓库外目录无 configs/ 时正常运行。"""
    from nids.config import load_config

    repo_yaml = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    assert load_config(repo_yaml).model_dump() == NidsConfig().model_dump()

    # 切换到仓库外的全新空白目录（不存在 configs/default.yaml）
    outside_dir = tmp_path / "outside_cwd"
    outside_dir.mkdir()
    monkeypatch.chdir(outside_dir)
    assert not (outside_dir / "configs" / "default.yaml").exists()

    runner = CliRunner()
    # 1. nids benchmark --eval-only 不应因缺少 configs/default.yaml 报错，而应正常进入检查点校验并返回 exit 2
    res_bench = runner.invoke(
        cli_app,
        [
            "benchmark",
            "--data-dir",
            str(outside_dir),
            "--checkpoints-root",
            str(outside_dir / "no_ckpts"),
            "--eval-only",
        ],
    )
    assert res_bench.exit_code == 2
    assert "configs/default.yaml" not in res_bench.output
    assert "--eval-only" in res_bench.output or "缺失" in res_bench.output

    # 2. nids train --dataset synthetic 不传 --config-path 时可在仓库外独立跑通并产出单文件 ONNX
    res_train = runner.invoke(
        cli_app,
        [
            "train",
            "--dataset",
            "synthetic",
            "--max-samples",
            "240",
            "--save-dir",
            str(outside_dir / "demo_ckpt"),
        ],
    )
    assert res_train.exit_code == 0, res_train.output
    assert (outside_dir / "demo_ckpt" / "deep_dfc.onnx").is_file()
    assert not (outside_dir / "demo_ckpt" / "deep_dfc.onnx.data").exists()
    assert (outside_dir / "demo_ckpt" / "checkpoint_sha256.json").is_file()


def test_checkpoint_sha256_manifest_written_verified_and_blocks_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验收：解析前校验顺序（先哈希再 ONNX）、schema/全文件覆盖校验、外部只读清单与防篡改拦截。"""
    import onnx

    import nids.runtime.api as api_mod
    import nids.runtime.detector as det_mod
    from nids.runtime.detector import write_checkpoint_checksums

    ckpt_dir, _ = _train_tiny_v2_ckpt(tmp_path / "ckpt_checksum", seed=77)
    manifest_path = ckpt_dir / "checkpoint_sha256.json"
    assert manifest_path.is_file()

    # 1. 验证真实调用顺序严格为 checksum_called -> onnx_loaded（绝不先解析 ONNX 再验哈希）
    events: list[str] = []
    orig_verify = det_mod.verify_checkpoint_checksums
    orig_onnx_load = onnx.load_model

    def _spy_verify(*args: object, **kwargs: object) -> dict[str, object]:
        events.append("checksum_called")
        return orig_verify(*args, **kwargs)  # type: ignore[arg-type]

    def _spy_onnx_load(*args: object, **kwargs: object) -> object:
        events.append("onnx_loaded")
        return orig_onnx_load(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(det_mod, "verify_checkpoint_checksums", _spy_verify)
    monkeypatch.setattr(api_mod, "verify_checkpoint_checksums", _spy_verify)
    monkeypatch.setattr(onnx, "load_model", _spy_onnx_load)

    app = create_app(
        model_dir=ckpt_dir,
        alert_log_path=tmp_path / "alerts.jsonl",
        verify_checkpoint_checksum=True,
    )
    assert events and events[0] == "checksum_called"
    assert "onnx_loaded" in events
    assert events.index("checksum_called") < events.index("onnx_loaded")

    client = TestClient(app)
    health = client.get("/api/health").json()
    assert health["checkpoint_integrity"]["status"] == "verified"
    assert health["checkpoint_integrity"]["manifest_source"] == "in_directory"

    # 2. 篡改 deep_dfc.onnx 时，必须在 onnx.load_model() 被调用之前就拦截（onnx_loaded 次数为 0）
    onnx_file = ckpt_dir / "deep_dfc.onnx"
    orig_onnx_bytes = onnx_file.read_bytes()
    onnx_file.write_bytes(orig_onnx_bytes + b"tampered")
    events.clear()
    with pytest.raises(ValueError, match="完整性校验失败"):
        create_app(model_dir=ckpt_dir, alert_log_path=tmp_path / "t.jsonl")
    assert events == ["checksum_called"]  # onnx_loaded 绝不能出现！

    events.clear()
    res_replay = CliRunner().invoke(
        cli_app,
        [
            "replay",
            "--input-file",
            str(tmp_path / "dummy.jsonl"),
            "--model-dir",
            str(ckpt_dir),
            "--generate-demo",
        ],
    )
    assert res_replay.exit_code == 2
    assert "SECURITY ERROR" in res_replay.output
    assert "onnx_loaded" not in events
    onnx_file.write_bytes(orig_onnx_bytes)

    # 还原 spy，测试恶意残缺清单与非法 schema_version 拦截
    monkeypatch.setattr(det_mod, "verify_checkpoint_checksums", orig_verify)
    monkeypatch.setattr(api_mod, "verify_checkpoint_checksums", orig_verify)
    monkeypatch.setattr(onnx, "load_model", orig_onnx_load)

    orig_manifest_text = manifest_path.read_text(encoding="utf-8")
    parsed_manifest = json.loads(orig_manifest_text)

    # 3a. 非法 schema_version="bogus" 必须报错
    bogus_schema = dict(parsed_manifest)
    bogus_schema["schema_version"] = "bogus"
    manifest_path.write_text(json.dumps(bogus_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        RealtimeNidsDetector(ckpt_dir, verify_checksum=True)

    # 3b. 仅包含 model_meta.json 的残缺清单必须被拒绝（未覆盖 lgbm/onnx/pt 等权重文件）
    partial_manifest = {
        "schema_version": "1.0",
        "files": {"model_meta.json": parsed_manifest["files"]["model_meta.json"]},
    }
    manifest_path.write_text(json.dumps(partial_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="不完整"):
        RealtimeNidsDetector(ckpt_dir, verify_checksum=True)

    # 4. 篡改 lgbm_multiclass.txt 1 字节同样在解析前拦截
    manifest_path.write_text(orig_manifest_text, encoding="utf-8")
    lgbm_file = ckpt_dir / "lgbm_multiclass.txt"
    orig_lgbm_bytes = lgbm_file.read_bytes()
    lgbm_file.write_bytes(orig_lgbm_bytes + b"\n# tampered\n")
    with pytest.raises(ValueError, match="完整性校验失败"):
        RealtimeNidsDetector(ckpt_dir, verify_checksum=False)
    lgbm_file.write_bytes(orig_lgbm_bytes)

    # 5. 支持位于检查点目录外的外部受保护只读清单 (--checksum-manifest)
    manifest_path.unlink()
    ext_manifest = tmp_path / "external_trusted_manifest.json"
    write_checkpoint_checksums(ckpt_dir, output_path=ext_manifest)
    app_ext = create_app(
        model_dir=ckpt_dir,
        alert_log_path=tmp_path / "ext_alerts.jsonl",
        checksum_manifest=ext_manifest,
    )
    ext_health = TestClient(app_ext).get("/api/health").json()
    assert ext_health["checkpoint_integrity"]["status"] == "verified"
    assert ext_health["checkpoint_integrity"]["manifest_source"] == "external"

    # 6. 无清单时：strict 模式拒绝，默认模式允许加载旧检查点并标记 no_manifest
    with pytest.raises(FileNotFoundError, match="checkpoint_sha256.json"):
        RealtimeNidsDetector(ckpt_dir, verify_checksum=True)
    det_legacy = RealtimeNidsDetector(ckpt_dir, verify_checksum=False)
    assert det_legacy.checkpoint_integrity["status"] == "no_manifest"

