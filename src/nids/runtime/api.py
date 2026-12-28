"""FastAPI + WebSocket 实时入侵监测 API 与 SOC v2.0 实战看板服务。"""

from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from nids.datasets.synthetic import generate_zeek_records
from nids.runtime.detector import DetectionResult, RealtimeNidsDetector

_WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"


class ZeekDetectRequest(BaseModel):
    """REST 检测请求体（支持单条或批量 Zeek JSON 连接流）。"""

    records: list[dict[str, Any]] = Field(..., min_length=1)


class DemoReplayRequest(BaseModel):
    """看板一键仿真回放参数。"""

    num_records: int = Field(default=150, ge=10, le=2000)
    seed: int = 42


class EmaToggleRequest(BaseModel):
    """在线防投毒 EMA 正常原型自适应开关。"""

    enabled: bool


class TelemetryStore:
    """实时监测统计、Stage-0 早退效率、Conformal 拒识率与 WebSocket 广播中心。"""

    def __init__(self, max_alerts: int = 500, alert_log_path: str | Path | None = None) -> None:
        self.max_alerts = max_alerts
        self.alert_log_path = Path(alert_log_path) if alert_log_path else None
        self.websockets: set[WebSocket] = set()
        self.reset()

    def reset(self) -> None:
        self.total_flows = 0
        self.attack_flows = 0
        self.benign_flows = 0
        self.zero_day_anomalies = 0
        self.conformal_abstains = 0
        self.stage0_exited_flows = 0
        self.total_latency_us = 0.0
        self.class_counts: Counter[str] = Counter()
        self.severity_counts: Counter[str] = Counter()
        self.cluster_counts: Counter[int] = Counter()
        self.mitre_tactic_counts: Counter[str] = Counter()
        self.recent_alerts: deque[dict[str, Any]] = deque(maxlen=self.max_alerts)

    async def ingest(
        self,
        results: list[DetectionResult],
        drift_status: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        ecs_events: list[dict[str, Any]] = []
        alert_lines: list[str] = []

        for res in results:
            self.total_flows += 1
            self.total_latency_us += res.inference_us
            self.class_counts[res.predicted_class] += 1
            self.cluster_counts[res.dominant_cluster] += 1
            self.severity_counts[res.severity] += 1
            if res.stage0_exited:
                self.stage0_exited_flows += 1
            if res.is_conformal_abstain:
                self.conformal_abstains += 1

            ecs = res.to_ecs_dict()
            ecs_events.append(ecs)

            if res.is_attack or res.is_zero_day_anomaly or res.is_conformal_abstain:
                self.attack_flows += 1
                if res.is_zero_day_anomaly or res.is_conformal_abstain:
                    self.zero_day_anomalies += 1
                tactic = res.mitre_attck.get("tactic_id", "UNKNOWN")
                if tactic and tactic != "NONE":
                    self.mitre_tactic_counts[tactic] += 1
                self.recent_alerts.appendleft(ecs)
                alert_lines.append(json.dumps(ecs, ensure_ascii=False))
            else:
                self.benign_flows += 1

        if self.alert_log_path is not None and alert_lines:
            self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.alert_log_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(alert_lines) + "\n")

        if self.websockets:
            payload = json.dumps(
                {
                    "type": "update",
                    "metrics": self.snapshot(),
                    "drift": drift_status or {},
                    "alerts": [e for e in ecs_events if e["event"]["kind"] == "alert"][:30],
                },
                ensure_ascii=False,
            )
            dead: list[WebSocket] = []
            for ws in list(self.websockets):
                try:
                    await ws.send_text(payload)
                except Exception:  # noqa: BLE001
                    dead.append(ws)
            for ws in dead:
                self.websockets.discard(ws)

        return ecs_events

    def snapshot(self) -> dict[str, Any]:
        avg_lat = self.total_latency_us / max(self.total_flows, 1)
        return {
            "total_flows": self.total_flows,
            "attack_flows": self.attack_flows,
            "benign_flows": self.benign_flows,
            "zero_day_anomalies": self.zero_day_anomalies,
            "conformal_abstains": self.conformal_abstains,
            "stage0_exited_flows": self.stage0_exited_flows,
            "early_exit_rate": round(self.stage0_exited_flows / max(self.total_flows, 1), 4),
            "attack_rate": round(self.attack_flows / max(self.total_flows, 1), 4),
            "avg_inference_us": round(avg_lat, 2),
            "class_counts": dict(self.class_counts),
            "severity_counts": dict(self.severity_counts),
            "cluster_counts": {str(k): v for k, v in sorted(self.cluster_counts.items())},
            "mitre_tactic_counts": dict(self.mitre_tactic_counts),
        }


def create_app(
    model_dir: str | Path = "artifacts/checkpoints/latest",
    alert_log_path: str | Path = "logs/alerts.ecs.jsonl",
) -> FastAPI:
    """构建 NIDS v2.0 FastAPI 应用实例（自动兼容 v2.0 Deep-DFC 与 v1.0 AFCM-MoE 检查点）。"""
    app = FastAPI(
        title="NIDS v2.0 (Deep-DFC Hybrid Cascade + Zeek 7/8)",
        version="2.0.0",
        description="基于可微深度度量模糊原型 (Deep-DFC)、异构双范式级联与 Split Conformal 零日护栏的实时网络入侵检测系统",
    )

    store = TelemetryStore(max_alerts=500, alert_log_path=alert_log_path)
    detector_box: dict[str, RealtimeNidsDetector | None] = {"instance": None}

    ckpt = Path(model_dir)
    if (ckpt / "model_meta.json").exists():
        detector_box["instance"] = RealtimeNidsDetector(ckpt)

    def _get_detector() -> RealtimeNidsDetector:
        det = detector_box["instance"]
        if det is None:
            raise HTTPException(
                status_code=503,
                detail=f"尚未加载训练好的模型检查点 ({ckpt})，请先运行 `nids train`。",
            )
        return det

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        if _WEB_INDEX.exists():
            return HTMLResponse(_WEB_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>NIDS v2.0 API Ready</h1>")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        det = detector_box["instance"]
        return {
            "status": "ok" if det is not None else "model_not_loaded",
            "version": "2.0.0",
            "engine_version": det.engine_version if det else "none",
            "architecture": (
                det.meta.get("architecture", "AFCM-MoE") if det else "none"
            ),
            "backend": det.backend if det else "none",
            "model_dir": str(ckpt),
            "num_features": len(det.preprocessor.feature_names) if det else 0,
            "num_clusters": det.get_num_prototypes() if det else 0,
            "enable_early_exit": det.enable_early_exit if det else False,
            "enable_ema_adaptation": det.enable_ema_adaptation if det else False,
            "conformal_alpha": (
                det.conformal_guard.alpha
                if (det and det.conformal_guard is not None)
                else None
            ),
            "classes": det.class_names if det else [],
        }

    @app.get("/api/metrics")
    async def metrics() -> dict[str, Any]:
        return store.snapshot()

    @app.get("/api/drift")
    async def drift() -> dict[str, Any]:
        det = _get_detector()
        return {
            "drift": det.get_drift_status(),
            "ema_enabled": det.enable_ema_adaptation,
            "last_ema_report": det.last_ema_report,
        }

    @app.post("/api/ema/toggle")
    async def toggle_ema(req: EmaToggleRequest) -> dict[str, Any]:
        det = _get_detector()
        return det.set_ema_adaptation(req.enabled)

    @app.post("/api/ema/reset")
    async def reset_ema() -> dict[str, Any]:
        det = _get_detector()
        return det.reset_ema_anchors()

    @app.get("/api/alerts")
    async def alerts(limit: int = 100) -> dict[str, Any]:
        cap = max(1, min(limit, 500))
        return {"alerts": list(store.recent_alerts)[:cap]}

    @app.post("/api/reset")
    async def reset_metrics() -> dict[str, str]:
        store.reset()
        det = detector_box["instance"]
        if det is not None and det.drift_monitor is not None:
            det.drift_monitor.reset_runtime_window()
        return {"status": "reset"}

    @app.post("/api/detect/zeek")
    async def detect_zeek(req: ZeekDetectRequest) -> dict[str, Any]:
        det = _get_detector()
        results = det.detect_zeek_batch(req.records)
        ecs_events = await store.ingest(results, drift_status=det.get_drift_status())
        return {
            "processed": len(ecs_events),
            "alerts_triggered": sum(1 for e in ecs_events if e["event"]["kind"] == "alert"),
            "results": ecs_events,
        }

    @app.post("/api/replay/demo")
    async def replay_demo(req: DemoReplayRequest) -> dict[str, Any]:
        det = _get_detector()
        records, _ = generate_zeek_records(num_records=req.num_records, seed=req.seed)
        results = det.detect_zeek_batch(records)
        await store.ingest(results, drift_status=det.get_drift_status())
        return {
            "replayed": len(results),
            "metrics": store.snapshot(),
            "drift": det.get_drift_status(),
        }

    @app.websocket("/ws/alerts")
    async def ws_alerts(websocket: WebSocket) -> None:
        await websocket.accept()
        store.websockets.add(websocket)
        det = detector_box["instance"]
        try:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "init",
                        "metrics": store.snapshot(),
                        "drift": det.get_drift_status() if det else {},
                        "alerts": list(store.recent_alerts)[:50],
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            store.websockets.discard(websocket)
        except Exception:  # noqa: BLE001
            store.websockets.discard(websocket)

    return app
