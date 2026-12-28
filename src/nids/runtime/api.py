"""FastAPI + WebSocket 实时入侵监测 API 与 SOC 看板服务。"""

from __future__ import annotations

import asyncio
import json
from collections import Counter, deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from nids import __version__
from nids.datasets.synthetic import generate_zeek_records
from nids.runtime.detector import DetectionResult, RealtimeNidsDetector
from nids.validation import ZeekDetectRequest

_WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"


class DemoReplayRequest(BaseModel):
    """看板一键仿真回放参数。"""

    num_records: int = Field(default=120, ge=10, le=2000)
    seed: int = 42


class TelemetryStore:
    """线程/协程安全的实时监测统计与 WebSocket 广播中心。"""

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
        self.total_latency_us = 0.0
        self.class_counts: Counter[str] = Counter()
        self.severity_counts: Counter[str] = Counter()
        self.cluster_counts: Counter[int] = Counter()
        self.recent_alerts: deque[dict[str, Any]] = deque(maxlen=self.max_alerts)

    async def ingest(self, results: list[DetectionResult]) -> list[dict[str, Any]]:
        ecs_events: list[dict[str, Any]] = []
        alert_lines: list[str] = []

        for res in results:
            self.total_flows += 1
            self.total_latency_us += res.inference_us
            self.class_counts[res.predicted_class] += 1
            self.cluster_counts[res.dominant_cluster] += 1
            self.severity_counts[res.severity] += 1

            ecs = res.to_ecs_dict()
            ecs_events.append(ecs)

            if res.is_attack or res.is_zero_day_anomaly:
                self.attack_flows += 1
                if res.is_zero_day_anomaly:
                    self.zero_day_anomalies += 1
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
                {"type": "update", "metrics": self.snapshot(), "alerts": [e for e in ecs_events if e["event"]["kind"] == "alert"][:30]},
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
            "attack_rate": round(self.attack_flows / max(self.total_flows, 1), 4),
            "avg_inference_us": round(avg_lat, 2),
            "class_counts": dict(self.class_counts),
            "severity_counts": dict(self.severity_counts),
            "cluster_counts": {str(k): v for k, v in sorted(self.cluster_counts.items())},
        }


def create_app(
    model_dir: str | Path = "artifacts/checkpoints/latest",
    alert_log_path: str | Path = "logs/alerts.ecs.jsonl",
) -> FastAPI:
    """构建 NIDS v1.0 FastAPI 应用实例。"""
    app = FastAPI(
        title=f"NIDS v{__version__} (AFCM-MoE + Zeek)",
        version=__version__,
        description="基于核自适应模糊聚类与残差通道注意力混合专家网络的实时网络入侵检测系统",
    )

    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    store = TelemetryStore(max_alerts=500, alert_log_path=alert_log_path)
    detector_box: dict[str, RealtimeNidsDetector | None] = {"instance": None}
    startup_error: str | None = None

    ckpt = Path(model_dir)
    if (ckpt / "model_meta.json").exists():
        try:
            detector_box["instance"] = RealtimeNidsDetector(ckpt)
        except FileNotFoundError as exc:
            startup_error = str(exc)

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
        return HTMLResponse("<h1>NIDS v1.0 API Ready</h1>")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        det = detector_box["instance"]
        return {
            "status": "ok" if det is not None else "model_not_loaded",
            "version": __version__,
            "backend": det.backend if det else "none",
            "model_dir": str(ckpt),
            "detail": startup_error if det is None else None,
            "num_features": len(det.preprocessor.feature_names) if det else 0,
            "num_clusters": det.meta["arch_config"]["num_clusters"] if det else 0,
            "classes": det.class_names if det else [],
        }

    @app.get("/api/metrics")
    async def metrics() -> dict[str, Any]:
        return store.snapshot()

    @app.get("/api/alerts")
    async def alerts(limit: int = 100) -> dict[str, Any]:
        cap = max(1, min(limit, 500))
        return {"alerts": list(store.recent_alerts)[:cap]}

    @app.post("/api/reset")
    async def reset_metrics() -> dict[str, str]:
        store.reset()
        return {"status": "reset"}

    @app.post("/api/detect/zeek")
    async def detect_zeek(req: ZeekDetectRequest) -> dict[str, Any]:
        det = _get_detector()
        results = await asyncio.to_thread(det.detect_zeek_batch, req.records)
        ecs_events = await store.ingest(results)
        return {
            "processed": len(ecs_events),
            "alerts_triggered": sum(1 for e in ecs_events if e["event"]["kind"] == "alert"),
            "results": ecs_events,
        }

    @app.post("/api/replay/demo")
    async def replay_demo(req: DemoReplayRequest) -> dict[str, Any]:
        det = _get_detector()
        records, _ = generate_zeek_records(num_records=req.num_records, seed=req.seed)
        results = await asyncio.to_thread(det.detect_zeek_batch, records)
        await store.ingest(results)
        return {
            "replayed": len(results),
            "metrics": store.snapshot(),
        }

    @app.websocket("/ws/alerts")
    async def ws_alerts(websocket: WebSocket) -> None:
        await websocket.accept()
        store.websockets.add(websocket)
        try:
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "init",
                        "metrics": store.snapshot(),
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
