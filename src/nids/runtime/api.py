"""FastAPI + WebSocket 实时入侵监测 API 与 SOC 看板服务（带 API Key 鉴权与 WebSocket Origin 校验）。"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import os
from collections import Counter, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from nids import __version__ as NIDS_VERSION
from nids.datasets.synthetic import generate_zeek_records
from nids.runtime.detector import (
    CHECKPOINT_CHECKSUM_FILENAME,
    DetectionResult,
    RealtimeNidsDetector,
    is_complete_checkpoint,
    verify_checkpoint_checksums,
)
from nids.runtime.stream import TailCursor, tail_zeek_log

_WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"
_DEFAULT_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})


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


def _is_origin_allowed(origin: str | None, host_header: str | None, allowed_origins: set[str]) -> bool:
    """校验 WebSocket Origin 头，防御跨站 WebSocket 劫持 (CSWSH)。"""
    # 非浏览器客户端（例如 CLI/单元测试无 Origin 头）放行；若带 Origin 头则严格校验
    if not origin:
        return True
    if "*" in allowed_origins or origin in allowed_origins:
        return True
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https"):
        return False
    origin_host = (parsed.hostname or "").lower()
    if origin_host in _DEFAULT_LOCAL_HOSTS:
        return True
    if host_header:
        req_host = host_header.split(":")[0].strip().lower()
        if origin_host and origin_host == req_host:
            return True
    return False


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
    api_key: str | None = None,
    allowed_origins: list[str] | None = None,
    zeek_log_path: str | Path | None = None,
    verify_checkpoint_checksum: bool | None = None,
    checksum_manifest: str | Path | None = None,
) -> FastAPI:
    """构建 NIDS v2.1 FastAPI 应用实例（支持可选 API Key 认证、Origin 校验与 Zeek 日志后台监听）。

    安全说明：
      - 当传入 `api_key` 或设置环境变量 `NIDS_API_KEY` 时，除 `/api/health` 与 `/` 外，所有接口
        均强制校验 `X-API-Key`（WebSocket 支持握手头 `X-API-Key` 或握手后首帧 `{"type":"auth","api_key":"..."}`）；
      - `/ws/alerts` 强制校验 `Origin` 白名单（默认仅放行同源与本地回环，可通过 `NIDS_ALLOWED_ORIGINS` 扩展）；
      - 若模型目录仅含 JSON 元数据而缺少模型权重（例如全新克隆仓库），服务正常启动并返回 `model_not_loaded`。
    """
    configured_key = api_key if api_key is not None else os.environ.get("NIDS_API_KEY")
    env_origins = os.environ.get("NIDS_ALLOWED_ORIGINS", "")
    origin_set: set[str] = {o.strip() for o in (allowed_origins or []) if o.strip()}
    origin_set.update(o.strip() for o in env_origins.split(",") if o.strip())

    raw_zeek_log = (
        str(zeek_log_path)
        if zeek_log_path is not None
        else os.environ.get("NIDS_ZEEK_LOG", "").strip()
    )
    watch_log_path = Path(raw_zeek_log) if raw_zeek_log else None

    require_checksum = (
        verify_checkpoint_checksum
        if verify_checkpoint_checksum is not None
        else os.environ.get("NIDS_VERIFY_CHECKPOINT_MANIFEST", "").strip().lower()
        in ("1", "true", "yes")
    )
    raw_manifest = (
        str(checksum_manifest)
        if checksum_manifest is not None
        else os.environ.get("NIDS_CHECKPOINT_MANIFEST", "").strip()
    )
    manifest_path = Path(raw_manifest) if raw_manifest else None

    store = TelemetryStore(max_alerts=500, alert_log_path=alert_log_path)
    detector_box: dict[str, RealtimeNidsDetector | None] = {"instance": None}

    ckpt = Path(model_dir)
    # 严格解析前验证顺序：在 is_complete_checkpoint() 调用 onnx.load_model() 之前先完成 SHA-256 校验
    if require_checksum or manifest_path is not None or (ckpt / CHECKPOINT_CHECKSUM_FILENAME).is_file():
        verify_checkpoint_checksums(
            ckpt,
            require_manifest=require_checksum,
            manifest_path=manifest_path,
        )
    if is_complete_checkpoint(
        ckpt,
        verify_checksum=require_checksum,
        manifest_path=manifest_path,
    ):
        detector_box["instance"] = RealtimeNidsDetector(
            ckpt,
            verify_checksum=require_checksum,
            checksum_manifest=manifest_path,
        )

    watcher_state: dict[str, Any] = {
        "status": "disabled",
        "log_path": str(watch_log_path) if watch_log_path is not None else None,
        "lines_processed": 0,
        "record_errors": 0,
        "restarts": 0,
        "last_error": None,
    }
    watcher_cursor = TailCursor()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        watch_task: asyncio.Task[None] | None = None
        det = detector_box["instance"]
        if det is not None and watch_log_path is not None:
            watcher_state["status"] = "running"

            async def _watch_loop() -> None:
                backoff_sec = 1.0
                while True:
                    try:
                        watcher_state["status"] = "running"
                        # 传递持久化 watcher_cursor：即使外层 I/O 异常重启，也从上次偏移恢复而非跳到文件尾
                        async for rec in tail_zeek_log(
                            watch_log_path,
                            poll_interval_sec=0.25,
                            from_end=True,
                            cursor=watcher_cursor,
                        ):
                            try:
                                res = det.detect_zeek_record(rec)
                                watcher_state["lines_processed"] += 1
                                await store.ingest([res], drift_status=det.get_drift_status())
                                backoff_sec = 1.0
                            except asyncio.CancelledError:
                                raise
                            except Exception as rec_exc:  # noqa: BLE001
                                # 单条记录推理/入库异常仅记录并继续消费同块内后续行，绝不重启丢行
                                watcher_state["record_errors"] += 1
                                watcher_state["last_error"] = (
                                    f"record_error: {type(rec_exc).__name__}: {rec_exc}"
                                )
                    except asyncio.CancelledError:
                        watcher_state["status"] = "stopped"
                        raise
                    except Exception as exc:  # noqa: BLE001
                        watcher_state["restarts"] += 1
                        watcher_state["last_error"] = f"{type(exc).__name__}: {exc}"
                        watcher_state["status"] = "restarting"
                        await asyncio.sleep(backoff_sec)
                        backoff_sec = min(backoff_sec * 2.0, 10.0)

            watch_task = asyncio.create_task(_watch_loop())
        try:
            yield
        finally:
            if watch_task is not None:
                watch_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watch_task
            if watcher_state["status"] != "disabled":
                watcher_state["status"] = "stopped"

    app = FastAPI(
        title="NIDS v2.1 (Deep-DFC Hybrid Cascade + Zeek)",
        version=NIDS_VERSION,
        description="基于可微深度模糊原型 (Deep-DFC)、级联树/神经网络与 Split Conformal 拒识的入侵检测服务",
        lifespan=_lifespan,
    )

    def _require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        if not configured_key:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, configured_key):
            raise HTTPException(status_code=401, detail="无效或缺失 X-API-Key 认证凭据")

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
        headers = {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self' ws: wss:",
        }
        if _WEB_INDEX.exists():
            return HTMLResponse(_WEB_INDEX.read_text(encoding="utf-8"), headers=headers)
        return HTMLResponse("<h1>NIDS v2.1 API Ready</h1>", headers=headers)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        det = detector_box["instance"]
        return {
            "status": "ok" if det is not None else "model_not_loaded",
            "version": NIDS_VERSION,
            "auth_required": bool(configured_key),
            "engine_version": det.engine_version if det else "none",
            "architecture": det.meta.get("architecture", "AFCM-MoE") if det else "none",
            "backend": det.backend if det else "none",
            "model_dir": str(ckpt),
            "num_features": len(det.preprocessor.feature_names) if det else 0,
            "num_clusters": det.get_num_prototypes() if det else 0,
            "enable_early_exit": det.enable_early_exit if det else False,
            "enable_ema_adaptation": det.enable_ema_adaptation if det else False,
            "has_pytorch_weights": (
                det.cascade_v2.has_pytorch_weights
                if (det and det.cascade_v2 is not None)
                else (det.torch_model is not None if det else False)
            ),
            "conformal_alpha": (
                det.conformal_guard.alpha
                if (det and det.conformal_guard is not None)
                else None
            ),
            "explainer": det.explainer.health_status() if (det and det.explainer) else None,
            "checkpoint_integrity": det.checkpoint_integrity if det else None,
            "zeek_watcher": dict(watcher_state),
            "classes": det.class_names if det else [],
        }

    @app.get("/api/metrics", dependencies=[Depends(_require_api_key)])
    async def metrics() -> dict[str, Any]:
        return store.snapshot()

    @app.get("/api/drift", dependencies=[Depends(_require_api_key)])
    async def drift() -> dict[str, Any]:
        det = _get_detector()
        return {
            "drift": det.get_drift_status(),
            "ema_enabled": det.enable_ema_adaptation,
            "last_ema_report": det.last_ema_report,
        }

    @app.post("/api/ema/toggle", dependencies=[Depends(_require_api_key)])
    async def toggle_ema(req: EmaToggleRequest) -> dict[str, Any]:
        det = _get_detector()
        try:
            return det.set_ema_adaptation(req.enabled)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/ema/reset", dependencies=[Depends(_require_api_key)])
    async def reset_ema() -> dict[str, Any]:
        det = _get_detector()
        return det.reset_ema_anchors()

    @app.get("/api/alerts", dependencies=[Depends(_require_api_key)])
    async def alerts(limit: int = 100) -> dict[str, Any]:
        cap = max(1, min(limit, 500))
        return {"alerts": list(store.recent_alerts)[:cap]}

    @app.post("/api/reset", dependencies=[Depends(_require_api_key)])
    async def reset_metrics() -> dict[str, str]:
        store.reset()
        det = detector_box["instance"]
        if det is not None and det.drift_monitor is not None:
            det.drift_monitor.reset_runtime_window()
        return {"status": "reset"}

    @app.post("/api/detect/zeek", dependencies=[Depends(_require_api_key)])
    async def detect_zeek(req: ZeekDetectRequest) -> dict[str, Any]:
        det = _get_detector()
        results = det.detect_zeek_batch(req.records)
        ecs_events = await store.ingest(results, drift_status=det.get_drift_status())
        return {
            "processed": len(ecs_events),
            "alerts_triggered": sum(1 for e in ecs_events if e["event"]["kind"] == "alert"),
            "results": ecs_events,
        }

    @app.post("/api/replay/demo", dependencies=[Depends(_require_api_key)])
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
        # 1. Origin 白名单校验（防御跨站 WebSocket 劫持）
        origin = websocket.headers.get("origin")
        host_hdr = websocket.headers.get("host")
        if not _is_origin_allowed(origin, host_hdr, origin_set):
            await websocket.close(code=1008, reason="Forbidden Origin")
            return

        # 2. 若启用了 API Key 认证：
        #    - 非浏览器客户端可在握手请求头直接带 X-API-Key；
        #    - 浏览器看板在握手后首条 JSON 帧发送 {"type": "auth", "api_key": "..."}（避免密钥出现在 URL 日志中）。
        header_key = websocket.headers.get("x-api-key")
        if configured_key and header_key is not None:
            if not hmac.compare_digest(header_key, configured_key):
                await websocket.close(code=1008, reason="Unauthorized")
                return
            await websocket.accept()
        elif configured_key:
            await websocket.accept()
            try:
                raw_auth = await asyncio.wait_for(websocket.receive_text(), timeout=5.0)
                auth_msg = json.loads(raw_auth)
            except Exception:  # noqa: BLE001
                await websocket.close(code=1008, reason="Auth timeout or invalid payload")
                return
            token = (
                str(auth_msg.get("api_key", ""))
                if isinstance(auth_msg, dict) and auth_msg.get("type") == "auth"
                else ""
            )
            if not token or not hmac.compare_digest(token, configured_key):
                await websocket.close(code=1008, reason="Unauthorized")
                return
        else:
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
