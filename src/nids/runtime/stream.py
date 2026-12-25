"""Zeek JSONL 实时流式监听与离线回放引擎（自动落盘 ECS 告警日志）。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from nids.runtime.detector import DetectionResult, RealtimeNidsDetector


def replay_zeek_jsonl(
    detector: RealtimeNidsDetector,
    input_path: str | Path,
    alert_log_path: str | Path | None = None,
    batch_size: int = 256,
) -> dict[str, Any]:
    """高速回放 Zeek JSONL 日志文件并输出检测统计与 ECS 告警日志。"""
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"未找到 Zeek 日志文件: {src}")

    alert_fh = None
    if alert_log_path is not None:
        out_path = Path(alert_log_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        alert_fh = out_path.open("a", encoding="utf-8")

    total = 0
    attacks = 0
    zero_days = 0
    class_counts: dict[str, int] = {}
    t0 = time.perf_counter()

    try:
        batch: list[dict[str, Any]] = []
        with src.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                batch.append(json.loads(line))
                if len(batch) >= batch_size:
                    results = detector.detect_zeek_batch(batch)
                    batch.clear()
                    for res in results:
                        total += 1
                        class_counts[res.predicted_class] = class_counts.get(res.predicted_class, 0) + 1
                        if res.is_attack:
                            attacks += 1
                        if res.is_zero_day_anomaly:
                            zero_days += 1
                        if alert_fh is not None and (res.is_attack or res.is_zero_day_anomaly):
                            alert_fh.write(json.dumps(res.to_ecs_dict(), ensure_ascii=False) + "\n")

        if batch:
            results = detector.detect_zeek_batch(batch)
            for res in results:
                total += 1
                class_counts[res.predicted_class] = class_counts.get(res.predicted_class, 0) + 1
                if res.is_attack:
                    attacks += 1
                if res.is_zero_day_anomaly:
                    zero_days += 1
                if alert_fh is not None and (res.is_attack or res.is_zero_day_anomaly):
                    alert_fh.write(json.dumps(res.to_ecs_dict(), ensure_ascii=False) + "\n")
    finally:
        if alert_fh is not None:
            alert_fh.close()

    elapsed = max(time.perf_counter() - t0, 1e-6)
    return {
        "input_file": str(src),
        "backend": detector.backend,
        "total_flows": total,
        "attack_flows": attacks,
        "zero_day_anomalies": zero_days,
        "elapsed_sec": round(elapsed, 4),
        "throughput_flows_per_sec": round(total / elapsed, 2),
        "class_distribution": class_counts,
    }


async def tail_zeek_log(
    log_path: str | Path,
    poll_interval_sec: float = 0.25,
    from_end: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    """异步增量监听 Zeek JSONL 日志文件（兼容 Zeek 日志轮转与截断）。"""
    path = Path(log_path)
    offset = 0
    initialized = False

    while True:
        if not path.exists():
            await asyncio.sleep(poll_interval_sec)
            continue

        file_size = path.stat().st_size
        if not initialized:
            offset = file_size if from_end else 0
            initialized = True
        elif file_size < offset:
            # Zeek 完成日志轮转，重置文件偏移
            offset = 0

        if file_size > offset:
            with path.open("r", encoding="utf-8") as fh:
                fh.seek(offset)
                for line in fh:
                    raw = line.strip()
                    if raw.startswith("{"):
                        try:
                            yield json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                offset = fh.tell()
        await asyncio.sleep(poll_interval_sec)


async def run_live_watcher(
    detector: RealtimeNidsDetector,
    zeek_log_path: str | Path,
    on_result: Callable[[DetectionResult], Any],
    poll_interval_sec: float = 0.25,
) -> None:
    """后台持续消费 Zeek 实时日志并回调告警分发函数。"""
    async for rec in tail_zeek_log(zeek_log_path, poll_interval_sec=poll_interval_sec, from_end=True):
        res = detector.detect_zeek_record(rec)
        maybe_coro = on_result(res)
        if asyncio.iscoroutine(maybe_coro):
            await maybe_coro
