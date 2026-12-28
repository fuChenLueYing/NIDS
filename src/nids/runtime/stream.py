"""Zeek JSONL 实时流式监听与离线回放引擎（自动落盘 ECS 告警日志，容错半行/轮转/后创建文件）。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nids.runtime.detector import DetectionResult, RealtimeNidsDetector


@dataclass
class TailCursor:
    """持久化日志监听游标（用于异常重启恢复字节偏移与半行缓存，绝不退回文件尾丢行）。"""

    offset: int = 0
    last_ino: int | None = None
    pending: bytes = b""
    initialized: bool = False


def replay_zeek_jsonl(
    detector: RealtimeNidsDetector,
    input_path: str | Path,
    alert_log_path: str | Path | None = None,
    batch_size: int = 256,
) -> dict[str, Any]:
    """回放 Zeek JSONL 日志文件并输出检测统计与 ECS 告警日志。"""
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
                        class_counts[res.predicted_class] = (
                            class_counts.get(res.predicted_class, 0) + 1
                        )
                        if res.is_attack:
                            attacks += 1
                        if res.is_zero_day_anomaly or res.is_conformal_abstain:
                            zero_days += 1
                        if alert_fh is not None and (
                            res.is_attack or res.is_zero_day_anomaly or res.is_conformal_abstain
                        ):
                            alert_fh.write(json.dumps(res.to_ecs_dict(), ensure_ascii=False) + "\n")

        if batch:
            results = detector.detect_zeek_batch(batch)
            for res in results:
                total += 1
                class_counts[res.predicted_class] = class_counts.get(res.predicted_class, 0) + 1
                if res.is_attack:
                    attacks += 1
                if res.is_zero_day_anomaly or res.is_conformal_abstain:
                    zero_days += 1
                if alert_fh is not None and (
                    res.is_attack or res.is_zero_day_anomaly or res.is_conformal_abstain
                ):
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
    cursor: TailCursor | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """异步增量监听 Zeek JSONL 日志文件。

    可靠性保证：
      1. 若传入持久化 `cursor` 且已初始化，重启时严格从上次保存的字节偏移与半行缓存恢复；
         首次启动时，仅当文件**已经存在**且 `from_end=True` 才定位到文件尾，后创建文件一律从偏移 0 读取；
      2. 按二进制字节偏移读取并缓存未以 `\\n` 结尾的半行数据，待完整行落盘后再解析；
      3. 仅在文件轮转（inode 变更）或截断（file_size < offset）时重置偏移；
      4. 单行损坏 JSON 自动跳过，不中断监听循环。
    """
    path = Path(log_path)
    state = cursor if cursor is not None else TailCursor()

    if not state.initialized:
        if path.exists():
            st0 = path.stat()
            state.last_ino = st0.st_ino or None
            state.offset = st0.st_size if from_end else 0
        else:
            state.offset = 0
            state.last_ino = None
        state.pending = b""
        state.initialized = True

    while True:
        if not path.exists():
            await asyncio.sleep(poll_interval_sec)
            continue

        try:
            st = path.stat()
        except OSError:
            await asyncio.sleep(poll_interval_sec)
            continue

        cur_ino = st.st_ino or None
        file_size = st.st_size

        # 检测文件替换/轮转（inode 变化）或截断（file_size < offset）
        if (
            state.last_ino is not None and cur_ino is not None and cur_ino != state.last_ino
        ) or (file_size < state.offset):
            state.offset = 0
            state.pending = b""
        state.last_ino = cur_ino

        if file_size > state.offset:
            try:
                with path.open("rb") as fh:
                    fh.seek(state.offset)
                    chunk = fh.read()
            except OSError:
                await asyncio.sleep(poll_interval_sec)
                continue

            if chunk:
                # 逐行推进字节偏移：即便消费方在处理某行时抛异常并重启监听器，
                # 同一字节块中尚未消费的后续完整行仍会被重新读取，绝不跳行。
                buf = state.pending + chunk
                pending_len = len(state.pending)
                pos = 0
                while True:
                    nl = buf.find(b"\n", pos)
                    if nl == -1:
                        remaining_in_chunk = len(buf) - max(pos, pending_len)
                        state.offset += max(0, remaining_in_chunk)
                        state.pending = buf[pos:] if pos < len(buf) else b""
                        break

                    raw_bytes = buf[pos:nl]
                    next_pos = nl + 1
                    consumed_from_chunk = max(0, next_pos - max(pos, pending_len))
                    state.offset += consumed_from_chunk
                    if pos < pending_len <= next_pos:
                        state.pending = b""
                    pos = next_pos

                    raw = raw_bytes.decode("utf-8", errors="replace").strip()
                    if raw.startswith("{"):
                        try:
                            obj = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict):
                            yield obj

        await asyncio.sleep(poll_interval_sec)


async def run_live_watcher(
    detector: RealtimeNidsDetector,
    zeek_log_path: str | Path,
    on_result: Callable[[DetectionResult], Any],
    poll_interval_sec: float = 0.25,
) -> None:
    """后台持续消费 Zeek 实时日志并回调告警分发函数。"""
    async for rec in tail_zeek_log(
        zeek_log_path, poll_interval_sec=poll_interval_sec, from_end=True
    ):
        res = detector.detect_zeek_record(rec)
        maybe_coro = on_result(res)
        if asyncio.iscoroutine(maybe_coro):
            await maybe_coro
