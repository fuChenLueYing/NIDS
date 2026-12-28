"""Zeek JSONL 实时流式监听与离线回放引擎（自动落盘 ECS 告警日志，容错半行/轮转/后创建文件）。"""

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
) -> AsyncIterator[dict[str, Any]]:
    """异步增量监听 Zeek JSONL 日志文件。

    可靠性保证：
      1. 仅当监听启动瞬间日志文件**已经存在**且 `from_end=True` 时从文件尾部开始读取；
         若启动时文件尚不存在、稍后由 Zeek 创建，则一律从字节偏移 0 读取，避免丢失首批日志；
      2. 按二进制字节偏移读取并缓存未以 `\\n` 结尾的半行数据，待完整行落盘后再解析；
      3. 自动识别日志轮转（inode 变更）与截断（文件体积小于当前偏移），重置偏移继续读取；
      4. 单行损坏 JSON 自动跳过，不中断监听循环。
    """
    path = Path(log_path)
    offset = 0
    last_ino: int | None = None
    pending = b""

    if path.exists():
        st0 = path.stat()
        last_ino = st0.st_ino or None
        offset = st0.st_size if from_end else 0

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
        if (last_ino is not None and cur_ino is not None and cur_ino != last_ino) or (
            file_size < offset
        ):
            offset = 0
            pending = b""
        last_ino = cur_ino

        if file_size > offset:
            try:
                with path.open("rb") as fh:
                    fh.seek(offset)
                    chunk = fh.read()
                    offset = fh.tell()
            except OSError:
                await asyncio.sleep(poll_interval_sec)
                continue

            if chunk:
                buf = pending + chunk
                parts = buf.split(b"\n")
                # 若未以换行符结束，将末尾半行保留至下一次轮询补全
                pending = parts.pop() if not buf.endswith(b"\n") else b""

                for raw_bytes in parts:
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
