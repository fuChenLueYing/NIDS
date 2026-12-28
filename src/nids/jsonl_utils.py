"""增量 JSONL 解析辅助函数。"""

from __future__ import annotations

import json


def extract_complete_jsonl_records(buffer: bytes, chunk: bytes) -> tuple[list[dict], bytes]:
    """从增量字节流中仅解析换行完整的 JSONL 记录，保留尚未写完的尾部。"""
    data = buffer + chunk
    records: list[dict] = []
    while b"\n" in data:
        raw_line, data = data.split(b"\n", 1)
        text = raw_line.strip().decode("utf-8", errors="replace")
        if not text.startswith("{"):
            continue
        try:
            record = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records, data
