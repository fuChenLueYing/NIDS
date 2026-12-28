"""增量 JSONL 边界测试。"""

from __future__ import annotations

from nids.jsonl_utils import extract_complete_jsonl_records


def test_incremental_jsonl_parser_waits_for_complete_line() -> None:
    first = b'{"ts":1,"orig_h":"192.0.2.1"}\n{"ts":2'
    records, pending = extract_complete_jsonl_records(b"", first)
    assert len(records) == 1 and records[0]["ts"] == 1
    assert pending == b'{"ts":2'

    records2, pending2 = extract_complete_jsonl_records(
        pending, b',"orig_h":"198.51.100.1"}\n'
    )
    assert len(records2) == 1 and records2[0]["ts"] == 2
    assert pending2 == b""
