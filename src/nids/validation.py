"""REST API 请求模型与输入校验。"""

from __future__ import annotations

import ipaddress
import math
from typing import Any

from pydantic import BaseModel, Field, field_validator

_MAX_RECORDS_PER_REQUEST = 4096
_MAX_RECORD_KEYS = 256
_MAX_STRING_LENGTH = 512
_IP_KEYS = frozenset({"orig_h", "resp_h", "id.orig_h", "id.resp_h"})
_PORT_KEYS = frozenset({"orig_p", "resp_p", "id.orig_p", "id.resp_p"})


class ZeekDetectRequest(BaseModel):
    """REST 检测请求体（支持单条或批量 Zeek JSON 连接流）。"""

    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=_MAX_RECORDS_PER_REQUEST,
    )

    @field_validator("records")
    @classmethod
    def validate_records(cls, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """限制请求规模并验证已知字段，避免畸形输入触发 500 或资源耗尽。"""
        normalized: list[dict[str, Any]] = []
        for row_index, record in enumerate(records):
            if len(record) > _MAX_RECORD_KEYS:
                raise ValueError(f"records[{row_index}] 字段数量超过 {_MAX_RECORD_KEYS}")

            clean: dict[str, Any] = {}
            for raw_key, raw_value in record.items():
                key = str(raw_key)
                if len(key) > 128:
                    raise ValueError(f"records[{row_index}] 含过长字段名")
                if isinstance(raw_value, (dict, list)):
                    raise ValueError(f"records[{row_index}].{key} 必须为标量值")
                if isinstance(raw_value, str) and len(raw_value) > _MAX_STRING_LENGTH:
                    raise ValueError(f"records[{row_index}].{key} 字符串过长")
                if isinstance(raw_value, float) and not math.isfinite(raw_value):
                    raise ValueError(f"records[{row_index}].{key} 必须为有限数值")
                if (
                    isinstance(raw_value, int)
                    and not isinstance(raw_value, bool)
                    and abs(raw_value) > 10**15
                ):
                    raise ValueError(f"records[{row_index}].{key} 数值超出允许范围")

                value = raw_value
                if key in _IP_KEYS and value not in (None, ""):
                    try:
                        value = str(ipaddress.ip_address(str(value).strip()))
                    except ValueError as exc:
                        raise ValueError(f"records[{row_index}].{key} 不是合法 IP 地址") from exc

                if key in _PORT_KEYS and value not in (None, ""):
                    try:
                        port = int(value)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"records[{row_index}].{key} 不是合法端口") from exc
                    if not 0 <= port <= 65535:
                        raise ValueError(f"records[{row_index}].{key} 超出 0..65535")
                    value = port

                if key == "ts" and value not in (None, ""):
                    try:
                        ts = float(value)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"records[{row_index}].ts 不是合法时间戳") from exc
                    if not math.isfinite(ts) or not 0.0 <= ts <= 1.0e11:
                        raise ValueError(f"records[{row_index}].ts 超出合理范围")
                    value = ts

                clean[key] = value
            normalized.append(clean)
        return normalized
