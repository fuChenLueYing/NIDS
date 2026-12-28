"""API 输入模型回归测试，无需加载 PyTorch/ONNX。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nids.validation import ZeekDetectRequest


def test_detection_request_normalizes_safe_fields() -> None:
    request = ZeekDetectRequest.model_validate(
        {
            "records": [
                {
                    "ts": "1700000000.5",
                    "orig_h": "2001:0db8::1",
                    "orig_p": "443",
                    "http_present": True,
                }
            ]
        }
    )
    record = request.records[0]
    assert record["orig_h"] == "2001:db8::1"
    assert record["orig_p"] == 443
    assert record["ts"] == 1700000000.5


@pytest.mark.parametrize(
    "record",
    [
        {"orig_h": "<script>alert(1)</script>"},
        {"resp_h": "not-an-ip"},
        {"orig_p": 65536},
        {"ts": -1},
        {"payload": {"nested": "not-a-scalar"}},
        {"payload": float("nan")},
    ],
)
def test_detection_request_rejects_malformed_values(record: dict) -> None:
    with pytest.raises(ValidationError):
        ZeekDetectRequest.model_validate({"records": [record]})


def test_detection_request_rejects_oversized_batch() -> None:
    with pytest.raises(ValidationError):
        ZeekDetectRequest.model_validate({"records": [{}] * 4097})
