"""52 维规范特征体系、预处理器及 C++20/Python Zeek 流聚合一致性测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nids.datasets.synthetic import write_sample_zeek_jsonl
from nids.features import (
    CANONICAL_FEATURE_DIM,
    CANONICAL_FEATURES,
    FlowFeaturePreprocessor,
    ZeekStreamExtractor,
    extract_zeek_via_cpp,
    find_cpp_core_binary,
)


def test_preprocessor_handles_inf_nan_and_roundtrip(tmp_path: Path) -> None:
    """验证预处理器对 NaN、±Inf、重尾极值的鲁棒性及无 pickle JSON 持久化一致复现。"""
    rng = np.random.default_rng(42)
    x_tr = rng.exponential(scale=500.0, size=(300, CANONICAL_FEATURE_DIM))
    x_tr[0, 0] = np.nan
    x_tr[1, 1] = np.inf
    x_tr[2, 2] = -np.inf

    prep = FlowFeaturePreprocessor(CANONICAL_FEATURES, scaler_type="robust")
    z_tr = prep.fit_transform(x_tr)
    assert z_tr.shape == (300, CANONICAL_FEATURE_DIM)
    assert z_tr.dtype == np.float32
    assert np.all(np.isfinite(z_tr))
    assert float(np.max(np.abs(z_tr))) <= 10.0

    prep.save(tmp_path)
    loaded = FlowFeaturePreprocessor.load(tmp_path)
    z_reloaded = loaded.transform(x_tr)
    assert np.allclose(z_tr, z_reloaded, atol=1e-6)


def test_zeek_extractor_cpp_python_parity(tmp_path: Path) -> None:
    """验证 C++20 `StreamFeatureAggregator` 与 Python `ZeekStreamExtractor` 52 维逐位对齐。"""
    cpp_bin = find_cpp_core_binary()
    if cpp_bin is None:
        pytest.skip("未检测到已编译的 nids-core 可执行文件")

    jsonl_path = write_sample_zeek_jsonl(tmp_path / "sample.jsonl", num_records=200, seed=123)
    csv_out = tmp_path / "cpp_features.csv"

    py_feats, metas = ZeekStreamExtractor().extract_jsonl_file(jsonl_path)
    df_cpp = extract_zeek_via_cpp(jsonl_path, csv_out, cpp_binary=cpp_bin)
    cpp_feats = df_cpp.to_numpy(dtype=np.float64)

    assert len(metas) == 200
    assert py_feats.shape == (200, CANONICAL_FEATURE_DIM)
    assert cpp_feats.shape == (200, CANONICAL_FEATURE_DIM)

    # 相对误差容忍 1e-4（浮点 CSV 有效位），验证 52 个特征完全等价
    assert np.allclose(py_feats, cpp_feats, rtol=1e-4, atol=1e-4)


def test_authoritative_window_ignores_stale_zeek_summary_fields() -> None:
    extractor = ZeekStreamExtractor()
    rec = {
        "ts": 100.0,
        "uid": "Cstale",
        "orig_h": "192.0.2.10",
        "orig_p": 40000,
        "resp_h": "198.51.100.20",
        "resp_p": 80,
        "proto": "tcp",
        "service": "http",
        "conn_state": "S0",
        "history": "S",
        "win2s_dst_conn_cnt": 999,
        "win2s_dst_syn_err_cnt": 999,
        "win2s_src_conn_cnt": 999,
        "win2s_src_uniq_dport_cnt": 999,
    }
    features, _ = extractor.extract_record(rec)
    assert features[46] == 1.0
    assert features[47] == 1.0
    assert features[49] == 1.0
    assert features[50] == 1.0
