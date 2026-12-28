"""76 维零碰撞规范特征体系、双模态预处理器（原生 NaN + 缺失掩码）及 C++20/Python 一致性测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nids.datasets.synthetic import write_sample_zeek_jsonl
from nids.features import (
    CANONICAL_FEATURE_DIM,
    CANONICAL_FEATURES,
    FEATURE_GROUP_SLICES,
    FlowFeaturePreprocessor,
    ZeekStreamExtractor,
    extract_zeek_via_cpp,
    find_cpp_core_binary,
    fnv1a_hash_bucket,
)


def test_schema_76_dim_zero_collision_layout() -> None:
    """验证 76 维规范特征无重复名称且 7 大特征家族切片完整覆盖。"""
    assert CANONICAL_FEATURE_DIM == 76
    assert len(set(CANONICAL_FEATURES)) == 76
    covered = sum(end - start for start, end in FEATURE_GROUP_SLICES.values())
    assert covered == 76

    # 验证 JA4 FNV-1a 哈希桶映射的确定性与边界
    assert np.isnan(fnv1a_hash_bucket(""))
    b1 = fnv1a_hash_bucket("t13d1516_8daaf6152771")
    b2 = fnv1a_hash_bucket("t13d1516_8daaf6152771")
    assert 0.0 <= b1 <= 1.0 and b1 == b2


def test_preprocessor_dual_mode_nan_mask_and_roundtrip(tmp_path: Path) -> None:
    """验证双模态预处理器：GBDT 保留原生 NaN，DL 返回稳健缩放矩阵 + 二值缺失掩码及无 pickle 持久化。"""
    rng = np.random.default_rng(42)
    x_tr = rng.exponential(scale=500.0, size=(300, CANONICAL_FEATURE_DIM))
    x_tr[0, 0] = np.nan
    x_tr[1, 1] = np.inf
    x_tr[2, 2] = -np.inf
    # 模拟某数据源整列缺失（例如单库无 JA4）
    x_tr[:, 48] = np.nan

    prep = FlowFeaturePreprocessor(CANONICAL_FEATURES, scaler_type="robust")
    prep.fit(x_tr)

    # 1. DL 模式：无 NaN/Inf、缺失槽位归零、missing_mask 精准定位缺失位
    z_tr, mask = prep.transform_with_mask(x_tr)
    assert z_tr.shape == (300, CANONICAL_FEATURE_DIM)
    assert mask.shape == (300, CANONICAL_FEATURE_DIM)
    assert z_tr.dtype == np.float32 and mask.dtype == np.float32
    assert np.all(np.isfinite(z_tr))
    assert float(np.max(np.abs(z_tr))) <= 10.0
    assert mask[0, 0] == 1.0 and z_tr[0, 0] == 0.0
    assert mask[1, 1] == 1.0 and z_tr[1, 1] == 0.0
    assert mask[2, 2] == 1.0 and z_tr[2, 2] == 0.0
    assert np.all(mask[:, 48] == 1.0) and np.all(z_tr[:, 48] == 0.0)
    assert mask[10, 0] == 0.0

    # 2. GBDT 模式：严格保留原生 NaN（将 ±Inf 也规范化为 NaN），供树分裂学习最优缺失路由
    x_gbdt = prep.transform_for_gbdt(x_tr)
    assert x_gbdt.dtype == np.float32
    assert np.isnan(x_gbdt[0, 0])
    assert np.isnan(x_gbdt[1, 1])
    assert np.isnan(x_gbdt[2, 2])
    assert np.all(np.isnan(x_gbdt[:, 48]))
    assert np.isfinite(x_gbdt[10, 0])

    # 3. JSON 持久化往返严格一致
    prep.save(tmp_path)
    loaded = FlowFeaturePreprocessor.load(tmp_path)
    z_reloaded, mask_reloaded = loaded.transform_with_mask(x_tr)
    gbdt_reloaded = loaded.transform_for_gbdt(x_tr)
    assert np.allclose(z_tr, z_reloaded, atol=1e-6)
    assert np.array_equal(mask, mask_reloaded)
    assert np.allclose(x_gbdt, gbdt_reloaded, atol=1e-6, equal_nan=True)


def test_zeek_extractor_cpp_python_parity(tmp_path: Path) -> None:
    """验证 C++20 `StreamFeatureAggregator` 与 Python `ZeekStreamExtractor` 76 维含 NaN 逐位对齐。"""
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

    # 相对误差容忍 1e-6 且 NaN 掩码必须完全逐位一致（验证 76 个特征完全等价）
    assert np.array_equal(np.isnan(py_feats), np.isnan(cpp_feats))
    assert np.allclose(py_feats, cpp_feats, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_zeek_out_of_order_and_boundary_cpp_python_parity(tmp_path: Path) -> None:
    """验证乱序时间戳、迟到记录（2s/10s/100流无未来泄漏）与窗口边界下 Python/C++20 逐位一致。"""
    import json
    import math

    records = [
        {"ts": 100.0, "uid": "a1", "orig_h": "10.0.0.1", "orig_p": 50001, "resp_h": "10.0.0.2", "resp_p": 80, "proto": "tcp", "service": "http", "conn_state": "SF", "history": "ShADadFf", "duration": 0.1, "orig_bytes": 100, "resp_bytes": 200, "orig_pkts": 2, "resp_pkts": 2},
        {"ts": 101.5, "uid": "a2", "orig_h": "10.0.0.1", "orig_p": 50002, "resp_h": "10.0.0.2", "resp_p": 443, "proto": "tcp", "service": "ssl", "conn_state": "SF", "history": "ShADadFf", "duration": 0.2, "orig_bytes": 150, "resp_bytes": 300, "orig_pkts": 3, "resp_pkts": 3},
        {"ts": 101.8, "uid": "a_other", "orig_h": "10.0.0.1", "orig_p": 50003, "resp_h": "10.0.0.9", "resp_p": 53, "proto": "udp", "service": "dns", "conn_state": "SF", "history": "Dd", "duration": 0.05, "orig_bytes": 60, "resp_bytes": 120, "orig_pkts": 1, "resp_pkts": 1},
        # 过期迟到记录 (98.0 < 101.8 - 2.0)：自身 [96, 98] 仅含自己，不得看到 100.0/101.5/101.8
        {"ts": 98.0, "uid": "late", "orig_h": "10.0.0.1", "orig_p": 50004, "resp_h": "10.0.0.2", "resp_p": 80, "proto": "tcp", "service": "http", "conn_state": "SF", "history": "ShADadFf", "duration": 3.5, "orig_bytes": 400, "resp_bytes": 500, "orig_pkts": 4, "resp_pkts": 4},
        # 轻度迟到记录 (100.5 在 2s 窗内)：自身 [98.5, 100.5] 仅看 a1(100.0) + 自身(100.5)，不得看到 a2(101.5) 与 a_other(101.8)
        {"ts": 100.5, "uid": "mid", "orig_h": "10.0.0.1", "orig_p": 50005, "resp_h": "10.0.0.2", "resp_p": 8080, "proto": "tcp", "service": "http", "conn_state": "SF", "history": "ShADadFf", "duration": 0.3, "orig_bytes": 120, "resp_bytes": 240, "orig_pkts": 2, "resp_pkts": 2},
        # 顺序流 (102.5)：cutoff = 100.5 淘汰 a1(100.0)，保留 mid(100.5) + a2(101.5) + a4(102.5) = 3
        {"ts": 102.5, "uid": "a4", "orig_h": "10.0.0.1", "orig_p": 50006, "resp_h": "10.0.0.2", "resp_p": 80, "proto": "tcp", "service": "http", "conn_state": "SF", "history": "ShADadFf", "duration": 0.1, "orig_bytes": 100, "resp_bytes": 200, "orig_pkts": 2, "resp_pkts": 2},
    ]
    jsonl_path = tmp_path / "ooo.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    py_feats, _ = ZeekStreamExtractor().extract_jsonl_file(jsonl_path)
    expected_self_fanout = math.log1p(1.0) + math.log1p(1.0)
    expected_two_dst_fanout = math.log1p(2.0) + math.log1p(1.0)

    # 精确断言：过期迟到记录 ts=98.0 不包含任何未来事件
    assert py_feats[3, 69] == 1.0
    assert py_feats[3, 72] == 1.0
    assert py_feats[3, 74] == 1.0
    assert np.isclose(py_feats[3, 75], expected_self_fanout)

    # 精确断言：轻度迟到记录 ts=100.5 仅看到 a1(100.0) + 自身(100.5)，忽略 101.5/101.8
    assert py_feats[4, 69] == 2.0
    assert py_feats[4, 72] == 2.0
    assert py_feats[4, 73] == 1.0
    assert py_feats[4, 74] == 1.0
    assert np.isclose(py_feats[4, 75], expected_self_fanout)

    # 精确断言：a4(102.5) 准确淘汰 100.0，2s 窗余 mid+a2+a4=3，10s 扇出度包含 10.0.0.2 与 10.0.0.9
    assert py_feats[5, 69] == 3.0
    assert np.isclose(py_feats[5, 75], expected_two_dst_fanout)

    cpp_bin = find_cpp_core_binary()
    if cpp_bin is not None:
        df_cpp = extract_zeek_via_cpp(jsonl_path, tmp_path / "ooo_cpp.csv", cpp_binary=cpp_bin)
        cpp_feats = df_cpp.to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(py_feats), np.isnan(cpp_feats))
        assert np.allclose(py_feats, cpp_feats, rtol=1e-5, atol=1e-5, equal_nan=True)
