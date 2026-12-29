"""UNSW-NB15 / CIC-DDoS2019 / CIC-IDS-2018 / CIC-IDS2017 76 维零碰撞适配器与流式 Zip 抽取测试。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nids.datasets import (
    CicDdos2019Adapter,
    CicIds2017Adapter,
    CicIds2018Adapter,
    UnswNb15Adapter,
    combine_canonical_bundles,
    load_processed_bundle_npz,
    save_processed_bundle_npz,
)
from nids.features import CANONICAL_FEATURE_DIM, CANONICAL_FEATURES, CLASS_TO_ID


def _make_mock_unsw_csv(path: Path, n: int = 80) -> None:
    rng = np.random.default_rng(1)
    cats = ["Normal", "DoS", "Exploits", "Reconnaissance", "Fuzzers", "Generic", "Backdoor", "Analysis"]
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "dur": rng.uniform(0.001, 5.0, n),
            "proto": rng.choice(["tcp", "udp", "icmp"], n),
            "service": rng.choice(["http", "dns", "ssl", "-"], n),
            "state": rng.choice(["FIN", "CON", "INT", "REQ"], n),
            "spkts": rng.integers(1, 40, n),
            "dpkts": rng.integers(0, 40, n),
            "sbytes": rng.integers(40, 12000, n),
            "dbytes": rng.integers(0, 24000, n),
            "rate": rng.uniform(1.0, 5000.0, n),
            "sttl": rng.integers(32, 255, n),
            "dttl": rng.integers(0, 255, n),
            "sload": rng.uniform(100.0, 1e6, n),
            "dload": rng.uniform(0.0, 1e6, n),
            "sloss": rng.integers(0, 3, n),
            "dloss": rng.integers(0, 3, n),
            "sinpkt": rng.uniform(0.1, 20.0, n),
            "dinpkt": rng.uniform(0.0, 20.0, n),
            "sjit": rng.uniform(0.0, 15.0, n),
            "djit": rng.uniform(0.0, 15.0, n),
            "swin": rng.choice([0, 255], n),
            "dwin": rng.choice([0, 255], n),
            "tcprtt": rng.uniform(0.0, 0.2, n),
            "synack": rng.uniform(0.0, 0.1, n),
            "ackdat": rng.uniform(0.0, 0.1, n),
            "smean": rng.integers(40, 800, n),
            "dmean": rng.integers(0, 1200, n),
            "trans_depth": rng.integers(0, 3, n),
            "response_body_len": rng.integers(0, 4096, n),
            "ct_srv_dst": rng.integers(1, 20, n),
            "ct_state_ttl": rng.integers(0, 6, n),
            "ct_dst_ltm": rng.integers(1, 25, n),
            "ct_src_dport_ltm": rng.integers(1, 15, n),
            "ct_dst_sport_ltm": rng.integers(1, 15, n),
            "ct_dst_src_ltm": rng.integers(1, 15, n),
            "ct_flw_http_mthd": rng.integers(0, 2, n),
            "ct_src_ltm": rng.integers(1, 25, n),
            "is_sm_ips_ports": rng.choice([0, 1], n),
            "attack_cat": [cats[i % len(cats)] for i in range(n)],
            "label": [0 if i % len(cats) == 0 else 1 for i in range(n)],
        }
    )
    df.to_csv(path, index=False)


def _make_mock_cic_df(labels: list[str], n: int = 80, ids2018_style: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    base_ts = pd.date_range("2018-02-22 08:31:00", periods=n, freq="250ms")
    if ids2018_style:
        return pd.DataFrame(
            {
                "Timestamp": base_ts.strftime("%d/%m/%Y %H:%M:%S"),
                "Dst Port": rng.choice([80, 443, 53, 22, 123], n),
                "Protocol": rng.choice([6, 17], n),
                "Flow Duration": rng.uniform(100, 5e6, n),
                "Tot Fwd Pkts": rng.integers(1, 50, n),
                "Tot Bwd Pkts": rng.integers(0, 50, n),
                "TotLen Fwd Pkts": rng.integers(0, 20000, n),
                "TotLen Bwd Pkts": rng.integers(0, 30000, n),
                "Fwd Pkt Len Max": rng.uniform(40, 1460, n),
                "Fwd Pkt Len Mean": rng.uniform(0, 600, n),
                "Fwd Pkt Len Std": rng.uniform(0, 250, n),
                "Bwd Pkt Len Mean": rng.uniform(0, 800, n),
                "Bwd Pkt Len Std": rng.uniform(0, 300, n),
                "Pkt Len Max": rng.uniform(40, 1500, n),
                "Pkt Len Min": rng.uniform(0, 60, n),
                "Pkt Len Std": rng.uniform(0, 400, n),
                "Pkt Len Var": rng.uniform(0, 50000, n),
                "Flow Byts/s": rng.uniform(10, 1e7, n),
                "Flow Pkts/s": rng.uniform(1, 1e5, n),
                "Flow IAT Mean": rng.uniform(10, 50000, n),
                "Flow IAT Std": rng.uniform(0, 20000, n),
                "Flow IAT Max": rng.uniform(100, 90000, n),
                "Flow IAT Min": rng.uniform(0, 50, n),
                "Fwd Header Len": rng.integers(20, 1000, n),
                "Bwd Header Len": rng.integers(0, 1000, n),
                "SYN Flag Cnt": rng.integers(0, 4, n),
                "ACK Flag Cnt": rng.integers(0, 10, n),
                "FIN Flag Cnt": rng.integers(0, 2, n),
                "RST Flag Cnt": rng.integers(0, 2, n),
                "PSH Flag Cnt": rng.integers(0, 5, n),
                "URG Flag Cnt": rng.integers(0, 1, n),
                "Init Fwd Win Byts": rng.choice([-1, 8192, 65535], n),
                "Init Bwd Win Byts": rng.choice([-1, 8192, 65535], n),
                "Fwd Seg Size Min": rng.choice([20, 32], n),
                "Subflow Fwd Pkts": rng.integers(1, 50, n),
                "Subflow Bwd Pkts": rng.integers(0, 50, n),
                "Down/Up Ratio": rng.uniform(0, 4, n),
                "Active Mean": rng.uniform(0, 1e5, n),
                "Idle Mean": rng.uniform(0, 5e5, n),
                "Label": [labels[i % len(labels)] for i in range(n)],
            }
        )
    return pd.DataFrame(
        {
            "Timestamp": base_ts.strftime("%Y-%m-%d %H:%M:%S.%f"),
            "Source IP": [f"10.0.0.{(i % 5) + 1}" for i in range(n)],
            "Destination IP": [f"192.168.1.{(i % 3) + 1}" for i in range(n)],
            "Source Port": rng.integers(1024, 65535, n),
            "Flow Duration": rng.uniform(100, 5e6, n),
            "Protocol": rng.choice([6, 17], n),
            "Destination Port": rng.choice([80, 443, 53, 22, 123], n),
            "Total Fwd Packets": rng.integers(1, 50, n),
            "Total Backward Packets": rng.integers(0, 50, n),
            "Total Length of Fwd Packets": rng.integers(0, 20000, n),
            "Total Length of Bwd Packets": rng.integers(0, 30000, n),
            "Fwd Packet Length Max": rng.uniform(40, 1460, n),
            "Fwd Packet Length Mean": rng.uniform(0, 600, n),
            "Fwd Packet Length Std": rng.uniform(0, 250, n),
            "Bwd Packet Length Mean": rng.uniform(0, 800, n),
            "Bwd Packet Length Std": rng.uniform(0, 300, n),
            "Max Packet Length": rng.uniform(40, 1500, n),
            "Min Packet Length": rng.uniform(0, 60, n),
            "Packet Length Std": rng.uniform(0, 400, n),
            "Packet Length Variance": rng.uniform(0, 50000, n),
            "Flow Bytes/s": rng.uniform(10, 1e7, n),
            "Flow Packets/s": rng.uniform(1, 1e5, n),
            "Flow IAT Mean": rng.uniform(10, 50000, n),
            "Flow IAT Std": rng.uniform(0, 20000, n),
            "Flow IAT Max": rng.uniform(100, 90000, n),
            "Flow IAT Min": rng.uniform(0, 50, n),
            "Fwd Header Length": rng.integers(20, 1000, n),
            "Bwd Header Length": rng.integers(0, 1000, n),
            "SYN Flag Count": rng.integers(0, 4, n),
            "ACK Flag Count": rng.integers(0, 10, n),
            "FIN Flag Count": rng.integers(0, 2, n),
            "RST Flag Count": rng.integers(0, 2, n),
            "PSH Flag Count": rng.integers(0, 5, n),
            "URG Flag Count": rng.integers(0, 1, n),
            "Init_Win_bytes_forward": rng.choice([-1, 8192, 65535], n),
            "Init_Win_bytes_backward": rng.choice([-1, 8192, 65535], n),
            "min_seg_size_forward": rng.choice([20, 32], n),
            "Subflow Fwd Packets": rng.integers(1, 50, n),
            "Subflow Bwd Packets": rng.integers(0, 50, n),
            "Down/Up Ratio": rng.uniform(0, 4, n),
            "Active Mean": rng.uniform(0, 1e5, n),
            "Idle Mean": rng.uniform(0, 5e5, n),
            "Label": [labels[i % len(labels)] for i in range(n)],
        }
    )


def test_all_adapters_76dim_zero_collision_and_fusion(tmp_path: Path) -> None:
    """验证 4 套数据集 76 维零碰撞映射、原生 NaN 语义、时间窗上下文与紧凑缓存往返。"""
    unsw_dir = tmp_path / "unsw"
    unsw_dir.mkdir()
    _make_mock_unsw_csv(unsw_dir / "UNSW_NB15_training-set.csv", n=120)
    _make_mock_unsw_csv(unsw_dir / "UNSW_NB15_testing-set.csv", n=60)

    ddos_dir = tmp_path / "ddos"
    ddos_dir.mkdir()
    df_ddos_tr = _make_mock_cic_df(["BENIGN", "DrDoS_DNS", "DrDoS_NTP", "Syn", "WebDDoS"], n=100)
    df_ddos_te = _make_mock_cic_df(["BENIGN", "UDP", "Portmap", "Syn"], n=60)
    with zipfile.ZipFile(ddos_dir / "CSV-01-12.zip", "w") as zf:
        zf.writestr("01-12/DrDoS_DNS.csv", df_ddos_tr.to_csv(index=False))
    with zipfile.ZipFile(ddos_dir / "CSV-03-11.zip", "w") as zf:
        zf.writestr("03-11/UDP.csv", df_ddos_te.to_csv(index=False))

    ids18_dir = tmp_path / "ids18"
    ids18_dir.mkdir()
    df_18 = _make_mock_cic_df(
        ["Benign", "SQL Injection", "SSH-Bruteforce", "Bot", "Infilteration", "DDOS attack-HOIC"],
        n=120,
        ids2018_style=True,
    )
    csv_text_18 = df_18.to_csv(index=False)
    header_line = csv_text_18.splitlines()[0]
    csv_text_18 = csv_text_18 + header_line + "\n"
    with zipfile.ZipFile(ids18_dir / "archive.zip", "w") as zf:
        zf.writestr("02-22-2018.csv", csv_text_18)

    ids17_dir = tmp_path / "ids17"
    ids17_dir.mkdir()
    _make_mock_cic_df(
        ["BENIGN", "Web Attack - SQL Injection", "SSH-Patator", "Bot", "PortScan"], n=100
    ).to_parquet(ids17_dir / "sample.parquet", index=False)

    b_unsw = UnswNb15Adapter().load(unsw_dir, mode="canonical")
    b_unsw_native = UnswNb15Adapter().load(unsw_dir, mode="native")
    b_ddos = CicDdos2019Adapter().load(ddos_dir, mode="canonical")
    b_ids18 = CicIds2018Adapter().load(ids18_dir, mode="canonical")
    b_ids17 = CicIds2017Adapter().load(ids17_dir, mode="canonical")

    assert b_unsw.num_features == CANONICAL_FEATURE_DIM == 76
    assert b_unsw_native.num_features > 25
    assert b_ddos.num_features == CANONICAL_FEATURE_DIM
    assert b_ids18.num_features == CANONICAL_FEATURE_DIM
    assert b_ids17.num_features == CANONICAL_FEATURE_DIM

    # 关键零碰撞校验：UNSW 的 src_port_norm(4)/dst_port_norm(5) 应为 NaN，src_ttl(59)/ct_state_ttl(68) 应非 NaN
    idx_src_port = CANONICAL_FEATURES.index("src_port_norm")
    idx_dst_port = CANONICAL_FEATURES.index("dst_port_norm")
    idx_src_ttl = CANONICAL_FEATURES.index("src_ttl")
    idx_ct_state_ttl = CANONICAL_FEATURES.index("ct_state_ttl")
    idx_pkt_len_std = CANONICAL_FEATURES.index("pkt_len_std")
    idx_win2s_dst = CANONICAL_FEATURES.index("win2s_dst_conn_cnt")
    idx_fanout = CANONICAL_FEATURES.index("win10s_inductive_host_fanout")

    assert np.all(np.isnan(b_unsw.x_train[:, idx_src_port]))
    assert np.all(np.isnan(b_unsw.x_train[:, idx_dst_port]))
    assert np.all(np.isfinite(b_unsw.x_train[:, idx_src_ttl]))
    assert np.all(np.isfinite(b_unsw.x_train[:, idx_ct_state_ttl]))

    # 关键零碰撞校验：CIC-IDS-2018 缺 src_port/src_ttl 应为 NaN，pkt_len_std 与 2s 并发密度应非 NaN
    assert np.all(np.isnan(b_ids18.x_train[:, idx_src_port]))
    assert np.all(np.isnan(b_ids18.x_train[:, idx_src_ttl]))
    assert np.all(np.isfinite(b_ids18.x_train[:, idx_pkt_len_std]))
    assert np.all(np.isfinite(b_ids18.x_train[:, idx_win2s_dst]))

    # CIC-DDoS2019 含 IP 与 Timestamp，应计算出真实的 10s 归纳主机扇出
    assert np.all(np.isfinite(b_ddos.x_train[:, idx_fanout]))

    ids18_classes = set(b_ids18.y_train.tolist()) | set(b_ids18.y_test.tolist())
    assert CLASS_TO_ID["WebAttack"] in ids18_classes
    assert CLASS_TO_ID["BruteForce"] in ids18_classes
    assert CLASS_TO_ID["Exploits"] in ids18_classes
    assert CLASS_TO_ID["Malware_Bot"] in ids18_classes

    # 验证紧凑 NPZ 压缩缓存往返（含原生 NaN）完全一致
    npz_path = save_processed_bundle_npz(b_ids18, tmp_path / "ids18.npz")
    reloaded = load_processed_bundle_npz(npz_path)
    assert np.allclose(b_ids18.x_train, reloaded.x_train, equal_nan=True)
    assert np.array_equal(b_ids18.y_test, reloaded.y_test)

    combined = combine_canonical_bundles([b_unsw, b_ddos, b_ids18])
    assert combined.num_features == CANONICAL_FEATURE_DIM
    assert not np.any(np.isinf(combined.x_train))


def test_offline_temporal_context_is_strictly_causal_and_chronological_split() -> None:
    """验证离线 2s/10s 上下文严格因果（绝不使用未来流）以及带 Embargo 的按时间顺序切分无重叠。"""
    from nids.datasets.cicddos2019 import _compute_temporal_context
    from nids.datasets.cicids2018 import chronological_purged_split

    # 构造同一秒内到达的 5 条发往同一目标的流，第 0 条绝不能看到第 1~4 条未来流！
    df_seq = pd.DataFrame(
        {
            "Timestamp": [
                "2018-12-01 10:00:00.100000",
                "2018-12-01 10:00:00.400000",
                "2018-12-01 10:00:00.800000",
                "2018-12-01 10:00:01.200000",
                "2018-12-01 10:00:03.500000",  # 超过 2s，前 4 条全部过期
            ],
            "Source IP": ["10.0.0.1"] * 5,
            "Destination IP": ["192.168.1.10"] * 5,
            "Destination Port": [80, 81, 82, 83, 84],
            "SYN Flag Count": [1, 1, 1, 1, 0],
            "ACK Flag Count": [0, 0, 0, 0, 1],
            "RST Flag Count": [0, 0, 0, 0, 0],
        }
    )
    ctx = _compute_temporal_context(df_seq)
    # 严格因果计数应依次为 1, 2, 3, 4, 1（若使用固定桶或非因果，第 0 条会看到未来而 > 1！）
    assert np.allclose(ctx["win2s_dst_conn_cnt"], [1.0, 2.0, 3.0, 4.0, 1.0])
    assert np.allclose(ctx["win2s_dst_syn_err_rate"], [1.0, 1.0, 1.0, 1.0, 0.0])

    # 验证 chronological_purged_split 满足测试集时间戳严格晚于训练集且遵守 10s 隔离带
    n = 100
    ts = np.arange(n, dtype=np.float64) * 2.0  # 0..198 秒
    x = np.arange(n, dtype=np.float32).reshape(-1, 1)
    y = np.zeros(n, dtype=np.int64)
    mem = np.zeros(n, dtype=np.int32)
    x_tr, x_te, _, _ = chronological_purged_split(x, y, ts, mem, test_ratio=0.25, embargo_sec=10.0)
    max_tr_ts = float(np.max(x_tr)) * 2.0
    min_te_ts = float(np.min(x_te)) * 2.0
    assert min_te_ts > max_tr_ts + 10.0


def test_cic_zip_cross_chunk_temporal_carry_over(tmp_path: Path) -> None:
    """验证流式读取 CIC Zip 时跨 chunk 传递 10s 尾部上下文，避免 chunk 边界窗口被重置为 1。"""
    import zipfile

    from nids.datasets.cicddos2019 import map_cicddos_label, stream_sample_cic_zip_to_canonical

    df = _make_mock_cic_df(labels=["Benign"], n=6, ids2018_style=False)
    df["Timestamp"] = [
        "2018-12-01 10:00:00.000000",
        "2018-12-01 10:00:00.200000",
        "2018-12-01 10:00:00.400000",
        "2018-12-01 10:00:00.600000",
        "2018-12-01 10:00:00.800000",
        "2018-12-01 10:00:01.000000",
    ]
    df["Source IP"] = "10.0.0.1"
    df["Destination IP"] = "192.168.1.99"

    zip_path = tmp_path / "mini_cic.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("day1.csv", df.to_csv(index=False))

    # 强制每块 3 行（拆成 2 个 chunk），无抽样上限
    x_all, _, _ = stream_sample_cic_zip_to_canonical(
        zip_path,
        label_mapper=map_cicddos_label,
        per_raw_label_cap=None,
        per_member_benign_cap=None,
        chunksize=3,
        seed=42,
    )
    idx_win2s = CANONICAL_FEATURES.index("win2s_dst_conn_cnt")
    # 若未跨 chunk 传递尾部，第 4 条（chunk 2 首行）会错误重置为 1.0；跨 chunk 后应连续递增 1..6
    assert np.allclose(x_all[:, idx_win2s], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_npz_provenance_roundtrip_strict_cache_restore_and_no_dir_inference(
    tmp_path: Path,
) -> None:
    """验证 NPZ 缓存严格溯源：禁止从当前目录推断来源、完整恢复 DDoS/IDS2018 配额参数、拒绝旧缓存。"""
    from nids.config import NidsConfig
    from nids.datasets.base import DatasetBundle
    from nids.evaluation.benchmark import (
        CACHE_PROVENANCE_SCHEMA_VERSION,
        build_causal_dataset_bundles,
        run_full_benchmark_suite,
    )

    def _dummy_bundle(name: str, prov: dict[str, object]) -> DatasetBundle:
        rng = np.random.default_rng(1)
        x_tr = rng.normal(size=(24, CANONICAL_FEATURE_DIM)).astype(np.float32)
        y_tr = np.array([0, 1] * 12, dtype=np.int64)
        x_te = rng.normal(size=(8, CANONICAL_FEATURE_DIM)).astype(np.float32)
        y_te = np.array([0, 1] * 4, dtype=np.int64)
        return DatasetBundle(
            x_train=x_tr,
            y_train=y_tr,
            x_test=x_te,
            y_test=y_te,
            feature_names=list(CANONICAL_FEATURES),
            dataset_name=name,
            provenance=prov,
        )

    def _valid_unsw_prov(seed_val: int = 7) -> dict[str, object]:
        return {
            "schema_version": CACHE_PROVENANCE_SCHEMA_VERSION,
            "mode": "official_full_split",
            "seed": seed_val,
            "source_archives": [
                {"name": "UNSW_NB15_training-set.csv", "size_bytes": 100, "sha256_16": "a" * 16},
                {"name": "UNSW_NB15_testing-set.csv", "size_bytes": 50, "sha256_16": "b" * 16},
            ],
            "train_rows": 24,
            "test_rows": 8,
        }

    def _valid_ddos_prov(
        cap_tr: int = 1, cap_te: int = 2, chunks: int = 1, seed_val: int = 7
    ) -> dict[str, object]:
        return {
            "schema_version": CACHE_PROVENANCE_SCHEMA_VERSION,
            "mode": "sample",
            "seed": seed_val,
            "zips_scanned": ["CSV-01-12.zip", "CSV-03-11.zip"],
            "source_archives": [
                {"name": "CSV-01-12.zip", "size_bytes": 200, "sha256_16": "c" * 16},
                {"name": "CSV-03-11.zip", "size_bytes": 180, "sha256_16": "d" * 16},
            ],
            "per_raw_label_cap_train": cap_tr,
            "per_raw_label_cap_test": cap_te,
            "max_chunks_per_member": chunks,
            "train_rows": 24,
            "test_rows": 8,
        }

    def _valid_ids18_prov(cap: int = 500, seed_val: int = 7) -> dict[str, object]:
        return {
            "schema_version": CACHE_PROVENANCE_SCHEMA_VERSION,
            "mode": "sample",
            "seed": seed_val,
            "zips_scanned": ["archive.zip"],
            "source_archives": [
                {"name": "archive.zip", "size_bytes": 300, "sha256_16": "e" * 16},
            ],
            "per_raw_label_cap": cap,
            "train_rows": 24,
            "test_rows": 8,
        }

    # 1. 构造带自定义配额 (seed=7, cap=1/2/1, ids18_cap=500) 的缓存：
    #    1a) 传入不匹配的默认参数 (seed=42, 16000/22857/12) 默认必须报错，绝不静默忽略调用方请求
    cache_dir = tmp_path / "npz_cache"
    save_processed_bundle_npz(
        _dummy_bundle("unsw_nb15_canonical", _valid_unsw_prov(seed_val=7)),
        cache_dir / "unsw_nb15_causal.npz",
    )
    save_processed_bundle_npz(
        _dummy_bundle("cicddos2019_canonical", _valid_ddos_prov(cap_tr=1, cap_te=2, chunks=1, seed_val=7)),
        cache_dir / "cicddos2019_sample.npz",
    )
    save_processed_bundle_npz(
        _dummy_bundle("cicids2018_canonical", _valid_ids18_prov(cap=500, seed_val=7)),
        cache_dir / "cicids2018_sample.npz",
    )

    empty_data = tmp_path / "empty_raw"
    empty_data.mkdir()
    with pytest.raises(ValueError, match="缓存抽样参数不匹配"):
        build_causal_dataset_bundles(
            data_root=empty_data,
            cache_dir=cache_dir,
            seed=42,
            sampling_mode="sample",
            ddos_max_chunks=12,
        )

    #    1b) 传入匹配参数时正常命中，标注 schema_validated_npz_cache 并记录 requested_params 与 cached_params
    _, sampling_meta = build_causal_dataset_bundles(
        data_root=empty_data,
        cache_dir=cache_dir,
        seed=7,
        sampling_mode="sample",
        ddos_max_chunks=1,
        ddos_cap_train=1,
        ddos_cap_test=2,
        ids18_cap=500,
    )
    assert sampling_meta["cicddos2019"]["zips_scanned"] == ["CSV-01-12.zip", "CSV-03-11.zip"]
    assert sampling_meta["cicddos2019"]["per_raw_label_cap_train"] == 1
    assert sampling_meta["cicddos2019"]["per_raw_label_cap_test"] == 2
    assert sampling_meta["cicddos2019"]["max_chunks_per_member"] == 1
    assert sampling_meta["cicddos2019"]["seed"] == 7
    assert sampling_meta["cicddos2019"]["provenance_source"] == "schema_validated_npz_cache"
    assert sampling_meta["cicddos2019"]["raw_archives_rehashed"] is False
    assert sampling_meta["cicddos2019"]["requested_params"] == sampling_meta["cicddos2019"]["cached_params"]
    assert sampling_meta["cicids2018"]["zips_scanned"] == ["archive.zip"]
    assert sampling_meta["cicids2018"]["per_raw_label_cap"] == 500
    assert sampling_meta["cicids2018"]["train_rows"] == 24

    # 2. 即使原始目录存在任意 archive.zip，无 provenance 的旧缓存也必须报错失效，严禁从目录推断来源
    decoy_raw = tmp_path / "decoy_raw"
    (decoy_raw / "CIC-IDS-2018").mkdir(parents=True)
    with zipfile.ZipFile(decoy_raw / "CIC-IDS-2018" / "archive.zip", "w") as zf:
        zf.writestr("decoy.csv", "a,b\n1,2\n")

    legacy_cache = tmp_path / "legacy_cache"
    save_processed_bundle_npz(
        _dummy_bundle("unsw_nb15_canonical", _valid_unsw_prov(seed_val=42)),
        legacy_cache / "unsw_nb15_causal.npz",
    )
    save_processed_bundle_npz(
        _dummy_bundle(
            "cicddos2019_canonical",
            _valid_ddos_prov(cap_tr=16000, cap_te=22857, chunks=12, seed_val=42),
        ),
        legacy_cache / "cicddos2019_sample.npz",
    )
    save_processed_bundle_npz(
        _dummy_bundle("cicids2018_canonical", {}),
        legacy_cache / "cicids2018_sample.npz",
    )
    with pytest.raises(ValueError, match="缺少 provenance|禁止从当前目录推断"):
        run_full_benchmark_suite(
            data_dir=decoy_raw,
            cfg=NidsConfig(),
            output_json=tmp_path / "out.json",
            checkpoints_root=tmp_path / "ckpts",
            cache_dir=legacy_cache,
            run_v1_baseline=False,
            sampling_mode="sample",
        )

    # 2b. CLI `nids benchmark` 遇到旧缓存 ValueError 应返回稳定退出码 2 并输出重建指引（无未捕获堆栈）
    from typer.testing import CliRunner

    from nids.cli import app as cli_app

    cli_res = CliRunner().invoke(
        cli_app,
        [
            "benchmark",
            "--data-dir",
            str(decoy_raw),
            "--cache-dir",
            str(legacy_cache),
            "--checkpoints-root",
            str(tmp_path / "ckpts"),
            "--output-json",
            str(tmp_path / "out.json"),
            "--skip-v1",
        ],
    )
    assert cli_res.exit_code == 2
    assert "BENCHMARK ERROR" in cli_res.output
    assert "HINT" in cli_res.output

    # 3. DDoS 缓存缺失 zips_scanned 时同样必须显式报错拦截（不能只校验 CIC-IDS2018）
    bad_ddos_cache = tmp_path / "bad_ddos_cache"
    save_processed_bundle_npz(
        _dummy_bundle("unsw_nb15_canonical", _valid_unsw_prov(seed_val=42)),
        bad_ddos_cache / "unsw_nb15_causal.npz",
    )
    bad_ddos_prov = _valid_ddos_prov(cap_tr=16000, cap_te=22857, chunks=12, seed_val=42)
    bad_ddos_prov["zips_scanned"] = []
    save_processed_bundle_npz(
        _dummy_bundle("cicddos2019_canonical", bad_ddos_prov),
        bad_ddos_cache / "cicddos2019_sample.npz",
    )
    save_processed_bundle_npz(
        _dummy_bundle("cicids2018_canonical", _valid_ids18_prov(cap=20000, seed_val=42)),
        bad_ddos_cache / "cicids2018_sample.npz",
    )
    with pytest.raises(ValueError, match="zips_scanned"):
        build_causal_dataset_bundles(
            data_root=decoy_raw,
            cache_dir=bad_ddos_cache,
            seed=42,
            sampling_mode="sample",
        )

    # 4. _detect_git_short_sha 仅读取 NIDS 自身源码仓库，切到外部无关目录不会误读其他仓库
    from nids.evaluation.benchmark import _detect_git_short_sha

    sha_in_repo = _detect_git_short_sha()
    orig_cwd = Path.cwd()
    try:
        import os

        os.chdir(tmp_path)
        assert _detect_git_short_sha() == sha_in_repo

        # 5. UNSW live-scan 即使工作目录存在 data/processed/unsw_nb15_canonical.npz 也禁止静默回退
        cwd_cache_dir = tmp_path / "data" / "processed"
        cwd_cache_dir.mkdir(parents=True, exist_ok=True)
        save_processed_bundle_npz(
            _dummy_bundle("unsw_nb15_canonical", _valid_unsw_prov(seed_val=42)),
            cwd_cache_dir / "unsw_nb15_canonical.npz",
        )
        with pytest.raises(FileNotFoundError, match="禁止静默回退"):
            build_causal_dataset_bundles(
                data_root=empty_data,
                cache_dir=None,
                seed=42,
                sampling_mode="sample",
            )
    finally:
        os.chdir(orig_cwd)


@pytest.mark.parametrize(
    ("dataset_name", "adapter_cls"),
    [
        ("unsw_nb15", UnswNb15Adapter),
        ("cicddos2019", CicDdos2019Adapter),
        ("cicids2018", CicIds2018Adapter),
        ("cicids2017", CicIds2017Adapter),
    ],
)
def test_all_datasets_support_npz_input_via_adapter_and_cli(
    tmp_path: Path,
    dataset_name: str,
    adapter_cls: type,
) -> None:
    """参数化验证全部 4 个数据集适配器及 CLI `_load_or_cache` 均支持直接传入 `.npz` 缓存路径。"""
    from nids.cli import _load_or_cache
    from nids.datasets.base import DatasetBundle

    rng = np.random.default_rng(13)
    bundle = DatasetBundle(
        x_train=rng.normal(size=(20, CANONICAL_FEATURE_DIM)).astype(np.float32),
        y_train=np.array([0, 1] * 10, dtype=np.int64),
        x_test=rng.normal(size=(8, CANONICAL_FEATURE_DIM)).astype(np.float32),
        y_test=np.array([0, 1] * 4, dtype=np.int64),
        feature_names=list(CANONICAL_FEATURES),
        dataset_name=f"{dataset_name}_canonical",
    )
    npz_path = save_processed_bundle_npz(bundle, tmp_path / f"{dataset_name}.npz")

    loaded_adapter = adapter_cls().load(data_dir=npz_path, mode="canonical")
    assert loaded_adapter.num_features == CANONICAL_FEATURE_DIM
    assert np.allclose(loaded_adapter.x_train, bundle.x_train, equal_nan=True)

    loaded_cli = _load_or_cache(dataset_name, "canonical", str(npz_path), max_samples=None, seed=42)
    assert loaded_cli.num_features == CANONICAL_FEATURE_DIM
    assert np.array_equal(loaded_cli.y_test, bundle.y_test)

    # 传入不存在的 .npz 路径应抛出明确 FileNotFoundError
    with pytest.raises(FileNotFoundError):
        _load_or_cache(dataset_name, "canonical", str(tmp_path / "missing.npz"), max_samples=None, seed=42)

    # 通过实际 CLI 入口 `nids train --dataset <name> --data-dir <npz>` 验证参数透传无报错
    from typer.testing import CliRunner

    import nids.cli as nids_cli

    captured: dict[str, object] = {}

    class _StubReport:
        accuracy = 0.9
        macro_f1 = 0.8
        weighted_f1 = 0.85
        binary_detection_rate = 0.9
        binary_false_positive_rate = 0.05
        binary_roc_auc = 0.95
        binary_pr_auc = 0.96
        throughput_flows_per_sec = 1000.0

    class _StubArtifacts:
        eval_report = _StubReport()
        eval_report_early_exit = None
        train_seconds = 0.01

    class _StubTrainer:
        def __init__(self, _cfg: object) -> None:
            pass

        def fit_and_evaluate(self, b: DatasetBundle, **_kwargs: object) -> _StubArtifacts:
            captured["bundle"] = b
            return _StubArtifacts()

    orig_trainer = nids_cli.DeepDfcCascadeTrainer
    nids_cli.DeepDfcCascadeTrainer = _StubTrainer  # type: ignore[assignment,misc]
    try:
        res = CliRunner().invoke(
            nids_cli.app,
            [
                "train",
                "--dataset",
                dataset_name,
                "--data-dir",
                str(npz_path),
                "--save-dir",
                str(tmp_path / f"ckpt_{dataset_name}"),
            ],
        )
        assert res.exit_code == 0, res.output
        assert isinstance(captured.get("bundle"), DatasetBundle)
    finally:
        nids_cli.DeepDfcCascadeTrainer = orig_trainer



