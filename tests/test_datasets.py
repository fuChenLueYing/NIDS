"""UNSW-NB15 / CIC-DDoS2019 / CIC-IDS-2018 / CIC-IDS2017 多数据集适配器与流式 Zip 抽取测试。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from nids.datasets import (
    CicDdos2019Adapter,
    CicIds2017Adapter,
    CicIds2018Adapter,
    UnswNb15Adapter,
    combine_canonical_bundles,
    load_processed_bundle_npz,
    save_processed_bundle_npz,
)
from nids.features import CANONICAL_FEATURE_DIM, CLASS_TO_ID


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
    if ids2018_style:
        return pd.DataFrame(
            {
                "Dst Port": rng.choice([80, 443, 53, 22, 123], n),
                "Protocol": rng.choice([6, 17], n),
                "Flow Duration": rng.uniform(100, 5e6, n),
                "Tot Fwd Pkts": rng.integers(1, 50, n),
                "Tot Bwd Pkts": rng.integers(0, 50, n),
                "TotLen Fwd Pkts": rng.integers(0, 20000, n),
                "TotLen Bwd Pkts": rng.integers(0, 30000, n),
                "Fwd Pkt Len Mean": rng.uniform(0, 600, n),
                "Bwd Pkt Len Mean": rng.uniform(0, 800, n),
                "Flow Byts/s": rng.uniform(10, 1e7, n),
                "Flow Pkts/s": rng.uniform(1, 1e5, n),
                "Flow IAT Mean": rng.uniform(10, 50000, n),
                "Flow IAT Std": rng.uniform(0, 20000, n),
                "Fwd Header Len": rng.integers(20, 1000, n),
                "Bwd Header Len": rng.integers(0, 1000, n),
                "SYN Flag Cnt": rng.integers(0, 4, n),
                "ACK Flag Cnt": rng.integers(0, 10, n),
                "FIN Flag Cnt": rng.integers(0, 2, n),
                "RST Flag Cnt": rng.integers(0, 2, n),
                "PSH Flag Cnt": rng.integers(0, 5, n),
                "URG Flag Cnt": rng.integers(0, 1, n),
                "Pkt Len Var": rng.uniform(0, 50000, n),
                "Subflow Fwd Pkts": rng.integers(1, 50, n),
                "Subflow Bwd Pkts": rng.integers(0, 50, n),
                "Down/Up Ratio": rng.uniform(0, 4, n),
                "Active Mean": rng.uniform(0, 1e5, n),
                "Label": [labels[i % len(labels)] for i in range(n)],
            }
        )
    return pd.DataFrame(
        {
            "Flow Duration": rng.uniform(100, 5e6, n),
            "Protocol": rng.choice([6, 17], n),
            "Destination Port": rng.choice([80, 443, 53, 22, 123], n),
            "Total Fwd Packets": rng.integers(1, 50, n),
            "Total Backward Packets": rng.integers(0, 50, n),
            "Total Length of Fwd Packets": rng.integers(0, 20000, n),
            "Total Length of Bwd Packets": rng.integers(0, 30000, n),
            "Fwd Packet Length Mean": rng.uniform(0, 600, n),
            "Bwd Packet Length Mean": rng.uniform(0, 800, n),
            "Flow Bytes/s": rng.uniform(10, 1e7, n),
            "Flow Packets/s": rng.uniform(1, 1e5, n),
            "Flow IAT Mean": rng.uniform(10, 50000, n),
            "Flow IAT Std": rng.uniform(0, 20000, n),
            "Fwd Header Length": rng.integers(20, 1000, n),
            "Bwd Header Length": rng.integers(0, 1000, n),
            "SYN Flag Count": rng.integers(0, 4, n),
            "ACK Flag Count": rng.integers(0, 10, n),
            "FIN Flag Count": rng.integers(0, 2, n),
            "RST Flag Count": rng.integers(0, 2, n),
            "PSH Flag Count": rng.integers(0, 5, n),
            "URG Flag Count": rng.integers(0, 1, n),
            "Packet Length Variance": rng.uniform(0, 50000, n),
            "Subflow Fwd Packets": rng.integers(1, 50, n),
            "Subflow Bwd Packets": rng.integers(0, 50, n),
            "Down/Up Ratio": rng.uniform(0, 4, n),
            "Active Mean": rng.uniform(0, 1e5, n),
            "Label": [labels[i % len(labels)] for i in range(n)],
        }
    )


def test_all_adapters_streaming_zip_and_fusion(tmp_path: Path) -> None:
    """验证 UNSW-NB15、CIC-DDoS2019(双日 Zip)、CIC-IDS-2018(流式 Zip+重复表头清洗)、CIC-IDS2017 全适配器。"""
    unsw_dir = tmp_path / "unsw"
    unsw_dir.mkdir()
    _make_mock_unsw_csv(unsw_dir / "UNSW_NB15_training-set.csv", n=120)
    _make_mock_unsw_csv(unsw_dir / "UNSW_NB15_testing-set.csv", n=60)

    # 模拟 CIC-DDoS2019 官方双日 Zip 归档
    ddos_dir = tmp_path / "ddos"
    ddos_dir.mkdir()
    df_ddos_tr = _make_mock_cic_df(["BENIGN", "DrDoS_DNS", "DrDoS_NTP", "Syn", "WebDDoS"], n=100)
    df_ddos_te = _make_mock_cic_df(["BENIGN", "UDP", "Portmap", "Syn"], n=60)
    with zipfile.ZipFile(ddos_dir / "CSV-01-12.zip", "w") as zf:
        zf.writestr("01-12/DrDoS_DNS.csv", df_ddos_tr.to_csv(index=False))
    with zipfile.ZipFile(ddos_dir / "CSV-03-11.zip", "w") as zf:
        zf.writestr("03-11/UDP.csv", df_ddos_te.to_csv(index=False))

    # 模拟 CIC-IDS-2018 archive.zip（包含正文中嵌入的重复表头行 Label == 'Label'）
    ids18_dir = tmp_path / "ids18"
    ids18_dir.mkdir()
    df_18 = _make_mock_cic_df(
        ["Benign", "SQL Injection", "SSH-Bruteforce", "Bot", "Infilteration", "DDOS attack-HOIC"],
        n=120,
        ids2018_style=True,
    )
    csv_text_18 = df_18.to_csv(index=False)
    header_line = csv_text_18.splitlines()[0]
    csv_text_18 = csv_text_18 + header_line + "\n"  # 注入一行脏表头验证自动过滤
    with zipfile.ZipFile(ids18_dir / "archive.zip", "w") as zf:
        zf.writestr("02-22-2018.csv", csv_text_18)

    # 模拟 CIC-IDS2017 Parquet
    ids17_dir = tmp_path / "ids17"
    ids17_dir.mkdir()
    _make_mock_cic_df(["BENIGN", "Web Attack - SQL Injection", "SSH-Patator", "Bot", "PortScan"], n=100).to_parquet(
        ids17_dir / "sample.parquet", index=False
    )

    b_unsw = UnswNb15Adapter().load(unsw_dir, mode="canonical")
    b_unsw_native = UnswNb15Adapter().load(unsw_dir, mode="native")
    b_ddos = CicDdos2019Adapter().load(ddos_dir, mode="canonical")
    b_ids18 = CicIds2018Adapter().load(ids18_dir, mode="canonical")
    b_ids17 = CicIds2017Adapter().load(ids17_dir, mode="canonical")

    assert b_unsw.num_features == CANONICAL_FEATURE_DIM
    assert b_unsw_native.num_features > 25
    assert b_ddos.num_features == CANONICAL_FEATURE_DIM
    assert b_ids18.num_features == CANONICAL_FEATURE_DIM
    assert b_ids17.num_features == CANONICAL_FEATURE_DIM

    ids18_classes = set(b_ids18.y_train.tolist()) | set(b_ids18.y_test.tolist())
    assert CLASS_TO_ID["WebAttack"] in ids18_classes
    assert CLASS_TO_ID["BruteForce"] in ids18_classes
    assert CLASS_TO_ID["Exploits"] in ids18_classes
    assert CLASS_TO_ID["Malware_Bot"] in ids18_classes

    # 验证紧凑 NPZ 压缩缓存往返一致
    npz_path = save_processed_bundle_npz(b_ids18, tmp_path / "ids18.npz")
    reloaded = load_processed_bundle_npz(npz_path)
    assert np.allclose(b_ids18.x_train, reloaded.x_train)
    assert np.array_equal(b_ids18.y_test, reloaded.y_test)

    combined = combine_canonical_bundles([b_unsw, b_ddos, b_ids18])
    assert combined.num_features == CANONICAL_FEATURE_DIM
    assert np.all(np.isfinite(combined.x_train))
