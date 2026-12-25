"""高仿真多攻击 Zeek JSONL 与 52 维流数据生成器（用于 CI 单元测试与实时看板演示）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from nids.datasets.base import DatasetBundle
from nids.features.schema import CANONICAL_CLASSES, CANONICAL_FEATURES, CLASS_TO_ID
from nids.features.zeek_extractor import ZeekStreamExtractor


def generate_zeek_records(
    num_records: int = 1200,
    seed: int = 42,
    start_ts: float = 1766650000.0,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """生成覆盖多种现代攻击（正常/DDoS/扫描/WebAttack/暴力破解/漏洞利用/僵尸网络）的仿真 Zeek JSON 记录。"""
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    labels: list[int] = []

    profile_choices = [
        ("Benign", 0.45),
        ("DoS_DDoS", 0.16),
        ("Reconnaissance", 0.10),
        ("WebAttack", 0.08),
        ("BruteForce", 0.07),
        ("Exploits", 0.06),
        ("Malware_Bot", 0.05),
        ("Fuzzers", 0.03),
    ]
    names = [p[0] for p in profile_choices]
    probs = [p[1] for p in profile_choices]

    ts = start_ts
    for idx in range(num_records):
        cls_name = str(rng.choice(names, p=probs))
        labels.append(CLASS_TO_ID[cls_name])

        if cls_name == "Benign":
            ts += float(rng.uniform(0.05, 0.45))
            svc = str(rng.choice(["ssl", "http", "dns", "ssh"], p=[0.45, 0.25, 0.2, 0.1]))
            dport = {"ssl": 443, "http": 80, "dns": 53, "ssh": 22}[svc]
            proto = "udp" if svc == "dns" else "tcp"
            rec = {
                "ts": round(ts, 4),
                "uid": f"Cbenign{idx:06d}",
                "orig_h": f"10.0.1.{int(rng.integers(10, 80))}",
                "orig_p": int(rng.integers(49152, 65000)),
                "resp_h": f"192.168.10.{int(rng.integers(2, 20))}",
                "resp_p": dport,
                "proto": proto,
                "service": svc,
                "conn_state": "SF",
                "history": "Dd" if proto == "udp" else "ShADadFf",
                "duration": round(float(rng.uniform(0.04, 4.5)), 4),
                "orig_bytes": int(rng.integers(180, 4000)),
                "resp_bytes": int(rng.integers(400, 28000)),
                "orig_pkts": int(rng.integers(4, 30)),
                "resp_pkts": int(rng.integers(4, 35)),
                "local_orig": True,
                "local_resp": True,
                "tls_present": svc == "ssl",
                "tls_sni_entropy": round(float(rng.uniform(2.3, 3.4)), 3) if svc == "ssl" else 0.0,
                "dns_present": svc == "dns",
                "dns_query_entropy": round(float(rng.uniform(2.0, 3.1)), 3) if svc == "dns" else 0.0,
                "http_present": svc == "http",
                "http_uri_entropy": round(float(rng.uniform(1.8, 3.0)), 3) if svc == "http" else 0.0,
                "http_suspicious_uri": False,
            }
        elif cls_name == "DoS_DDoS":
            ts += float(rng.uniform(0.0005, 0.006))
            is_syn = bool(rng.random() < 0.55)
            rec = {
                "ts": round(ts, 4),
                "uid": f"Cddos{idx:06d}",
                "orig_h": f"198.51.100.{int(rng.integers(1, 250))}",
                "orig_p": int(rng.integers(1024, 65535)),
                "resp_h": "192.168.10.5",
                "resp_p": 80 if is_syn else int(rng.choice([53, 123, 389, 1900])),
                "proto": "tcp" if is_syn else "udp",
                "service": "http" if is_syn else "dns",
                "conn_state": "S0",
                "history": "S" if is_syn else "D",
                "duration": round(float(rng.uniform(0.0001, 0.005)), 5),
                "orig_bytes": 0 if is_syn else int(rng.integers(40, 120)),
                "resp_bytes": 0 if is_syn else int(rng.integers(1200, 6000)),
                "orig_pkts": int(rng.integers(1, 8)),
                "resp_pkts": 0 if is_syn else int(rng.integers(1, 4)),
                "dns_present": not is_syn,
                "dns_query_entropy": round(float(rng.uniform(1.0, 2.2)), 3) if not is_syn else 0.0,
            }
        elif cls_name == "Reconnaissance":
            ts += float(rng.uniform(0.002, 0.02))
            rec = {
                "ts": round(ts, 4),
                "uid": f"Cscan{idx:06d}",
                "orig_h": "203.0.113.77",
                "orig_p": int(rng.integers(40000, 60000)),
                "resp_h": f"192.168.10.{int(rng.integers(2, 20))}",
                "resp_p": int(rng.integers(1, 10000)),
                "proto": "tcp",
                "service": "unknown",
                "conn_state": str(rng.choice(["S0", "REJ"])),
                "history": "Sr",
                "duration": round(float(rng.uniform(0.0002, 0.01)), 5),
                "orig_bytes": 0,
                "resp_bytes": 0,
                "orig_pkts": 1,
                "resp_pkts": int(rng.choice([0, 1])),
            }
        elif cls_name == "WebAttack":
            ts += float(rng.uniform(0.02, 0.15))
            rec = {
                "ts": round(ts, 4),
                "uid": f"Cweb{idx:06d}",
                "orig_h": "203.0.113.99",
                "orig_p": int(rng.integers(35000, 60000)),
                "resp_h": "192.168.10.8",
                "resp_p": 80,
                "proto": "tcp",
                "service": "http",
                "conn_state": "SF",
                "history": "ShADadFf",
                "duration": round(float(rng.uniform(0.05, 0.8)), 4),
                "orig_bytes": int(rng.integers(900, 5000)),
                "resp_bytes": int(rng.integers(200, 2000)),
                "orig_pkts": int(rng.integers(6, 20)),
                "resp_pkts": int(rng.integers(4, 15)),
                "http_present": True,
                "http_uri_entropy": round(float(rng.uniform(4.2, 5.6)), 3),
                "http_suspicious_uri": True,
            }
        elif cls_name == "BruteForce":
            ts += float(rng.uniform(0.01, 0.06))
            rec = {
                "ts": round(ts, 4),
                "uid": f"Cbrute{idx:06d}",
                "orig_h": "198.51.100.42",
                "orig_p": int(rng.integers(42000, 62000)),
                "resp_h": "192.168.10.3",
                "resp_p": 22,
                "proto": "tcp",
                "service": "ssh",
                "conn_state": "RSTO",
                "history": "ShADaR",
                "duration": round(float(rng.uniform(0.2, 1.5)), 4),
                "orig_bytes": int(rng.integers(1400, 3200)),
                "resp_bytes": int(rng.integers(1800, 3600)),
                "orig_pkts": int(rng.integers(12, 24)),
                "resp_pkts": int(rng.integers(12, 24)),
            }
        elif cls_name == "Exploits":
            ts += float(rng.uniform(0.05, 0.25))
            rec = {
                "ts": round(ts, 4),
                "uid": f"Cexp{idx:06d}",
                "orig_h": "203.0.113.150",
                "orig_p": int(rng.integers(30000, 55000)),
                "resp_h": "192.168.10.12",
                "resp_p": 445,
                "proto": "tcp",
                "service": "smb",
                "conn_state": "RSTR",
                "history": "ShADdRr",
                "duration": round(float(rng.uniform(0.08, 1.2)), 4),
                "orig_bytes": int(rng.integers(8000, 45000)),
                "resp_bytes": int(rng.integers(120, 900)),
                "orig_pkts": int(rng.integers(20, 80)),
                "resp_pkts": int(rng.integers(3, 12)),
                "missed_bytes": int(rng.integers(256, 4096)),
            }
        elif cls_name == "Malware_Bot":
            ts += float(rng.uniform(0.1, 0.4))
            rec = {
                "ts": round(ts, 4),
                "uid": f"Cbot{idx:06d}",
                "orig_h": "10.0.1.66",
                "orig_p": int(rng.integers(50000, 64000)),
                "resp_h": "198.51.100.201",
                "resp_p": 8443,
                "proto": "tcp",
                "service": "ssl",
                "conn_state": "SF",
                "history": "ShADadFf",
                "duration": round(float(rng.uniform(15.0, 120.0)), 4),
                "orig_bytes": int(rng.integers(600, 1800)),
                "resp_bytes": int(rng.integers(400, 1500)),
                "orig_pkts": int(rng.integers(15, 40)),
                "resp_pkts": int(rng.integers(15, 40)),
                "local_orig": True,
                "local_resp": False,
                "tls_present": True,
                "tls_sni_entropy": round(float(rng.uniform(4.4, 5.5)), 3),
            }
        else:  # Fuzzers
            ts += float(rng.uniform(0.005, 0.04))
            rec = {
                "ts": round(ts, 4),
                "uid": f"Cfuzz{idx:06d}",
                "orig_h": "203.0.113.88",
                "orig_p": int(rng.integers(20000, 65000)),
                "resp_h": "192.168.10.15",
                "resp_p": int(rng.choice([21, 25, 80, 443, 5060])),
                "proto": "tcp",
                "service": "ftp",
                "conn_state": "RSTR",
                "history": "ShADQrr",
                "duration": round(float(rng.uniform(0.01, 0.15)), 4),
                "orig_bytes": int(rng.integers(3000, 18000)),
                "resp_bytes": int(rng.integers(0, 400)),
                "orig_pkts": int(rng.integers(8, 30)),
                "resp_pkts": int(rng.integers(1, 5)),
            }

        records.append(rec)

    return records, np.asarray(labels, dtype=np.int64)


def write_sample_zeek_jsonl(path: str | Path, num_records: int = 500, seed: int = 42) -> Path:
    """将高仿真多攻击 Zeek JSONL 流量写入磁盘供离线验证与实时看板回放。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records, _ = generate_zeek_records(num_records=num_records, seed=seed)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def build_synthetic_bundle(num_records: int = 3000, seed: int = 42) -> DatasetBundle:
    """通过 ZeekStreamExtractor 构建完整的 52 维仿真训练/测试集（用于快速单元测试）。"""
    records, labels = generate_zeek_records(num_records=num_records, seed=seed)
    extractor = ZeekStreamExtractor()
    feats = np.vstack([extractor.extract_record(r)[0] for r in records]).astype(np.float32)

    x_tr, x_te, y_tr, y_te = train_test_split(
        feats, labels, test_size=0.25, random_state=seed, stratify=labels
    )
    uniq, counts = np.unique(labels, return_counts=True)
    return DatasetBundle(
        x_train=x_tr,
        y_train=y_tr,
        x_test=x_te,
        y_test=y_te,
        feature_names=list(CANONICAL_FEATURES),
        class_names=list(CANONICAL_CLASSES),
        dataset_name="synthetic_zeek",
        raw_label_counts={CANONICAL_CLASSES[int(u)]: int(c) for u, c in zip(uniq, counts, strict=True)},
    )
