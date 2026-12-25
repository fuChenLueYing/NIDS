"""CSE-CIC-IDS-2018 企业级多场景入侵检测数据集适配器。

覆盖现代全谱系网络攻击：
  - DoS / DDoS: DDOS attack-HOIC, DDOS attack-LOIC-UDP, DDoS attacks-LOIC-HTTP,
                DoS attacks-Hulk, DoS attacks-GoldenEye, DoS attacks-Slowloris, DoS attacks-SlowHTTPTest
  - BruteForce: FTP-BruteForce, SSH-Bruteforce
  - WebAttack:  Brute Force -Web, Brute Force -XSS, SQL Injection
  - Exploits:   Infiltration
  - Malware_Bot: Bot
支持从原始 `archive.zip` 零落盘流式分块提取，极大节省磁盘空间。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from nids.datasets.base import BaseDatasetAdapter, DatasetBundle
from nids.datasets.cicddos2019 import (
    _find_label_column,
    _load_cic_files,
    load_processed_bundle_npz,
    map_cicflowmeter_to_canonical,
    stream_sample_cic_zip_to_canonical,
)
from nids.features.schema import CANONICAL_CLASSES, CANONICAL_FEATURES, CLASS_TO_ID


def map_cicids2018_label(raw: str) -> int:
    """将 CSE-CIC-IDS2018 原始标签映射至统一 10 类威胁体系。"""
    s = raw.strip().lower()
    if s in ("benign", "normal"):
        return CLASS_TO_ID["Benign"]
    if "sql" in s or "xss" in s or "web" in s:
        return CLASS_TO_ID["WebAttack"]
    if "bruteforce" in s or "brute force" in s or "patator" in s:
        return CLASS_TO_ID["BruteForce"]
    if "dos" in s or "ddos" in s or "hoic" in s or "loic" in s or "hulk" in s or "slow" in s:
        return CLASS_TO_ID["DoS_DDoS"]
    if "bot" in s:
        return CLASS_TO_ID["Malware_Bot"]
    if "infilt" in s:
        return CLASS_TO_ID["Exploits"]
    if "scan" in s:
        return CLASS_TO_ID["Reconnaissance"]
    return CLASS_TO_ID["Analysis_Other"]


class CicIds2018Adapter(BaseDatasetAdapter):
    """CSE-CIC-IDS2018 适配器（支持压缩缓存 / 零落盘流式 Zip / CSV & Parquet）。"""

    name = "cicids2018"

    def load(
        self,
        data_dir: str | Path = "data/raw/cicids2018",
        mode: Literal["canonical", "native"] = "canonical",
        max_samples_per_split: int | None = None,
        seed: int = 42,
    ) -> DatasetBundle:
        root = Path(data_dir)
        if root.is_file() and root.suffix.lower() == ".npz":
            return load_processed_bundle_npz(root)
        default_cache = Path("data/processed/cicids2018_canonical.npz")
        if mode == "canonical" and not root.exists() and default_cache.exists():
            return load_processed_bundle_npz(default_cache)

        zip_files = sorted(root.glob("*.zip")) if root.is_dir() else ([root] if root.suffix.lower() == ".zip" else [])
        if mode == "canonical" and zip_files:
            cap_per_label = max(8000, (max_samples_per_split or 180000) // 10)
            x_all, y_all, raw_counts = stream_sample_cic_zip_to_canonical(
                zip_files[0],
                label_mapper=map_cicids2018_label,
                per_raw_label_cap=cap_per_label,
                per_member_benign_cap=max(10000, cap_per_label),
                seed=seed,
            )
            uniq, counts = np.unique(y_all, return_counts=True)
            strat = y_all if np.all(counts >= 2) and len(uniq) > 1 else None
            x_tr, x_te, y_tr, y_te = train_test_split(
                x_all, y_all, test_size=0.25, random_state=seed, stratify=strat
            )
            return DatasetBundle(
                x_train=x_tr,
                y_train=y_tr,
                x_test=x_te,
                y_test=y_te,
                feature_names=list(CANONICAL_FEATURES),
                class_names=list(CANONICAL_CLASSES),
                dataset_name="cicids2018_canonical",
                raw_label_counts=raw_counts,
            )

        max_total = int(max_samples_per_split * 1.35) if max_samples_per_split is not None else None
        df = _load_cic_files(root, max_rows_total=max_total, seed=seed)
        label_col = _find_label_column(df)
        raw_labels = df[label_col].fillna("Benign").astype(str).str.strip()
        raw_counts = {str(k): int(v) for k, v in raw_labels.value_counts().to_dict().items()}
        y = raw_labels.map(map_cicids2018_label).to_numpy(dtype=np.int64)

        if mode == "canonical":
            x = map_cicflowmeter_to_canonical(df)
            feature_names = list(CANONICAL_FEATURES)
        else:
            drop_meta = {
                label_col, "Flow ID", "Source IP", "Src IP", "Destination IP",
                "Dst IP", "Timestamp", "Unnamed: 0",
            }
            num_cols = [c for c in df.columns if c not in drop_meta]
            num_df = df[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
            x = num_df.to_numpy(dtype=np.float32)
            feature_names = num_cols

        uniq, counts = np.unique(y, return_counts=True)
        strat = y if np.all(counts >= 2) and len(uniq) > 1 else None
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=0.25, random_state=seed, stratify=strat
        )
        return DatasetBundle(
            x_train=x_tr,
            y_train=y_tr,
            x_test=x_te,
            y_test=y_te,
            feature_names=feature_names,
            class_names=list(CANONICAL_CLASSES),
            dataset_name=f"cicids2018_{mode}",
            raw_label_counts=raw_counts,
        )
