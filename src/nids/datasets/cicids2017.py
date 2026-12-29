"""CIC-IDS2017 企业级多场景入侵检测数据集适配器。

覆盖 Web 攻击（SQLi/XSS/Brute Force）、SSH/FTP 暴力破解、僵尸网络 Bot、
端口扫描 PortScan、内网渗透 Infiltration 以及各类 DoS/DDoS。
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
)
from nids.features.schema import CANONICAL_CLASSES, CANONICAL_FEATURES, CLASS_TO_ID


def _map_cicids2017_label(raw: str) -> int:
    s = raw.strip().lower()
    if s in ("benign", "normal"):
        return CLASS_TO_ID["Benign"]
    if "dos" in s or "heartbleed" in s:
        return CLASS_TO_ID["DoS_DDoS"]
    if "portscan" in s or "scan" in s:
        return CLASS_TO_ID["Reconnaissance"]
    if "web" in s or "sql" in s or "xss" in s:
        return CLASS_TO_ID["WebAttack"]
    if "patator" in s or "brute" in s:
        return CLASS_TO_ID["BruteForce"]
    if "bot" in s:
        return CLASS_TO_ID["Malware_Bot"]
    if "infiltration" in s:
        return CLASS_TO_ID["Exploits"]
    return CLASS_TO_ID["Analysis_Other"]


class CicIds2017Adapter(BaseDatasetAdapter):
    """CIC-IDS2017 统一适配器（支持 Parquet / CSV 与 canonical / native 双模式）。"""

    name = "cicids2017"

    def load(
        self,
        data_dir: str | Path = "data/raw/cicids2017",
        mode: Literal["canonical", "native"] = "canonical",
        max_samples_per_split: int | None = None,
        seed: int = 42,
    ) -> DatasetBundle:
        root = Path(data_dir)
        if root.suffix.lower() == ".npz":
            if not root.is_file():
                raise FileNotFoundError(f"指定的 CIC-IDS2017 NPZ 缓存文件不存在: {root}")
            return load_processed_bundle_npz(root)
        default_cache = Path("data/processed/cicids2017_canonical.npz")
        if mode == "canonical" and not root.exists() and default_cache.exists():
            return load_processed_bundle_npz(default_cache)

        max_total = int(max_samples_per_split * 1.35) if max_samples_per_split is not None else None
        df = _load_cic_files(root, max_rows_total=max_total, seed=seed)

        label_col = _find_label_column(df)
        raw_labels = df[label_col].fillna("Benign").astype(str).str.strip()
        raw_counts = {str(k): int(v) for k, v in raw_labels.value_counts().to_dict().items()}
        y = raw_labels.map(_map_cicids2017_label).to_numpy(dtype=np.int64)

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
            dataset_name=f"cicids2017_{mode}",
            raw_label_counts=raw_counts,
        )
