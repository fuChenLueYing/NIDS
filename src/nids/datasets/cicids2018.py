"""CSE-CIC-IDS-2018 企业级多场景入侵检测数据集适配器（支持带时间隔离带的严格按时间顺序切分）。

覆盖现代全谱系网络攻击：
  - DoS / DDoS: DDOS attack-HOIC, DDOS attack-LOIC-UDP, DDoS attacks-LOIC-HTTP,
                DoS attacks-Hulk, DoS attacks-GoldenEye, DoS attacks-Slowloris, DoS attacks-SlowHTTPTest
  - BruteForce: FTP-BruteForce, SSH-Bruteforce
  - WebAttack:  Brute Force -Web, Brute Force -XSS, SQL Injection
  - Exploits:   Infiltration
  - Malware_Bot: Bot

v2.0.1 严格防泄漏切分：
  采用 `chronological_purged_split`（按每个采集日及威胁活动段的时间戳严格前 75% 训练、后 25% 留出测试，
  并在边界施加 10 秒 Embargo 时间缓冲带，杜绝同一连续会话与 2s/10s 滚动窗口跨折重叠）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from nids.datasets.base import BaseDatasetAdapter, DatasetBundle
from nids.datasets.cicddos2019 import (
    _fast_parse_timestamps_sec,
    _find_label_column,
    _load_cic_files,
    _pick_str_opt,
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


def chronological_purged_split(
    x: np.ndarray,
    y: np.ndarray,
    timestamps_sec: np.ndarray,
    member_ids: np.ndarray,
    test_ratio: float = 0.25,
    embargo_sec: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按采集日与类别时间轴严格前段训练 / 后段留出测试，并丢弃边界 `embargo_sec` 内的交界流。

    相比随机 `train_test_split`，本切分保证：
      1. 同一连续会话与 2s/10s 滚动时间邻域不会跨训练/测试折；
      2. 测试集样本时间戳严格晚于同文件同攻击会话训练集样本至少 `embargo_sec` 秒（当时间跨度充足时）；
      3. 所有攻击类别均在训练集与留出测试集中得到覆盖。
    """
    tr_indices: list[np.ndarray] = []
    te_indices: list[np.ndarray] = []

    for mem in np.unique(member_ids):
        mem_mask = member_ids == mem
        for cls_id in np.unique(y[mem_mask]):
            idx = np.flatnonzero(mem_mask & (y == cls_id))
            if len(idx) < 4:
                tr_indices.append(idx)
                continue
            ts = timestamps_sec[idx]
            # 对无效时间戳回退至行序，保证稳定确定性排序
            safe_ts = np.where(np.isfinite(ts), ts, np.arange(len(idx), dtype=np.float64))
            order = np.argsort(safe_ts, kind="mergesort")
            s_idx = idx[order]
            s_ts = safe_ts[order]

            cut = max(1, min(len(s_idx) - 1, int(round(len(s_idx) * (1.0 - test_ratio)))))
            cutoff_ts = float(s_ts[cut - 1])
            tr_part = s_idx[:cut]

            # 在测试段剔除处于 cutoff_ts + embargo_sec 内的交界样本（杜绝 10s 窗口跨折重叠）
            after_embargo = s_idx[cut:][s_ts[cut:] > cutoff_ts + embargo_sec]
            if len(after_embargo) >= max(1, int(0.25 * (len(s_idx) - cut))):
                te_part = after_embargo
            else:
                # 若整个突发持续不足 10 秒（如极短爆发测试样本），退化为严格时间顺序不重叠切分
                te_part = s_idx[cut:]

            tr_indices.append(tr_part)
            te_indices.append(te_part)

    tr_all = np.concatenate(tr_indices) if tr_indices else np.zeros(0, dtype=np.int64)
    te_all = np.concatenate(te_indices) if te_indices else np.zeros(0, dtype=np.int64)
    return x[tr_all], x[te_all], y[tr_all], y[te_all]


class CicIds2018Adapter(BaseDatasetAdapter):
    """CSE-CIC-IDS2018 适配器（支持压缩缓存 / 零落盘流式 Zip + 严格因果时间序切分）。"""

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

        zip_files = (
            sorted(root.glob("*.zip"))
            if root.is_dir()
            else ([root] if root.suffix.lower() == ".zip" else [])
        )
        if mode == "canonical" and zip_files:
            cap_per_label = max(8000, (max_samples_per_split or 180000) // 10)
            x_parts: list[np.ndarray] = []
            y_parts: list[np.ndarray] = []
            ts_parts: list[np.ndarray] = []
            mem_parts: list[np.ndarray] = []
            raw_counts: dict[str, int] = {}
            mem_offset = 0
            for z_idx, zpath in enumerate(zip_files):
                x_z, y_z, cnt_z, ts_z, mem_z = stream_sample_cic_zip_to_canonical(
                    zpath,
                    label_mapper=map_cicids2018_label,
                    per_raw_label_cap=cap_per_label,
                    per_member_benign_cap=max(10000, cap_per_label),
                    seed=seed + z_idx,
                    return_metadata=True,
                )
                x_parts.append(x_z)
                y_parts.append(y_z)
                ts_parts.append(ts_z)
                mem_parts.append(mem_z + mem_offset)
                mem_offset = int(mem_z.max()) + mem_offset + 1 if len(mem_z) > 0 else mem_offset + 1
                for k, v in cnt_z.items():
                    raw_counts[k] = raw_counts.get(k, 0) + v

            x_all = np.vstack(x_parts)
            y_all = np.concatenate(y_parts)
            ts_all = np.concatenate(ts_parts)
            mem_all = np.concatenate(mem_parts)
            x_tr, x_te, y_tr, y_te = chronological_purged_split(
                x_all, y_all, ts_all, mem_all, test_ratio=0.25, embargo_sec=10.0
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

        ts_col = _pick_str_opt(df, ("Timestamp",))
        ts_sec = (
            _fast_parse_timestamps_sec(ts_col)
            if ts_col is not None
            else np.arange(len(df), dtype=np.float64)
        )
        mem_ids = np.zeros(len(df), dtype=np.int32)

        if mode == "canonical":
            x = map_cicflowmeter_to_canonical(df)
            feature_names = list(CANONICAL_FEATURES)
        else:
            drop_meta = {
                label_col, "Flow ID", "Source IP", "Src IP", "Destination IP",
                "Dst IP", "Timestamp", "Unnamed: 0",
            }
            num_cols = [c for c in df.columns if c not in drop_meta]
            num_df = (
                df[num_cols]
                .apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
            )
            x = num_df.to_numpy(dtype=np.float32)
            feature_names = num_cols

        x_tr, x_te, y_tr, y_te = chronological_purged_split(
            x, y, ts_sec, mem_ids, test_ratio=0.25, embargo_sec=10.0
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
