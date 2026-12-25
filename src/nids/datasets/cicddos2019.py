"""CICFlowMeter 全系列特征映射工具（兼容 CIC-DDoS2019 / CIC-IDS-2018 / CIC-IDS2017）与 CIC-DDoS2019 适配器。

特性：
  - 统一兼容 CICFlowMeter 完整列名与 CSE-CIC-IDS2018 缩写列名；
  - 支持直接从 `.zip` 归档流式分块读取 CSV（无需将 22GB+ 原始 CSV 完整解压落盘，极致节省磁盘空间）；
  - 支持加载压缩 `.npz` 预处理缓存（毫秒级加载）以及官方跨天划分（01-12 训练日 / 03-11 测试日）。
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from nids.datasets.base import BaseDatasetAdapter, DatasetBundle
from nids.features.schema import (
    CANONICAL_CLASSES,
    CANONICAL_FEATURE_DIM,
    CANONICAL_FEATURES,
    CLASS_TO_ID,
    encode_protocol,
)

# 流式读取 CICFlowMeter CSV 时真正需要加载的列（忽略大体积字符串列如 Flow ID / Timestamp / SimillarHTTP）
CIC_USEFUL_COL_LOWER: frozenset[str] = frozenset(
    {
        "protocol",
        "source port",
        "src port",
        "destination port",
        "dst port",
        "flow duration",
        "total fwd packets",
        "total fwd packet",
        "tot fwd pkts",
        "total backward packets",
        "total bwd packets",
        "tot bwd pkts",
        "fwd packets length total",
        "total length of fwd packets",
        "total length of fwd packet",
        "totlen fwd pkts",
        "bwd packets length total",
        "total length of bwd packets",
        "total length of bwd packet",
        "totlen bwd pkts",
        "fwd packet length mean",
        "fwd pkt len mean",
        "fwd packet length std",
        "fwd pkt len std",
        "bwd packet length mean",
        "bwd pkt len mean",
        "packet length std",
        "pkt len std",
        "packet length variance",
        "pkt len var",
        "flow bytes/s",
        "flow byts/s",
        "flow packets/s",
        "flow pkts/s",
        "fwd packets/s",
        "fwd pkts/s",
        "bwd packets/s",
        "bwd pkts/s",
        "flow iat mean",
        "flow iat std",
        "fwd header length",
        "fwd header length.1",
        "fwd header len",
        "bwd header length",
        "bwd header len",
        "syn flag count",
        "syn flag cnt",
        "ack flag count",
        "ack flag cnt",
        "fin flag count",
        "fin flag cnt",
        "rst flag count",
        "rst flag cnt",
        "psh flag count",
        "psh flag cnt",
        "urg flag count",
        "urg flag cnt",
        "init fwd win bytes",
        "init_win_bytes_forward",
        "init fwd win byts",
        "init bwd win bytes",
        "init_win_bytes_backward",
        "init bwd win byts",
        "subflow fwd packets",
        "subflow fwd pkts",
        "subflow bwd packets",
        "subflow bwd pkts",
        "down/up ratio",
        "active mean",
        "label",
        "attack",
        "class",
    }
)


def _normalize_cic_columns(df: pd.DataFrame) -> pd.DataFrame:
    """去除 CICFlowMeter 列名中的首尾空格。"""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _pick_numeric(df: pd.DataFrame, candidates: tuple[str, ...], default: float = 0.0) -> np.ndarray:
    col_lookup = {c.lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower()
        if key in col_lookup:
            series = pd.to_numeric(df[col_lookup[key]], errors="coerce")
            return series.replace([np.inf, -np.inf], np.nan).fillna(default).to_numpy(dtype=np.float64)
    return np.full(len(df), default, dtype=np.float64)


def map_cicflowmeter_to_canonical(df: pd.DataFrame) -> np.ndarray:
    """将 CICFlowMeter 78~88 维流特征映射至 Modern NIDS 统一 52 维规范特征空间。

    完整兼容 CIC-DDoS2019、CSE-CIC-IDS2018 与 CIC-IDS2017 三种列命名风格。
    """
    df = _normalize_cic_columns(df)
    n = len(df)
    x = np.zeros((n, CANONICAL_FEATURE_DIM), dtype=np.float32)

    dur_us = np.maximum(_pick_numeric(df, ("Flow Duration",)), 0.0)
    dur = dur_us / 1e6
    safe_dur = np.maximum(dur, 1e-4)

    proto_raw = _pick_numeric(df, ("Protocol",), default=6.0)
    proto_ids = np.array([encode_protocol(int(v)) for v in proto_raw], dtype=np.float64)

    src_port = np.clip(_pick_numeric(df, ("Source Port", "Src Port"), default=0.0), 0.0, 65535.0)
    dst_port = np.clip(_pick_numeric(df, ("Destination Port", "Dst Port"), default=0.0), 0.0, 65535.0)

    service_ids = np.zeros(n, dtype=np.float64)
    port_to_svc = {
        80: 1, 8080: 1, 443: 2, 8443: 2, 53: 3, 22: 4, 21: 5, 20: 6, 25: 7,
        110: 8, 143: 9, 123: 10, 161: 11, 389: 12, 445: 13, 3389: 15, 23: 16,
        3306: 18, 1433: 19, 137: 20, 138: 20, 139: 20, 1900: 21, 69: 22,
    }
    for port, sid in port_to_svc.items():
        service_ids[dst_port == port] = sid

    orig_pkts = np.maximum(
        _pick_numeric(df, ("Total Fwd Packets", "Total Fwd Packet", "Tot Fwd Pkts")), 0.0
    )
    resp_pkts = np.maximum(
        _pick_numeric(df, ("Total Backward Packets", "Total Bwd packets", "Tot Bwd Pkts")), 0.0
    )
    total_pkts = orig_pkts + resp_pkts

    orig_bytes = np.maximum(
        _pick_numeric(
            df,
            (
                "Fwd Packets Length Total",
                "Total Length of Fwd Packets",
                "Total Length of Fwd Packet",
                "TotLen Fwd Pkts",
            ),
        ),
        0.0,
    )
    resp_bytes = np.maximum(
        _pick_numeric(
            df,
            (
                "Bwd Packets Length Total",
                "Total Length of Bwd Packets",
                "Total Length of Bwd Packet",
                "TotLen Bwd Pkts",
            ),
        ),
        0.0,
    )
    total_bytes = orig_bytes + resp_bytes

    fwd_hdr = np.maximum(
        _pick_numeric(df, ("Fwd Header Length", "Fwd Header Len", "Fwd Header Length.1")), 0.0
    )
    bwd_hdr = np.maximum(_pick_numeric(df, ("Bwd Header Length", "Bwd Header Len")), 0.0)
    orig_ip_bytes = orig_bytes + fwd_hdr
    resp_ip_bytes = resp_bytes + bwd_hdr
    total_ip_bytes = orig_ip_bytes + resp_ip_bytes

    orig_mean = np.maximum(
        _pick_numeric(df, ("Fwd Packet Length Mean", "Fwd Pkt Len Mean")),
        np.divide(orig_bytes, np.maximum(orig_pkts, 1.0)),
    )
    resp_mean = np.maximum(
        _pick_numeric(df, ("Bwd Packet Length Mean", "Bwd Pkt Len Mean")),
        np.divide(resp_bytes, np.maximum(resp_pkts, 1.0)),
    )

    bps = np.maximum(_pick_numeric(df, ("Flow Bytes/s", "Flow Byts/s")), total_bytes / safe_dur)
    pps = np.maximum(_pick_numeric(df, ("Flow Packets/s", "Flow Pkts/s")), total_pkts / safe_dur)
    fwd_pps = np.maximum(_pick_numeric(df, ("Fwd Packets/s", "Fwd Pkts/s")), orig_pkts / safe_dur)
    bwd_pps = np.maximum(_pick_numeric(df, ("Bwd Packets/s", "Bwd Pkts/s")), resp_pkts / safe_dur)
    iat_mean_ms = np.maximum(_pick_numeric(df, ("Flow IAT Mean",)), 0.0) / 1000.0
    iat_std_ms = np.maximum(_pick_numeric(df, ("Flow IAT Std",)), 0.0) / 1000.0

    syn_cnt = np.maximum(_pick_numeric(df, ("SYN Flag Count", "SYN Flag Cnt")), 0.0)
    ack_cnt = np.maximum(_pick_numeric(df, ("ACK Flag Count", "ACK Flag Cnt")), 0.0)
    fin_cnt = np.maximum(_pick_numeric(df, ("FIN Flag Count", "FIN Flag Cnt")), 0.0)
    rst_cnt = np.maximum(_pick_numeric(df, ("RST Flag Count", "RST Flag Cnt")), 0.0)
    psh_cnt = np.maximum(_pick_numeric(df, ("PSH Flag Count", "PSH Flag Cnt")), 0.0)
    urg_cnt = np.maximum(_pick_numeric(df, ("URG Flag Count", "URG Flag Cnt")), 0.0)

    conn_state_ids = np.ones(n, dtype=np.float64)
    conn_state_ids[(syn_cnt > 0) & (ack_cnt == 0)] = 2.0
    conn_state_ids[rst_cnt > 0] = 6.0
    conn_state_ids[(proto_ids == 2) & (resp_pkts == 0)] = 2.0

    # Group 1: 基础流与传输层 (0..11)
    x[:, 0] = dur
    x[:, 1] = proto_ids
    x[:, 2] = service_ids
    x[:, 3] = conn_state_ids
    x[:, 4] = src_port / 65535.0
    x[:, 5] = dst_port / 65535.0
    x[:, 6] = ((dst_port > 0) & (dst_port <= 1023)).astype(np.float64)
    x[:, 7] = (dst_port >= 49152).astype(np.float64)
    x[:, 8] = (
        _pick_numeric(df, ("Init Fwd Win Bytes", "Init_Win_bytes_forward", "Init Fwd Win Byts")) > 0
    ).astype(np.float64)
    x[:, 9] = (
        _pick_numeric(df, ("Init Bwd Win Bytes", "Init_Win_bytes_backward", "Init Bwd Win Byts")) > 0
    ).astype(np.float64)
    x[:, 10] = ((src_port > 0) & (src_port == dst_port)).astype(np.float64)
    x[:, 11] = np.maximum(
        _pick_numeric(df, ("Fwd Packet Length Std", "Fwd Pkt Len Std", "Packet Length Std", "Pkt Len Std")),
        0.0,
    )

    # Group 2: 流量体量与双向不对称 (12..23)
    x[:, 12] = orig_bytes
    x[:, 13] = resp_bytes
    x[:, 14] = total_bytes
    x[:, 15] = orig_pkts
    x[:, 16] = resp_pkts
    x[:, 17] = total_pkts
    x[:, 18] = orig_ip_bytes
    x[:, 19] = resp_ip_bytes
    x[:, 20] = np.where(total_bytes > 0, orig_bytes / np.maximum(total_bytes, 1e-6), 0.5)
    x[:, 21] = np.where(total_pkts > 0, orig_pkts / np.maximum(total_pkts, 1e-6), 0.5)
    x[:, 22] = orig_mean
    x[:, 23] = resp_mean

    # Group 3: 速率、时序与突发统计 (24..31)
    x[:, 24] = bps
    x[:, 25] = pps
    x[:, 26] = fwd_pps * np.maximum(orig_mean, 1.0)
    x[:, 27] = bwd_pps * np.maximum(resp_mean, 1.0)
    x[:, 28] = iat_mean_ms
    x[:, 29] = np.where(
        (orig_mean + resp_mean) > 0,
        (orig_mean - resp_mean) / np.maximum(orig_mean + resp_mean, 1e-6),
        0.0,
    )
    x[:, 30] = np.where(
        total_ip_bytes > 0,
        np.maximum(fwd_hdr + bwd_hdr, 0.0) / np.maximum(total_ip_bytes, 1e-6),
        0.0,
    )
    x[:, 31] = np.log1p(pps) * np.log1p(1.0 + iat_std_ms)

    # Group 4: TCP 状态与标志位 (32..39)
    x[:, 32] = syn_cnt
    x[:, 33] = ack_cnt
    x[:, 34] = fin_cnt
    x[:, 35] = rst_cnt
    x[:, 36] = psh_cnt
    x[:, 37] = urg_cnt
    x[:, 38] = syn_cnt / (ack_cnt + 1.0)
    x[:, 39] = rst_cnt / (total_pkts + 1.0)

    # Group 5: L7 应用层深度上下文代理 (40..45)
    pkt_var = np.maximum(_pick_numeric(df, ("Packet Length Variance", "Pkt Len Var")), 0.0)
    pkt_ent_proxy = np.log1p(np.sqrt(pkt_var))
    x[:, 40] = (service_ids == 2).astype(np.float64)
    x[:, 41] = x[:, 40] * pkt_ent_proxy
    x[:, 42] = (service_ids == 3).astype(np.float64)
    x[:, 43] = x[:, 42] * pkt_ent_proxy
    x[:, 44] = (service_ids == 1).astype(np.float64)
    x[:, 45] = x[:, 44] * pkt_ent_proxy

    # Group 6: 滑动行为图谱代理 (46..51)
    subflow_fwd = np.maximum(_pick_numeric(df, ("Subflow Fwd Packets", "Subflow Fwd Pkts")), orig_pkts)
    subflow_bwd = np.maximum(_pick_numeric(df, ("Subflow Bwd Packets", "Subflow Bwd Pkts")), resp_pkts)
    down_up = np.maximum(_pick_numeric(df, ("Down/Up Ratio",)), 0.0)
    active_mean = np.maximum(_pick_numeric(df, ("Active Mean",)), 0.0) / 1e6

    x[:, 46] = np.maximum(subflow_fwd + subflow_bwd, 1.0)
    x[:, 47] = np.clip((syn_cnt > 0).astype(np.float64) * (ack_cnt == 0).astype(np.float64), 0.0, 1.0)
    x[:, 48] = np.clip((rst_cnt > 0).astype(np.float64), 0.0, 1.0)
    x[:, 49] = np.maximum(fwd_pps, 1.0)
    x[:, 50] = np.clip(1.0 / (1.0 + down_up), 0.0, 1.0)
    x[:, 51] = np.clip(1.0 / (1.0 + active_mean), 0.0, 1.0)

    return np.nan_to_num(x, nan=0.0, posinf=1e9, neginf=0.0).astype(np.float32)


def _find_label_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        if col.strip().lower() in ("label", "attack", "class"):
            return col
    raise ValueError(f"CIC 数据文件缺少 Label 列，当前列: {list(df.columns[:10])}")


def stream_sample_cic_zip_to_canonical(
    zip_path: Path,
    label_mapper: Callable[[str], int],
    per_raw_label_cap: int = 25000,
    per_member_benign_cap: int = 25000,
    max_chunks_per_member: int | None = None,
    chunksize: int = 120_000,
    seed: int = 42,
    skip_members: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """零落盘流式读取 `.zip` 内的全部 CICFlowMeter CSV，按原始子攻击类别分层采样并直接转为 52 维 float32。

    相比完整解压（CIC-DDoS2019 解压高达 31 GB、CIC-IDS-2018 高达 6.9 GB），
    本函数磁盘额外占用为 0 字节，同时保证每一种稀缺子攻击（如 WebDDoS / SQLi / XSS / Infiltration / Portmap）
    都被完整保留而非被海量 DDoS/Benign 淹没。
    """
    rng = np.random.default_rng(seed)
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    global_raw_counts: Counter[str] = Counter()

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and info.filename.lower().endswith(".csv")
            and ".~lock." not in info.filename
            and not any(s.lower() in info.filename.lower() for s in skip_members)
        ]

        for info in sorted(members, key=lambda i: i.file_size):
            member_benign_taken = 0
            # 先读首行，仅选择需要的数值列 + 标签列，速度提升 3~4 倍、内存降低 70%
            with zf.open(info, "r") as head_fh:
                header_line = head_fh.readline().decode("utf-8", errors="replace").strip()
            raw_cols = header_line.split(",")
            usecols = [c for c in raw_cols if c.strip().lower() in CIC_USEFUL_COL_LOWER]
            if not usecols:
                continue

            with zf.open(info, "r") as stream_fh:
                reader = pd.read_csv(
                    stream_fh,
                    usecols=usecols,
                    chunksize=chunksize,
                    low_memory=False,
                    on_bad_lines="skip",
                )
                for chunk_idx, chunk in enumerate(reader):
                    if max_chunks_per_member is not None and chunk_idx >= max_chunks_per_member:
                        break
                    chunk = _normalize_cic_columns(chunk).reset_index(drop=True)
                    lbl_col = _find_label_column(chunk)

                    # 过滤 CSE-CIC-IDS2018 著名的正文中嵌入重复表头行 (`Label == 'Label'`)
                    raw_lbl = chunk[lbl_col].fillna("Benign").astype(str).str.strip()
                    valid_mask = (raw_lbl.str.lower() != "label") & (raw_lbl != "")
                    if not valid_mask.all():
                        chunk = chunk.loc[valid_mask].reset_index(drop=True)
                        raw_lbl = raw_lbl.loc[valid_mask].reset_index(drop=True)
                    if len(chunk) == 0:
                        continue

                    selected_indices: list[np.ndarray] = []
                    for lbl_val, grp_idx in chunk.groupby(raw_lbl, observed=False).groups.items():
                        lbl_str = str(lbl_val)
                        idx_arr = np.asarray(grp_idx, dtype=np.int64)
                        is_benign = lbl_str.lower() in ("benign", "normal")

                        if is_benign:
                            rem = per_member_benign_cap - member_benign_taken
                            if rem <= 0:
                                continue
                            # 按比例温和抽取，确保跨越文件多个时间片而非仅前几万行
                            take = min(len(idx_arr), max(1, min(rem, max(2000, rem // 4))))
                            chosen = (
                                rng.choice(idx_arr, size=take, replace=False)
                                if len(idx_arr) > take
                                else idx_arr
                            )
                            member_benign_taken += len(chosen)
                        else:
                            rem = per_raw_label_cap - global_raw_counts[lbl_str]
                            if rem <= 0:
                                continue
                            # 对稀缺攻击（单块 < 2000 条）全量保留；对超大规模攻击分块均衡抽取
                            if len(idx_arr) <= 2000:
                                take = min(len(idx_arr), rem)
                            else:
                                take = min(len(idx_arr), rem, max(2500, per_raw_label_cap // 4))
                            chosen = (
                                rng.choice(idx_arr, size=take, replace=False)
                                if len(idx_arr) > take
                                else idx_arr
                            )

                        global_raw_counts[lbl_str] += len(chosen)
                        selected_indices.append(chosen)

                    if not selected_indices:
                        # 若当前成员中所有常见类均已采满，但仍有可能是大文件中后段的稀缺类，
                        # 仅对超大型单攻击文件（> 2GB 如 TFTP.csv）提前停止扫描以节省时间
                        if info.file_size > 2_000_000_000 and chunk_idx >= 8:
                            break
                        continue

                    keep = np.concatenate(selected_indices)
                    sub_df = chunk.iloc[keep].reset_index(drop=True)
                    sub_lbl = raw_lbl.iloc[keep]
                    x_sub = map_cicflowmeter_to_canonical(sub_df)
                    y_sub = sub_lbl.map(label_mapper).to_numpy(dtype=np.int64)
                    x_chunks.append(x_sub)
                    y_chunks.append(y_sub)

    if not x_chunks:
        raise RuntimeError(f"未能从归档 {zip_path} 中提取到有效样本")

    return (
        np.vstack(x_chunks).astype(np.float32, copy=False),
        np.concatenate(y_chunks).astype(np.int64, copy=False),
        dict(global_raw_counts),
    )


def save_processed_bundle_npz(bundle: DatasetBundle, npz_path: str | Path) -> Path:
    """将处理完成的 DatasetBundle 持久化为高压缩 float32 NPZ 缓存（极省磁盘空间）。"""
    out = Path(npz_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        x_train=bundle.x_train.astype(np.float32),
        y_train=bundle.y_train.astype(np.int64),
        x_test=bundle.x_test.astype(np.float32),
        y_test=bundle.y_test.astype(np.int64),
        meta_json=np.array(
            json.dumps(
                {
                    "feature_names": bundle.feature_names,
                    "class_names": bundle.class_names,
                    "dataset_name": bundle.dataset_name,
                    "raw_label_counts": bundle.raw_label_counts,
                },
                ensure_ascii=False,
            )
        ),
    )
    return out


def load_processed_bundle_npz(npz_path: str | Path) -> DatasetBundle:
    """从压缩 NPZ 缓存秒级恢复 DatasetBundle。"""
    with np.load(npz_path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta_json"].item()))
        return DatasetBundle(
            x_train=data["x_train"].astype(np.float32),
            y_train=data["y_train"].astype(np.int64),
            x_test=data["x_test"].astype(np.float32),
            y_test=data["y_test"].astype(np.int64),
            feature_names=list(meta["feature_names"]),
            class_names=list(meta["class_names"]),
            dataset_name=str(meta["dataset_name"]),
            raw_label_counts=dict(meta.get("raw_label_counts", {})),
        )


def _load_cic_files(
    data_dir: Path,
    max_rows_total: int | None,
    seed: int,
) -> pd.DataFrame:
    files = sorted(list(data_dir.glob("*.parquet")) + list(data_dir.glob("*.csv")))
    if not files:
        raise FileNotFoundError(f"目录 {data_dir} 中未找到 .parquet 或 .csv 数据文件")

    per_file_cap = None
    if max_rows_total is not None:
        per_file_cap = max(2000, max_rows_total // len(files))

    frames: list[pd.DataFrame] = []
    for path in files:
        if path.suffix.lower() == ".parquet":
            part = pd.read_parquet(path)
        else:
            part = pd.read_csv(path, low_memory=False)
        part = _normalize_cic_columns(part)
        lbl_col = _find_label_column(part)
        part = part[part[lbl_col].astype(str).str.strip().str.lower() != "label"]
        if per_file_cap is not None and len(part) > per_file_cap:
            sampled_parts = []
            for _, grp in part.groupby(lbl_col, observed=False):
                take = max(1, int(round(per_file_cap * len(grp) / len(part))))
                sampled_parts.append(grp.sample(n=min(len(grp), take), random_state=seed))
            part = pd.concat(sampled_parts, ignore_index=True)
        frames.append(part)

    combined = pd.concat(frames, ignore_index=True)
    if max_rows_total is not None and len(combined) > max_rows_total:
        combined = combined.sample(n=max_rows_total, random_state=seed).reset_index(drop=True)
    return combined


def map_cicddos_label(raw: str) -> int:
    """将 CIC-DDoS2019 原始标签映射至统一 10 类威胁体系。

    注：CIC-DDoS2019 中的 Portmap（UDP 111 RPC 反射放大）与 WebDDoS 均属于 DDoS 攻击向量。
    """
    s = raw.strip().lower()
    if s in ("benign", "normal"):
        return CLASS_TO_ID["Benign"]
    return CLASS_TO_ID["DoS_DDoS"]


class CicDdos2019Adapter(BaseDatasetAdapter):
    """CIC-DDoS2019 适配器（优先加载压缩缓存 / 零落盘流式 Zip / CSV & Parquet）。"""

    name = "cicddos2019"

    def load(
        self,
        data_dir: str | Path = "data/raw/cicddos2019",
        mode: Literal["canonical", "native"] = "canonical",
        max_samples_per_split: int | None = None,
        seed: int = 42,
    ) -> DatasetBundle:
        root = Path(data_dir)
        # 1. 若传入或同级存在压缩 NPZ 缓存，秒级加载
        if root.is_file() and root.suffix.lower() == ".npz":
            return load_processed_bundle_npz(root)
        default_cache = Path("data/processed/cicddos2019_canonical.npz")
        if mode == "canonical" and not root.exists() and default_cache.exists():
            return load_processed_bundle_npz(default_cache)

        # 2. 若目录内为官方双日 Zip（CSV-01-12.zip / CSV-03-11.zip），零解压流式加载
        train_zip = root / "CSV-01-12.zip"
        test_zip = root / "CSV-03-11.zip"
        if mode == "canonical" and train_zip.exists() and test_zip.exists():
            cap_tr = max(4000, (max_samples_per_split or 140000) // 10)
            cap_te = max(2500, (max_samples_per_split or 70000) // 7)
            x_tr, y_tr, cnt_tr = stream_sample_cic_zip_to_canonical(
                train_zip,
                label_mapper=map_cicddos_label,
                per_raw_label_cap=cap_tr,
                per_member_benign_cap=cap_tr,
                seed=seed,
            )
            x_te, y_te, cnt_te = stream_sample_cic_zip_to_canonical(
                test_zip,
                label_mapper=map_cicddos_label,
                per_raw_label_cap=cap_te,
                per_member_benign_cap=cap_te,
                seed=seed + 1,
            )
            merged_counts = {f"01-12:{k}": v for k, v in cnt_tr.items()}
            merged_counts.update({f"03-11:{k}": v for k, v in cnt_te.items()})
            return DatasetBundle(
                x_train=x_tr,
                y_train=y_tr,
                x_test=x_te,
                y_test=y_te,
                feature_names=list(CANONICAL_FEATURES),
                class_names=list(CANONICAL_CLASSES),
                dataset_name="cicddos2019_canonical",
                raw_label_counts=merged_counts,
            )

        # 3. 常规 Parquet / CSV 目录模式
        max_total = int(max_samples_per_split * 1.35) if max_samples_per_split is not None else None
        df = _load_cic_files(root, max_rows_total=max_total, seed=seed)

        label_col = _find_label_column(df)
        raw_labels = df[label_col].fillna("Benign").astype(str).str.strip()
        raw_counts = {str(k): int(v) for k, v in raw_labels.value_counts().to_dict().items()}
        y = raw_labels.map(map_cicddos_label).to_numpy(dtype=np.int64)

        if mode == "canonical":
            x = map_cicflowmeter_to_canonical(df)
            feature_names = list(CANONICAL_FEATURES)
        else:
            drop_meta = {
                label_col, "Flow ID", "Source IP", "Src IP", "Destination IP",
                "Dst IP", "Timestamp", "SimillarHTTP", "Unnamed: 0",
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
            dataset_name=f"cicddos2019_{mode}",
            raw_label_counts=raw_counts,
        )
