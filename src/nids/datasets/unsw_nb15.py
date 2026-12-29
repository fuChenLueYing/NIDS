"""UNSW-NB15 现代综合网络入侵检测数据集适配器 (v2.0 76 维零碰撞无损映射)。

UNSW-NB15 原生基于 Argus + Bro(Zeek) 提取 42 维特征，涵盖 Normal 与 9 类现代攻击：
  Fuzzers, Analysis, Backdoor, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms。
v2.0 升级亮点：
  - 彻底消除 v1.0 的 TTL/Port 槽位碰撞：UNSW 官方分割缺失的端口与内网标记诚实置 `NaN`；
  - 无损恢复全部 UNSW 顶级判别特征：`sttl`, `dttl`, `tcprtt`, `synack`, `swin`, `dwin`,
    `sjit/djit` (IAT 抖动), `ct_state_ttl`, `ct_dst_ltm`, `ct_src_ltm`, `ct_dst_src_ltm`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from nids.datasets.base import BaseDatasetAdapter, DatasetBundle
from nids.datasets.cicddos2019 import load_processed_bundle_npz
from nids.features.schema import (
    CANONICAL_CLASSES,
    CANONICAL_FEATURE_DIM,
    CANONICAL_FEATURES,
    CLASS_TO_ID,
    encode_conn_state,
    encode_protocol,
    encode_service,
)

# UNSW-NB15 攻击类别 -> Modern NIDS 统一 10 类威胁映射表
UNSW_TO_CANONICAL: dict[str, str] = {
    "normal": "Benign",
    "dos": "DoS_DDoS",
    "reconnaissance": "Reconnaissance",
    "exploits": "Exploits",
    "shellcode": "Exploits",
    "fuzzers": "Fuzzers",
    "backdoor": "Malware_Bot",
    "backdoors": "Malware_Bot",
    "worms": "Malware_Bot",
    "generic": "Generic",
    "analysis": "Analysis_Other",
}


def _col(df: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=np.float64)
    return np.full(len(df), default, dtype=np.float64)


def _col_opt(df: pd.DataFrame, name: str) -> np.ndarray:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)
    return np.full(len(df), np.nan, dtype=np.float64)


def _str_col(df: pd.DataFrame, name: str, default: str = "-") -> pd.Series:
    if name in df.columns:
        return df[name].fillna(default).astype(str).str.strip()
    return pd.Series([default] * len(df), index=df.index)


def _map_unsw_to_canonical_features(df: pd.DataFrame) -> np.ndarray:
    """将 UNSW-NB15 DataFrame 向量化无损映射至统一 76 维零碰撞规范特征矩阵（缺失槽位保留 NaN）。"""
    n = len(df)
    x = np.full((n, CANONICAL_FEATURE_DIM), np.nan, dtype=np.float32)

    dur = np.maximum(_col(df, "dur"), 0.0)
    safe_dur = np.maximum(dur, 1e-4)
    proto_ids = _str_col(df, "proto", "tcp").map(encode_protocol).to_numpy(dtype=np.float64)
    service_series = _str_col(df, "service", "-").str.lower()
    service_ids = service_series.map(encode_service).to_numpy(dtype=np.float64)
    state_series = _str_col(df, "state", "OTH").str.upper()
    state_ids = state_series.map(encode_conn_state).to_numpy(dtype=np.float64)

    orig_bytes = np.maximum(_col(df, "sbytes"), 0.0)
    resp_bytes = np.maximum(_col(df, "dbytes"), 0.0)
    total_bytes = orig_bytes + resp_bytes
    orig_pkts = np.maximum(_col(df, "spkts"), 0.0)
    resp_pkts = np.maximum(_col(df, "dpkts"), 0.0)
    total_pkts = orig_pkts + resp_pkts

    orig_mean = np.maximum(_col(df, "smean"), np.divide(orig_bytes, np.maximum(orig_pkts, 1.0)))
    resp_mean = np.maximum(_col(df, "dmean"), np.divide(resp_bytes, np.maximum(resp_pkts, 1.0)))

    orig_ip_bytes = orig_bytes + orig_pkts * 40.0
    resp_ip_bytes = resp_bytes + resp_pkts * 40.0
    total_ip_bytes = orig_ip_bytes + resp_ip_bytes

    sload = np.maximum(_col(df, "sload"), 0.0) / 8.0  # bits/s -> bytes/s
    dload = np.maximum(_col(df, "dload"), 0.0) / 8.0
    rate = np.maximum(_col(df, "rate"), np.divide(total_pkts, safe_dur))
    sinpkt = np.maximum(_col(df, "sinpkt"), 0.0)
    dinpkt = np.maximum(_col(df, "dinpkt"), 0.0)
    mean_iat_ms = np.where(
        (sinpkt + dinpkt) > 0,
        0.5 * (sinpkt + dinpkt),
        (dur * 1000.0) / np.maximum(total_pkts, 1.0),
    )

    sjit = np.maximum(_col(df, "sjit"), 0.0)
    djit = np.maximum(_col(df, "djit"), 0.0)
    synack = np.maximum(_col(df, "synack"), 0.0)
    ackdat = np.maximum(_col(df, "ackdat"), 0.0)
    tcprtt = np.maximum(_col(df, "tcprtt"), 0.0)
    sloss = np.maximum(_col(df, "sloss"), 0.0)
    dloss = np.maximum(_col(df, "dloss"), 0.0)

    ct_srv_dst = np.maximum(_col(df, "ct_srv_dst"), 1.0)
    ct_dst_ltm = np.maximum(_col(df, "ct_dst_ltm"), 1.0)
    ct_src_ltm = np.maximum(_col(df, "ct_src_ltm"), 1.0)
    ct_src_dport_ltm = np.maximum(_col(df, "ct_src_dport_ltm"), 1.0)
    ct_dst_src_ltm = np.maximum(_col(df, "ct_dst_src_ltm"), 1.0)

    is_sm_ips_ports = _col(df, "is_sm_ips_ports")
    sttl = _col_opt(df, "sttl")
    dttl = _col_opt(df, "dttl")
    swin = _col_opt(df, "swin")
    dwin = _col_opt(df, "dwin")
    ct_state_ttl = _col_opt(df, "ct_state_ttl")
    trans_depth = _col(df, "trans_depth")
    resp_body_len = _col(df, "response_body_len")
    ct_flw_http_mthd = _col(df, "ct_flw_http_mthd")

    # Group 1: 基础流与传输层 (0..11) — 缺失端口与内外网标记诚实保留 NaN，零语义碰撞！
    x[:, 0] = dur
    x[:, 1] = proto_ids
    x[:, 2] = service_ids
    x[:, 3] = state_ids
    # 4..9 (src_port_norm, dst_port_norm, dst_port_is_*, is_local_*) 保留 NaN
    x[:, 10] = (is_sm_ips_ports > 0).astype(np.float32)
    x[:, 11] = (sloss + dloss) * 64.0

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
    x[:, 24] = np.where((sload + dload) > 0, sload + dload, total_bytes / safe_dur)
    x[:, 25] = rate
    x[:, 26] = np.where(sload > 0, sload, orig_bytes / safe_dur)
    x[:, 27] = np.where(dload > 0, dload, resp_bytes / safe_dur)
    x[:, 28] = mean_iat_ms
    x[:, 29] = np.where(
        (orig_mean + resp_mean) > 0,
        (orig_mean - resp_mean) / np.maximum(orig_mean + resp_mean, 1e-6),
        0.0,
    )
    x[:, 30] = np.where(
        total_ip_bytes > 0,
        np.maximum(total_ip_bytes - total_bytes, 0.0) / np.maximum(total_ip_bytes, 1e-6),
        0.0,
    )
    x[:, 31] = np.log1p(rate) * np.log1p(ct_dst_ltm)

    # Group 4: TCP 状态与标志位 (32..39)
    is_tcp = (proto_ids == 1).astype(np.float64)
    syn_est = is_tcp * (
        state_series.isin(["INT", "REQ", "S0", "CON", "FIN"]).astype(np.float64)
        + (synack > 0).astype(np.float64)
    )
    ack_est = is_tcp * (
        (ackdat > 0).astype(np.float64) + state_series.isin(["CON", "FIN", "SF"]).astype(np.float64)
    )
    fin_est = is_tcp * state_series.isin(["FIN", "CLO", "SF"]).astype(np.float64)
    rst_est = is_tcp * state_series.isin(["RST", "REJ", "RSTO", "RSTR"]).astype(np.float64)
    psh_est = is_tcp * (orig_pkts > 2).astype(np.float64)
    urg_est = is_tcp * (tcprtt > 0.5).astype(np.float64)

    x[:, 32] = syn_est
    x[:, 33] = ack_est
    x[:, 34] = fin_est
    x[:, 35] = rst_est
    x[:, 36] = psh_est
    x[:, 37] = urg_est
    x[:, 38] = syn_est / (ack_est + 1.0)
    x[:, 39] = rst_est / (total_pkts + 1.0)

    # Group 5: L7 应用层深度上下文 (40..49)
    is_tls = service_series.isin(["ssl", "tls", "https"]).to_numpy(dtype=np.float64)
    is_dns = (service_series == "dns").to_numpy(dtype=np.float64)
    is_http = (
        (service_series == "http") | (ct_flw_http_mthd > 0) | (trans_depth > 0)
    ).to_numpy(dtype=np.float64)
    is_quic = (service_series == "quic").to_numpy(dtype=np.float64)
    x[:, 40] = is_tls
    x[:, 41] = is_tls * np.log1p(orig_mean)
    x[:, 42] = is_dns
    x[:, 43] = is_dns * np.log1p(orig_bytes)
    x[:, 44] = is_http
    x[:, 45] = is_http * (np.log1p(resp_body_len) + 0.5 * ct_flw_http_mthd)
    x[:, 46] = is_quic
    # 47..49 (doh_suspect, ja4_hash_bucket, ja4s_hash_bucket) 保留 NaN

    # Group 6: 精细包长、IAT 抖动、TTL、TCP RTT/窗口与 UNSW 核心状态机特征 (50..68)
    # 50..55 (pkt_len_max/min/std, fwd/bwd_pkt_len_*) 保留 NaN
    x[:, 56] = 0.5 * (sjit + djit)       # iat_std_ms (UNSW 双向包到达抖动毫秒)
    # 57..58 (iat_max_ms, iat_min_ms) 保留 NaN
    x[:, 59] = np.clip(sttl, 0.0, 255.0)
    x[:, 60] = np.clip(dttl, 0.0, 255.0)
    x[:, 61] = tcprtt * 1000.0           # tcp_rtt_ms
    x[:, 62] = synack * 1000.0           # tcp_synack_ms
    x[:, 63] = np.maximum(swin, 0.0)     # init_fwd_win_bytes
    x[:, 64] = np.maximum(dwin, 0.0)     # init_bwd_win_bytes
    # 65..67 (fwd_seg_size_min, active_mean_ms, idle_mean_ms) 保留 NaN
    x[:, 68] = np.maximum(ct_state_ttl, 0.0)

    # Group 7: 滑动窗口与无身份归纳主机图谱 (69..75)
    x[:, 69] = ct_dst_ltm
    # 70..71 (win2s_dst_syn_err_rate, win2s_dst_rej_err_rate) UNSW 无精确 2s SYN/REJ 比例，保留 NaN
    x[:, 72] = ct_src_ltm
    x[:, 73] = np.clip(ct_src_dport_ltm / np.maximum(ct_src_ltm, 1.0), 0.0, 1.0)
    x[:, 74] = np.clip(ct_srv_dst / np.maximum(ct_dst_ltm, 1.0), 0.0, 1.0)
    # 由最近 100 流统计无身份估算目的入度与源出度联合扇出指标
    est_in_deg = np.maximum(ct_dst_ltm / np.maximum(ct_dst_src_ltm, 1.0), 1.0)
    est_out_deg = np.maximum(ct_src_ltm / np.maximum(ct_dst_src_ltm, 1.0), 1.0)
    x[:, 75] = np.log1p(est_out_deg) + np.log1p(est_in_deg)

    # 仅清洗 ±Inf，完整保留 NaN 缺失语义供 GBDT/缺失掩码利用
    x[np.isposinf(x)] = 1e9
    x[np.isneginf(x)] = 0.0
    return x.astype(np.float32, copy=False)


def _map_unsw_labels(df: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
    if "attack_cat" in df.columns:
        raw_series = df["attack_cat"].fillna("Normal").astype(str).str.strip()
        counts = raw_series.value_counts().to_dict()
        mapped = raw_series.str.lower().map(
            lambda s: CLASS_TO_ID[UNSW_TO_CANONICAL.get(s, "Analysis_Other")]
        )
        return mapped.to_numpy(dtype=np.int64), {str(k): int(v) for k, v in counts.items()}
    if "label" in df.columns:
        binary = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int).to_numpy(dtype=np.int64)
        return binary, {"Benign": int((binary == 0).sum()), "Attack": int((binary == 1).sum())}
    raise ValueError("UNSW-NB15 CSV 缺少 `attack_cat` 或 `label` 标签列")


def _extract_unsw_native_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """提取 UNSW-NB15 全部原生 42 维特征（仅基于训练集编码类别特征，避免泄漏）。"""
    drop_cols = {"id", "attack_cat", "label"}
    feature_cols = [c for c in train_df.columns if c not in drop_cols and c in test_df.columns]
    cat_cols = [c for c in ("proto", "service", "state") if c in feature_cols]

    train_out = train_df[feature_cols].copy()
    test_out = test_df[feature_cols].copy()

    for col in cat_cols:
        train_vals = train_out[col].fillna("-").astype(str).str.strip().str.lower()
        test_vals = test_out[col].fillna("-").astype(str).str.strip().str.lower()
        freq = train_vals.value_counts(normalize=True).to_dict()
        train_out[col] = train_vals.map(freq).fillna(0.0).astype(np.float64)
        test_out[col] = test_vals.map(freq).fillna(0.0).astype(np.float64)

    for col in feature_cols:
        train_out[col] = pd.to_numeric(train_out[col], errors="coerce").fillna(0.0)
        test_out[col] = pd.to_numeric(test_out[col], errors="coerce").fillna(0.0)

    x_tr = np.nan_to_num(train_out.to_numpy(dtype=np.float32), nan=0.0, posinf=1e9, neginf=-1e9)
    x_te = np.nan_to_num(test_out.to_numpy(dtype=np.float32), nan=0.0, posinf=1e9, neginf=-1e9)
    return x_tr, x_te, feature_cols


class UnswNb15Adapter(BaseDatasetAdapter):
    """UNSW-NB15 数据集官方分割加载与 76 维特征映射器。"""

    name = "unsw_nb15"

    def load(
        self,
        data_dir: str | Path = "data/raw/unsw_nb15",
        mode: Literal["canonical", "native"] = "canonical",
        max_samples_per_split: int | None = None,
        seed: int = 42,
    ) -> DatasetBundle:
        root = Path(data_dir)
        if root.suffix.lower() == ".npz":
            if not root.is_file():
                raise FileNotFoundError(f"指定的 UNSW-NB15 NPZ 缓存文件不存在: {root}")
            return load_processed_bundle_npz(root)
        default_cache = Path("data/processed/unsw_nb15_canonical.npz")
        if mode == "canonical" and not root.exists() and default_cache.exists():
            return load_processed_bundle_npz(default_cache)

        train_csv = root / "UNSW_NB15_training-set.csv"
        test_csv = root / "UNSW_NB15_testing-set.csv"

        if not train_csv.exists() or not test_csv.exists():
            raise FileNotFoundError(
                f"未找到 UNSW-NB15 数据集文件 ({train_csv}, {test_csv})。"
                "请将官方 CSV 放置于 data/raw/unsw_nb15 目录或通过 --data-dir 指定路径。"
            )

        train_df = pd.read_csv(train_csv, low_memory=False)
        test_df = pd.read_csv(test_csv, low_memory=False)

        if len(test_df) > len(train_df):
            train_df, test_df = test_df, train_df

        if max_samples_per_split is not None:
            if len(train_df) > max_samples_per_split:
                train_df = train_df.sample(n=max_samples_per_split, random_state=seed)
            if len(test_df) > max_samples_per_split:
                test_df = test_df.sample(n=max_samples_per_split, random_state=seed)

        y_train, counts_train = _map_unsw_labels(train_df)
        y_test, _ = _map_unsw_labels(test_df)

        if mode == "canonical":
            x_train = _map_unsw_to_canonical_features(train_df)
            x_test = _map_unsw_to_canonical_features(test_df)
            feature_names = list(CANONICAL_FEATURES)
        else:
            x_train, x_test, feature_names = _extract_unsw_native_features(train_df, test_df)

        return DatasetBundle(
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            feature_names=feature_names,
            class_names=list(CANONICAL_CLASSES),
            dataset_name=f"unsw_nb15_{mode}",
            raw_label_counts=counts_train,
        )
