"""CICFlowMeter 全系列 76 维零碰撞特征映射工具与 CIC-DDoS2019 适配器 (v2.0)。

核心特性：
  - 统一兼容 CIC-DDoS2019 / CSE-CIC-IDS2018 / CIC-IDS2017 三套 CICFlowMeter 列名；
  - 彻底消除槽位冲突：缺失字段（如 TTL / TCP RTT / JA4 / 缺失的 Src Port）诚实置为 `NaN`；
  - 无损恢复 CIC 金牌高判别特征：`Init Fwd/Bwd Win Byts`, `Fwd Seg Size Min`, `Pkt Len Max/Min/Std`,
    `Fwd/Bwd Pkt Len Max/Std`, `Flow IAT Std/Max/Min`, `Active/Idle Mean`；
  - 在未降采样原始流块上按真实 `Timestamp` 计算 2s 并发流突发密度、SYN/RST 比例与 10s 归纳图谱扇出；
  - 零落盘流式读取 `.zip` 归档（无需解压 38 GB 原始 CSV），支持压缩 `.npz` 毫秒缓存。
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal, overload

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

# 流式读取 CICFlowMeter CSV 时加载的最小完备列集合（忽略大字符串列如 Flow ID / SimillarHTTP）
CIC_USEFUL_COL_LOWER: frozenset[str] = frozenset(
    {
        "timestamp",
        "source ip",
        "src ip",
        "destination ip",
        "dst ip",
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
        "fwd packet length max",
        "fwd pkt len max",
        "fwd packet length mean",
        "fwd pkt len mean",
        "fwd packet length std",
        "fwd pkt len std",
        "bwd packet length mean",
        "bwd pkt len mean",
        "bwd packet length std",
        "bwd pkt len std",
        "max packet length",
        "pkt len max",
        "min packet length",
        "pkt len min",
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
        "flow iat max",
        "flow iat min",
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
        "fwd seg size min",
        "min_seg_size_forward",
        "subflow fwd packets",
        "subflow fwd pkts",
        "subflow bwd packets",
        "subflow bwd pkts",
        "down/up ratio",
        "active mean",
        "idle mean",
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


def _pick_numeric(
    df: pd.DataFrame,
    candidates: tuple[str, ...],
    default: float = 0.0,
) -> np.ndarray:
    col_lookup = {c.lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower()
        if key in col_lookup:
            series = pd.to_numeric(df[col_lookup[key]], errors="coerce")
            return series.replace([np.inf, -np.inf], np.nan).fillna(default).to_numpy(dtype=np.float64)
    return np.full(len(df), default, dtype=np.float64)


def _pick_numeric_opt(df: pd.DataFrame, candidates: tuple[str, ...]) -> tuple[np.ndarray, bool]:
    """读取可选数值列；缺失列或非有限值保持 np.nan，返回 (数组, 列是否存在)。"""
    col_lookup = {c.lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower()
        if key in col_lookup:
            series = pd.to_numeric(df[col_lookup[key]], errors="coerce")
            arr = series.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
            return arr, True
    return np.full(len(df), np.nan, dtype=np.float64), False


def _pick_str_opt(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series | None:
    col_lookup = {c.lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower()
        if key in col_lookup:
            return df[col_lookup[key]].fillna("").astype(str).str.strip()
    return None


def _fast_parse_timestamps_sec(ts_series: pd.Series) -> np.ndarray:
    """Cython 向量化快速解析 CIC 时间戳为 Unix 秒（避免 format='mixed' 逐行 Python 回退）。"""
    sample = ""
    for val in ts_series.head(50):
        s = str(val).strip()
        if s and s.lower() != "timestamp" and any(ch.isdigit() for ch in s):
            sample = s
            break
    if not sample:
        return np.full(len(ts_series), np.nan, dtype=np.float64)

    # 优先用显式 C 向量化格式解析（比 format='mixed' 快 50~100 倍）
    candidate_formats: list[str] = []
    if "-" in sample and "." in sample:
        candidate_formats = ["%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"]
    elif "-" in sample:
        candidate_formats = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"]
    elif "/" in sample:
        candidate_formats = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M"]

    parsed: pd.Series | None = None
    for fmt in candidate_formats:
        cand = pd.to_datetime(ts_series, format=fmt, errors="coerce")
        if float(cand.notna().mean()) >= 0.5:
            parsed = cand
            break
    if parsed is None:
        parsed = pd.to_datetime(ts_series, format="mixed", dayfirst=True, errors="coerce")

    valid = parsed.notna().to_numpy()
    # 兼容 pandas 2/3 不同时间精度（ns/us/s），统一转为 float64 秒
    unit_ns = parsed.astype("datetime64[ns]").astype("int64").to_numpy()
    return np.where(valid, unit_ns / 1e9, np.nan)


def _causal_group_window_stats(
    ts_sec: np.ndarray,
    valid_ts: np.ndarray,
    group_codes: np.ndarray,
    window_sec: float,
    syn_only: np.ndarray | None = None,
    rst: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """O(N log N) 全向量化严格因果滚动窗 [t - W, t] 统计（仅看过去与当前流，绝不使用未来流）。

    与 C++20 `StreamFeatureAggregator` 的因果淘汰语义严格等价。
    """
    n = len(ts_sec)
    cnt_out = np.full(n, np.nan, dtype=np.float64)
    syn_out = np.full(n, np.nan, dtype=np.float64) if syn_only is not None else None
    rst_out = np.full(n, np.nan, dtype=np.float64) if rst is not None else None

    valid_idx = np.flatnonzero(valid_ts)
    if len(valid_idx) == 0:
        return cnt_out, syn_out, rst_out

    v_ts = ts_sec[valid_idx]
    v_grp = group_codes[valid_idx].astype(np.int64)
    # 稳定排序：按 (group_code, ts, 原始顺序)，确保同时间戳按到达顺序严格因果累计
    order = np.lexsort((np.arange(len(valid_idx)), v_ts, v_grp))
    s_idx = valid_idx[order]
    s_ts = v_ts[order]
    s_grp = v_grp[order]

    # 计算每个分组在排序数组中的起始边界，防跨组越界
    grp_change = np.empty(len(s_grp), dtype=bool)
    grp_change[0] = True
    grp_change[1:] = s_grp[1:] != s_grp[:-1]
    grp_starts = np.maximum.accumulate(np.where(grp_change, np.arange(len(s_grp)), 0))

    # 利用组偏移构造单调递增复合键，单次向量化 searchsorted 找到 [t_i - W, t_i] 的最左因果索引
    ts_base = float(np.min(s_ts))
    rel_ts = s_ts - ts_base
    span = max(float(np.max(rel_ts)) + window_sec + 100.0, 1e6)
    comp = s_grp.astype(np.float64) * (span * 2.0) + rel_ts
    left = np.searchsorted(comp, comp - window_sec, side="left")
    left = np.maximum(left, grp_starts)

    pos = np.arange(len(s_idx), dtype=np.int64)
    counts = (pos - left + 1).astype(np.float64)
    cnt_out[s_idx] = counts

    if syn_only is not None and syn_out is not None:
        s_syn = syn_only[s_idx]
        csum_syn = np.concatenate([[0.0], np.cumsum(s_syn)])
        syn_sum = csum_syn[pos + 1] - csum_syn[left]
        syn_out[s_idx] = syn_sum / np.maximum(counts, 1.0)

    if rst is not None and rst_out is not None:
        s_rst = rst[s_idx]
        csum_rst = np.concatenate([[0.0], np.cumsum(s_rst)])
        rst_sum = csum_rst[pos + 1] - csum_rst[left]
        rst_out[s_idx] = rst_sum / np.maximum(counts, 1.0)

    return cnt_out, syn_out, rst_out


def _causal_unique_partner_count(
    ts_sec: np.ndarray,
    valid_ts: np.ndarray,
    group_codes: np.ndarray,
    partner_codes: np.ndarray,
    window_sec: float,
    eval_indices: np.ndarray | None = None,
) -> np.ndarray:
    """均摊 O(N) 精确严格因果滚动窗 [t - W, t] 内每组唯一对端数（如 2s 唯一目的端口数、10s 出度/入度）。

    采用与 C++20 `StreamFeatureAggregator` 完全一致的双指针 + 引用计数字典淘汰算法，
    单次线性扫描完成全块统计，避免高并发 DDoS 长窗口重复切片排序，且绝不读取未来记录。
    """
    _ = eval_indices  # 均摊 O(N) 线性扫描无需子集切片，直接产出全块精确因果计数
    n = len(ts_sec)
    out = np.full(n, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(valid_ts)
    if len(valid_idx) == 0:
        return out

    v_ts = ts_sec[valid_idx]
    v_grp = group_codes[valid_idx].astype(np.int64)
    v_ptr = partner_codes[valid_idx].astype(np.int64)
    order = np.lexsort((np.arange(len(valid_idx)), v_ts, v_grp))
    s_idx = valid_idx[order]
    s_ts = v_ts[order].tolist()
    s_grp = v_grp[order].tolist()
    s_ptr = v_ptr[order].tolist()

    m = len(s_idx)
    res = np.empty(m, dtype=np.float64)
    refcnt: dict[int, int] = {}
    left = 0
    cur_grp = s_grp[0]

    for right in range(m):
        g = s_grp[right]
        if g != cur_grp:
            refcnt.clear()
            left = right
            cur_grp = g

        t_now = s_ts[right]
        p_now = s_ptr[right]
        refcnt[p_now] = refcnt.get(p_now, 0) + 1

        cutoff = t_now - window_sec
        while left < right and s_ts[left] < cutoff:
            p_old = s_ptr[left]
            c = refcnt[p_old] - 1
            if c <= 0:
                del refcnt[p_old]
            else:
                refcnt[p_old] = c
            left += 1

        res[right] = float(len(refcnt))

    out[s_idx] = res
    return out


def _compute_temporal_context(
    df: pd.DataFrame,
    eval_indices: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """在未降采样原始流块上按真实 Timestamp 提取严格因果滚动窗 [t-2s, t] / [t-10s, t] 上下文。

    严格因果保证：第 i 条流仅使用到达时间在 [t_i - W, t_i] 且不晚于自身的历史记录，
    绝不访问任何未来记录或标签列，与在线 C++20 `StreamFeatureAggregator` 语义一致。
    """
    n = len(df)
    ctx: dict[str, np.ndarray] = {}
    if n == 0:
        return ctx

    ts_series = _pick_str_opt(df, ("Timestamp",))
    if ts_series is None:
        return ctx

    ts_sec = _fast_parse_timestamps_sec(ts_series)
    valid_ts = np.isfinite(ts_sec)
    if float(valid_ts.mean()) < 0.5:
        return ctx

    dst_port = np.clip(
        _pick_numeric(df, ("Destination Port", "Dst Port"), default=0.0), 0.0, 65535.0
    ).astype(np.int64)
    syn_cnt = np.maximum(_pick_numeric(df, ("SYN Flag Count", "SYN Flag Cnt")), 0.0)
    ack_cnt = np.maximum(_pick_numeric(df, ("ACK Flag Count", "ACK Flag Cnt")), 0.0)
    rst_cnt = np.maximum(_pick_numeric(df, ("RST Flag Count", "RST Flag Cnt")), 0.0)
    is_syn_only = ((syn_cnt > 0) & (ack_cnt == 0)).astype(np.float64)
    is_rst = (rst_cnt > 0).astype(np.float64)

    src_ip = _pick_str_opt(df, ("Source IP", "Src IP"))
    dst_ip = _pick_str_opt(df, ("Destination IP", "Dst IP"))

    if dst_ip is not None and src_ip is not None:
        src_codes = pd.Categorical(src_ip).codes.astype(np.int64)
        dst_codes = pd.Categorical(dst_ip).codes.astype(np.int64)

        # 2s 严格因果目的主机窗口
        dst_cnt, dst_syn_rate, dst_rst_rate = _causal_group_window_stats(
            ts_sec, valid_ts, dst_codes, window_sec=2.0, syn_only=is_syn_only, rst=is_rst
        )
        # 2s 严格因果源主机窗口与唯一目的端口比
        src_cnt, _, _ = _causal_group_window_stats(ts_sec, valid_ts, src_codes, window_sec=2.0)
        src_uniq_dp = _causal_unique_partner_count(
            ts_sec, valid_ts, src_codes, dst_port, window_sec=2.0, eval_indices=eval_indices
        )
        src_uniq_dport_rate = np.clip(src_uniq_dp / np.maximum(src_cnt, 1.0), 0.0, 1.0)

        # 2s 严格因果同目的主机同目的端口集中度
        dst_port_pair = dst_codes * 70000 + dst_port
        dst_same_port, _, _ = _causal_group_window_stats(
            ts_sec, valid_ts, dst_port_pair, window_sec=2.0
        )
        same_srv_rate = np.clip(dst_same_port / np.maximum(dst_cnt, 1.0), 0.0, 1.0)

        # 10s 严格因果无身份归纳主机图谱（源出度 + 目的入度）
        out_deg = _causal_unique_partner_count(
            ts_sec, valid_ts, src_codes, dst_codes, window_sec=10.0, eval_indices=eval_indices
        )
        in_deg = _causal_unique_partner_count(
            ts_sec, valid_ts, dst_codes, src_codes, window_sec=10.0, eval_indices=eval_indices
        )
        fanout = np.log1p(out_deg) + np.log1p(in_deg)

        ctx["win2s_dst_conn_cnt"] = dst_cnt
        ctx["win2s_dst_syn_err_rate"] = dst_syn_rate if dst_syn_rate is not None else np.full(n, np.nan)
        ctx["win2s_dst_rej_err_rate"] = dst_rst_rate if dst_rst_rate is not None else np.full(n, np.nan)
        ctx["win2s_src_conn_cnt"] = src_cnt
        ctx["win2s_src_uniq_dport_rate"] = src_uniq_dport_rate
        ctx["win100_dst_same_srv_rate"] = same_srv_rate
        ctx["win10s_inductive_host_fanout"] = fanout
    else:
        # 仅含 Timestamp 无 IP（如 CSE-CIC-IDS2018 9/10 文件）：按严格因果 [t-2s, t] 统计同目的端口与全局突发
        port_cnt, port_syn_rate, port_rst_rate = _causal_group_window_stats(
            ts_sec, valid_ts, dst_port, window_sec=2.0, syn_only=is_syn_only, rst=is_rst
        )
        all_group = np.zeros(n, dtype=np.int64)
        win_tot, _, _ = _causal_group_window_stats(ts_sec, valid_ts, all_group, window_sec=2.0)
        same_srv_rate = np.clip(port_cnt / np.maximum(win_tot, 1.0), 0.0, 1.0)

        ctx["win2s_dst_conn_cnt"] = port_cnt
        ctx["win2s_dst_syn_err_rate"] = port_syn_rate if port_syn_rate is not None else np.full(n, np.nan)
        ctx["win2s_dst_rej_err_rate"] = port_rst_rate if port_rst_rate is not None else np.full(n, np.nan)
        ctx["win100_dst_same_srv_rate"] = same_srv_rate

    return ctx


def map_cicflowmeter_to_canonical(
    df: pd.DataFrame,
    temporal_ctx: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """将 CICFlowMeter 78~88 维流特征无损映射至 Modern NIDS v2.0 统一 76 维零碰撞特征空间。

    完整兼容 CIC-DDoS2019、CSE-CIC-IDS2018 与 CIC-IDS2017 三种列命名风格，
    跨库不存在的物理字段严格置为 `NaN`（零语义污染）。
    """
    df = _normalize_cic_columns(df)
    n = len(df)
    x = np.full((n, CANONICAL_FEATURE_DIM), np.nan, dtype=np.float32)
    if n == 0:
        return x

    if temporal_ctx is None:
        temporal_ctx = _compute_temporal_context(df)

    dur_us = np.maximum(_pick_numeric(df, ("Flow Duration",)), 0.0)
    dur = dur_us / 1e6
    safe_dur = np.maximum(dur, 1e-4)

    proto_raw = _pick_numeric(df, ("Protocol",), default=6.0)
    proto_ids = np.array([encode_protocol(int(v)) for v in proto_raw], dtype=np.float64)

    src_port_opt, has_src_port = _pick_numeric_opt(df, ("Source Port", "Src Port"))
    dst_port = np.clip(_pick_numeric(df, ("Destination Port", "Dst Port"), default=0.0), 0.0, 65535.0)

    service_ids = np.zeros(n, dtype=np.float64)
    port_to_svc = {
        80: 1, 8080: 1, 443: 2, 8443: 2, 53: 3, 22: 4, 21: 5, 20: 6, 25: 7,
        110: 8, 143: 9, 123: 10, 161: 11, 389: 12, 445: 13, 3389: 15, 23: 16,
        3306: 18, 1433: 19, 137: 20, 138: 20, 139: 20, 1900: 21, 69: 22,
    }
    for port, sid in port_to_svc.items():
        service_ids[dst_port == port] = sid
    is_quic = (proto_ids == 2) & (dst_port == 443)
    service_ids[is_quic] = 25.0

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

    # Group 1: 基础流与传输层 (0..11) — 零语义冲突！
    x[:, 0] = dur
    x[:, 1] = proto_ids
    x[:, 2] = service_ids
    x[:, 3] = conn_state_ids
    if has_src_port:
        src_p_clean = np.clip(src_port_opt, 0.0, 65535.0)
        x[:, 4] = src_p_clean / 65535.0
        x[:, 10] = np.where(
            np.isfinite(src_p_clean),
            ((src_p_clean > 0) & (src_p_clean == dst_port)).astype(np.float64),
            np.nan,
        )
    x[:, 5] = dst_port / 65535.0
    x[:, 6] = ((dst_port > 0) & (dst_port <= 1023)).astype(np.float64)
    x[:, 7] = (dst_port >= 49152).astype(np.float64)
    # 8, 9 (is_local_orig, is_local_resp) 与 11 (missed_bytes) 在 CIC 中缺失，诚实保留 NaN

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
    win2s_proxy = temporal_ctx.get("win2s_dst_conn_cnt")
    burst_count = (
        np.nan_to_num(win2s_proxy, nan=1.0)
        if win2s_proxy is not None
        else np.maximum(1.0 + iat_std_ms, 1.0)
    )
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
    x[:, 31] = np.log1p(pps) * np.log1p(np.maximum(burst_count, 0.0))

    # Group 4: TCP 状态与标志位 (32..39)
    x[:, 32] = syn_cnt
    x[:, 33] = ack_cnt
    x[:, 34] = fin_cnt
    x[:, 35] = rst_cnt
    x[:, 36] = psh_cnt
    x[:, 37] = urg_cnt
    x[:, 38] = syn_cnt / (ack_cnt + 1.0)
    x[:, 39] = rst_cnt / (total_pkts + 1.0)

    # Group 5: L7 应用层深度上下文 (40..49)
    pkt_var = np.maximum(_pick_numeric(df, ("Packet Length Variance", "Pkt Len Var")), 0.0)
    pkt_ent_proxy = np.log1p(np.sqrt(pkt_var))
    x[:, 40] = (service_ids == 2).astype(np.float64)
    x[:, 41] = x[:, 40] * pkt_ent_proxy
    x[:, 42] = (service_ids == 3).astype(np.float64)
    x[:, 43] = x[:, 42] * pkt_ent_proxy
    x[:, 44] = (service_ids == 1).astype(np.float64)
    x[:, 45] = x[:, 44] * pkt_ent_proxy
    x[:, 46] = is_quic.astype(np.float64)
    # 47..49 (doh_suspect, ja4_hash_bucket, ja4s_hash_bucket) 保留 NaN

    # Group 6: CIC 金牌包长分布、IAT 动力学、TCP 初始窗口、最小段长与活跃/空闲时间 (50..68)
    pkt_max, has_pmax = _pick_numeric_opt(df, ("Max Packet Length", "Pkt Len Max"))
    pkt_min, has_pmin = _pick_numeric_opt(df, ("Min Packet Length", "Pkt Len Min"))
    pkt_std, has_pstd = _pick_numeric_opt(df, ("Packet Length Std", "Pkt Len Std"))
    fwd_max, has_fmax = _pick_numeric_opt(df, ("Fwd Packet Length Max", "Fwd Pkt Len Max"))
    fwd_std, has_fstd = _pick_numeric_opt(df, ("Fwd Packet Length Std", "Fwd Pkt Len Std"))
    bwd_std, has_bstd = _pick_numeric_opt(df, ("Bwd Packet Length Std", "Bwd Pkt Len Std"))
    iat_max, has_imax = _pick_numeric_opt(df, ("Flow IAT Max",))
    iat_min, has_imin = _pick_numeric_opt(df, ("Flow IAT Min",))
    init_fwd_win, has_fwin = _pick_numeric_opt(
        df, ("Init Fwd Win Bytes", "Init_Win_bytes_forward", "Init Fwd Win Byts")
    )
    init_bwd_win, has_bwin = _pick_numeric_opt(
        df, ("Init Bwd Win Bytes", "Init_Win_bytes_backward", "Init Bwd Win Byts")
    )
    fwd_seg_min, has_fseg = _pick_numeric_opt(df, ("Fwd Seg Size Min", "min_seg_size_forward"))
    act_mean, has_act = _pick_numeric_opt(df, ("Active Mean",))
    idl_mean, has_idl = _pick_numeric_opt(df, ("Idle Mean",))

    if has_pmax:
        x[:, 50] = np.maximum(pkt_max, 0.0)
    if has_pmin:
        x[:, 51] = np.maximum(pkt_min, 0.0)
    if has_pstd:
        x[:, 52] = np.maximum(pkt_std, 0.0)
    if has_fmax:
        x[:, 53] = np.maximum(fwd_max, 0.0)
    if has_fstd:
        x[:, 54] = np.maximum(fwd_std, 0.0)
    if has_bstd:
        x[:, 55] = np.maximum(bwd_std, 0.0)
    x[:, 56] = iat_std_ms
    if has_imax:
        x[:, 57] = np.maximum(iat_max, 0.0) / 1000.0
    if has_imin:
        x[:, 58] = np.maximum(iat_min, 0.0) / 1000.0
    # 59..62 (src_ttl, dst_ttl, tcp_rtt_ms, tcp_synack_ms) 在 CIC 中缺失，诚实保留 NaN
    if has_fwin:
        # CIC 中 -1 表示非 TCP 或未记录窗口，转为 NaN 而非混淆为 0
        x[:, 63] = np.where(init_fwd_win >= 0.0, init_fwd_win, np.nan)
    if has_bwin:
        x[:, 64] = np.where(init_bwd_win >= 0.0, init_bwd_win, np.nan)
    if has_fseg:
        x[:, 65] = np.where(fwd_seg_min >= 0.0, fwd_seg_min, np.nan)
    if has_act:
        x[:, 66] = np.maximum(act_mean, 0.0) / 1000.0
    if has_idl:
        x[:, 67] = np.maximum(idl_mean, 0.0) / 1000.0
    # 68 (ct_state_ttl) 在 CIC 中缺失，诚实保留 NaN

    # Group 7: 滑动时间窗与无身份归纳主机图谱 (69..75)
    # 优先使用未降采样时间块计算出的真实 2s/10s 上下文，缺失字段保留 NaN 杜绝语义污染
    if "win2s_dst_conn_cnt" in temporal_ctx:
        x[:, 69] = temporal_ctx["win2s_dst_conn_cnt"]
    if "win2s_dst_syn_err_rate" in temporal_ctx:
        x[:, 70] = temporal_ctx["win2s_dst_syn_err_rate"]
    if "win2s_dst_rej_err_rate" in temporal_ctx:
        x[:, 71] = temporal_ctx["win2s_dst_rej_err_rate"]
    if "win2s_src_conn_cnt" in temporal_ctx:
        x[:, 72] = temporal_ctx["win2s_src_conn_cnt"]
    if "win2s_src_uniq_dport_rate" in temporal_ctx:
        x[:, 73] = temporal_ctx["win2s_src_uniq_dport_rate"]
    if "win100_dst_same_srv_rate" in temporal_ctx:
        x[:, 74] = temporal_ctx["win100_dst_same_srv_rate"]
    if "win10s_inductive_host_fanout" in temporal_ctx:
        x[:, 75] = temporal_ctx["win10s_inductive_host_fanout"]

    x[np.isposinf(x)] = 1e9
    x[np.isneginf(x)] = 0.0
    return x.astype(np.float32, copy=False)


def _find_label_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        if col.strip().lower() in ("label", "attack", "class"):
            return col
    raise ValueError(f"CIC 数据文件缺少 Label 列，当前列: {list(df.columns[:10])}")


@overload
def stream_sample_cic_zip_to_canonical(
    zip_path: Path,
    label_mapper: Callable[[str], int],
    per_raw_label_cap: int | None = 25000,
    per_member_benign_cap: int | None = 25000,
    max_chunks_per_member: int | None = None,
    chunksize: int = 120_000,
    seed: int = 42,
    skip_members: tuple[str, ...] = (),
    return_metadata: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]: ...


@overload
def stream_sample_cic_zip_to_canonical(
    zip_path: Path,
    label_mapper: Callable[[str], int],
    per_raw_label_cap: int | None = 25000,
    per_member_benign_cap: int | None = 25000,
    max_chunks_per_member: int | None = None,
    chunksize: int = 120_000,
    seed: int = 42,
    skip_members: tuple[str, ...] = (),
    *,
    return_metadata: Literal[True],
) -> tuple[np.ndarray, np.ndarray, dict[str, int], np.ndarray, np.ndarray]: ...


def stream_sample_cic_zip_to_canonical(
    zip_path: Path,
    label_mapper: Callable[[str], int],
    per_raw_label_cap: int | None = 25000,
    per_member_benign_cap: int | None = 25000,
    max_chunks_per_member: int | None = None,
    chunksize: int = 120_000,
    seed: int = 42,
    skip_members: tuple[str, ...] = (),
    return_metadata: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, dict[str, int]]
    | tuple[np.ndarray, np.ndarray, dict[str, int], np.ndarray, np.ndarray]
):
    """流式读取 `.zip` 内全部 CICFlowMeter CSV，跨块传递 10 秒尾部状态后计算事件时间因果窗口特征。

    当 `per_raw_label_cap=None` 且 `per_member_benign_cap=None` 时为无上限全量读取模式；
    当 `return_metadata=True` 时，额外返回 `(timestamps_sec, member_ids)` 供带隔离带的时序切分使用。
    """
    rng = np.random.default_rng(seed)
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []
    mem_chunks: list[np.ndarray] = []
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

        for mem_idx, info in enumerate(sorted(members, key=lambda i: i.file_size)):
            member_benign_taken = 0
            carry_df: pd.DataFrame | None = None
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
                            if per_member_benign_cap is None:
                                chosen = idx_arr
                            else:
                                rem = per_member_benign_cap - member_benign_taken
                                if rem <= 0:
                                    continue
                                take = min(len(idx_arr), max(1, min(rem, max(2000, rem // 4))))
                                chosen = (
                                    rng.choice(idx_arr, size=take, replace=False)
                                    if len(idx_arr) > take
                                    else idx_arr
                                )
                            member_benign_taken += len(chosen)
                        else:
                            if per_raw_label_cap is None:
                                chosen = idx_arr
                            else:
                                rem = per_raw_label_cap - global_raw_counts[lbl_str]
                                if rem <= 0:
                                    continue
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

                    # 维护跨 chunk 尾部 10 秒上下文（有界上限 20,000 行）
                    ts_col_chunk = _pick_str_opt(chunk, ("Timestamp",))
                    ts_chunk_sec = (
                        _fast_parse_timestamps_sec(ts_col_chunk)
                        if ts_col_chunk is not None
                        else np.full(len(chunk), np.nan, dtype=np.float64)
                    )
                    valid_ts_chunk = np.isfinite(ts_chunk_sec)
                    if np.any(valid_ts_chunk):
                        tail_cut = float(np.max(ts_chunk_sec[valid_ts_chunk])) - 10.0
                        tail_idx = np.flatnonzero(valid_ts_chunk & (ts_chunk_sec >= tail_cut))
                        if len(tail_idx) > 20_000:
                            tail_idx = tail_idx[-20_000:]
                        next_carry: pd.DataFrame | None = chunk.iloc[tail_idx].reset_index(drop=True)
                    else:
                        next_carry = None

                    if not selected_indices:
                        carry_df = next_carry
                        if (
                            per_raw_label_cap is not None
                            and info.file_size > 2_000_000_000
                            and chunk_idx >= 8
                        ):
                            break
                        continue

                    keep = np.concatenate(selected_indices)
                    # 将上一 chunk 尾部 10 秒拼接到当前 chunk 之前，避免 chunk 边界窗口被重置
                    if carry_df is not None and len(carry_df) > 0:
                        prefix_len = len(carry_df)
                        ctx_df = pd.concat([carry_df, chunk], ignore_index=True)
                    else:
                        prefix_len = 0
                        ctx_df = chunk
                    full_ctx = _compute_temporal_context(ctx_df, eval_indices=keep + prefix_len)
                    sub_ctx = {k: v[keep + prefix_len] for k, v in full_ctx.items()}
                    carry_df = next_carry

                    sub_df = chunk.iloc[keep].reset_index(drop=True)
                    sub_lbl = raw_lbl.iloc[keep]
                    x_sub = map_cicflowmeter_to_canonical(sub_df, temporal_ctx=sub_ctx)
                    y_sub = sub_lbl.map(label_mapper).to_numpy(dtype=np.int64)
                    x_chunks.append(x_sub)
                    y_chunks.append(y_sub)

                    if return_metadata:
                        ts_col = _pick_str_opt(sub_df, ("Timestamp",))
                        if ts_col is not None:
                            ts_sub = _fast_parse_timestamps_sec(ts_col)
                        else:
                            ts_sub = np.arange(len(sub_df), dtype=np.float64) + chunk_idx * float(chunksize)
                        ts_chunks.append(ts_sub)
                        mem_chunks.append(np.full(len(sub_df), mem_idx, dtype=np.int32))

    if not x_chunks:
        raise RuntimeError(f"未能从归档 {zip_path} 中提取到有效样本")

    x_all = np.vstack(x_chunks).astype(np.float32, copy=False)
    y_all = np.concatenate(y_chunks).astype(np.int64, copy=False)
    if return_metadata:
        return (
            x_all,
            y_all,
            dict(global_raw_counts),
            np.concatenate(ts_chunks).astype(np.float64, copy=False),
            np.concatenate(mem_chunks).astype(np.int32, copy=False),
        )
    return x_all, y_all, dict(global_raw_counts)


def save_processed_bundle_npz(bundle: DatasetBundle, npz_path: str | Path) -> Path:
    """将处理完成的 DatasetBundle（含采样来源与归档 provenance）持久化为高压缩 float32 NPZ 缓存。"""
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
                    "provenance": bundle.provenance,
                },
                ensure_ascii=False,
            )
        ),
    )
    return out


def load_processed_bundle_npz(npz_path: str | Path) -> DatasetBundle:
    """从压缩 NPZ 缓存秒级恢复 DatasetBundle 与其来源 provenance 元数据。"""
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
            provenance=dict(meta.get("provenance", {})),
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
    """将 CIC-DDoS2019 原始标签映射至统一 10 类威胁体系。"""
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
        if root.is_file() and root.suffix.lower() == ".npz":
            return load_processed_bundle_npz(root)
        default_cache = Path("data/processed/cicddos2019_canonical.npz")
        if mode == "canonical" and not root.exists() and default_cache.exists():
            return load_processed_bundle_npz(default_cache)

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
