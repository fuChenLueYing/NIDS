"""Zeek JSONL 实时流特征提取器 (v2.0，与 C++20 `StreamFeatureAggregator` 76 维逐位等价)。

同时支持：
  1. Python 原生 O(1) 2s 短窗 + 10s 无身份归纳主机图谱 + 100 流环形窗提取（适配实时 FastAPI 服务）；
  2. 离线批量调用编译后的 C++20 `nids-core aggregate-zeek` 进行超高速批量聚合。
"""

from __future__ import annotations

import heapq
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nids.features.schema import (
    CANONICAL_FEATURE_DIM,
    CANONICAL_FEATURES,
    encode_conn_state,
    encode_protocol,
    encode_service,
    fnv1a_hash_bucket,
)

_SYN_ERR_STATES = frozenset({"S0", "S1", "S2", "S3", "SH"})
_REJ_ERR_STATES = frozenset({"REJ", "RSTO", "RSTR", "RSTOS0", "RSTRH"})


def _sanitize_meta_str(val: object, default: str = "", max_len: int = 128) -> str:
    """净化来自外部不可信 Zeek JSON 的字符串元数据（剔除控制字符/换行并限长，防御日志注入）。"""
    if val is None:
        return default
    raw = str(val).replace("\r", "").replace("\n", "").replace("\t", " ").strip()
    cleaned = "".join(ch for ch in raw if ord(ch) >= 32)
    return cleaned[:max_len] if cleaned else default


def _optional_nonneg(rec: dict[str, Any], *keys: str) -> float:
    """读取可选非负遥测字段；缺失、为 None 或 < 0 时返回标准 NaN（零碰撞语义）。"""
    for k in keys:
        if k in rec and rec[k] is not None and rec[k] != "":
            try:
                val = float(rec[k])
            except (TypeError, ValueError):
                continue
            if math.isfinite(val) and val >= 0.0:
                return val
            return math.nan
    return math.nan


@dataclass(slots=True)
class FlowMetadata:
    """单条网络流的告警上下文五元组与加密指纹元数据。"""

    ts: float
    uid: str
    orig_h: str
    orig_p: int
    resp_h: str
    resp_p: int
    proto: str
    service: str
    conn_state: str
    ja4: str = ""
    ja4s: str = ""


class ZeekStreamExtractor:
    """与 C++20 `StreamFeatureAggregator` 逐位一致的事件时间水位线 + 最小堆滑动窗提取器。"""

    def __init__(
        self,
        short_window_sec: float = 2.0,
        conn_window_size: int = 100,
        long_window_sec: float = 10.0,
        use_external_window_hints: bool = False,
    ) -> None:
        self.short_window_sec = short_window_sec
        self.conn_window_size = conn_window_size
        self.long_window_sec = long_window_sec
        self.use_external_window_hints = use_external_window_hints
        self.reset()

    def reset(self) -> None:
        """清空全部滑动窗口与扇出统计状态。"""
        self._seq_counter = 0
        self._has_watermark = False
        self._watermark_ts = 0.0

        # 2s 短窗（最小堆按 (ts, seq) 有序淘汰，兼容乱序到达）
        self._time_window: list[tuple[float, int, str, str, int, str, bool, bool]] = []
        self._dst_conn: dict[str, int] = defaultdict(int)
        self._dst_syn: dict[str, int] = defaultdict(int)
        self._dst_rej: dict[str, int] = defaultdict(int)
        self._src_conn: dict[str, int] = defaultdict(int)
        self._src_dports: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))

        # 10s 主机连接扇出度（源出度与目的入度）
        self._long_window: list[tuple[float, int, str, str]] = []
        self._src_long_dsts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._dst_long_srcs: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

        # 最近 100 条连接环形窗（携带事件时间戳以支持乱序记录的严格因果过滤）
        self._recent_conns: deque[tuple[float, str, str]] = deque()
        self._recent_host_total: dict[str, int] = defaultdict(int)
        self._recent_host_srv: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def _evict_expired(self, watermark_ts: float) -> None:
        cutoff = watermark_ts - self.short_window_sec
        while self._time_window and self._time_window[0][0] < cutoff:
            _, _, orig_h, resp_h, resp_p, _, is_syn, is_rej = heapq.heappop(self._time_window)
            self._dst_conn[resp_h] -= 1
            if is_syn:
                self._dst_syn[resp_h] -= 1
            if is_rej:
                self._dst_rej[resp_h] -= 1
            if self._dst_conn[resp_h] <= 0:
                self._dst_conn.pop(resp_h, None)
                self._dst_syn.pop(resp_h, None)
                self._dst_rej.pop(resp_h, None)

            self._src_conn[orig_h] -= 1
            port_map = self._src_dports[orig_h]
            port_map[resp_p] -= 1
            if port_map[resp_p] <= 0:
                port_map.pop(resp_p, None)
            if self._src_conn[orig_h] <= 0:
                self._src_conn.pop(orig_h, None)
                self._src_dports.pop(orig_h, None)

    def _evict_expired_long(self, watermark_ts: float) -> None:
        cutoff = watermark_ts - self.long_window_sec
        while self._long_window and self._long_window[0][0] < cutoff:
            _, _, orig_h, resp_h = heapq.heappop(self._long_window)

            dst_map = self._src_long_dsts.get(orig_h)
            if dst_map is not None:
                dst_map[resp_h] -= 1
                if dst_map[resp_h] <= 0:
                    dst_map.pop(resp_h, None)
                if not dst_map:
                    self._src_long_dsts.pop(orig_h, None)

            src_map = self._dst_long_srcs.get(resp_h)
            if src_map is not None:
                src_map[orig_h] -= 1
                if src_map[orig_h] <= 0:
                    src_map.pop(orig_h, None)
                if not src_map:
                    self._dst_long_srcs.pop(resp_h, None)

    def extract_record(self, rec: dict[str, Any]) -> tuple[np.ndarray, FlowMetadata]:
        """解析单条 Zeek JSON 字典并返回 (76 维特征向量, 流元数据)。"""
        ts = float(rec.get("ts", 0.0) or 0.0)
        uid = _sanitize_meta_str(rec.get("uid", ""), default="", max_len=64)
        orig_h = _sanitize_meta_str(
            rec.get("orig_h", rec.get("id.orig_h", "0.0.0.0")), default="0.0.0.0", max_len=64
        )
        orig_p = int(rec.get("orig_p", rec.get("id.orig_p", 0)) or 0)
        resp_h = _sanitize_meta_str(
            rec.get("resp_h", rec.get("id.resp_h", "0.0.0.0")), default="0.0.0.0", max_len=64
        )
        resp_p = int(rec.get("resp_p", rec.get("id.resp_p", 0)) or 0)
        proto = _sanitize_meta_str(rec.get("proto", "tcp"), default="tcp", max_len=16)
        service = _sanitize_meta_str(rec.get("service", "unknown"), default="unknown", max_len=32)
        conn_state = _sanitize_meta_str(rec.get("conn_state", "OTH"), default="OTH", max_len=16)
        history = _sanitize_meta_str(rec.get("history", ""), default="", max_len=64)
        ja4 = _sanitize_meta_str(rec.get("ja4", ""), default="", max_len=64)
        ja4s = _sanitize_meta_str(rec.get("ja4s", ""), default="", max_len=64)

        is_in_order = (not self._has_watermark) or (ts >= self._watermark_ts)
        if not self._has_watermark or ts > self._watermark_ts:
            self._watermark_ts = ts
            self._has_watermark = True
        self._evict_expired(self._watermark_ts)
        self._evict_expired_long(self._watermark_ts)
        is_syn = conn_state in _SYN_ERR_STATES
        is_rej = conn_state in _REJ_ERR_STATES
        self._seq_counter += 1
        seq = self._seq_counter

        within_short_wm = ts >= self._watermark_ts - self.short_window_sec
        within_long_wm = ts >= self._watermark_ts - self.long_window_sec

        if within_short_wm:
            heapq.heappush(
                self._time_window, (ts, seq, orig_h, resp_h, resp_p, service, is_syn, is_rej)
            )
            self._dst_conn[resp_h] += 1
            if is_syn:
                self._dst_syn[resp_h] += 1
            if is_rej:
                self._dst_rej[resp_h] += 1
            self._src_conn[orig_h] += 1
            self._src_dports[orig_h][resp_p] += 1

        if within_long_wm:
            heapq.heappush(self._long_window, (ts, seq, orig_h, resp_h))
            self._src_long_dsts[orig_h][resp_h] += 1
            self._dst_long_srcs[resp_h][orig_h] += 1

        cur_dst_cnt = 1
        cur_dst_syn = 1 if is_syn else 0
        cur_dst_rej = 1 if is_rej else 0
        cur_src_cnt = 1
        cur_src_dports = 1
        cur_src_out_deg = 1
        cur_dst_in_deg = 1

        if is_in_order:
            cur_dst_cnt = self._dst_conn[resp_h]
            cur_dst_syn = self._dst_syn[resp_h]
            cur_dst_rej = self._dst_rej[resp_h]
            cur_src_cnt = self._src_conn[orig_h]
            cur_src_dports = len(self._src_dports[orig_h])
            cur_src_out_deg = len(self._src_long_dsts[orig_h])
            cur_dst_in_deg = len(self._dst_long_srcs[resp_h])
        else:
            # 乱序迟到慢路径：严格按 [ts - W, ts] 过滤活窗事件，绝不计入 ev_ts > ts 的相对未来事件
            if within_short_wm:
                cur_dst_cnt = 0
                cur_dst_syn = 0
                cur_dst_rej = 0
                cur_src_cnt = 0
                uniq_dports: set[int] = set()
                low_s = ts - self.short_window_sec
                for ev_ts, _, ev_orig, ev_resp, ev_dport, _, ev_syn, ev_rej in self._time_window:
                    if ev_ts < low_s or ev_ts > ts:
                        continue
                    if ev_resp == resp_h:
                        cur_dst_cnt += 1
                        if ev_syn:
                            cur_dst_syn += 1
                        if ev_rej:
                            cur_dst_rej += 1
                    if ev_orig == orig_h:
                        cur_src_cnt += 1
                        uniq_dports.add(ev_dport)
                cur_src_dports = len(uniq_dports)
            if within_long_wm:
                uniq_dsts: set[str] = set()
                uniq_srcs: set[str] = set()
                low_l = ts - self.long_window_sec
                for ev_ts, _, ev_orig, ev_resp in self._long_window:
                    if ev_ts < low_l or ev_ts > ts:
                        continue
                    if ev_orig == orig_h:
                        uniq_dsts.add(ev_resp)
                    if ev_resp == resp_h:
                        uniq_srcs.add(ev_orig)
                cur_src_out_deg = len(uniq_dsts)
                cur_dst_in_deg = len(uniq_srcs)

        if len(self._recent_conns) >= self.conn_window_size:
            _, old_dst, old_srv = self._recent_conns.popleft()
            self._recent_host_total[old_dst] -= 1
            self._recent_host_srv[old_dst][old_srv] -= 1
            if self._recent_host_srv[old_dst][old_srv] <= 0:
                self._recent_host_srv[old_dst].pop(old_srv, None)
            if self._recent_host_total[old_dst] <= 0:
                self._recent_host_total.pop(old_dst, None)
                self._recent_host_srv.pop(old_dst, None)

        self._recent_conns.append((ts, resp_h, service))
        self._recent_host_total[resp_h] += 1
        self._recent_host_srv[resp_h][service] += 1

        if is_in_order:
            host_tot = self._recent_host_total[resp_h]
            win100_same_srv_rate = (
                self._recent_host_srv[resp_h][service] / host_tot if host_tot > 0 else 0.0
            )
        else:
            host_tot = 0
            srv_tot = 0
            for ev_ts, ev_dst, ev_srv in self._recent_conns:
                if ev_ts <= ts and ev_dst == resp_h:
                    host_tot += 1
                    if ev_srv == service:
                        srv_tot += 1
            win100_same_srv_rate = srv_tot / host_tot if host_tot > 0 else 1.0

        proto_id = encode_protocol(proto)
        service_id = encode_service(service)
        dur = max(float(rec.get("duration", 0.0) or 0.0), 0.0)
        safe_dur = max(dur, 1e-4)
        orig_bytes = max(float(rec.get("orig_bytes", 0.0) or 0.0), 0.0)
        resp_bytes = max(float(rec.get("resp_bytes", 0.0) or 0.0), 0.0)
        total_bytes = orig_bytes + resp_bytes
        orig_pkts = max(float(rec.get("orig_pkts", 0.0) or 0.0), 0.0)
        resp_pkts = max(float(rec.get("resp_pkts", 0.0) or 0.0), 0.0)
        total_pkts = orig_pkts + resp_pkts

        orig_ip_bytes = float(rec.get("orig_ip_bytes", 0.0) or 0.0)
        if orig_ip_bytes <= 0.0:
            orig_ip_bytes = orig_bytes + orig_pkts * 40.0
        resp_ip_bytes = float(rec.get("resp_ip_bytes", 0.0) or 0.0)
        if resp_ip_bytes <= 0.0:
            resp_ip_bytes = resp_bytes + resp_pkts * 40.0

        orig_mean_pkt = orig_bytes / orig_pkts if orig_pkts > 0.0 else 0.0
        resp_mean_pkt = resp_bytes / resp_pkts if resp_pkts > 0.0 else 0.0
        total_ip_bytes = orig_ip_bytes + resp_ip_bytes
        header_bytes = max(total_ip_bytes - total_bytes, 0.0)

        syn_cnt = sum(1.0 for c in history if c in "SsHh")
        ack_cnt = sum(1.0 for c in history if c in "Aa")
        fin_cnt = sum(1.0 for c in history if c in "Ff")
        rst_cnt = sum(1.0 for c in history if c in "Rr")
        psh_cnt = sum(1.0 for c in history if c in "Dd")
        urg_cnt = sum(1.0 for c in history if c in "Qq")

        if self.use_external_window_hints:
            win2s_dst_cnt = float(max(cur_dst_cnt, int(rec.get("win2s_dst_conn_cnt", -1))))
            win2s_dst_syn = float(max(cur_dst_syn, int(rec.get("win2s_dst_syn_err_cnt", -1))))
            win2s_dst_rej = float(max(cur_dst_rej, int(rec.get("win2s_dst_rej_err_cnt", -1))))
            win2s_src_cnt = float(max(cur_src_cnt, int(rec.get("win2s_src_conn_cnt", -1))))
            win2s_src_dports = float(max(cur_src_dports, int(rec.get("win2s_src_uniq_dport_cnt", -1))))
            win10s_src_out_deg = float(max(cur_src_out_deg, int(rec.get("win10s_src_uniq_dst_cnt", -1))))
            win10s_dst_in_deg = float(max(cur_dst_in_deg, int(rec.get("win10s_dst_uniq_src_cnt", -1))))
        else:
            win2s_dst_cnt = float(cur_dst_cnt)
            win2s_dst_syn = float(cur_dst_syn)
            win2s_dst_rej = float(cur_dst_rej)
            win2s_src_cnt = float(cur_src_cnt)
            win2s_src_dports = float(cur_src_dports)
            win10s_src_out_deg = float(cur_src_out_deg)
            win10s_dst_in_deg = float(cur_dst_in_deg)

        bps = total_bytes / safe_dur
        pps = total_pkts / safe_dur
        mean_iat_ms = (dur * 1000.0) / (total_pkts - 1.0) if total_pkts > 1.0 else dur * 1000.0
        pkt_len_asym = (
            (orig_mean_pkt - resp_mean_pkt) / (orig_mean_pkt + resp_mean_pkt)
            if (orig_mean_pkt + resp_mean_pkt) > 0.0
            else 0.0
        )

        f = np.full(CANONICAL_FEATURE_DIM, math.nan, dtype=np.float64)

        # Group 1: 基础流与传输层 (0..11)
        f[0] = dur
        f[1] = float(proto_id)
        f[2] = float(service_id)
        f[3] = float(encode_conn_state(conn_state))
        f[4] = min(max(orig_p, 0), 65535) / 65535.0
        f[5] = min(max(resp_p, 0), 65535) / 65535.0
        f[6] = 1.0 if 0 < resp_p <= 1023 else 0.0
        f[7] = 1.0 if resp_p >= 49152 else 0.0
        f[8] = 1.0 if bool(rec.get("local_orig", False)) else 0.0
        f[9] = 1.0 if bool(rec.get("local_resp", False)) else 0.0
        f[10] = 1.0 if (orig_h and orig_h == resp_h and orig_p == resp_p) else 0.0
        f[11] = max(float(rec.get("missed_bytes", 0.0) or 0.0), 0.0)

        # Group 2: 流量体量与双向不对称 (12..23)
        f[12] = orig_bytes
        f[13] = resp_bytes
        f[14] = total_bytes
        f[15] = orig_pkts
        f[16] = resp_pkts
        f[17] = total_pkts
        f[18] = orig_ip_bytes
        f[19] = resp_ip_bytes
        f[20] = orig_bytes / total_bytes if total_bytes > 0.0 else 0.5
        f[21] = orig_pkts / total_pkts if total_pkts > 0.0 else 0.5
        f[22] = orig_mean_pkt
        f[23] = resp_mean_pkt

        # Group 3: 速率、时序与突发统计 (24..31)
        f[24] = bps
        f[25] = pps
        f[26] = orig_bytes / safe_dur
        f[27] = resp_bytes / safe_dur
        f[28] = mean_iat_ms
        f[29] = pkt_len_asym
        f[30] = header_bytes / total_ip_bytes if total_ip_bytes > 0.0 else 0.0
        f[31] = math.log1p(pps) * math.log1p(win2s_dst_cnt)

        # Group 4: TCP 状态与标志位 (32..39)
        f[32] = syn_cnt
        f[33] = ack_cnt
        f[34] = fin_cnt
        f[35] = rst_cnt
        f[36] = psh_cnt
        f[37] = urg_cnt
        f[38] = syn_cnt / (ack_cnt + 1.0)
        f[39] = rst_cnt / (total_pkts + 1.0)

        # Group 5: L7 应用层与现代加密上下文 (40..49)
        is_quic = bool(rec.get("quic_present", False)) or (service_id == 25) or (
            proto_id == 2 and resp_p == 443
        )
        f[40] = 1.0 if bool(rec.get("tls_present", False)) else 0.0
        f[41] = max(float(rec.get("tls_sni_entropy", 0.0) or 0.0), 0.0)
        f[42] = 1.0 if bool(rec.get("dns_present", False)) else 0.0
        f[43] = max(float(rec.get("dns_query_entropy", 0.0) or 0.0), 0.0)
        f[44] = 1.0 if bool(rec.get("http_present", False)) else 0.0
        http_ent = max(float(rec.get("http_uri_entropy", 0.0) or 0.0), 0.0)
        f[45] = http_ent + (2.5 if bool(rec.get("http_suspicious_uri", False)) else 0.0)
        f[46] = 1.0 if is_quic else 0.0
        f[47] = 1.0 if bool(rec.get("doh_suspect", False)) else 0.0
        f[48] = fnv1a_hash_bucket(ja4)
        f[49] = fnv1a_hash_bucket(ja4s)

        # Group 6: 精细包长分布、IAT 动力学、TCP 窗口/RTT/TTL 与活跃度特征 (50..68)
        f[50] = _optional_nonneg(rec, "pkt_len_max")
        f[51] = _optional_nonneg(rec, "pkt_len_min")
        f[52] = _optional_nonneg(rec, "pkt_len_std")
        f[53] = _optional_nonneg(rec, "fwd_pkt_len_max")
        f[54] = _optional_nonneg(rec, "fwd_pkt_len_std")
        f[55] = _optional_nonneg(rec, "bwd_pkt_len_std")
        f[56] = _optional_nonneg(rec, "iat_std_ms")
        f[57] = _optional_nonneg(rec, "iat_max_ms")
        f[58] = _optional_nonneg(rec, "iat_min_ms")
        f[59] = _optional_nonneg(rec, "orig_ttl", "src_ttl")
        f[60] = _optional_nonneg(rec, "resp_ttl", "dst_ttl")
        f[61] = _optional_nonneg(rec, "tcp_rtt_ms")
        f[62] = _optional_nonneg(rec, "tcp_synack_ms")
        f[63] = _optional_nonneg(rec, "init_fwd_win_bytes")
        f[64] = _optional_nonneg(rec, "init_bwd_win_bytes")
        f[65] = _optional_nonneg(rec, "fwd_seg_size_min")
        f[66] = _optional_nonneg(rec, "active_mean_ms")
        f[67] = _optional_nonneg(rec, "idle_mean_ms")
        f[68] = _optional_nonneg(rec, "ct_state_ttl")

        # Group 7: 滑动窗口与无身份归纳主机图谱 (69..75)
        f[69] = win2s_dst_cnt
        f[70] = win2s_dst_syn / win2s_dst_cnt if win2s_dst_cnt > 0.0 else 0.0
        f[71] = win2s_dst_rej / win2s_dst_cnt if win2s_dst_cnt > 0.0 else 0.0
        f[72] = win2s_src_cnt
        f[73] = win2s_src_dports / win2s_src_cnt if win2s_src_cnt > 0.0 else 0.0
        f[74] = win100_same_srv_rate
        f[75] = math.log1p(win10s_src_out_deg) + math.log1p(win10s_dst_in_deg)

        meta = FlowMetadata(
            ts=ts,
            uid=uid,
            orig_h=orig_h,
            orig_p=orig_p,
            resp_h=resp_h,
            resp_p=resp_p,
            proto=proto,
            service=service,
            conn_state=conn_state,
            ja4=ja4,
            ja4s=ja4s,
        )
        return f, meta

    def extract_jsonl_file(self, jsonl_path: str | Path) -> tuple[np.ndarray, list[FlowMetadata]]:
        """批量解析 Zeek JSONL 文件并输出 76 维特征矩阵与元数据列表。"""
        features: list[np.ndarray] = []
        metas: list[FlowMetadata] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                rec = json.loads(line)
                vec, meta = self.extract_record(rec)
                features.append(vec)
                metas.append(meta)
        if not features:
            return np.zeros((0, CANONICAL_FEATURE_DIM), dtype=np.float64), []
        return np.vstack(features), metas


def find_cpp_core_binary(project_root: str | Path = ".") -> Path | None:
    """跨平台定位已编译的 C++20 `nids-core` 可执行文件（支持环境变量、PATH 与多目录构建）。"""
    env_bin = os.environ.get("NIDS_CPP_BINARY", "").strip()
    if env_bin:
        env_path = Path(env_bin)
        if env_path.is_file():
            return env_path

    which_bin = shutil.which("nids-core")
    if which_bin:
        which_path = Path(which_bin)
        if which_path.is_file():
            return which_path

    repo_root = Path(__file__).resolve().parents[3]
    roots = [Path(project_root)]
    if repo_root not in roots:
        roots.append(repo_root)

    rel_candidates = [
        Path("build/release/nids-core.exe"),
        Path("build/release/nids-core"),
        Path("build/debug/nids-core.exe"),
        Path("build/debug/nids-core"),
        Path("build/vs-x64-release/nids-core.exe"),
        Path("build/vs-x64-debug/nids-core.exe"),
        Path("build/Release/nids-core.exe"),
        Path("build/Release/nids-core"),
        Path("build/Debug/nids-core.exe"),
        Path("build/Debug/nids-core"),
        Path("build/nids-core.exe"),
        Path("build/nids-core"),
    ]
    for root in roots:
        for rel in rel_candidates:
            path = root / rel
            if path.is_file():
                return path
    return None


def extract_zeek_via_cpp(
    jsonl_path: str | Path,
    output_csv_path: str | Path,
    cpp_binary: str | Path | None = None,
) -> pd.DataFrame:
    """调用高性能 C++20 `nids-core aggregate-zeek` 聚合 Zeek JSONL 并返回 76 维 DataFrame。"""
    binary = Path(cpp_binary) if cpp_binary is not None else find_cpp_core_binary()
    if binary is None or not binary.exists():
        raise FileNotFoundError(
            "未找到已编译的 C++20 nids-core 可执行文件，请先使用 CMake 编译："
            "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build"
        )

    subprocess.run(
        [
            str(binary),
            "aggregate-zeek",
            "--input",
            str(jsonl_path),
            "--output",
            str(output_csv_path),
        ],
        check=True,
    )
    df = pd.read_csv(output_csv_path)
    return df[list(CANONICAL_FEATURES)]
