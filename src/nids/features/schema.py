"""Modern NIDS v2.0 统一 76 维零碰撞规范特征体系与 10 类现代威胁分类法。

核心设计原则：
  1. 与 C++20 引擎 `cpp/include/nids/types.hpp` 中的 `kCanonicalFeatureNames` 严格逐位一一对应；
  2. 彻底消除跨库语义槽位冲突：不同传感器/数据集缺失的特征统一输出 `NaN`（供 GBDT 原生分支路由，
     供 Deep-DFC / PLR-TabM 通过显式二值缺失掩码感知）；
  3. 完整覆盖 TLS 1.3 JA4/JA4S、QUIC (HTTP/3)、DoH、包长分布、IAT 动力学、TCP RTT/TTL/窗口与
     10s 无身份归纳主机图谱特征。
"""

from __future__ import annotations

import math
from typing import Final

# =============================================================================
# 统一 10 类现代网络威胁分类法
# =============================================================================
CANONICAL_CLASSES: Final[tuple[str, ...]] = (
    "Benign",           # 0: 正常流量
    "DoS_DDoS",         # 1: 拒绝服务与反射放大 DDoS（SYN/UDP/DNS/NTP/LDAP/SSDP/MSSQL/HOIC/LOIC）
    "Reconnaissance",   # 2: 网络侦察与端口扫描（Nmap/PortScan/Reconnaissance）
    "Exploits",         # 3: 漏洞利用、Shellcode 与内网渗透（Infiltration）
    "Fuzzers",          # 4: 协议模糊测试与畸形报文攻击
    "BruteForce",       # 5: 暴力破解（SSH/FTP/Web 登录爆破）
    "WebAttack",        # 6: Web 应用攻击（SQL 注入 / XSS / 路径遍历）
    "Malware_Bot",      # 7: 僵尸网络、后门、C2 心跳与蠕虫
    "Generic",          # 8: 通用加密/协议层攻击
    "Analysis_Other",   # 9: 流量分析、异常探测及其他未知威胁
)

CLASS_TO_ID: Final[dict[str, int]] = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}
ID_TO_CLASS: Final[dict[int, str]] = {idx: name for idx, name in enumerate(CANONICAL_CLASSES)}

# 告警严重等级映射（对接 SIEM / ECS 告警标准）
CLASS_SEVERITY: Final[dict[str, str]] = {
    "Benign": "info",
    "Reconnaissance": "low",
    "Analysis_Other": "low",
    "Fuzzers": "medium",
    "BruteForce": "medium",
    "Generic": "high",
    "WebAttack": "high",
    "DoS_DDoS": "high",
    "Exploits": "critical",
    "Malware_Bot": "critical",
}

# MITRE ATT&CK v15+ 权威战术/技术映射（SOC 自动化研判与剧本联动）
CLASS_MITRE_ATTCK: Final[dict[str, dict[str, str]]] = {
    "Benign": {
        "tactic_id": "NONE",
        "tactic_name": "Normal Baseline",
        "technique_id": "NONE",
        "technique_name": "Benign Network Activity",
    },
    "DoS_DDoS": {
        "tactic_id": "TA0040",
        "tactic_name": "Impact",
        "technique_id": "T1498",
        "technique_name": "Network Denial of Service",
    },
    "Reconnaissance": {
        "tactic_id": "TA0043",
        "tactic_name": "Reconnaissance",
        "technique_id": "T1595.001",
        "technique_name": "Active Scanning: Scanning IP Blocks",
    },
    "Exploits": {
        "tactic_id": "TA0001",
        "tactic_name": "Initial Access / Lateral Movement",
        "technique_id": "T1190",
        "technique_name": "Exploit Public-Facing Application & Infiltration",
    },
    "Fuzzers": {
        "tactic_id": "TA0043",
        "tactic_name": "Reconnaissance",
        "technique_id": "T1595.002",
        "technique_name": "Active Scanning: Vulnerability Scanning / Fuzzing",
    },
    "BruteForce": {
        "tactic_id": "TA0006",
        "tactic_name": "Credential Access",
        "technique_id": "T1110",
        "technique_name": "Brute Force",
    },
    "WebAttack": {
        "tactic_id": "TA0001",
        "tactic_name": "Initial Access",
        "technique_id": "T1190",
        "technique_name": "Web Application Injection (SQLi / XSS)",
    },
    "Malware_Bot": {
        "tactic_id": "TA0011",
        "tactic_name": "Command and Control",
        "technique_id": "T1071",
        "technique_name": "Application Layer Protocol C2 / Botnet",
    },
    "Generic": {
        "tactic_id": "TA0005",
        "tactic_name": "Defense Evasion",
        "technique_id": "T1040",
        "technique_name": "Generic Protocol / Cipher Anomaly",
    },
    "Analysis_Other": {
        "tactic_id": "TA0007",
        "tactic_name": "Discovery",
        "technique_id": "T1046",
        "technique_name": "Network Service Discovery & Traffic Analysis",
    },
}

# =============================================================================
# 统一 76 维零碰撞多模态流特征（7 大语义特征家族）
# =============================================================================
FEATURE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "basic_flow_transport": (
        "duration",
        "proto_id",
        "service_id",
        "conn_state_id",
        "src_port_norm",
        "dst_port_norm",
        "dst_port_is_well_known",
        "dst_port_is_ephemeral",
        "is_local_orig",
        "is_local_resp",
        "land_flag",
        "missed_bytes",
    ),
    "volume_asymmetry": (
        "orig_bytes",
        "resp_bytes",
        "total_bytes",
        "orig_pkts",
        "resp_pkts",
        "total_pkts",
        "orig_ip_bytes",
        "resp_ip_bytes",
        "bytes_ratio_orig",
        "pkts_ratio_orig",
        "orig_mean_pkt_len",
        "resp_mean_pkt_len",
    ),
    "rate_timing_burst": (
        "bytes_per_sec",
        "pkts_per_sec",
        "orig_bytes_per_sec",
        "resp_bytes_per_sec",
        "mean_iat_ms",
        "pkt_len_asymmetry",
        "header_to_payload_ratio",
        "burst_intensity",
    ),
    "tcp_flags_state": (
        "syn_count",
        "ack_count",
        "fin_count",
        "rst_count",
        "psh_count",
        "urg_count",
        "syn_ack_ratio",
        "rst_to_pkt_ratio",
    ),
    "l7_encrypted_context": (
        "tls_present",
        "tls_sni_entropy",
        "dns_present",
        "dns_query_entropy",
        "http_present",
        "http_uri_entropy",
        "quic_present",
        "doh_suspect",
        "ja4_hash_bucket",
        "ja4s_hash_bucket",
    ),
    "packet_timing_tcp_deep": (
        "pkt_len_max",
        "pkt_len_min",
        "pkt_len_std",
        "fwd_pkt_len_max",
        "fwd_pkt_len_std",
        "bwd_pkt_len_std",
        "iat_std_ms",
        "iat_max_ms",
        "iat_min_ms",
        "src_ttl",
        "dst_ttl",
        "tcp_rtt_ms",
        "tcp_synack_ms",
        "init_fwd_win_bytes",
        "init_bwd_win_bytes",
        "fwd_seg_size_min",
        "active_mean_ms",
        "idle_mean_ms",
        "ct_state_ttl",
    ),
    "inductive_window_graph": (
        "win2s_dst_conn_cnt",
        "win2s_dst_syn_err_rate",
        "win2s_dst_rej_err_rate",
        "win2s_src_conn_cnt",
        "win2s_src_uniq_dport_rate",
        "win100_dst_same_srv_rate",
        "win10s_inductive_host_fanout",
    ),
}

CANONICAL_FEATURES: Final[tuple[str, ...]] = tuple(
    feat for group in FEATURE_GROUPS.values() for feat in group
)
CANONICAL_FEATURE_DIM: Final[int] = len(CANONICAL_FEATURES)
assert CANONICAL_FEATURE_DIM == 76, f"期望 76 维特征，实际为 {CANONICAL_FEATURE_DIM}"

# 7 大特征家族的切片范围（供 Temporal-SSM 特征组 Token 化与分组 SHAP 归因使用）
FEATURE_GROUP_SLICES: Final[dict[str, tuple[int, int]]] = {}
_cursor = 0
for _gname, _gfeats in FEATURE_GROUPS.items():
    FEATURE_GROUP_SLICES[_gname] = (_cursor, _cursor + len(_gfeats))
    _cursor += len(_gfeats)

# 与 C++20 `StreamFeatureAggregator` 完全一致的确定性协议/服务/连接状态编码表
PROTOCOL_MAP: Final[dict[str, int]] = {
    "tcp": 1,
    "udp": 2,
    "icmp": 3,
    "icmpv6": 3,
    "arp": 4,
    "sctp": 5,
    "6": 1,
    "17": 2,
    "1": 3,
    "58": 3,
}

SERVICE_MAP: Final[dict[str, int]] = {
    "unknown": 0,
    "-": 0,
    "none": 0,
    "http": 1,
    "https": 2,
    "ssl": 2,
    "tls": 2,
    "dns": 3,
    "ssh": 4,
    "ftp": 5,
    "ftp-data": 6,
    "smtp": 7,
    "pop3": 8,
    "imap": 9,
    "ntp": 10,
    "snmp": 11,
    "ldap": 12,
    "smb": 13,
    "dce_rpc": 13,
    "dhcp": 14,
    "rdp": 15,
    "telnet": 16,
    "irc": 17,
    "mysql": 18,
    "mssql": 19,
    "netbios": 20,
    "ssdp": 21,
    "tftp": 22,
    "radius": 23,
    "sip": 24,
    "quic": 25,
    "doh": 26,
}

CONN_STATE_MAP: Final[dict[str, int]] = {
    "OTH": 0,
    "SF": 1,
    "S0": 2,
    "S1": 3,
    "S2": 4,
    "S3": 5,
    "REJ": 6,
    "RSTO": 7,
    "RSTR": 8,
    "RSTOS0": 9,
    "RSTRH": 10,
    "SH": 11,
    "SHR": 12,
    "INT": 13,
    "CON": 14,
    "FIN": 15,
    "REQ": 16,
    "ACC": 14,
    "CLO": 15,
    "ECO": 1,
    "RST": 7,
}

# 11 维精简基准特征索引子集（供消融实验对照）
LEGACY_11_FEATURE_INDICES: Final[tuple[int, ...]] = (
    0,   # duration
    2,   # service_id
    12,  # orig_bytes
    13,  # resp_bytes
    69,  # win2s_dst_conn_cnt
    72,  # win2s_src_conn_cnt
    70,  # win2s_dst_syn_err_rate
    71,  # win2s_dst_rej_err_rate
    73,  # win2s_src_uniq_dport_rate
    74,  # win100_dst_same_srv_rate
    38,  # syn_ack_ratio
)


def encode_protocol(value: object) -> int:
    """将协议名称或 IANA 协议号映射为统一整数编码。"""
    key = str(value).strip().lower()
    return PROTOCOL_MAP.get(key, 0)


def encode_service(value: object) -> int:
    """将应用层服务名称映射为统一整数编码。"""
    key = str(value).strip().lower()
    return SERVICE_MAP.get(key, 27)


def encode_conn_state(value: object) -> int:
    """将 Zeek/UNSW 连接状态映射为统一整数编码。"""
    key = str(value).strip().upper()
    return CONN_STATE_MAP.get(key, 0)


def fnv1a_hash_bucket(value: str | None) -> float:
    """确定性 FNV-1a 64-bit 哈希桶映射至 [0, 1]（与 C++20 引擎逐位等价，空串返回 NaN）。"""
    if not value:
        return math.nan
    h = 14695981039346656037
    for b in value.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return float(h & 0xFFFFFF) / 16777215.0
