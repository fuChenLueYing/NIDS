"""NIDS v1.0 兼容的 52 列特征契约与 10 类威胁分类法。

注意：这些列在 UNSW/CIC 数据集中可能由不同代理量或零填充得到；固定列位置不代表跨数据源
物理语义完全一致。v2 的 76 维零碰撞 schema 不在本维护分支范围内。

本模块与 C++20 引擎 `cpp/include/nids/types.hpp` 中的 `kCanonicalFeatureNames` 保持逐位严格对齐，
确保 Zeek 实时流、C++20 聚合器、UNSW-NB15、CICDDoS2019 与 CIC-IDS2017 在同一特征空间无缝协同。
"""

from __future__ import annotations

from typing import Final

# =============================================================================
# 统一 10 类现代网络威胁分类法（覆盖旧版 4 类及全部现代主流攻击谱系）
# =============================================================================
CANONICAL_CLASSES: Final[tuple[str, ...]] = (
    "Benign",           # 0: 正常流量
    "DoS_DDoS",         # 1: 拒绝服务与反射放大 DDoS（SYN/UDP/DNS/NTP/LDAP/SSDP/MSSQL 等）
    "Reconnaissance",   # 2: 网络侦察与端口扫描（Nmap/PortScan/Reconnaissance）
    "Exploits",         # 3: 漏洞利用、Shellcode 与内网渗透
    "Fuzzers",          # 4: 协议模糊测试与畸形报文攻击
    "BruteForce",       # 5: 暴力破解（SSH/FTP/Web 登录爆破）
    "WebAttack",        # 6: Web 应用攻击（SQL 注入 / XSS / 路径遍历）
    "Malware_Bot",      # 7: 僵尸网络、后门与蠕虫
    "Generic",          # 8: 通用加密/协议层攻击
    "Analysis_Other",   # 9: 流量分析、异常探测及其他攻击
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

# =============================================================================
# 统一 52 维多模态流特征（6 大特征家族，较旧版 11 维特征扩展 4.7 倍）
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
    "l7_application_context": (
        "tls_present",
        "tls_sni_entropy",
        "dns_present",
        "dns_query_entropy",
        "http_present",
        "http_uri_entropy",
    ),
    "behavioral_sliding_window": (
        "win2s_dst_conn_cnt",
        "win2s_dst_syn_err_rate",
        "win2s_dst_rej_err_rate",
        "win2s_src_conn_cnt",
        "win2s_src_uniq_dport_rate",
        "win100_dst_same_srv_rate",
    ),
}

CANONICAL_FEATURES: Final[tuple[str, ...]] = tuple(
    feat for group in FEATURE_GROUPS.values() for feat in group
)
CANONICAL_FEATURE_DIM: Final[int] = len(CANONICAL_FEATURES)
assert CANONICAL_FEATURE_DIM == 52, f"期望 52 维特征，实际为 {CANONICAL_FEATURE_DIM}"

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

# 旧版 KDD'99 11 维核心特征索引子集（用于新旧系统消融对比实验）
LEGACY_11_FEATURE_INDICES: Final[tuple[int, ...]] = (
    0,   # duration
    2,   # service_id
    12,  # orig_bytes
    13,  # resp_bytes
    46,  # win2s_dst_conn_cnt
    49,  # win2s_src_conn_cnt
    47,  # win2s_dst_syn_err_rate
    48,  # win2s_dst_rej_err_rate
    50,  # win2s_src_uniq_dport_rate
    51,  # win100_dst_same_srv_rate
    38,  # syn_ack_ratio
)


def encode_protocol(value: object) -> int:
    """将协议名称或 IANA 协议号映射为统一整数编码。"""
    key = str(value).strip().lower()
    return PROTOCOL_MAP.get(key, 0)


def encode_service(value: object) -> int:
    """将应用层服务名称映射为统一整数编码。"""
    key = str(value).strip().lower()
    return SERVICE_MAP.get(key, 26)


def encode_conn_state(value: object) -> int:
    """将 Zeek/UNSW 连接状态映射为统一整数编码。"""
    key = str(value).strip().upper()
    return CONN_STATE_MAP.get(key, 0)
