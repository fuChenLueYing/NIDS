#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace nids {

/// NIDS v2.0 统一 76 维零碰撞规范特征维度（支持原生 NaN 缺失值语义）
inline constexpr std::size_t kCanonicalFeatureDim = 76;

/// 缺失特征统一哨兵值（IEEE 754 NaN，供 GBDT 原生分支路由与 DL 显式缺失掩码使用）
inline constexpr double kMissingFeature = std::numeric_limits<double>::quiet_NaN();

/// 统一 76 维零碰撞规范特征名称表（与 Python `nids.features.schema.CANONICAL_FEATURES` 严格一一对应）
inline const std::array<const char*, kCanonicalFeatureDim> kCanonicalFeatureNames = {
    // 1. 基础流与传输层特征 (0..11, 12 维)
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

    // 2. 流量体量与双向不对称特征 (12..23, 12 维)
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

    // 3. 速率、时序与突发统计特征 (24..31, 8 维)
    "bytes_per_sec",
    "pkts_per_sec",
    "orig_bytes_per_sec",
    "resp_bytes_per_sec",
    "mean_iat_ms",
    "pkt_len_asymmetry",
    "header_to_payload_ratio",
    "burst_intensity",

    // 4. TCP 状态与标志位细粒度特征 (32..39, 8 维)
    "syn_count",
    "ack_count",
    "fin_count",
    "rst_count",
    "psh_count",
    "urg_count",
    "syn_ack_ratio",
    "rst_to_pkt_ratio",

    // 5. L7 应用层与现代加密上下文 (TLS 1.3 / JA4 / QUIC / DoH / DNS / HTTP) (40..49, 10 维)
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

    // 6. 精细包长分布、IAT 动力学、TCP 窗口/RTT/TTL 与活跃度特征 (50..68, 19 维)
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

    // 7. 实时滑动时间窗与无身份归纳主机图谱特征 (69..75, 7 维)
    "win2s_dst_conn_cnt",
    "win2s_dst_syn_err_rate",
    "win2s_dst_rej_err_rate",
    "win2s_src_conn_cnt",
    "win2s_src_uniq_dport_rate",
    "win100_dst_same_srv_rate",
    "win10s_inductive_host_fanout"
};

/// 单条 Zeek 原始连接与 L7/加密遥测记录
struct ZeekFlowRecord {
    double ts = 0.0;
    std::string uid;
    std::string orig_h;
    int orig_p = 0;
    std::string resp_h;
    int resp_p = 0;
    std::string proto = "tcp";
    std::string service = "unknown";
    std::string conn_state = "OTH";
    std::string history;

    double duration = 0.0;
    double orig_bytes = 0.0;
    double resp_bytes = 0.0;
    double orig_ip_bytes = 0.0;
    double resp_ip_bytes = 0.0;
    double orig_pkts = 0.0;
    double resp_pkts = 0.0;
    double missed_bytes = 0.0;
    bool local_orig = false;
    bool local_resp = false;

    // L7 与现代加密上下文 (TLS 1.3 / JA4 / QUIC / DoH / DNS / HTTP)
    bool tls_present = false;
    double tls_sni_entropy = 0.0;
    bool dns_present = false;
    double dns_query_entropy = 0.0;
    bool http_present = false;
    double http_uri_entropy = 0.0;
    bool http_suspicious_uri = false;
    bool quic_present = false;
    bool doh_suspect = false;
    std::string ja4;
    std::string ja4s;

    // 可选深层包长/IAT/TTL/TCP 握手动力学遥测（未采集时保持 NaN，零语义冲突）
    double pkt_len_max = kMissingFeature;
    double pkt_len_min = kMissingFeature;
    double pkt_len_std = kMissingFeature;
    double fwd_pkt_len_max = kMissingFeature;
    double fwd_pkt_len_std = kMissingFeature;
    double bwd_pkt_len_std = kMissingFeature;
    double iat_std_ms = kMissingFeature;
    double iat_max_ms = kMissingFeature;
    double iat_min_ms = kMissingFeature;
    double orig_ttl = kMissingFeature;
    double resp_ttl = kMissingFeature;
    double tcp_rtt_ms = kMissingFeature;
    double tcp_synack_ms = kMissingFeature;
    double init_fwd_win_bytes = kMissingFeature;
    double init_bwd_win_bytes = kMissingFeature;
    double fwd_seg_size_min = kMissingFeature;
    double active_mean_ms = kMissingFeature;
    double idle_mean_ms = kMissingFeature;
    double ct_state_ttl = kMissingFeature;

    // 若 Zeek 脚本已直接输出窗口统计，可作为辅助字段（-1 表示由 C++20 聚合器实时计算）
    int win2s_dst_conn_cnt = -1;
    int win2s_dst_syn_err_cnt = -1;
    int win2s_dst_rej_err_cnt = -1;
    int win2s_src_conn_cnt = -1;
    int win2s_src_uniq_dport_cnt = -1;
    int win10s_src_uniq_dst_cnt = -1;
    int win10s_dst_uniq_src_cnt = -1;
};

/// 行主序稠密矩阵（缓存友好，支持开放维度特征与聚类矩阵）
struct DenseMatrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> data;

    DenseMatrix() = default;
    DenseMatrix(std::size_t r, std::size_t c, double init_val = 0.0)
        : rows(r), cols(c), data(r * c, init_val) {}

    inline double& at(std::size_t r, std::size_t c) { return data[r * cols + c]; }
    inline double at(std::size_t r, std::size_t c) const { return data[r * cols + c]; }
    inline double* row_ptr(std::size_t r) { return data.data() + r * cols; }
    inline const double* row_ptr(std::size_t r) const { return data.data() + r * cols; }
};

} // namespace nids
