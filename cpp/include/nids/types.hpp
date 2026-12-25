#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace nids {

/// 现代 NIDS 2.0 统一 52 维规范特征维度（较旧版 11 维特征大幅扩展）
inline constexpr std::size_t kCanonicalFeatureDim = 52;

/// 统一 52 维规范特征名称表（与 Python `nids.features.schema.CANONICAL_FEATURES` 严格一一对应）
inline const std::array<const char*, kCanonicalFeatureDim> kCanonicalFeatureNames = {
    // 1. 基础流与传输层特征 (12 维)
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

    // 2. 流量体量与双向不对称特征 (12 维)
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

    // 3. 速率、时序与突发统计特征 (8 维)
    "bytes_per_sec",
    "pkts_per_sec",
    "orig_bytes_per_sec",
    "resp_bytes_per_sec",
    "mean_iat_ms",
    "pkt_len_asymmetry",
    "header_to_payload_ratio",
    "burst_intensity",

    // 4. TCP 状态与标志位细粒度特征 (8 维)
    "syn_count",
    "ack_count",
    "fin_count",
    "rst_count",
    "psh_count",
    "urg_count",
    "syn_ack_ratio",
    "rst_to_pkt_ratio",

    // 5. L7 应用层深度上下文（TLS / DNS / HTTP）(6 维)
    "tls_present",
    "tls_sni_entropy",
    "dns_present",
    "dns_query_entropy",
    "http_present",
    "http_uri_entropy",

    // 6. 实时滑动时间窗 & 主机行为图谱特征 (6 维)
    "win2s_dst_conn_cnt",
    "win2s_dst_syn_err_rate",
    "win2s_dst_rej_err_rate",
    "win2s_src_conn_cnt",
    "win2s_src_uniq_dport_rate",
    "win100_dst_same_srv_rate"
};

/// 单条 Zeek 原始连接与 L7 遥测记录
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

    // L7 深度上下文
    bool tls_present = false;
    double tls_sni_entropy = 0.0;
    bool dns_present = false;
    double dns_query_entropy = 0.0;
    bool http_present = false;
    double http_uri_entropy = 0.0;
    bool http_suspicious_uri = false;

    // 若 Zeek 脚本已直接输出窗口统计，可作为辅助字段（-1 表示由 C++20 聚合器实时计算）
    int win2s_dst_conn_cnt = -1;
    int win2s_dst_syn_err_cnt = -1;
    int win2s_dst_rej_err_cnt = -1;
    int win2s_src_conn_cnt = -1;
    int win2s_src_uniq_dport_cnt = -1;
};

/// 行主序稠密矩阵（缓存友好，替代旧版静态二维数组）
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
