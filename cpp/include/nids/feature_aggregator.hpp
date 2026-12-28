#pragma once

#include "nids/types.hpp"

#include <array>
#include <deque>
#include <string>
#include <unordered_map>

namespace nids {

/// O(1) 均摊复杂度的实时流特征提取、滑动窗口与无身份归纳主机图谱聚合引擎 (v2.0)
///
/// 核心能力：
/// - 维护 2 秒短滚动窗口（目的主机连接数、SYN/REJ 错误率、源主机发包频次与端口扇出）
/// - 维护 10 秒长滚动窗口（无身份归纳主机图谱：源主机独立目的出度 + 目的主机独立源入度）
/// - 维护最近 100 条连接环形窗口（同目的主机同服务比例）
/// - 结合 L3/L4 基础流统计、TCP History 标志解析、TLS 1.3 JA4/JA4S FNV-1a 确定性桶哈希、
///   QUIC/DoH 与 TCP 握手 RTT，直接输出统一 76 维零碰撞规范特征向量（缺失维度严格输出 NaN）。
class StreamFeatureAggregator {
public:
    explicit StreamFeatureAggregator(double short_window_sec = 2.0,
                                     std::size_t conn_window_size = 100,
                                     double long_window_sec = 10.0);

    /// 流式处理单条 Zeek 记录并立即返回 76 维零碰撞规范特征向量
    std::array<double, kCanonicalFeatureDim> process(const ZeekFlowRecord& rec);

    /// 重置内部全部滑动窗口与归纳图谱状态
    void reset();

    /// 返回当前已处理的流总数
    std::size_t processed_count() const { return total_processed_; }

    /// 协议/服务/连接状态的确定性数值编码（与 Python 端严格逐位一致）
    static int encode_protocol(const std::string& proto);
    static int encode_service(const std::string& service);
    static int encode_conn_state(const std::string& state);

    /// 确定性 FNV-1a 64-bit 哈希桶映射至 [0, 1]（空字符串返回 NaN，与 Python 端逐位一致）
    static double hash_to_bucket(const std::string& value);

private:
    struct WindowEvent {
        double ts = 0.0;
        std::string orig_h;
        std::string resp_h;
        int resp_p = 0;
        std::string service;
        bool is_syn_err = false;
        bool is_rej_err = false;
    };

    struct LongGraphEvent {
        double ts = 0.0;
        std::string orig_h;
        std::string resp_h;
    };

    struct DstWindowCounter {
        int conn_cnt = 0;
        int syn_err_cnt = 0;
        int rej_err_cnt = 0;
    };

    struct SrcWindowCounter {
        int conn_cnt = 0;
        std::unordered_map<int, int> dport_refcnt;
    };

    struct HostRecentCounter {
        int total = 0;
        std::unordered_map<std::string, int> service_cnt;
    };

    void evict_expired(double current_ts);
    void evict_expired_long(double current_ts);
    static bool is_syn_error_state(const std::string& state);
    static bool is_rej_error_state(const std::string& state);

    double short_window_sec_ = 2.0;
    std::size_t conn_window_size_ = 100;
    double long_window_sec_ = 10.0;
    std::size_t total_processed_ = 0;

    // 2s 短窗口状态
    std::deque<WindowEvent> time_window_;
    std::unordered_map<std::string, DstWindowCounter> dst_stats_;
    std::unordered_map<std::string, SrcWindowCounter> src_stats_;

    // 10s 长窗口无身份归纳主机图谱（出度/入度计数，不暴露 IP 身份给模型）
    std::deque<LongGraphEvent> long_window_;
    std::unordered_map<std::string, std::unordered_map<std::string, int>> src_long_dsts_;
    std::unordered_map<std::string, std::unordered_map<std::string, int>> dst_long_srcs_;

    // 最近 N 条连接环形窗
    std::deque<std::pair<std::string, std::string>> recent_conns_;
    std::unordered_map<std::string, HostRecentCounter> recent_host_stats_;
};

} // namespace nids
