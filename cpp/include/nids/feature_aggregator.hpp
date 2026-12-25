#pragma once

#include "nids/types.hpp"

#include <array>
#include <deque>
#include <string>
#include <unordered_map>

namespace nids {

/// O(1) 均摊复杂度的实时流特征提取与滑动窗口聚合引擎
///
/// 彻底取代旧版 `ANN/trafAld.c`（O(N^2) 嵌套扫描 + 固定 800,000 行内存池）：
/// - 维护 2 秒滚动时间窗口队列（目的主机连接数、SYN/REJ 错误率、源主机发包频次与端口扇出）
/// - 维护最近 100 条连接环形窗口（同目的主机同服务比例）
/// - 结合 L3/L4 基础流统计、双向对称性、TCP History 标志解析与 L7 (TLS/DNS/HTTP) 元数据，
///   直接输出统一 52 维规范特征向量。
class StreamFeatureAggregator {
public:
    explicit StreamFeatureAggregator(double short_window_sec = 2.0, std::size_t conn_window_size = 100);

    /// 流式处理单条 Zeek 记录并立即返回 52 维规范特征向量
    std::array<double, kCanonicalFeatureDim> process(const ZeekFlowRecord& rec);

    /// 重置内部滑动窗口状态
    void reset();

    /// 返回当前已处理的流总数
    std::size_t processed_count() const { return total_processed_; }

    /// 协议/服务/连接状态的确定性数值编码（与 Python 端严格一致）
    static int encode_protocol(const std::string& proto);
    static int encode_service(const std::string& service);
    static int encode_conn_state(const std::string& state);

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
    static bool is_syn_error_state(const std::string& state);
    static bool is_rej_error_state(const std::string& state);

    double short_window_sec_ = 2.0;
    std::size_t conn_window_size_ = 100;
    std::size_t total_processed_ = 0;

    std::deque<WindowEvent> time_window_;
    std::unordered_map<std::string, DstWindowCounter> dst_stats_;
    std::unordered_map<std::string, SrcWindowCounter> src_stats_;

    std::deque<std::pair<std::string, std::string>> recent_conns_;
    std::unordered_map<std::string, HostRecentCounter> recent_host_stats_;
};

} // namespace nids
