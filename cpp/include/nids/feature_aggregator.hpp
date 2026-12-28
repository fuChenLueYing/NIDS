#pragma once

#include "nids/types.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace nids {

/// 基于事件时间水位线与最小堆淘汰的实时流特征聚合引擎 (v2.0)
///
/// 核心能力：
/// - 维护 2 秒事件时间因果滚动窗口（最小堆按事件时间戳淘汰，容忍长连接结束导致的乱序到达）
/// - 维护 10 秒事件时间主机连接扇出度（源出度 + 目的入度对数和，不向模型暴露 IP 地址）
/// - 维护最近 100 条连接环形窗口（同目的主机同服务占比）
/// - 默认以聚合器自身窗口为唯一权威口径（避免与 Zeek `&create_expire` 粗略计数双重叠加）
/// - 直接输出统一 76 维特征向量（缺失维度严格输出 NaN）。
class StreamFeatureAggregator {
public:
    explicit StreamFeatureAggregator(double short_window_sec = 2.0,
                                     std::size_t conn_window_size = 100,
                                     double long_window_sec = 10.0,
                                     bool use_external_window_hints = false);

    /// 流式处理单条 Zeek 记录并立即返回 76 维特征向量
    std::array<double, kCanonicalFeatureDim> process(const ZeekFlowRecord& rec);

    /// 重置内部全部滑动窗口与扇出统计状态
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
        std::uint64_t seq = 0;
        std::string orig_h;
        std::string resp_h;
        int resp_p = 0;
        std::string service;
        bool is_syn_err = false;
        bool is_rej_err = false;
    };

    struct WindowEventLater {
        bool operator()(const WindowEvent& a, const WindowEvent& b) const {
            if (a.ts != b.ts) return a.ts > b.ts;
            return a.seq > b.seq;
        }
    };

    struct LongGraphEvent {
        double ts = 0.0;
        std::uint64_t seq = 0;
        std::string orig_h;
        std::string resp_h;
    };

    struct LongGraphEventLater {
        bool operator()(const LongGraphEvent& a, const LongGraphEvent& b) const {
            if (a.ts != b.ts) return a.ts > b.ts;
            return a.seq > b.seq;
        }
    };

    template <typename T, typename Cmp>
    struct InspectableMinHeap : std::priority_queue<T, std::vector<T>, Cmp> {
        const std::vector<T>& container() const { return this->c; }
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

    void evict_expired(double watermark_ts);
    void evict_expired_long(double watermark_ts);
    static bool is_syn_error_state(const std::string& state);
    static bool is_rej_error_state(const std::string& state);

    double short_window_sec_ = 2.0;
    std::size_t conn_window_size_ = 100;
    double long_window_sec_ = 10.0;
    bool use_external_window_hints_ = false;
    std::size_t total_processed_ = 0;
    std::uint64_t seq_counter_ = 0;
    bool has_watermark_ = false;
    double watermark_ts_ = 0.0;

    // 2s 短窗口（最小堆按事件时间有序淘汰，迟到记录按自身 [t-W, t] 严格因果计算，不看相对未来事件）
    InspectableMinHeap<WindowEvent, WindowEventLater> time_window_;
    std::unordered_map<std::string, DstWindowCounter> dst_stats_;
    std::unordered_map<std::string, SrcWindowCounter> src_stats_;

    // 10s 长窗口主机连接扇出度（出度/入度计数，不暴露 IP 身份给模型）
    InspectableMinHeap<LongGraphEvent, LongGraphEventLater> long_window_;
    std::unordered_map<std::string, std::unordered_map<std::string, int>> src_long_dsts_;
    std::unordered_map<std::string, std::unordered_map<std::string, int>> dst_long_srcs_;

    // 最近 N 条连接环形窗（携带事件时间戳以支持乱序记录的严格因果过滤）
    struct RecentConnEvent {
        double ts = 0.0;
        std::string resp_h;
        std::string service;
    };
    std::deque<RecentConnEvent> recent_conns_;
    std::unordered_map<std::string, HostRecentCounter> recent_host_stats_;
};

} // namespace nids
