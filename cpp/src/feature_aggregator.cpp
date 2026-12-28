#include "nids/feature_aggregator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace nids {

namespace {

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return out;
}

inline double sanitize_optional_nonneg(double v) {
    if (!std::isfinite(v) || v < 0.0) {
        return kMissingFeature;
    }
    return v;
}

} // namespace

StreamFeatureAggregator::StreamFeatureAggregator(double short_window_sec,
                                                 std::size_t conn_window_size,
                                                 double long_window_sec,
                                                 bool use_external_window_hints)
    : short_window_sec_(short_window_sec),
      conn_window_size_(conn_window_size),
      long_window_sec_(long_window_sec),
      use_external_window_hints_(use_external_window_hints) {}

void StreamFeatureAggregator::reset() {
    time_window_ = {};
    dst_stats_.clear();
    src_stats_.clear();
    long_window_ = {};
    src_long_dsts_.clear();
    dst_long_srcs_.clear();
    recent_conns_.clear();
    recent_host_stats_.clear();
    total_processed_ = 0;
    seq_counter_ = 0;
    has_watermark_ = false;
    watermark_ts_ = 0.0;
}

int StreamFeatureAggregator::encode_protocol(const std::string& proto) {
    const std::string p = to_lower_copy(proto);
    if (p == "tcp") return 1;
    if (p == "udp") return 2;
    if (p == "icmp" || p == "icmpv6") return 3;
    if (p == "arp") return 4;
    if (p == "sctp") return 5;
    return 0;
}

int StreamFeatureAggregator::encode_service(const std::string& service) {
    static const std::unordered_map<std::string, int> kServiceMap = {
        {"unknown", 0}, {"-", 0},      {"http", 1},     {"https", 2},  {"ssl", 2},
        {"tls", 2},     {"dns", 3},    {"ssh", 4},      {"ftp", 5},    {"ftp-data", 6},
        {"smtp", 7},    {"pop3", 8},   {"imap", 9},     {"ntp", 10},   {"snmp", 11},
        {"ldap", 12},   {"smb", 13},   {"dce_rpc", 13}, {"dhcp", 14},  {"rdp", 15},
        {"telnet", 16}, {"irc", 17},   {"mysql", 18},   {"mssql", 19}, {"netbios", 20},
        {"ssdp", 21},   {"tftp", 22},  {"radius", 23},  {"sip", 24},   {"quic", 25},
        {"doh", 26}
    };
    const std::string key = to_lower_copy(service);
    const auto it = kServiceMap.find(key);
    return (it != kServiceMap.end()) ? it->second : 27;
}

int StreamFeatureAggregator::encode_conn_state(const std::string& state) {
    static const std::unordered_map<std::string, int> kStateMap = {
        {"OTH", 0},    {"SF", 1},     {"S0", 2},     {"S1", 3},     {"S2", 4},
        {"S3", 5},     {"REJ", 6},    {"RSTO", 7},   {"RSTR", 8},   {"RSTOS0", 9},
        {"RSTRH", 10}, {"SH", 11},    {"SHR", 12},   {"INT", 13},   {"CON", 14},
        {"FIN", 15},   {"REQ", 16}
    };
    const auto it = kStateMap.find(state);
    return (it != kStateMap.end()) ? it->second : 0;
}

double StreamFeatureAggregator::hash_to_bucket(const std::string& value) {
    if (value.empty()) {
        return kMissingFeature;
    }
    constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
    std::uint64_t h = kFnvOffset;
    for (unsigned char ch : value) {
        h ^= static_cast<std::uint64_t>(ch);
        h *= kFnvPrime;
    }
    return static_cast<double>(h & 0xFFFFFFULL) / 16777215.0;
}

bool StreamFeatureAggregator::is_syn_error_state(const std::string& state) {
    return state == "S0" || state == "S1" || state == "S2" || state == "S3" || state == "SH";
}

bool StreamFeatureAggregator::is_rej_error_state(const std::string& state) {
    return state == "REJ" || state == "RSTO" || state == "RSTR" || state == "RSTOS0" ||
           state == "RSTRH";
}

void StreamFeatureAggregator::evict_expired(double watermark_ts) {
    const double cutoff = watermark_ts - short_window_sec_;
    while (!time_window_.empty() && time_window_.top().ts < cutoff) {
        const WindowEvent ev = time_window_.top();
        time_window_.pop();

        auto dst_it = dst_stats_.find(ev.resp_h);
        if (dst_it != dst_stats_.end()) {
            dst_it->second.conn_cnt -= 1;
            if (ev.is_syn_err) dst_it->second.syn_err_cnt -= 1;
            if (ev.is_rej_err) dst_it->second.rej_err_cnt -= 1;
            if (dst_it->second.conn_cnt <= 0) {
                dst_stats_.erase(dst_it);
            }
        }

        auto src_it = src_stats_.find(ev.orig_h);
        if (src_it != src_stats_.end()) {
            src_it->second.conn_cnt -= 1;
            auto port_it = src_it->second.dport_refcnt.find(ev.resp_p);
            if (port_it != src_it->second.dport_refcnt.end()) {
                port_it->second -= 1;
                if (port_it->second <= 0) {
                    src_it->second.dport_refcnt.erase(port_it);
                }
            }
            if (src_it->second.conn_cnt <= 0) {
                src_stats_.erase(src_it);
            }
        }
    }
}

void StreamFeatureAggregator::evict_expired_long(double watermark_ts) {
    const double cutoff = watermark_ts - long_window_sec_;
    while (!long_window_.empty() && long_window_.top().ts < cutoff) {
        const LongGraphEvent ev = long_window_.top();
        long_window_.pop();

        auto src_it = src_long_dsts_.find(ev.orig_h);
        if (src_it != src_long_dsts_.end()) {
            auto dst_it = src_it->second.find(ev.resp_h);
            if (dst_it != src_it->second.end()) {
                dst_it->second -= 1;
                if (dst_it->second <= 0) {
                    src_it->second.erase(dst_it);
                }
            }
            if (src_it->second.empty()) {
                src_long_dsts_.erase(src_it);
            }
        }

        auto dst_it = dst_long_srcs_.find(ev.resp_h);
        if (dst_it != dst_long_srcs_.end()) {
            auto s_it = dst_it->second.find(ev.orig_h);
            if (s_it != dst_it->second.end()) {
                s_it->second -= 1;
                if (s_it->second <= 0) {
                    dst_it->second.erase(s_it);
                }
            }
            if (dst_it->second.empty()) {
                dst_long_srcs_.erase(dst_it);
            }
        }
    }
}

std::array<double, kCanonicalFeatureDim> StreamFeatureAggregator::process(
    const ZeekFlowRecord& rec) {
    // 1. 更新单调事件时间水位线并按最小堆淘汰过期事件（兼容 Zeek 长连接乱序到达）
    if (!has_watermark_ || rec.ts > watermark_ts_) {
        watermark_ts_ = rec.ts;
        has_watermark_ = true;
    }
    evict_expired(watermark_ts_);
    evict_expired_long(watermark_ts_);

    const bool syn_err = is_syn_error_state(rec.conn_state);
    const bool rej_err = is_rej_error_state(rec.conn_state);
    const std::uint64_t seq = ++seq_counter_;

    // 写入 2s 最小堆窗口（若为严重迟到流，计入本条后立即淘汰以免污染后续窗口）
    time_window_.push(WindowEvent{
        rec.ts, seq, rec.orig_h, rec.resp_h, rec.resp_p, rec.service, syn_err, rej_err
    });

    auto& dst_counter = dst_stats_[rec.resp_h];
    dst_counter.conn_cnt += 1;
    if (syn_err) dst_counter.syn_err_cnt += 1;
    if (rej_err) dst_counter.rej_err_cnt += 1;

    auto& src_counter = src_stats_[rec.orig_h];
    src_counter.conn_cnt += 1;
    src_counter.dport_refcnt[rec.resp_p] += 1;

    // 写入 10s 主机扇出度最小堆窗口
    long_window_.push(LongGraphEvent{rec.ts, seq, rec.orig_h, rec.resp_h});
    src_long_dsts_[rec.orig_h][rec.resp_h] += 1;
    dst_long_srcs_[rec.resp_h][rec.orig_h] += 1;

    const int cur_win2s_dst_cnt = dst_counter.conn_cnt;
    const int cur_win2s_dst_syn = dst_counter.syn_err_cnt;
    const int cur_win2s_dst_rej = dst_counter.rej_err_cnt;
    const int cur_win2s_src_cnt = src_counter.conn_cnt;
    const int cur_win2s_src_dports = static_cast<int>(src_counter.dport_refcnt.size());
    const int cur_win10s_src_out = static_cast<int>(src_long_dsts_[rec.orig_h].size());
    const int cur_win10s_dst_in = static_cast<int>(dst_long_srcs_[rec.resp_h].size());

    // 若当前记录本身已早于水位线窗口下界，读取完本条计数后立刻淘汰以保持窗口洁净
    if (rec.ts < watermark_ts_ - short_window_sec_) {
        evict_expired(watermark_ts_);
    }
    if (rec.ts < watermark_ts_ - long_window_sec_) {
        evict_expired_long(watermark_ts_);
    }

    // 2. 更新最近 100 条连接环形窗（均摊 O(1)）
    if (recent_conns_.size() >= conn_window_size_) {
        const auto oldest = recent_conns_.front();
        recent_conns_.pop_front();
        auto host_it = recent_host_stats_.find(oldest.first);
        if (host_it != recent_host_stats_.end()) {
            host_it->second.total -= 1;
            auto srv_it = host_it->second.service_cnt.find(oldest.second);
            if (srv_it != host_it->second.service_cnt.end()) {
                srv_it->second -= 1;
                if (srv_it->second <= 0) {
                    host_it->second.service_cnt.erase(srv_it);
                }
            }
            if (host_it->second.total <= 0) {
                recent_host_stats_.erase(host_it);
            }
        }
    }
    recent_conns_.emplace_back(rec.resp_h, rec.service);
    auto& recent_host = recent_host_stats_[rec.resp_h];
    recent_host.total += 1;
    recent_host.service_cnt[rec.service] += 1;

    ++total_processed_;

    // 3. 构造 76 维零碰撞规范特征向量
    std::array<double, kCanonicalFeatureDim> f{};
    f.fill(kMissingFeature);

    const double dur = std::max(rec.duration, 0.0);
    const double safe_dur = std::max(dur, 1e-4);
    const int proto_id = encode_protocol(rec.proto);
    const int service_id = encode_service(rec.service);
    const double orig_bytes = std::max(rec.orig_bytes, 0.0);
    const double resp_bytes = std::max(rec.resp_bytes, 0.0);
    const double total_bytes = orig_bytes + resp_bytes;
    const double orig_pkts = std::max(rec.orig_pkts, 0.0);
    const double resp_pkts = std::max(rec.resp_pkts, 0.0);
    const double total_pkts = orig_pkts + resp_pkts;
    const double orig_ip_bytes =
        rec.orig_ip_bytes > 0.0 ? rec.orig_ip_bytes : (orig_bytes + orig_pkts * 40.0);
    const double resp_ip_bytes =
        rec.resp_ip_bytes > 0.0 ? rec.resp_ip_bytes : (resp_bytes + resp_pkts * 40.0);

    const double orig_mean_pkt = orig_pkts > 0.0 ? (orig_bytes / orig_pkts) : 0.0;
    const double resp_mean_pkt = resp_pkts > 0.0 ? (resp_bytes / resp_pkts) : 0.0;
    const double total_ip_bytes = orig_ip_bytes + resp_ip_bytes;
    const double header_bytes = std::max(total_ip_bytes - total_bytes, 0.0);

    // 解析 Zeek `history` 字符串中的 TCP 标志位计数
    double syn_cnt = 0.0, ack_cnt = 0.0, fin_cnt = 0.0, rst_cnt = 0.0, psh_cnt = 0.0, urg_cnt = 0.0;
    for (char ch : rec.history) {
        switch (ch) {
            case 'S': case 's': case 'H': case 'h': syn_cnt += 1.0; break;
            case 'A': case 'a': ack_cnt += 1.0; break;
            case 'F': case 'f': fin_cnt += 1.0; break;
            case 'R': case 'r': rst_cnt += 1.0; break;
            case 'D': case 'd': psh_cnt += 1.0; break;
            case 'Q': case 'q': urg_cnt += 1.0; break;
            default: break;
        }
    }

    // 默认仅使用聚合器自身的单一窗口统计，避免与 Zeek &create_expire 估算双重叠加
    const double win2s_dst_cnt = static_cast<double>(
        use_external_window_hints_ ? std::max(cur_win2s_dst_cnt, rec.win2s_dst_conn_cnt)
                                   : cur_win2s_dst_cnt);
    const double win2s_dst_syn_cnt = static_cast<double>(
        use_external_window_hints_ ? std::max(cur_win2s_dst_syn, rec.win2s_dst_syn_err_cnt)
                                   : cur_win2s_dst_syn);
    const double win2s_dst_rej_cnt = static_cast<double>(
        use_external_window_hints_ ? std::max(cur_win2s_dst_rej, rec.win2s_dst_rej_err_cnt)
                                   : cur_win2s_dst_rej);
    const double win2s_src_cnt = static_cast<double>(
        use_external_window_hints_ ? std::max(cur_win2s_src_cnt, rec.win2s_src_conn_cnt)
                                   : cur_win2s_src_cnt);
    const double win2s_src_uniq_dports = static_cast<double>(
        use_external_window_hints_ ? std::max(cur_win2s_src_dports, rec.win2s_src_uniq_dport_cnt)
                                   : cur_win2s_src_dports);

    const double win10s_src_out_deg = static_cast<double>(
        use_external_window_hints_ ? std::max(cur_win10s_src_out, rec.win10s_src_uniq_dst_cnt)
                                   : cur_win10s_src_out);
    const double win10s_dst_in_deg = static_cast<double>(
        use_external_window_hints_ ? std::max(cur_win10s_dst_in, rec.win10s_dst_uniq_src_cnt)
                                   : cur_win10s_dst_in);

    const double win100_same_srv_rate =
        recent_host.total > 0
            ? static_cast<double>(recent_host.service_cnt[rec.service]) /
                  static_cast<double>(recent_host.total)
            : 0.0;

    // Group 1: 基础流与传输层特征 (0..11)
    f[0] = dur;
    f[1] = static_cast<double>(proto_id);
    f[2] = static_cast<double>(service_id);
    f[3] = static_cast<double>(encode_conn_state(rec.conn_state));
    f[4] = static_cast<double>(std::clamp(rec.orig_p, 0, 65535)) / 65535.0;
    f[5] = static_cast<double>(std::clamp(rec.resp_p, 0, 65535)) / 65535.0;
    f[6] = (rec.resp_p > 0 && rec.resp_p <= 1023) ? 1.0 : 0.0;
    f[7] = (rec.resp_p >= 49152) ? 1.0 : 0.0;
    f[8] = rec.local_orig ? 1.0 : 0.0;
    f[9] = rec.local_resp ? 1.0 : 0.0;
    f[10] = (!rec.orig_h.empty() && rec.orig_h == rec.resp_h && rec.orig_p == rec.resp_p) ? 1.0 : 0.0;
    f[11] = std::max(rec.missed_bytes, 0.0);

    // Group 2: 流量体量与双向不对称特征 (12..23)
    f[12] = orig_bytes;
    f[13] = resp_bytes;
    f[14] = total_bytes;
    f[15] = orig_pkts;
    f[16] = resp_pkts;
    f[17] = total_pkts;
    f[18] = orig_ip_bytes;
    f[19] = resp_ip_bytes;
    f[20] = total_bytes > 0.0 ? (orig_bytes / total_bytes) : 0.5;
    f[21] = total_pkts > 0.0 ? (orig_pkts / total_pkts) : 0.5;
    f[22] = orig_mean_pkt;
    f[23] = resp_mean_pkt;

    // Group 3: 速率、时序与突发统计特征 (24..31)
    const double bps = total_bytes / safe_dur;
    const double pps = total_pkts / safe_dur;
    f[24] = bps;
    f[25] = pps;
    f[26] = orig_bytes / safe_dur;
    f[27] = resp_bytes / safe_dur;
    f[28] = total_pkts > 1.0 ? ((dur * 1000.0) / (total_pkts - 1.0)) : (dur * 1000.0);
    f[29] = (orig_mean_pkt + resp_mean_pkt) > 0.0
                ? ((orig_mean_pkt - resp_mean_pkt) / (orig_mean_pkt + resp_mean_pkt))
                : 0.0;
    f[30] = total_ip_bytes > 0.0 ? (header_bytes / total_ip_bytes) : 0.0;
    f[31] = std::log1p(pps) * std::log1p(win2s_dst_cnt);

    // Group 4: TCP 状态与标志位细粒度特征 (32..39)
    f[32] = syn_cnt;
    f[33] = ack_cnt;
    f[34] = fin_cnt;
    f[35] = rst_cnt;
    f[36] = psh_cnt;
    f[37] = urg_cnt;
    f[38] = syn_cnt / (ack_cnt + 1.0);
    f[39] = rst_cnt / (total_pkts + 1.0);

    // Group 5: L7 应用层与现代加密上下文 (40..49)
    const bool is_quic = rec.quic_present || (service_id == 25) || (proto_id == 2 && rec.resp_p == 443);
    f[40] = rec.tls_present ? 1.0 : 0.0;
    f[41] = std::max(rec.tls_sni_entropy, 0.0);
    f[42] = rec.dns_present ? 1.0 : 0.0;
    f[43] = std::max(rec.dns_query_entropy, 0.0);
    f[44] = rec.http_present ? 1.0 : 0.0;
    f[45] = std::max(rec.http_uri_entropy, 0.0) + (rec.http_suspicious_uri ? 2.5 : 0.0);
    f[46] = is_quic ? 1.0 : 0.0;
    f[47] = rec.doh_suspect ? 1.0 : 0.0;
    f[48] = hash_to_bucket(rec.ja4);
    f[49] = hash_to_bucket(rec.ja4s);

    // Group 6: 精细包长分布、IAT 动力学、TCP 窗口/RTT/TTL 与活跃度特征 (50..68)
    f[50] = sanitize_optional_nonneg(rec.pkt_len_max);
    f[51] = sanitize_optional_nonneg(rec.pkt_len_min);
    f[52] = sanitize_optional_nonneg(rec.pkt_len_std);
    f[53] = sanitize_optional_nonneg(rec.fwd_pkt_len_max);
    f[54] = sanitize_optional_nonneg(rec.fwd_pkt_len_std);
    f[55] = sanitize_optional_nonneg(rec.bwd_pkt_len_std);
    f[56] = sanitize_optional_nonneg(rec.iat_std_ms);
    f[57] = sanitize_optional_nonneg(rec.iat_max_ms);
    f[58] = sanitize_optional_nonneg(rec.iat_min_ms);
    f[59] = sanitize_optional_nonneg(rec.orig_ttl);
    f[60] = sanitize_optional_nonneg(rec.resp_ttl);
    f[61] = sanitize_optional_nonneg(rec.tcp_rtt_ms);
    f[62] = sanitize_optional_nonneg(rec.tcp_synack_ms);
    f[63] = sanitize_optional_nonneg(rec.init_fwd_win_bytes);
    f[64] = sanitize_optional_nonneg(rec.init_bwd_win_bytes);
    f[65] = sanitize_optional_nonneg(rec.fwd_seg_size_min);
    f[66] = sanitize_optional_nonneg(rec.active_mean_ms);
    f[67] = sanitize_optional_nonneg(rec.idle_mean_ms);
    f[68] = sanitize_optional_nonneg(rec.ct_state_ttl);

    // Group 7: 实时滑动时间窗与无身份归纳主机图谱特征 (69..75)
    f[69] = win2s_dst_cnt;
    f[70] = win2s_dst_cnt > 0.0 ? (win2s_dst_syn_cnt / win2s_dst_cnt) : 0.0;
    f[71] = win2s_dst_cnt > 0.0 ? (win2s_dst_rej_cnt / win2s_dst_cnt) : 0.0;
    f[72] = win2s_src_cnt;
    f[73] = win2s_src_cnt > 0.0 ? (win2s_src_uniq_dports / win2s_src_cnt) : 0.0;
    f[74] = win100_same_srv_rate;
    f[75] = std::log1p(win10s_src_out_deg) + std::log1p(win10s_dst_in_deg);

    return f;
}

} // namespace nids
