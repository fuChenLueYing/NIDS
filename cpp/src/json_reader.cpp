#include "nids/json_reader.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace nids {

namespace {

bool find_json_value_start(const std::string& line, const std::string& key, std::size_t& out_pos) {
    const std::string quoted = "\"" + key + "\"";
    std::size_t pos = 0;
    while ((pos = line.find(quoted, pos)) != std::string::npos) {
        std::size_t cursor = pos + quoted.size();
        while (cursor < line.size() && std::isspace(static_cast<unsigned char>(line[cursor]))) {
            ++cursor;
        }
        if (cursor < line.size() && line[cursor] == ':') {
            ++cursor;
            while (cursor < line.size() && std::isspace(static_cast<unsigned char>(line[cursor]))) {
                ++cursor;
            }
            out_pos = cursor;
            return true;
        }
        pos += quoted.size();
    }
    return false;
}

bool read_json_string(const std::string& line, const std::string& key, std::string& out) {
    std::size_t pos = 0;
    if (!find_json_value_start(line, key, pos) || pos >= line.size() || line[pos] != '"') {
        return false;
    }
    ++pos;
    std::string result;
    while (pos < line.size() && line[pos] != '"') {
        if (line[pos] == '\\' && pos + 1 < line.size()) {
            ++pos;
        }
        result.push_back(line[pos]);
        ++pos;
    }
    out = std::move(result);
    return true;
}

bool read_json_double(const std::string& line, const std::string& key, double& out) {
    std::size_t pos = 0;
    if (!find_json_value_start(line, key, pos) || pos >= line.size()) {
        return false;
    }
    if (line[pos] == '"' || line[pos] == 'n' || line[pos] == 't' || line[pos] == 'f') {
        return false;
    }
    char* end_ptr = nullptr;
    const double val = std::strtod(line.c_str() + pos, &end_ptr);
    if (end_ptr == line.c_str() + pos) {
        return false;
    }
    out = val;
    return true;
}

bool read_json_int(const std::string& line, const std::string& key, int& out) {
    double val = 0.0;
    if (!read_json_double(line, key, val)) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

bool read_json_bool(const std::string& line, const std::string& key, bool& out) {
    std::size_t pos = 0;
    if (!find_json_value_start(line, key, pos) || pos >= line.size()) {
        return false;
    }
    if (line.compare(pos, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (line.compare(pos, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

} // namespace

bool parse_zeek_json_line(const std::string& line, ZeekFlowRecord& rec) {
    const auto first_brace = line.find('{');
    if (first_brace == std::string::npos) {
        return false;
    }

    rec = ZeekFlowRecord{};
    read_json_double(line, "ts", rec.ts);
    read_json_string(line, "uid", rec.uid);

    // 同时兼容 Zeek 标准 conn.log (`id.orig_h`) 与自定义 nids_features.log (`orig_h`)
    if (!read_json_string(line, "orig_h", rec.orig_h)) {
        read_json_string(line, "id.orig_h", rec.orig_h);
    }
    if (!read_json_int(line, "orig_p", rec.orig_p)) {
        read_json_int(line, "id.orig_p", rec.orig_p);
    }
    if (!read_json_string(line, "resp_h", rec.resp_h)) {
        read_json_string(line, "id.resp_h", rec.resp_h);
    }
    if (!read_json_int(line, "resp_p", rec.resp_p)) {
        read_json_int(line, "id.resp_p", rec.resp_p);
    }

    read_json_string(line, "proto", rec.proto);
    read_json_string(line, "service", rec.service);
    read_json_string(line, "conn_state", rec.conn_state);
    read_json_string(line, "history", rec.history);

    read_json_double(line, "duration", rec.duration);
    read_json_double(line, "orig_bytes", rec.orig_bytes);
    read_json_double(line, "resp_bytes", rec.resp_bytes);
    read_json_double(line, "orig_ip_bytes", rec.orig_ip_bytes);
    read_json_double(line, "resp_ip_bytes", rec.resp_ip_bytes);
    read_json_double(line, "orig_pkts", rec.orig_pkts);
    read_json_double(line, "resp_pkts", rec.resp_pkts);
    read_json_double(line, "missed_bytes", rec.missed_bytes);
    read_json_bool(line, "local_orig", rec.local_orig);
    read_json_bool(line, "local_resp", rec.local_resp);

    // L7 与现代加密字段
    read_json_bool(line, "tls_present", rec.tls_present);
    read_json_double(line, "tls_sni_entropy", rec.tls_sni_entropy);
    read_json_bool(line, "dns_present", rec.dns_present);
    read_json_double(line, "dns_query_entropy", rec.dns_query_entropy);
    read_json_bool(line, "http_present", rec.http_present);
    read_json_double(line, "http_uri_entropy", rec.http_uri_entropy);
    read_json_bool(line, "http_suspicious_uri", rec.http_suspicious_uri);
    read_json_bool(line, "quic_present", rec.quic_present);
    read_json_bool(line, "doh_suspect", rec.doh_suspect);
    read_json_string(line, "ja4", rec.ja4);
    read_json_string(line, "ja4s", rec.ja4s);

    // 可选深层包长/IAT/TTL/TCP 握手遥测字段
    read_json_double(line, "pkt_len_max", rec.pkt_len_max);
    read_json_double(line, "pkt_len_min", rec.pkt_len_min);
    read_json_double(line, "pkt_len_std", rec.pkt_len_std);
    read_json_double(line, "fwd_pkt_len_max", rec.fwd_pkt_len_max);
    read_json_double(line, "fwd_pkt_len_std", rec.fwd_pkt_len_std);
    read_json_double(line, "bwd_pkt_len_std", rec.bwd_pkt_len_std);
    read_json_double(line, "iat_std_ms", rec.iat_std_ms);
    read_json_double(line, "iat_max_ms", rec.iat_max_ms);
    read_json_double(line, "iat_min_ms", rec.iat_min_ms);
    if (!read_json_double(line, "orig_ttl", rec.orig_ttl)) {
        read_json_double(line, "src_ttl", rec.orig_ttl);
    }
    if (!read_json_double(line, "resp_ttl", rec.resp_ttl)) {
        read_json_double(line, "dst_ttl", rec.resp_ttl);
    }
    read_json_double(line, "tcp_rtt_ms", rec.tcp_rtt_ms);
    read_json_double(line, "tcp_synack_ms", rec.tcp_synack_ms);
    read_json_double(line, "init_fwd_win_bytes", rec.init_fwd_win_bytes);
    read_json_double(line, "init_bwd_win_bytes", rec.init_bwd_win_bytes);
    read_json_double(line, "fwd_seg_size_min", rec.fwd_seg_size_min);
    read_json_double(line, "active_mean_ms", rec.active_mean_ms);
    read_json_double(line, "idle_mean_ms", rec.idle_mean_ms);
    read_json_double(line, "ct_state_ttl", rec.ct_state_ttl);

    // 滑动窗与无身份归纳图谱辅助统计
    read_json_int(line, "win2s_dst_conn_cnt", rec.win2s_dst_conn_cnt);
    read_json_int(line, "win2s_dst_syn_err_cnt", rec.win2s_dst_syn_err_cnt);
    read_json_int(line, "win2s_dst_rej_err_cnt", rec.win2s_dst_rej_err_cnt);
    read_json_int(line, "win2s_src_conn_cnt", rec.win2s_src_conn_cnt);
    read_json_int(line, "win2s_src_uniq_dport_cnt", rec.win2s_src_uniq_dport_cnt);
    read_json_int(line, "win10s_src_uniq_dst_cnt", rec.win10s_src_uniq_dst_cnt);
    read_json_int(line, "win10s_dst_uniq_src_cnt", rec.win10s_dst_uniq_src_cnt);

    return !rec.orig_h.empty() || !rec.resp_h.empty() || rec.ts > 0.0;
}

DenseMatrix load_numeric_csv(const std::string& path, bool has_header) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("无法打开 CSV 文件: " + path);
    }

    std::string line;
    if (has_header) {
        std::getline(ifs, line);
    }

    std::vector<double> flat_data;
    std::size_t rows = 0;
    std::size_t cols = 0;

    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        std::stringstream ss(line);
        std::string cell;
        std::size_t cur_cols = 0;
        while (std::getline(ss, cell, ',')) {
            const auto first = cell.find_first_not_of(" \t\r");
            const auto last = cell.find_last_not_of(" \t\r");
            const std::string trimmed =
                (first == std::string::npos) ? "" : cell.substr(first, last - first + 1);
            if (trimmed == "nan" || trimmed == "NaN" || trimmed == "NAN" || trimmed.empty()) {
                flat_data.push_back(kMissingFeature);
            } else {
                flat_data.push_back(std::stod(trimmed));
            }
            ++cur_cols;
        }
        if (rows == 0) {
            cols = cur_cols;
        } else if (cur_cols != cols) {
            throw std::runtime_error("CSV 行列数不一致，位于第 " + std::to_string(rows + 1) + " 行");
        }
        ++rows;
    }

    DenseMatrix mat;
    mat.rows = rows;
    mat.cols = cols;
    mat.data = std::move(flat_data);
    return mat;
}

void save_numeric_csv(const std::string& path, const DenseMatrix& matrix,
                      const std::vector<std::string>& header) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("无法写入 CSV 文件: " + path);
    }

    if (!header.empty()) {
        for (std::size_t c = 0; c < header.size(); ++c) {
            ofs << header[c] << (c + 1 < header.size() ? "," : "\n");
        }
    }

    ofs << std::setprecision(12);
    for (std::size_t r = 0; r < matrix.rows; ++r) {
        for (std::size_t c = 0; c < matrix.cols; ++c) {
            const double val = matrix.at(r, c);
            if (std::isnan(val)) {
                ofs << "nan";
            } else {
                ofs << val;
            }
            ofs << (c + 1 < matrix.cols ? "," : "\n");
        }
    }
}

} // namespace nids
