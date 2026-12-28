#include "nids/afcm.hpp"
#include "nids/feature_aggregator.hpp"
#include "nids/json_reader.hpp"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Assertion failed: " + msg);
    }
}

void test_afcm_convergence_and_partition() {
    constexpr std::size_t kSamples = 600;
    constexpr std::size_t kDims = 8;
    constexpr std::size_t kClusters = 3;

    std::mt19937_64 rng(123);
    std::normal_distribution<double> dist(0.0, 0.25);

    nids::DenseMatrix x(kSamples, kDims, 0.0);
    for (std::size_t i = 0; i < kSamples; ++i) {
        const std::size_t group = i % kClusters;
        const double center_val = static_cast<double>(group) * 5.0;
        for (std::size_t d = 0; d < kDims; ++d) {
            x.at(i, d) = center_val + dist(rng);
        }
    }

    nids::AfcmConfig cfg{};
    cfg.num_clusters = kClusters;
    cfg.fuzziness = 1.8;
    cfg.max_iter = 100;
    cfg.epsilon = 1e-6;
    cfg.seed = 42;

    nids::AfcmEngine engine(cfg);
    const auto u = engine.fit_predict_membership(x);

    require(engine.is_fitted(), "AFCM should be fitted");
    require(engine.metrics().converged, "AFCM should converge on well-separated clusters");
    require(engine.metrics().partition_coefficient > 0.75,
            "Partition coefficient should be high on separated clusters");

    for (std::size_t i = 0; i < kSamples; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < kClusters; ++j) {
            const double val = u.at(i, j);
            require(std::isfinite(val) && val >= 0.0 && val <= 1.0,
                    "Membership value must be finite in [0, 1]");
            sum += val;
        }
        require(std::fabs(sum - 1.0) < 1e-9, "Row sum of membership matrix must equal 1");
    }

    const auto center_u = engine.predict_membership(engine.centers());
    for (std::size_t j = 0; j < kClusters; ++j) {
        require(std::fabs(center_u.at(j, j) - 1.0) < 1e-9,
                "Exact center must have membership 1.0 to itself");
    }

    const std::string tmp_path = "test_afcm_roundtrip.json";
    engine.save_json(tmp_path);
    const auto loaded = nids::AfcmEngine::load_json(tmp_path);
    const auto u_loaded = loaded.predict_membership(x);
    std::remove(tmp_path.c_str());

    for (std::size_t i = 0; i < kSamples; ++i) {
        for (std::size_t j = 0; j < kClusters; ++j) {
            require(std::fabs(u.at(i, j) - u_loaded.at(i, j)) < 1e-9,
                    "Loaded AFCM model must produce identical memberships");
        }
    }
    std::cout << "[PASS] test_afcm_convergence_and_partition\n";
}

void test_zeek_parser_and_v2_inductive_graph_aggregator() {
    nids::StreamFeatureAggregator agg(2.0, 100, 10.0);

    // 1. 模拟 5 条突发端口扫描流（来自同一源 IP，访问不同目标端口且全为 S0 SYN 失败）
    std::array<double, nids::kCanonicalFeatureDim> last_feats{};
    for (int i = 0; i < 5; ++i) {
        const std::string line =
            "{\"ts\":" + std::to_string(1700000000.0 + i * 0.2) +
            ",\"uid\":\"Ctest" + std::to_string(i) +
            "\",\"orig_h\":\"10.0.0.5\",\"orig_p\":" + std::to_string(50000 + i) +
            ",\"resp_h\":\"192.168.1.10\",\"resp_p\":" + std::to_string(20 + i) +
            ",\"proto\":\"tcp\",\"service\":\"unknown\",\"conn_state\":\"S0\","
            "\"history\":\"S\",\"duration\":0.001,\"orig_bytes\":0,\"resp_bytes\":0,"
            "\"orig_pkts\":1,\"resp_pkts\":0,\"http_present\":false}";
        nids::ZeekFlowRecord rec;
        require(nids::parse_zeek_json_line(line, rec), "JSONL parsing failed");
        last_feats = agg.process(rec);
    }

    // 验证 76 维零碰撞特征与 2s 窗口统计（Group 7: 69..75）
    require(std::fabs(last_feats[69] - 5.0) < 1e-9, "2s dst_conn_cnt should equal 5");
    require(std::fabs(last_feats[70] - 1.0) < 1e-9, "2s dst_syn_err_rate should equal 1.0");
    require(std::fabs(last_feats[72] - 5.0) < 1e-9, "2s src_conn_cnt should equal 5");
    require(std::fabs(last_feats[73] - 1.0) < 1e-9,
            "2s src_uniq_dport_rate should equal 1.0 during port scan");
    require(std::isnan(last_feats[48]), "Empty JA4 should map to NaN");
    require(std::isnan(last_feats[50]), "Unobserved pkt_len_max should map to NaN");

    // 2. 模拟超过 2 秒但在 10 秒归纳图谱窗口内的 TLS 1.3 + JA4 + TCP RTT + 多目的横移流
    const std::string benign_line =
        "{\"ts\":1700000005.0,\"uid\":\"Cbenign\",\"orig_h\":\"10.0.0.5\",\"orig_p\":51000,"
        "\"resp_h\":\"192.168.1.20\",\"resp_p\":443,\"proto\":\"tcp\",\"service\":\"ssl\","
        "\"conn_state\":\"SF\",\"history\":\"ShADadFf\",\"duration\":1.25,\"orig_bytes\":1200,"
        "\"resp_bytes\":8400,\"orig_pkts\":10,\"resp_pkts\":12,\"tls_present\":true,"
        "\"tls_sni_entropy\":3.25,\"ja4\":\"t13d1516_8daaf6152771\",\"ja4s\":\"t13_1301\","
        "\"doh_suspect\":true,\"tcp_rtt_ms\":12.5,\"tcp_synack_ms\":6.1,\"orig_ttl\":64}";
    nids::ZeekFlowRecord benign_rec;
    require(nids::parse_zeek_json_line(benign_line, benign_rec), "Benign JSONL parsing failed");
    const auto benign_feats = agg.process(benign_rec);

    require(std::fabs(benign_feats[69] - 1.0) < 1e-9,
            "Expired 2s window events must be evicted so dst_conn_cnt == 1");
    require(std::fabs(benign_feats[70] - 0.0) < 1e-9,
            "Benign SF flow should have 0.0 syn_err_rate after eviction");
    require(std::fabs(benign_feats[40] - 1.0) < 1e-9, "tls_present should be 1.0");
    require(std::fabs(benign_feats[41] - 3.25) < 1e-9, "tls_sni_entropy should match");
    require(std::fabs(benign_feats[47] - 1.0) < 1e-9, "doh_suspect should be 1.0");
    require(std::isfinite(benign_feats[48]) && benign_feats[48] >= 0.0 && benign_feats[48] <= 1.0,
            "ja4_hash_bucket should be normalized in [0, 1]");
    require(std::isfinite(benign_feats[49]) && benign_feats[49] >= 0.0 && benign_feats[49] <= 1.0,
            "ja4s_hash_bucket should be normalized in [0, 1]");
    require(std::fabs(benign_feats[59] - 64.0) < 1e-9, "src_ttl should match");
    require(std::fabs(benign_feats[61] - 12.5) < 1e-9, "tcp_rtt_ms should match");
    require(std::fabs(benign_feats[62] - 6.1) < 1e-9, "tcp_synack_ms should match");

    // 10s 归纳图谱：10.0.0.5 访问了 2 个目的主机 (192.168.1.10, 192.168.1.20)，192.168.1.20 有 1 个源主机
    const double expected_fanout = std::log1p(2.0) + std::log1p(1.0);
    require(std::fabs(benign_feats[75] - expected_fanout) < 1e-9,
            "10s inductive host fanout should reflect out-degree=2 and in-degree=1");

    // 3. 模拟 QUIC (UDP 443) 且跨越 10 秒长窗淘汰验证
    const std::string quic_line =
        "{\"ts\":1700000020.0,\"uid\":\"Cquic\",\"orig_h\":\"10.0.0.5\",\"orig_p\":52000,"
        "\"resp_h\":\"192.168.1.30\",\"resp_p\":443,\"proto\":\"udp\",\"service\":\"quic\","
        "\"conn_state\":\"SF\",\"history\":\"Dd\",\"duration\":0.4,\"orig_bytes\":500,"
        "\"resp_bytes\":2500,\"orig_pkts\":5,\"resp_pkts\":6}";
    nids::ZeekFlowRecord quic_rec;
    require(nids::parse_zeek_json_line(quic_line, quic_rec), "QUIC JSONL parsing failed");
    const auto quic_feats = agg.process(quic_rec);
    require(std::fabs(quic_feats[46] - 1.0) < 1e-9, "quic_present should be 1.0 for UDP/443");
    const double expected_evicted_fanout = std::log1p(1.0) + std::log1p(1.0);
    require(std::fabs(quic_feats[75] - expected_evicted_fanout) < 1e-9,
            "Expired 10s inductive graph entries must be evicted");

    std::cout << "[PASS] test_zeek_parser_and_v2_inductive_graph_aggregator\n";
}

} // namespace

int main() {
    try {
        test_afcm_convergence_and_partition();
        test_zeek_parser_and_v2_inductive_graph_aggregator();
        std::cout << "All Modern NIDS v2.0 C++20 core tests PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << "\n";
        return 1;
    }
}
