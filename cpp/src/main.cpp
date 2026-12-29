#include "nids/afcm.hpp"
#include "nids/feature_aggregator.hpp"
#include "nids/json_reader.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void print_usage() {
    std::cout
        << "NIDS v2.1 C++20 Core Engine (nids-core)\n"
        << "用法:\n"
        << "  nids-core afcm-fit --input <data.csv> --output <afcm.json> "
           "[--clusters 8] [--fuzziness 1.8] [--max-iter 150] [--epsilon 1e-5] "
           "[--beta-strategy median|variance] [--seed 42] [--header]\n"
        << "  nids-core afcm-predict --model <afcm.json> --input <data.csv> --output <u.csv> [--header]\n"
        << "  nids-core aggregate-zeek --input <zeek.jsonl> --output <features.csv>\n"
        << "  nids-core benchmark [--samples 50000] [--dims 76] [--clusters 8]\n";
}

std::unordered_map<std::string, std::string> parse_args(int argc, char** argv, int start_idx) {
    std::unordered_map<std::string, std::string> args;
    for (int i = start_idx; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) == 0) {
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                args[key] = argv[++i];
            } else {
                args[key] = "true";
            }
        }
    }
    return args;
}

int cmd_afcm_fit(const std::unordered_map<std::string, std::string>& args) {
    if (!args.count("--input") || !args.count("--output")) {
        std::cerr << "错误: afcm-fit 需要 --input 与 --output 参数\n";
        return 1;
    }

    const bool has_header = args.count("--header") > 0;
    nids::AfcmConfig cfg{};
    if (args.count("--clusters")) cfg.num_clusters = std::stoul(args.at("--clusters"));
    if (args.count("--fuzziness")) cfg.fuzziness = std::stod(args.at("--fuzziness"));
    if (args.count("--max-iter")) cfg.max_iter = std::stoul(args.at("--max-iter"));
    if (args.count("--epsilon")) cfg.epsilon = std::stod(args.at("--epsilon"));
    if (args.count("--seed")) cfg.seed = std::stoull(args.at("--seed"));
    if (args.count("--beta-strategy") && args.at("--beta-strategy") == "variance") {
        cfg.beta_strategy = nids::BetaStrategy::Variance;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const nids::DenseMatrix x = nids::load_numeric_csv(args.at("--input"), has_header);
    nids::AfcmEngine engine(cfg);
    const nids::DenseMatrix u = engine.fit_predict_membership(x);
    engine.save_json(args.at("--output"));
    if (args.count("--membership-out")) {
        nids::save_numeric_csv(args.at("--membership-out"), u);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto& m = engine.metrics();
    std::cout << std::fixed << std::setprecision(6)
              << "[AFCM++] 拟合完成: samples=" << x.rows << ", dims=" << x.cols
              << ", clusters=" << cfg.num_clusters << ", iters=" << m.iterations
              << ", converged=" << (m.converged ? "true" : "false")
              << ", beta=" << engine.beta() << ", PC=" << m.partition_coefficient
              << ", XB=" << m.xie_beni_index << ", time_ms=" << elapsed_ms << "\n";
    return 0;
}

int cmd_afcm_predict(const std::unordered_map<std::string, std::string>& args) {
    if (!args.count("--model") || !args.count("--input") || !args.count("--output")) {
        std::cerr << "错误: afcm-predict 需要 --model, --input, --output 参数\n";
        return 1;
    }
    const bool has_header = args.count("--header") > 0;
    const auto engine = nids::AfcmEngine::load_json(args.at("--model"));
    const auto x = nids::load_numeric_csv(args.at("--input"), has_header);
    const auto u = engine.predict_membership(x);
    nids::save_numeric_csv(args.at("--output"), u);
    std::cout << "[AFCM++] 隶属度推理完成: samples=" << x.rows
              << ", clusters=" << engine.config().num_clusters << "\n";
    return 0;
}

int cmd_aggregate_zeek(const std::unordered_map<std::string, std::string>& args) {
    if (!args.count("--input") || !args.count("--output")) {
        std::cerr << "错误: aggregate-zeek 需要 --input 与 --output 参数\n";
        return 1;
    }

    std::ifstream ifs(args.at("--input"));
    if (!ifs) {
        std::cerr << "错误: 无法打开 Zeek JSONL 文件: " << args.at("--input") << "\n";
        return 1;
    }
    std::ofstream ofs(args.at("--output"));
    if (!ofs) {
        std::cerr << "错误: 无法创建特征输出 CSV: " << args.at("--output") << "\n";
        return 1;
    }

    for (std::size_t i = 0; i < nids::kCanonicalFeatureDim; ++i) {
        ofs << nids::kCanonicalFeatureNames[i]
            << (i + 1 < nids::kCanonicalFeatureDim ? "," : "\n");
    }

    nids::StreamFeatureAggregator aggregator;
    std::string line;
    nids::ZeekFlowRecord rec;
    std::size_t parsed = 0;

    const auto t0 = std::chrono::steady_clock::now();
    ofs << std::setprecision(12);
    while (std::getline(ifs, line)) {
        if (!nids::parse_zeek_json_line(line, rec)) {
            continue;
        }
        const auto feats = aggregator.process(rec);
        for (std::size_t i = 0; i < nids::kCanonicalFeatureDim; ++i) {
            if (std::isnan(feats[i])) {
                ofs << "nan";
            } else {
                ofs << feats[i];
            }
            ofs << (i + 1 < nids::kCanonicalFeatureDim ? "," : "\n");
        }
        ++parsed;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "[ZeekAggregator] 聚合完成: flows=" << parsed << ", dims="
              << nids::kCanonicalFeatureDim << ", throughput="
              << (sec > 0.0 ? static_cast<double>(parsed) / sec : 0.0) << " flows/s\n";
    return 0;
}

int cmd_benchmark(const std::unordered_map<std::string, std::string>& args) {
    const std::size_t samples = args.count("--samples") ? std::stoul(args.at("--samples")) : 20000;
    const std::size_t dims = args.count("--dims") ? std::stoul(args.at("--dims")) : nids::kCanonicalFeatureDim;
    const std::size_t clusters = args.count("--clusters") ? std::stoul(args.at("--clusters")) : 8;

    std::mt19937_64 rng(42);
    std::normal_distribution<double> noise(0.0, 0.35);
    nids::DenseMatrix x(samples, dims, 0.0);
    for (std::size_t i = 0; i < samples; ++i) {
        const double offset = static_cast<double>(i % clusters) * 2.5;
        for (std::size_t d = 0; d < dims; ++d) {
            x.at(i, d) = offset + noise(rng);
        }
    }

    nids::AfcmConfig cfg{};
    cfg.num_clusters = clusters;
    cfg.max_iter = 40;
    nids::AfcmEngine engine(cfg);

    const auto t0 = std::chrono::steady_clock::now();
    const auto u = engine.fit_predict_membership(x);
    const auto t1 = std::chrono::steady_clock::now();
    const auto t2 = std::chrono::steady_clock::now();
    const auto u_pred = engine.predict_membership(x);
    const auto t3 = std::chrono::steady_clock::now();

    const double fit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double pred_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::cout << "[Benchmark] C++20 AFCM++ (samples=" << samples << ", dims=" << dims
              << ", C=" << clusters << ")\n"
              << "  Fit time     : " << fit_ms << " ms (iters=" << engine.metrics().iterations
              << ", PC=" << engine.metrics().partition_coefficient << ")\n"
              << "  Predict time : " << pred_ms << " ms ("
              << (static_cast<double>(samples) / (pred_ms / 1000.0)) << " flows/s)\n";
    return u.rows == samples && u_pred.rows == samples ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 1;
        }
        const std::string cmd = argv[1];
        const auto args = parse_args(argc, argv, 2);

        if (cmd == "afcm-fit") return cmd_afcm_fit(args);
        if (cmd == "afcm-predict") return cmd_afcm_predict(args);
        if (cmd == "aggregate-zeek") return cmd_aggregate_zeek(args);
        if (cmd == "benchmark") return cmd_benchmark(args);

        print_usage();
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 2;
    }
}
