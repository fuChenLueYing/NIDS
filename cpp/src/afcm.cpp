#include "nids/afcm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

#ifdef NIDS_HAS_OPENMP
#include <omp.h>
#endif

namespace nids {

namespace {

constexpr double kEps = 1e-12;

/// 计算两向量间的欧氏距离平方
inline double squared_l2(const double* a, const double* b, std::size_t dims) {
    double acc = 0.0;
    for (std::size_t d = 0; d < dims; ++d) {
        const double diff = a[d] - b[d];
        acc += diff * diff;
    }
    return acc;
}

/// 数值稳定的高斯核距离 D_K(x, v) = 1 - exp(-beta * ||x - v||^2)
/// 使用 -expm1(-z) 避免 z -> 0 时的浮点精度相消
inline double kernel_distance(double dist_sq, double beta) {
    const double z = beta * dist_sq;
    if (z <= 0.0) {
        return 0.0;
    }
    if (z > 700.0) {
        return 1.0;
    }
    return -std::expm1(-z);
}

/// 高斯核相似度 K(x, v) = exp(-beta * ||x - v||^2)
inline double kernel_similarity(double dist_sq, double beta) {
    const double z = beta * dist_sq;
    if (z <= 0.0) {
        return 1.0;
    }
    if (z > 700.0) {
        return 0.0;
    }
    return std::exp(-z);
}

/// 极简 JSON 字段提取工具（用于加载 save_json 生成的标准 AFCM 模型文件）
double extract_json_number(const std::string& content, const std::string& key) {
    const std::string token = "\"" + key + "\"";
    const auto pos = content.find(token);
    if (pos == std::string::npos) {
        throw std::runtime_error("AFCM JSON 缺少必要字段: " + key);
    }
    const auto colon = content.find(':', pos + token.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("AFCM JSON 语法错误: " + key);
    }
    return std::stod(content.substr(colon + 1));
}

std::string extract_json_string(const std::string& content, const std::string& key) {
    const std::string token = "\"" + key + "\"";
    const auto pos = content.find(token);
    if (pos == std::string::npos) {
        return "";
    }
    const auto colon = content.find(':', pos + token.size());
    const auto q1 = content.find('"', colon + 1);
    const auto q2 = content.find('"', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos) {
        return "";
    }
    return content.substr(q1 + 1, q2 - q1 - 1);
}

DenseMatrix extract_json_centers(const std::string& content, std::size_t rows, std::size_t cols) {
    const std::string token = "\"centers\"";
    const auto pos = content.find(token);
    if (pos == std::string::npos) {
        throw std::runtime_error("AFCM JSON 缺少 centers 矩阵");
    }
    const auto start = content.find('[', pos + token.size());
    if (start == std::string::npos) {
        throw std::runtime_error("AFCM JSON centers 格式无效");
    }

    // 扫描外层嵌套数组边界
    int depth = 0;
    std::size_t end = start;
    for (; end < content.size(); ++end) {
        if (content[end] == '[') {
            ++depth;
        } else if (content[end] == ']') {
            --depth;
            if (depth == 0) {
                break;
            }
        }
    }
    if (depth != 0) {
        throw std::runtime_error("AFCM JSON centers 括号不匹配");
    }

    DenseMatrix mat(rows, cols, 0.0);
    std::vector<double> values;
    values.reserve(rows * cols);

    std::size_t idx = start;
    while (idx <= end) {
        const char ch = content[idx];
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+') {
            char* next_ptr = nullptr;
            const double val = std::strtod(content.c_str() + idx, &next_ptr);
            values.push_back(val);
            idx = static_cast<std::size_t>(next_ptr - content.c_str());
        } else {
            ++idx;
        }
    }

    if (values.size() != rows * cols) {
        throw std::runtime_error("AFCM JSON centers 元素数量与维度不匹配");
    }
    mat.data = std::move(values);
    return mat;
}

} // namespace

AfcmEngine::AfcmEngine(AfcmConfig config) : config_(config) {
    if (config_.num_clusters < 2) {
        throw std::invalid_argument("AFCM++ 聚类数 num_clusters 必须 >= 2");
    }
    if (config_.fuzziness <= 1.0) {
        throw std::invalid_argument("AFCM++ 模糊系数 fuzziness 必须 > 1.0");
    }
    if (config_.epsilon <= 0.0) {
        throw std::invalid_argument("AFCM++ 收敛阈值 epsilon 必须 > 0.0");
    }
}

double AfcmEngine::compute_beta(const DenseMatrix& x) const {
    const std::size_t n = x.rows;
    const std::size_t d = x.cols;

    std::vector<double> mean(d, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double* row = x.row_ptr(i);
        for (std::size_t k = 0; k < d; ++k) {
            mean[k] += row[k];
        }
    }
    for (std::size_t k = 0; k < d; ++k) {
        mean[k] /= static_cast<double>(n);
    }

    std::vector<double> sq_dists(n, 0.0);
    double total_var = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dist_sq = squared_l2(x.row_ptr(i), mean.data(), d);
        sq_dists[i] = dist_sq;
        total_var += dist_sq;
    }

    if (config_.beta_strategy == BetaStrategy::Variance) {
        const double avg_var = total_var / static_cast<double>(n);
        return avg_var > kEps ? (1.0 / avg_var) : 1.0;
    }

    // 鲁棒中位数核带宽策略：避免重尾 DDoS 流量拉垮 beta 值导致核矩阵退化
    const std::size_t mid = n / 2;
    std::nth_element(sq_dists.begin(), sq_dists.begin() + static_cast<std::ptrdiff_t>(mid), sq_dists.end());
    double median_sq = sq_dists[mid];
    if (median_sq <= kEps) {
        const double avg_var = total_var / static_cast<double>(n);
        median_sq = avg_var > kEps ? avg_var : 1.0;
    }
    return 1.0 / median_sq;
}

void AfcmEngine::init_centers_kmeans_pp(const DenseMatrix& x) {
    const std::size_t n = x.rows;
    const std::size_t d = x.cols;
    const std::size_t c = config_.num_clusters;

    centers_ = DenseMatrix(c, d, 0.0);
    std::mt19937_64 rng(config_.seed);
    std::uniform_int_distribution<std::size_t> uniform_idx(0, n - 1);

    // 第一个聚类中心随机选取
    const std::size_t first_idx = uniform_idx(rng);
    std::copy_n(x.row_ptr(first_idx), d, centers_.row_ptr(0));

    std::vector<double> min_dist_sq(n, std::numeric_limits<double>::max());

    for (std::size_t cluster = 1; cluster < c; ++cluster) {
        const double* prev_center = centers_.row_ptr(cluster - 1);
        double dist_sum = 0.0;

        for (std::size_t i = 0; i < n; ++i) {
            const double d2 = squared_l2(x.row_ptr(i), prev_center, d);
            if (d2 < min_dist_sq[i]) {
                min_dist_sq[i] = d2;
            }
            dist_sum += min_dist_sq[i];
        }

        std::size_t chosen = uniform_idx(rng);
        if (dist_sum > kEps) {
            std::uniform_real_distribution<double> u01(0.0, dist_sum);
            const double target = u01(rng);
            double cumulative = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                cumulative += min_dist_sq[i];
                if (cumulative >= target) {
                    chosen = i;
                    break;
                }
            }
        }
        std::copy_n(x.row_ptr(chosen), d, centers_.row_ptr(cluster));
    }
}

void AfcmEngine::init_centers_random(const DenseMatrix& x) {
    const std::size_t n = x.rows;
    const std::size_t d = x.cols;
    const std::size_t c = config_.num_clusters;

    centers_ = DenseMatrix(c, d, 0.0);
    std::vector<std::size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937_64 rng(config_.seed);
    std::shuffle(indices.begin(), indices.end(), rng);

    for (std::size_t j = 0; j < c; ++j) {
        std::copy_n(x.row_ptr(indices[j % n]), d, centers_.row_ptr(j));
    }
}

double AfcmEngine::update_membership_step(const DenseMatrix& x, DenseMatrix& u) const {
    const std::size_t n = x.rows;
    const std::size_t d = x.cols;
    const std::size_t c = config_.num_clusters;
    const double p = 1.0 / (config_.fuzziness - 1.0);

    double global_max_diff = 0.0;

#ifdef NIDS_HAS_OPENMP
#pragma omp parallel
    {
        double local_max_diff = 0.0;
#pragma omp for schedule(static)
        for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
#else
    {
        double local_max_diff = 0.0;
        for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
#endif
            const auto i = static_cast<std::size_t>(ii);
            const double* xi = x.row_ptr(i);
            double* ui = u.row_ptr(i);

            std::vector<double> dk(c, 0.0);
            double min_dk = std::numeric_limits<double>::max();
            std::size_t zero_count = 0;

            for (std::size_t j = 0; j < c; ++j) {
                const double dist_sq = squared_l2(xi, centers_.row_ptr(j), d);
                const double val = kernel_distance(dist_sq, beta_);
                dk[j] = val;
                if (val <= 1e-15) {
                    ++zero_count;
                }
                if (val < min_dk) {
                    min_dk = val;
                }
            }

            double row_max_diff = 0.0;
            if (zero_count > 0) {
                // 样本精确重合于聚类中心：无除零 NaN，均匀分配隶属度
                const double share = 1.0 / static_cast<double>(zero_count);
                for (std::size_t j = 0; j < c; ++j) {
                    const double next_u = (dk[j] <= 1e-15) ? share : 0.0;
                    const double diff = std::fabs(next_u - ui[j]);
                    if (diff > row_max_diff) {
                        row_max_diff = diff;
                    }
                    ui[j] = next_u;
                }
            } else {
                // 数值防溢出缩放：(min_dk / dk[j])^p 恒在 (0, 1]，数学上与 dk[j]^(-p) 严格等价
                std::vector<double> weights(c, 0.0);
                double sum_w = 0.0;
                for (std::size_t j = 0; j < c; ++j) {
                    const double ratio = min_dk / dk[j];
                    const double w = std::pow(ratio, p);
                    weights[j] = w;
                    sum_w += w;
                }
                const double inv_sum = (sum_w > kEps) ? (1.0 / sum_w) : (1.0 / static_cast<double>(c));
                for (std::size_t j = 0; j < c; ++j) {
                    const double next_u = (sum_w > kEps) ? (weights[j] * inv_sum) : inv_sum;
                    const double diff = std::fabs(next_u - ui[j]);
                    if (diff > row_max_diff) {
                        row_max_diff = diff;
                    }
                    ui[j] = next_u;
                }
            }

            if (row_max_diff > local_max_diff) {
                local_max_diff = row_max_diff;
            }
        }
#ifdef NIDS_HAS_OPENMP
#pragma omp critical
#endif
        {
            if (local_max_diff > global_max_diff) {
                global_max_diff = local_max_diff;
            }
        }
    }

    return global_max_diff;
}

void AfcmEngine::update_centers_step(const DenseMatrix& x, const DenseMatrix& u) {
    const std::size_t n = x.rows;
    const std::size_t d = x.cols;
    const std::size_t c = config_.num_clusters;
    const double m = config_.fuzziness;

    DenseMatrix next_centers(c, d, 0.0);

#ifdef NIDS_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t jj = 0; jj < static_cast<std::int64_t>(c); ++jj) {
        const auto j = static_cast<std::size_t>(jj);
        const double* old_center = centers_.row_ptr(j);
        double* new_center = next_centers.row_ptr(j);

        double denom = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double* xi = x.row_ptr(i);
            const double u_ij = u.at(i, j);
            if (u_ij <= 0.0) {
                continue;
            }
            const double dist_sq = squared_l2(xi, old_center, d);
            const double weight = std::pow(u_ij, m) * kernel_similarity(dist_sq, beta_);
            denom += weight;
            for (std::size_t k = 0; k < d; ++k) {
                new_center[k] += weight * xi[k];
            }
        }

        if (denom > kEps) {
            const double inv_denom = 1.0 / denom;
            for (std::size_t k = 0; k < d; ++k) {
                new_center[k] *= inv_denom;
            }
        } else {
            // 保护机制：若极端情况下分母过小，保留原中心防止 NaN 传播
            std::copy_n(old_center, d, new_center);
        }
    }

    centers_ = std::move(next_centers);
}

AfcmMetrics AfcmEngine::evaluate_clustering(const DenseMatrix& x, const DenseMatrix& u,
                                            std::size_t iters, bool converged,
                                            double max_diff) const {
    const std::size_t n = x.rows;
    const std::size_t d = x.cols;
    const std::size_t c = config_.num_clusters;
    const double m = config_.fuzziness;

    double objective = 0.0;
    double pc_sum = 0.0;
    double pe_sum = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        const double* xi = x.row_ptr(i);
        const double* ui = u.row_ptr(i);
        for (std::size_t j = 0; j < c; ++j) {
            const double uij = ui[j];
            const double dist_sq = squared_l2(xi, centers_.row_ptr(j), d);
            objective += std::pow(uij, m) * kernel_distance(dist_sq, beta_);
            pc_sum += uij * uij;
            if (uij > 1e-15) {
                pe_sum -= uij * std::log(uij);
            }
        }
    }

    double min_center_dk = std::numeric_limits<double>::max();
    for (std::size_t j = 0; j < c; ++j) {
        for (std::size_t k = j + 1; k < c; ++k) {
            const double dist_sq = squared_l2(centers_.row_ptr(j), centers_.row_ptr(k), d);
            const double dk = kernel_distance(dist_sq, beta_);
            if (dk < min_center_dk) {
                min_center_dk = dk;
            }
        }
    }

    AfcmMetrics metrics{};
    metrics.iterations = iters;
    metrics.converged = converged;
    metrics.final_max_diff = max_diff;
    metrics.objective_value = objective;
    metrics.partition_coefficient = pc_sum / static_cast<double>(n);
    metrics.partition_entropy = pe_sum / static_cast<double>(n);
    metrics.xie_beni_index =
        objective / (static_cast<double>(n) * std::max(min_center_dk, kEps));
    return metrics;
}

DenseMatrix AfcmEngine::fit_predict_membership(const DenseMatrix& x) {
    if (x.rows < config_.num_clusters || x.cols == 0) {
        throw std::invalid_argument("AFCM++ 输入矩阵行数必须 >= 聚类数且维度 > 0");
    }

    beta_ = compute_beta(x);
    if (config_.use_kmeans_pp) {
        init_centers_kmeans_pp(x);
    } else {
        init_centers_random(x);
    }

    DenseMatrix u(x.rows, config_.num_clusters, 1.0 / static_cast<double>(config_.num_clusters));
    // 初始化第一轮隶属度矩阵（基于初始聚类中心）
    update_membership_step(x, u);

    double max_diff = std::numeric_limits<double>::max();
    bool converged = false;
    std::size_t iter = 0;

    for (; iter < config_.max_iter; ++iter) {
        update_centers_step(x, u);
        max_diff = update_membership_step(x, u);
        if (max_diff <= config_.epsilon) {
            converged = true;
            ++iter;
            break;
        }
    }

    fitted_ = true;
    metrics_ = evaluate_clustering(x, u, iter, converged, max_diff);
    return u;
}

DenseMatrix AfcmEngine::predict_membership(const DenseMatrix& x,
                                           DenseMatrix* out_kernel_dist) const {
    if (!fitted_) {
        throw std::runtime_error("AFCM++ 模型尚未拟合，无法执行预测");
    }
    if (x.cols != centers_.cols) {
        throw std::invalid_argument("AFCM++ 预测输入维度与训练模型不匹配");
    }

    DenseMatrix u(x.rows, config_.num_clusters, 0.0);
    update_membership_step(x, u);

    if (out_kernel_dist != nullptr) {
        *out_kernel_dist = DenseMatrix(x.rows, config_.num_clusters, 0.0);
        const std::size_t n = x.rows;
        const std::size_t d = x.cols;
        const std::size_t c = config_.num_clusters;

#ifdef NIDS_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
            const auto i = static_cast<std::size_t>(ii);
            const double* xi = x.row_ptr(i);
            for (std::size_t j = 0; j < c; ++j) {
                const double dist_sq = squared_l2(xi, centers_.row_ptr(j), d);
                out_kernel_dist->at(i, j) = kernel_distance(dist_sq, beta_);
            }
        }
    }

    return u;
}

std::vector<double> AfcmEngine::compute_min_kernel_distance(const DenseMatrix& x) const {
    if (!fitted_) {
        throw std::runtime_error("AFCM++ 模型尚未拟合");
    }
    const std::size_t n = x.rows;
    const std::size_t d = x.cols;
    const std::size_t c = config_.num_clusters;
    std::vector<double> min_dists(n, 1.0);

#ifdef NIDS_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
        const auto i = static_cast<std::size_t>(ii);
        const double* xi = x.row_ptr(i);
        double best = 1.0;
        for (std::size_t j = 0; j < c; ++j) {
            const double dk = kernel_distance(squared_l2(xi, centers_.row_ptr(j), d), beta_);
            if (dk < best) {
                best = dk;
            }
        }
        min_dists[i] = best;
    }
    return min_dists;
}

void AfcmEngine::save_json(const std::string& path) const {
    if (!fitted_) {
        throw std::runtime_error("AFCM++ 模型尚未拟合，无法保存");
    }
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("无法打开输出文件: " + path);
    }

    ofs << std::setprecision(15);
    ofs << "{\n";
    ofs << "  \"format_version\": \"2.0\",\n";
    ofs << "  \"num_clusters\": " << config_.num_clusters << ",\n";
    ofs << "  \"num_features\": " << centers_.cols << ",\n";
    ofs << "  \"fuzziness\": " << config_.fuzziness << ",\n";
    ofs << "  \"epsilon\": " << config_.epsilon << ",\n";
    ofs << "  \"beta\": " << beta_ << ",\n";
    ofs << "  \"beta_strategy\": \""
        << (config_.beta_strategy == BetaStrategy::Median ? "median" : "variance") << "\",\n";
    ofs << "  \"metrics\": {\n";
    ofs << "    \"iterations\": " << metrics_.iterations << ",\n";
    ofs << "    \"converged\": " << (metrics_.converged ? "true" : "false") << ",\n";
    ofs << "    \"final_max_diff\": " << metrics_.final_max_diff << ",\n";
    ofs << "    \"objective_value\": " << metrics_.objective_value << ",\n";
    ofs << "    \"partition_coefficient\": " << metrics_.partition_coefficient << ",\n";
    ofs << "    \"partition_entropy\": " << metrics_.partition_entropy << ",\n";
    ofs << "    \"xie_beni_index\": " << metrics_.xie_beni_index << "\n";
    ofs << "  },\n";
    ofs << "  \"centers\": [\n";
    for (std::size_t j = 0; j < centers_.rows; ++j) {
        ofs << "    [";
        for (std::size_t k = 0; k < centers_.cols; ++k) {
            ofs << centers_.at(j, k);
            if (k + 1 < centers_.cols) {
                ofs << ", ";
            }
        }
        ofs << "]" << (j + 1 < centers_.rows ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
}

AfcmEngine AfcmEngine::load_json(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("无法读取 AFCM JSON 文件: " + path);
    }
    std::stringstream buffer;
    buffer << ifs.rdbuf();
    const std::string content = buffer.str();

    AfcmConfig cfg{};
    cfg.num_clusters = static_cast<std::size_t>(std::llround(extract_json_number(content, "num_clusters")));
    const auto num_features =
        static_cast<std::size_t>(std::llround(extract_json_number(content, "num_features")));
    cfg.fuzziness = extract_json_number(content, "fuzziness");
    cfg.epsilon = extract_json_number(content, "epsilon");
    const std::string strategy = extract_json_string(content, "beta_strategy");
    cfg.beta_strategy = (strategy == "variance") ? BetaStrategy::Variance : BetaStrategy::Median;

    AfcmEngine engine(cfg);
    engine.beta_ = extract_json_number(content, "beta");
    engine.centers_ = extract_json_centers(content, cfg.num_clusters, num_features);
    engine.fitted_ = true;
    return engine;
}

} // namespace nids
