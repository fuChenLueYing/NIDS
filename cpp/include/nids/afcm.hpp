#pragma once

#include "nids/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nids {

/// AFCM++ 核带宽 beta 计算策略
enum class BetaStrategy {
    Median,   ///< 基于样本到均值平方距离的中位数（抗 DDoS 极端离群值，推荐）
    Variance  ///< 经典 AFCM 策略：beta = N / sum(||x_i - mean||^2)
};

/// AFCM++ 聚类配置参数
struct AfcmConfig {
    std::size_t num_clusters = 8;
    double fuzziness = 1.8;               ///< 模糊系数 m > 1.0
    std::size_t max_iter = 150;
    double epsilon = 1e-5;                ///< 隶属度 L_inf 收敛阈值
    BetaStrategy beta_strategy = BetaStrategy::Median;
    bool use_kmeans_pp = true;            ///< K-Means++ 启发式初始化，避免随机初始化震荡
    std::uint64_t seed = 42;
};

/// AFCM++ 聚类质量评估指标
struct AfcmMetrics {
    std::size_t iterations = 0;
    bool converged = false;
    double final_max_diff = 0.0;
    double objective_value = 0.0;         ///< J_AFCM = sum_i sum_j u_ij^m * (1 - K(x_i, v_j))
    double partition_coefficient = 0.0;   ///< PC in [1/C, 1]，越大表示簇边界越清晰
    double partition_entropy = 0.0;       ///< PE >= 0，越小表示不确定性越低
    double xie_beni_index = 0.0;          ///< XB 越小表示簇内紧致度/簇间分离度越优
};

/// 改进型核自适应模糊 C 均值聚类引擎 (AFCM++)
///
/// 相比旧版 `AFCM/afcm.c` 的核心修复与革命性升级：
/// 1. 解除 10,000 样本与 15 维特征硬编码限制，动态扁平内存布局支持百万级高维流量；
/// 2. 修复旧版 `get_new_value()` 分子漏掉 `pow(..., 1/(m-1))` 导致的归一化破坏；
/// 3. 修复旧版 `max_diff` 未取绝对值、零距离除零 NaN 及标签列混入聚类特征的数据泄漏；
/// 4. 引入 K-Means++ 初始化、鲁棒中位数核带宽 beta 与 OpenMP 多线程 SIMD 并行加速；
/// 5. 支持与 PyTorch 端无损互通的 JSON 持久化模型格式。
class AfcmEngine {
public:
    explicit AfcmEngine(AfcmConfig config = {});

    /// 拟合聚类中心，返回训练隶属度矩阵 U (N x C)
    DenseMatrix fit_predict_membership(const DenseMatrix& x);

    /// 对新流量样本计算模糊隶属度矩阵 U (N x C) 及核距离矩阵 D_k (N x C)
    DenseMatrix predict_membership(const DenseMatrix& x, DenseMatrix* out_kernel_dist = nullptr) const;

    /// 计算每条样本到最近聚类中心的最小高斯核距离（用于零日/OOD 异常检测）
    std::vector<double> compute_min_kernel_distance(const DenseMatrix& x) const;

    /// 持久化模型为 JSON 文件（与 Python `AfcmClusterer.from_json` 完全兼容）
    void save_json(const std::string& path) const;

    /// 从 JSON 文件恢复已训练的 AFCM++ 模型
    static AfcmEngine load_json(const std::string& path);

    const AfcmConfig& config() const { return config_; }
    const AfcmMetrics& metrics() const { return metrics_; }
    const DenseMatrix& centers() const { return centers_; }
    double beta() const { return beta_; }
    bool is_fitted() const { return fitted_; }

private:
    double compute_beta(const DenseMatrix& x) const;
    void init_centers_kmeans_pp(const DenseMatrix& x);
    void init_centers_random(const DenseMatrix& x);
    double update_membership_step(const DenseMatrix& x, DenseMatrix& u) const;
    void update_centers_step(const DenseMatrix& x, const DenseMatrix& u);
    AfcmMetrics evaluate_clustering(const DenseMatrix& x, const DenseMatrix& u,
                                    std::size_t iters, bool converged, double max_diff) const;

    AfcmConfig config_;
    DenseMatrix centers_;
    double beta_ = 1.0;
    bool fitted_ = false;
    AfcmMetrics metrics_{};
};

} // namespace nids
