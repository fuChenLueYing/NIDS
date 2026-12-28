# NIDS v1.0.0 历史性能基准报告

本报告保留 `v1.0.0` 标签对应的历史实验记录，累计 **959,477 条网络流**（训练+测试）。
`artifacts/benchmark_results.json` 不由 v1.0.1 的 `scripts/train_benchmark.py` 原样生成：
维护版脚本已统一输出 `afcm_moe_v1` 和 `legacy_afcm_ann` 字段，但当前环境没有原始数据或
已训练权重，故未改写历史指标。

> 解释限制：v1 的 52 列在多数据源间包含不同物理量及代理映射（例如第 4–7、46–51 维）。
> 下表衡量的是该历史映射下的闭集分类，不是在线 Zeek 领域迁移验证，也不包含零日/OOD
> 的召回率、误报率或置信区间。

---

## 1. 实验环境与数据集配置

| 项目 | 配置详情 |
|---|---|
| **GPU 计算平台** | NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, CUDA 12.6 / Driver 592.00) |
| **C++20 编译器** | Visual Studio 2026 Community MSVC 19.52 (`/O2 /GL /LTCG /openmp`, CMake 4.3.1 + Ninja) |
| **深度学习框架** | Python 3.12.10 · PyTorch 2.14.1+cu126 (FP16 AMP) · ONNX Runtime 1.32.0 |
| **模型超参配置** | AFCM++ `C=8, m=1.8, beta=median`；Stage II `8×SE-ResMLP (H=192, 3 blocks)`；Stage III `FuzzyGatedMetaFusion (H=128)`；Focal Loss `gamma=2.0` |
| **评测数据集** | 1. **UNSW-NB15**：官方训练/测试集（175,341 训练 / 82,332 测试，9 类现代攻击）<br>2. **CIC-DDoS2019**：官方跨天划分（01-12 训练日 202,371 / 03-11 测试日 161,449，含测试日新增 Portmap 反射攻击）<br>3. **CSE-CIC-IDS2018**：10 天全谱系分层抽样（253,488 训练 / 84,496 测试，覆盖 DoS/DDoS/BruteForce/WebAttack/Infiltration/Bot）<br>4. **三库联合生产集**：631,200 训练 / 328,277 测试（统一 52 维 Zeek 规范特征空间，10 大威胁类别） |

---

## 2. 总体检测指标汇总（v1.0.0）

| 数据集 | 测试流总数 | Accuracy | Macro-F1 | Weighted-F1 | Binary DR (检出率) | Binary FPR (误报率) | Binary F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **UNSW-NB15** | 82,332 | 77.15% | 49.53% | 77.54% | **96.32%** | 22.56% | 89.71% | **0.9767** | **0.9834** |
| **CIC-DDoS2019** *(跨天泛化)* | 161,449 | **99.43%** | **99.14%** | **99.43%** | **99.98%** | **2.62%** | **99.64%** | **0.9999** | **1.0000** |
| **CSE-CIC-IDS2018** | 84,496 | **92.13%** | **79.58%** | **90.58%** | 88.58% | **1.04%** | **93.30%** | **0.9774** | **0.9786** |
| **三库联合生产模型 (`latest`)** | 328,277 | **88.29%** | **71.92%** | **88.92%** | **91.86%** | 9.11% | **93.28%** | **0.9754** | **0.9876** |

---

## 3. 各数据集逐类细粒度检测表现

### 3.1 三库联合生产模型（328,277 条测试流，10 类全覆盖）

| 威胁类别 | 测试样本数 | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| **Generic** | 18,871 | 99.72% | 96.83% | **98.25%** |
| **DoS_DDoS** | 152,108 | 98.08% | 89.27% | **93.47%** |
| **Malware_Bot** | 4,377 | 96.19% | 86.50% | **91.09%** |
| **BruteForce** | 8,239 | 84.95% | 93.60% | **89.07%** |
| **Benign** | 117,705 | 86.19% | 90.90% | **88.48%** |
| **Reconnaissance** | 3,496 | 90.71% | 80.69% | **85.41%** |
| **WebAttack** *(SQLi/XSS/Web 爆破，占 0.07%)* | 232 | **95.68%** | 57.33% | **71.70%** |
| **Exploits** *(Exploits/Shellcode/Infiltration)* | 16,510 | 57.50% | 66.05% | **61.48%** |
| **Fuzzers** | 6,062 | 30.51% | 56.48% | 39.62% |
| **Analysis_Other** | 677 | 0.54% | 0.74% | 0.62% |

### 3.2 单数据集专项重点表现

- **CIC-DDoS2019（跨天泛化）**：`DoS_DDoS` Precision **99.31%** / Recall **99.98%** / F1 **99.64%**；`Benign` Precision **99.92%** / Recall **97.38%** / F1 **98.63%**（仅漏报 26 条 DDoS / 127,586 条）。
- **CSE-CIC-IDS2018**：`Malware_Bot` F1 **99.95%**（Precision 100.0%、Recall 99.89%）；`Benign` F1 **95.09%**（FPR 仅 **1.04%**）；`DoS_DDoS` F1 **95.03%**；`BruteForce` F1 **89.35%**；`WebAttack` F1 **72.00%**（Precision 94.41%）；`Exploits (Infiltration)` Recall **16.08%**（单流表征下存在显著提升空间）。
- **UNSW-NB15**：`Generic` F1 **98.08%**、`Reconnaissance` F1 **85.27%**、`Benign` F1 **85.12%**、`Exploits` Recall **88.58%**；二分类攻击检出率达 **96.32%**、ROC-AUC **0.9767**。

---

## 4. 聚类质量、ONNX 精度与系统吞吐表现

### 4.1 Stage I AFCM++ 聚类统计

| 数据集 | 迭代次数 | 核带宽 $\beta$ | Partition Coefficient (PC) | Xie-Beni Index (XB) |
|---|---:|---:|---:|---:|
| UNSW-NB15 | 39 | 0.06138 | 0.4827 | 0.6544 |
| CIC-DDoS2019 | 150 | 0.02858 | 0.4597 | 0.1763 |
| CSE-CIC-IDS2018 | 44 | 0.02920 | 0.4260 | 0.1853 |
| 三库联合集 (`latest`) | 30 | 0.02102 | 0.3981 | 0.4339 |

### 4.2 系统吞吐与推理延迟

| 模块 / 运行后端 | 实测吞吐 / 延迟 | 精度与体积 |
|---|---|---|
| **C++20 `nids-core.exe` AFCM++** (MSVC OpenMP) | **7,146,180 flows/s**（20,000 × 52 维拟合 **42.8 ms**，推理 **2.80 ms**） | 与 Python 隶属度误差 $< 10^{-5}$ |
| **C++20 `StreamFeatureAggregator`** (Zeek JSONL) | **33,825 flows/s**（均摊 $O(1)$ 滑动窗口） | 52 维最大相对误差 $4.6 \times 10^{-8}$ |
| **PyTorch GPU 推理** (RTX 3060, FP16 AMP) | **59,841 ~ 155,852 flows/s**（6.4 ~ 16.7 ms / 1,000 flows） | 完整三阶段端到端 |
| **单图 ONNX Runtime CPU 推理** | **7,516 ~ 55,111 flows/s**（18.2 ~ 133.1 µs / flow） | 体积 **9.21 MB**，最大偏差 $1.19 \times 10^{-7} \sim 3.58 \times 10^{-7}$ |

---

## 5. v1.0 诊断结论（为 v2.0 演进提供量化依据）

从 v1.0 混淆矩阵与逐类召回分析可见以下核心瓶颈，将作为 v2.0 算法与架构重点攻关方向：
1. **单流视角盲区**：`CSE-CIC-IDS2018 Infiltration`（Recall 16.08%）与 `UNSW-NB15 Analysis/DoS/Fuzzers` 高度依赖跨连接主机通信拓扑与多流时序上下文，孤立单流向量难以完全区分；
2. **数值特征高频边界刻画不足**：纯线性投影 MLP 在重尾/多模态表格特征（尤其是 `UNSW-NB15 Benign vs Fuzzers` 导致 22.56% FPR）上对轴对齐分段阈值不如树模型或周期数值嵌入（PLR / TabM）敏锐；
3. **跨库领域偏移（Domain Shift）**：三库联合时，UNSW-NB15（Argus/Zeek 语义）与 CICFlowMeter（无状态统计语义）在部分派生字段上存在分布差异，可通过领域自适应对齐与原生 L7 加密指纹（JA4+）进一步缩小。

完整 JSON 数据见 [artifacts/benchmark_results.json](../artifacts/benchmark_results.json)。
