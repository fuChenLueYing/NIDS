# NIDS v1.0 — 基于 Zeek、C++20 与 AFCM-MoE 的现代网络入侵检测系统

[![Version](https://img.shields.io/badge/Release-v1.0.0-0ea5e9.svg)](https://github.com/fuChenLueYing/NIDS)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20CMake-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/Python-3.12%20%2F%20PyTorch%20CUDA-EE4C2C.svg)](pyproject.toml)
[![Zeek](https://img.shields.io/badge/Sensor-Zeek%206%2F7%2F8%20JSON-0A9396.svg)](zeek/scripts/nids_features.zeek)
[![ONNX](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED.svg)](src/nids/models/onnx_export.py)

**NIDS v1.0** 是一款面向现代高速网络环境的混合式网络入侵检测系统（Network Intrusion Detection System）。系统采用 **Zeek 6/7/8 结构化流量遥测 + C++20 高性能特征聚合与核模糊聚类引擎 + PyTorch 三阶段 AFCM-MoE 深度学习模型 + 单图 ONNX Runtime 生产推理 + FastAPI/WebSocket SOC 实时看板** 架构，覆盖现代主流 10 大网络威胁类别与零日分布外（OOD）未知威胁感知。

---

## 核心技术特性（v1.0.0）

1. **Zeek 6/7/8 多维流量遥测套件** ([zeek/](zeek/))
   - 符合标准 `zkg` 包规范，通过 [nids_features.zeek](zeek/scripts/nids_features.zeek) 直接输出结构化 JSONL 流量特征流；
   - 涵盖 L3/L4 连接与传输特征、**TLS / DNS / HTTP L7 应用层深度元数据与香农熵**，以及基于 `&create_expire` 过期表的 $O(1)$ 实时滑动窗口统计；
   - 提供 [docker-compose.yml](docker-compose.yml) 实现 Zeek 传感器与检测引擎一键容器化部署。

2. **统一 52 维规范特征空间与多数据集适配框架** ([schema.py](src/nids/features/schema.py), [datasets/](src/nids/datasets/))
   - 构建覆盖基础流与传输层、流量体量与双向不对称、速率/IAT 时序突发、TCP 细粒度标志位、L7 应用层上下文、滑动窗口行为图谱 6 大特征家族的 **52 维规范特征体系**；
   - 原生支持 **UNSW-NB15**、**CIC-DDoS2019**、**CSE-CIC-IDS2018**（及可选 CIC-IDS2017）无缝映射至同一特征空间与 **10 大统一威胁分类法**，并支持从原始 `.zip` 归档零落盘流式提取，极大节省磁盘空间。

3. **跨平台 C++20 高速核心引擎** ([cpp/](cpp/))
   - **AFCM++ 核自适应模糊聚类引擎** ([afcm.cpp](cpp/src/afcm.cpp))：动态连续内存布局、K-Means++ 启发式初始化、鲁棒中位数核带宽 $\beta$、防相消 `-expm1` 高斯核计算、防溢出缩放与 OpenMP 并行加速，实测 52 维 8 簇推理吞吐达 **714.6 万流/秒**；
   - **O(1) 实时流特征聚合器** ([feature_aggregator.cpp](cpp/src/feature_aggregator.cpp))：使用滑动时间队列与哈希引用计数实时计算 52 维特征，吞吐达 **33,825 流/秒**，与 Python 端数值相对误差低至 $4.6 \times 10^{-8}$；
   - 提供标准跨平台 [CMakeLists.txt](CMakeLists.txt) 与 [CMakePresets.json](CMakePresets.json)，支持 Windows MSVC 与 Linux GCC/Clang 编译及 CTest 自动化验证。

4. **三阶段 AFCM-MoE 深度学习检测引擎与单图 ONNX 部署** ([models/](src/nids/models/))
   - **Stage I（AFCM++ 核模糊聚类层）**：计算样本在 8 个模糊子空间中的软隶属度向量 $\mathbf{u}(\mathbf{x})$ 与高斯核距离 $\mathbf{D}_K(\mathbf{x})$；
   - **Stage II（SE-ResMLP 残差通道注意力专家集群）**：为每个模糊子空间训练独立深度残差特征注意力专家，结合软模糊加权 **Class-Balanced Focal Loss**、标签平滑、AdamW、余弦退火与 FP16 AMP 混合精度训练；
   - **Stage III（动态模糊门控元融合 + 零日 OOD 检测）**：在模糊加权集成之上引入上下文动态门控修正，并融合最小高斯核距离与预测香农熵校准零日/未知攻击告警阈值；
   - **单图 ONNX 生产导出**：将 Stage I~III 完整打包为仅 **9.21 MB** 的 `nids_afcm_moe.onnx`，与 PyTorch 输出最大绝对偏差仅 $1.19 \times 10^{-7} \sim 3.58 \times 10^{-7}$。

5. **实时流检测服务与现代 SOC 监控看板** ([runtime/](src/nids/runtime/), [index.html](src/nids/web/index.html))
   - 基于 FastAPI + WebSocket 提供实时 REST 检测接口、WebSocket 告警推送、Elastic Common Schema (ECS) 标准告警落盘以及内置暗色 SOC 实时监控面板。

---

## v1.0 真实数据集基准实测表现（RTX 3060 GPU，累计 959,477 条流量）

| 评测集 | 测试样本量 | Accuracy | Macro-F1 | Weighted-F1 | 攻击检出率 (DR) | 误报率 (FPR) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **UNSW-NB15**（9 类攻击） | 82,332 | 77.15% | 49.53% | 77.54% | 96.32% | 22.56% | **0.9767** | **0.9834** |
| **CIC-DDoS2019**（01-12→03-11 跨天测试） | 161,449 | **99.43%** | **99.14%** | **99.43%** | **99.98%** | **2.62%** | **0.9999** | **1.0000** |
| **CSE-CIC-IDS2018**（10 天全谱系） | 84,496 | **92.13%** | **79.58%** | **90.58%** | 88.58% | **1.04%** | **0.9774** | **0.9786** |
| **三库联合生产模型**（10 大统一威胁类） | 328,277 | **88.29%** | **71.92%** | **88.92%** | **91.86%** | 9.11% | **0.9754** | **0.9876** |

详尽逐类精确率/召回率/F1、混淆矩阵及吞吐压测请见 [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)。

---

## 目录结构

```text
NIDS/
├── CMakeLists.txt / CMakePresets.json   # 跨平台 CMake + C++20 / OpenMP 构建配置
├── pyproject.toml                       # PEP 621 Python 包、Ruff、Mypy、Pytest 配置
├── Dockerfile / docker-compose.yml      # Zeek 7 + NIDS 引擎一键容器编排
├── .github/workflows/ci.yml             # C++20 (Windows/Ubuntu) + Python 自动化 CI
├── configs/                             # 系统配置 (default.yaml) 与数据集定义 (datasets.yaml)
├── cpp/                                 # C++20 核心引擎（AFCM++ OpenMP、O(1) 滑动窗聚合器、CTest）
├── zeek/                                # Zeek 6/7/8 遥测脚本套件 (zkg 规范)
├── src/nids/                            # Python 核心包（特征、多数据集适配、AFCM-MoE、ONNX、API/看板、CLI）
├── tests/                               # Pytest 自动化测试套件（含 C++/Python 与 PyTorch/ONNX 对齐测试）
├── artifacts/                           # v1.0 实测基准报告与检查点元数据
└── docs/                                # 系统架构、实测基准报告与 Zeek 部署指南
```

---

## 快速开始

### 1. 安装 Python 环境与核心包
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126  # 或 CPU 版
pip install -e ".[dev]"
```

### 2. 编译并测试 C++20 核心引擎（标准 CMake）
```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DNIDS_BUILD_TESTS=ON
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

### 3. 训练模型（支持合成快速验证 / 单库 / 三库联合）
```bash
# 使用仿真 Zeek 流量快速端到端验证训练与 ONNX 导出
nids train --dataset synthetic --save-dir artifacts/checkpoints/demo

# 使用本地数据集目录训练（支持 CSV / Parquet / 官方 Zip 流式读取）
nids train --dataset unsw_nb15 --data-dir /path/to/unsw_nb15 --save-dir artifacts/checkpoints/unsw_nb15
nids train --dataset combined --data-dir /path/to/datasets_root --save-dir artifacts/checkpoints/latest
```

### 4. 回放 Zeek JSONL 流量日志与启动 SOC 实时看板
```bash
# 回放 Zeek JSONL（--generate-demo 可在文件不存在时自动生成仿真多攻击日志）
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/latest --generate-demo

# 启动 FastAPI 实时检测接口与 Web SOC 看板 (http://127.0.0.1:8088)
nids serve --model-dir artifacts/checkpoints/latest --host 127.0.0.1 --port 8088
```

### 5. 运行全套自动化测试与代码规范检查
```bash
pytest
ruff check src tests
```

---

## 技术文档导航
- [系统架构与数学原理 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)
- [v1.0 实测性能基准报告 (docs/BENCHMARK_REPORT.md)](docs/BENCHMARK_REPORT.md)
- [Zeek 6/7/8 部署与流量接入指南 (docs/ZEEK_DEPLOYMENT.md)](docs/ZEEK_DEPLOYMENT.md)

---

## 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and related follow-up study *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考该文献的核模糊聚类与多神经网络结合思路，并在后续工程迭代中演化为当前的 AFCM-MoE 架构）。
2. Kuo-Lung Wu and Miin-Shen Yang, *"Alternative c-means clustering algorithms"*, Pattern Recognition, 35(10): 2267–2278, 2002.
3. Nour Moustafa and Jill Slay, *"UNSW-NB15: a comprehensive data set for network intrusion detection systems"*, MilCIS, 2015.
4. Iman Sharafaldin et al., *"Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy (CICDDoS2019)"*, IEEE ICCST, 2019.
5. Communications Security Establishment (CSE) & Canadian Institute for Cybersecurity (CIC), *"A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018)"*, 2018.
