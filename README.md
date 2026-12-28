# NIDS v1.0 — 基于 Zeek、C++20 与 AFCM-MoE 的现代网络入侵检测系统

[![Version](https://img.shields.io/badge/Maintenance-v1.0.1-0ea5e9.svg)](docs/MAINTENANCE_V1.0.1.md)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20Visual%20Studio%202026-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/Python-3.12%20%2F%20PyTorch%20CUDA-EE4C2C.svg)](pyproject.toml)
[![Zeek](https://img.shields.io/badge/Sensor-Zeek%206%2F7%2F8%20JSON-0A9396.svg)](zeek/scripts/nids_features.zeek)
[![ONNX](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED.svg)](src/nids/models/onnx_export.py)

**NIDS v1.0.1** 是 `v1.0.0` 的隔离维护分支，保留 52 维 AFCM-MoE 架构，不包含
`master` 上的 v2 Deep-DFC 实现。系统采用 **Zeek 6/7/8 结构化流量遥测 + C++20 特征聚合与核模糊聚类引擎 + PyTorch 三阶段 AFCM-MoE + ONNX Runtime + FastAPI/WebSocket 看板**。

> 重要边界：仓库只提交历史流程元数据，不附带可直接推理的 `.onnx`/`.pt` 权重。请先按快速开始生成检查点。OOD 是启发式尾部告警，不是已经量化验证的零日召回率。完整修复与保留限制见 [MAINTENANCE_V1.0.1.md](docs/MAINTENANCE_V1.0.1.md)。

---

## 核心技术特性（v1.0.0）

1. **Zeek 6/7/8 多维流量遥测套件** ([zeek/](zeek/))
   - 符合标准 `zkg` 包规范，通过 [nids_features.zeek](zeek/scripts/nids_features.zeek) 直接输出结构化 JSONL 流量特征流；
   - 涵盖 L3/L4 连接与传输特征、**TLS / DNS / HTTP L7 应用层元数据与香农熵**；
   - Zeek 侧 `&create_expire` 表只输出辅助主机计数；严格的 2 秒滑动窗口由 C++/Python 事件队列重建；
   - 提供 [docker-compose.yml](docker-compose.yml) 编排模板；镜像不内置训练权重，需挂载自行生成的检查点。

2. **统一 52 维规范特征空间与多数据集适配框架** ([schema.py](src/nids/features/schema.py), [datasets/](src/nids/datasets/))
   - 构建覆盖基础流与传输层、流量体量与双向不对称、速率/IAT 时序突发、TCP 细粒度标志位、L7 应用层上下文、滑动窗口行为图谱 6 大特征家族的 **52 维规范特征体系**；
   - 原生支持 UNSW-NB15、CIC-DDoS2019、CSE-CIC-IDS2018 及可选 CIC-IDS2017 的 52 列位置映射与 10 类标签映射；
   - **限制**：部分列在不同数据源中仍是代理量或零填充，不能视为物理语义完全一致的统一特征；联合基准不直接等同于在线 Zeek 泛化精度。

3. **Visual Studio MSVC C++20 高速核心引擎** ([cpp/](cpp/))
   - **AFCM++ 核自适应模糊聚类引擎** ([afcm.cpp](cpp/src/afcm.cpp))：动态连续内存布局、K-Means++ 启发式初始化、鲁棒中位数核带宽 $\beta$、防相消 `-expm1` 高斯核计算、防溢出缩放与 OpenMP 并行加速，实测 52 维 8 簇推理吞吐达 **714.6 万流/秒**；
   - **O(1) 实时流特征聚合器** ([feature_aggregator.cpp](cpp/src/feature_aggregator.cpp))：使用滑动时间队列与哈希引用计数实时计算 52 维特征，吞吐达 **33,825 流/秒**，与 Python 端数值相对误差低至 $4.6 \times 10^{-8}$；
   - 提供标准 [CMakeLists.txt](CMakeLists.txt)、[CMakePresets.json](CMakePresets.json) 与 [build_cpp.ps1](scripts/build_cpp.ps1)，原生支持 Visual Studio 2026 开发与 CTest 验证。

4. **三阶段 AFCM-MoE 深度学习检测引擎与单图 ONNX 部署** ([models/](src/nids/models/))
   - **Stage I（AFCM++ 核模糊聚类层）**：计算样本在 8 个模糊子空间中的软隶属度向量 $\mathbf{u}(\mathbf{x})$ 与高斯核距离 $\mathbf{D}_K(\mathbf{x})$；
   - **Stage II（SE-ResMLP 残差通道注意力专家集群）**：为每个模糊子空间训练独立深度残差特征注意力专家，结合软模糊加权 **Class-Balanced Focal Loss**、标签平滑、AdamW、余弦退火与 FP16 AMP 混合精度训练；
   - **Stage III（动态模糊门控元融合 + OOD 启发式告警）**：融合最小高斯核距离与预测熵，在正常验证集 99% 分位设置异常阈值；该阈值尚未用独立未知攻击集验证；
   - **单图 ONNX 生产导出**：将 Stage I~III 完整打包为仅 **9.21 MB** 的 `nids_afcm_moe.onnx`，与 PyTorch 输出最大绝对偏差仅 $1.19 \times 10^{-7} \sim 3.58 \times 10^{-7}$。

5. **实时流检测服务与现代 SOC 监控看板** ([runtime/](src/nids/runtime/), [index.html](src/nids/web/index.html))
   - 基于 FastAPI + WebSocket 提供实时 REST 检测接口、WebSocket 告警推送、Elastic Common Schema (ECS) 标准告警落盘以及内置暗色 SOC 实时监控面板。

---

## v1.0.0 历史基准快照（RTX 3060 GPU，累计 959,477 条流量）

下表保留自 `v1.0.0` 提交的历史 JSON。它使用上节所述代理/非完全统一列语义，且维护分支未重新训练模型，因此仅用于历史追踪，不应作为 v1.0.1 或在线 Zeek 的重新验证结果。

| 评测集 | 测试样本量 | Accuracy | Macro-F1 | Weighted-F1 | 攻击检出率 (DR) | 误报率 (FPR) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **UNSW-NB15**（官方分割，9 类攻击） | 82,332 | 77.15% | 49.53% | 77.54% | 96.32% | 22.56% | **0.9767** | **0.9834** |
| **CIC-DDoS2019**（01-12→03-11 跨天测试） | 161,449 | **99.43%** | **99.14%** | **99.43%** | **99.98%** | **2.62%** | **0.9999** | **1.0000** |
| **CSE-CIC-IDS2018**（10 天全谱系） | 84,496 | **92.13%** | **79.58%** | **90.58%** | 88.58% | **1.04%** | **0.9774** | **0.9786** |
| **三库联合生产模型**（10 大统一威胁类） | 328,277 | **88.29%** | **71.92%** | **88.92%** | **91.86%** | 9.11% | **0.9754** | **0.9876** |

详尽逐类精确率/召回率/F1、混淆矩阵及吞吐压测请见 [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)。

---

## 目录结构

```text
NIDS/
├── CMakeLists.txt / CMakePresets.json   # Visual Studio 2026 CMake + MSVC C++20 构建配置
├── pyproject.toml                       # PEP 621 Python 包、Ruff、Mypy、Pytest 配置
├── Dockerfile / docker-compose.yml      # Zeek 7 + NIDS 引擎一键容器编排
├── .github/workflows/ci.yml             # C++20 (Windows/Ubuntu) + Python 自动化 CI
├── configs/                             # 系统配置 (default.yaml) 与数据集定义 (datasets.yaml)
├── cpp/                                 # C++20 核心引擎（AFCM++ OpenMP、O(1) 滑动窗聚合器、CTest）
├── zeek/                                # Zeek 6/7/8 遥测脚本套件 (zkg 规范)
├── src/nids/                            # Python 核心包（特征、多数据集适配、AFCM-MoE、ONNX、API/看板、CLI）
├── tests/                               # Pytest 自动化测试套件（含 C++/Python 与 PyTorch/ONNX 对齐测试）
├── scripts/                             # Visual Studio 构建脚本、零落盘流式预处理与基准训练脚本
├── artifacts/                           # v1.0.0 历史报告与检查点元数据（不含可加载权重）
└── docs/                                # 系统架构、实测基准报告与 Zeek 部署指南
```

---

## 快速开始

### 1. 安装 Python 环境
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### 2. 编译并测试 C++20 核心引擎
```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_cpp.ps1 -Config Release
# 如需直接调用 Visual Studio IDE 打开工程：
powershell -ExecutionPolicy Bypass -File scripts\build_cpp.ps1 -Config Release -OpenIDE
```

Linux/macOS 可直接使用 CMake。脚本会读取 `NIDS_VS_ROOT`，或用 `vswhere` 自动定位 Visual Studio。

### 3. 生成一个可运行的演示检查点
```powershell
.\.venv\Scripts\nids.exe train --dataset synthetic --max-samples 1200 `
  --config-path configs\smoke.yaml --save-dir artifacts\checkpoints\demo
```

### 4. 启动实时 SOC 监控看板与检测 API
```powershell
.\.venv\Scripts\nids.exe serve --model-dir artifacts\checkpoints\demo --host 127.0.0.1 --port 8088
# 浏览器访问 http://127.0.0.1:8088
```

### 5. 回放 Zeek JSONL 流量日志并生成 ECS 告警
```powershell
.\.venv\Scripts\python.exe scripts\generate_sample_zeek.py
.\.venv\Scripts\nids.exe replay --input-file logs\sample_zeek.jsonl --model-dir artifacts\checkpoints\demo --alert-log logs\alerts.ecs.jsonl
```

### 6. 从本地原始归档构建数据并训练真实模型
```powershell
.\.venv\Scripts\python.exe scripts\prepare_local_datasets.py --source-dir "<本地数据集目录>"
.\.venv\Scripts\python.exe scripts\train_benchmark.py
```

### 7. 运行全套测试与代码规范检查
```powershell
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\ruff.exe check src tests scripts
```

---

## 技术文档导航
- [v1.0.1 维护说明、修复范围与保留限制 (docs/MAINTENANCE_V1.0.1.md)](docs/MAINTENANCE_V1.0.1.md)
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
