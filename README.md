# NIDS v2.0 — 基于 Deep-DFC 深度模糊原型与异构双范式级联的现代网络入侵检测系统

[![Version](https://img.shields.io/badge/Release-v2.0.0-10b981.svg)](https://github.com/fuChenLueYing/NIDS)
[![Architecture](https://img.shields.io/badge/Engine-Deep--DFC%20Hybrid%20Cascade-6366f1.svg)](docs/ARCHITECTURE.md)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20CMake-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/Python-3.12%20%2F%20PyTorch%20%2B%20GBDT-EE4C2C.svg)](pyproject.toml)
[![Zeek](https://img.shields.io/badge/Sensor-Zeek%207%2F8%20JA4%2B%20%2F%20QUIC-0A9396.svg)](zeek/scripts/nids_features.zeek)
[![ONNX](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED.svg)](src/nids/models/deep_dfc_net.py)

**NIDS v2.0** 是一款面向 2026+ 真实高速加密网络与云原生实战环境打造的下一代网络入侵检测系统。系统在 v1.0（`AFCM-MoE`）基础上实现全方位代际重构：保留模糊聚类核心哲学并彻底重构底层算法为 **端到端可微双池深度度量模糊原型 (`Deep-DFC`)**，融合 **Zeek 7/8 `JA4+/QUIC/DoH` 加密遥测 + C++20 76 维零碰撞特征与 10s 无身份归纳主机图谱 + Stage-0 极速早退 + 原生 `NaN` `LightGBM/CatBoost` + `PLR-TabM` (ICLR 2025) + 线性 `Selective-SSM` + `Split Conformal` 零日护栏 + 毫秒级 `TreeSHAP` + `MITRE ATT&CK` + SOC v2.0 实时态势看板**。

---

## 核心技术突破（v2.0.0）

1. **76 维零碰撞规范特征体系 + 原生 `NaN` / 缺失掩码双模态预处理** ([schema.py](src/nids/features/schema.py), [preprocessor.py](src/nids/features/preprocessor.py))
   - 彻底消除跨库槽位冲突，不同传感器/数据集缺失字段严格保留 IEEE 754 `NaN`；
   - 完整覆盖包长分布、IAT 动力学、`sttl/dttl`、实测 `tcp_rtt_ms`、初始 TCP 窗口、`Fwd Seg Size Min`、Active/Idle、`ct_state_ttl` 与真实 2s/10s 时间戳并发上下文；
   - 双模态零泄漏输出：GBDT 原生学习最优 `NaN` 路由，深度分支显式融合二值缺失掩码。

2. **Zeek 6/7/8 全加密遥测与 C++20 无身份归纳主机图谱** ([zeek/](zeek/), [cpp/](cpp/))
   - [nids_features.zeek](zeek/scripts/nids_features.zeek) 原生采集 **TLS 1.3 `JA4 / JA4S` 抗乱序握手指纹**、**`QUIC (HTTP/3)`**、**`DoH` 隐蔽隧道启发式**与精确 TCP 握手 RTT；
   - C++20 [feature_aggregator.cpp](cpp/src/feature_aggregator.cpp) 均摊 $O(1)$ 实时维护 2s 突发窗口 + **10s 无 IP 身份泄漏归纳主机图谱**（源出度 + 目的入度），与 Python 端 76 维含 `NaN` 逐位严格等价。

3. **核心算法重构：`Deep-DFC` 可微双池模糊原型 + 异构双范式级联** ([models/](src/nids/models/))
   - **Stage 0（`< 10 µs` 极速早退闸门）**：轻量 `LightGBM` 快筛明确正常流量，抵御 10G+ DDoS 反制洪泛；
   - **Stage 1A（原生 `NaN` 异构双树）**：`LightGBM` + `CatBoost` 精准拟合网络协议硬边界与跨库缺失；
   - **Stage 1B（端到端 `DeepDfcNeuralBranch`，单图导出 `deep_dfc.onnx`）**：整合 **`PLR-TabM`（ICLR 2025）** 参数共享集成、跨 7 大特征家族双向线性 **`Selective-SSM`** 与 **`Deep-DFC` 双池 Student-t 模糊原型**（6 正常业务原型 + 12 攻击原型 + 防坍缩分离正则）；
   - **四重防投毒在线无标注 EMA 原型自适应**：抵抗跨网段冷启动与业务概念漂移（压测对 1,000 条攻击样本实现 **100% 投毒拦截**），支持 API 一键开关与锚点回滚。

4. **实战安全运营闭环（Zero-Day + Explainable SOC v2.0）** ([runtime/](src/nids/runtime/), [index.html](src/nids/web/index.html))
   - **Split Conformal Prediction**：分布无关有限样本误差界 $\alpha$，对未知分布外样本主动触发 `ZeroDay_Abstain` 安全拒识；
   - **毫秒级 `TreeSHAP` + `Deep-DFC` 原型偏离证据 + `MITRE ATT&CK v15+`**：仅对告警流按需归因，在 SOC v2.0 看板点击告警即可查看 Top-5 驱动特征与战术建议；
   - **在线概念漂移监测**：实时计算关键特征 **PSI** 与双子窗 **ADWIN** 拒识率突变预警。

---

## v2.0 vs v1.0 真实数据集权威实测对比（RTX 3060 GPU，943,750 条真实流）

| 评测集 | 版本 | Accuracy | Macro-F1 | Weighted-F1 | 攻击检出率 (DR) | 误报率 (FPR) | ROC-AUC | 核心亮点 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **CIC-DDoS2019** (01-12→03-11 跨天) | v1.0 | 99.43% | 99.14% | 99.43% | 99.98% | 2.62% | 0.9999 | — |
| | **v2.0** | **99.88%** | **99.78%** | **99.88%** | **99.98%** | **0.64%** | **1.0000** | **误报率暴降 4.1× (-75.6%)** |
| **CSE-CIC-IDS2018** (全 10 天混合) | v1.0 | 92.13% | 79.58% | 90.58% | 88.58% | 1.04% | 0.9774 | — |
| | **v2.0** | **93.30%** | **87.20%** | **92.70%** | **91.57%** | 2.10% | **0.9883** | **`WebAttack` F1 +20.8%，`Infiltration` 召回 2.29×，早退 1.46× 零损** |
| **UNSW-NB15** (官方分割) | v1.0 | 77.15% | 49.53% | 77.54% | 96.32% | 22.56% | 0.9767 | — |
| | **v2.0** | 75.89% | **52.64%** | **78.40%** | **98.12%** | 26.37% | **0.9824** | **`DoS_DDoS` F1 2.25×，漏报率砍半** |
| **三库联合 10 类模型** (94.3 万流) | v1.0 | 88.29% | 71.92% | 88.92% | 91.86% | 9.11% | 0.9754 | — |
| | **v2.0** | **91.35%** | **74.90%** | **92.42%** | **98.07%** | 11.91% | **0.9948** | **DR +6.21%（漏报降 76%），`WebAttack` F1 94.27%，训练快 24.7%** |

- **对抗微扰鲁棒性（±15% 包长/速率/IAT 扰动）**：融合引擎检出率仅微降 `0.15%`（`98.08% → 97.93%`），其中 `Deep-DFC` 平滑流形 (`97.98%`) 反超纯 `LightGBM` (`97.78%`)。
- 详尽对比分析、分支消融与压测数据请见 [docs/V2_VS_V1_COMPARISON.md](docs/V2_VS_V1_COMPARISON.md) 与 [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)。

---

## 目录结构

```text
NIDS/
├── CMakeLists.txt / CMakePresets.json   # 跨平台 CMake + C++20 / OpenMP 构建配置
├── pyproject.toml                       # PEP 621 Python 包（PyTorch/LightGBM/CatBoost/SHAP/FastAPI/ONNX）
├── Dockerfile / docker-compose.yml      # Zeek 7 + NIDS v2.0 一键容器编排
├── .github/workflows/ci.yml             # C++20 (Windows/Ubuntu) + Python 全套 CI
├── configs/                             # v2.0 系统配置 (default.yaml) 与数据集定义 (datasets.yaml)
├── cpp/                                 # C++20 核心引擎（76 维零碰撞流聚合器、10s 归纳图谱、AFCM++、CTest）
├── zeek/                                # Zeek 6/7/8 遥测套件 (JA4/JA4S、QUIC/DoH、TCP RTT、10s 归纳度数)
├── src/nids/                            # Python 核心包（76 维特征、多库流式适配器、Deep-DFC Hybrid Cascade、Conformal/SHAP/Drift、SOC v2.0）
├── tests/                               # 18 项 Pytest 自动化测试（含跨语言 76 维对齐、ONNX 精度、防投毒 EMA、Conformal/SHAP/API）
├── artifacts/                           # v1.0 & v2.0 实测基准 JSON 报告与检查点元数据
└── docs/                                # 架构原理、v2.0 vs v1.0 对比报告、基准报告与 Zeek 部署指南
```

---

## 快速开始

### 1. 安装环境与依赖
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126  # 或 CPU 版
pip install -e ".[dev]"
```

### 2. 编译并验证 C++20 核心引擎（标准 CMake）
```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DNIDS_BUILD_TESTS=ON
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

### 3. 训练 v2.0 Deep-DFC Hybrid Cascade 模型
```bash
# 使用仿真 Zeek 流量快速端到端验证（默认 v2.0 引擎）
nids train --dataset synthetic --save-dir artifacts/checkpoints/demo

# 使用本地真实数据集目录训练（支持 CSV / Parquet / 官方 Zip 零落盘流式抽取）
nids train --dataset unsw_nb15 --data-dir /path/to/unsw_nb15 --save-dir artifacts/checkpoints/unsw_nb15
nids train --dataset combined --data-dir /path/to/datasets_root --save-dir artifacts/checkpoints/latest

# 可选：指定 --engine afcm_moe 复现 v1.0 基线架构
nids train --dataset synthetic --engine afcm_moe --save-dir artifacts/checkpoints/v1_demo
```

### 4. 回放 Zeek 流量与启动 SOC v2.0 实时监控看板
```bash
# 回放 Zeek JSONL 并生成含 TreeSHAP 与 MITRE ATT&CK 的 ECS 告警
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/latest --generate-demo

# 启动 FastAPI + WebSocket SOC v2.0 监控看板 (http://127.0.0.1:8088)
nids serve --model-dir artifacts/checkpoints/latest --host 127.0.0.1 --port 8088
```

### 5. 运行全套自动化测试与代码检查
```bash
pytest
ruff check src tests
```

---

## 技术文档导航
- [v2.0 vs v1.0 全面演进与对比报告 (docs/V2_VS_V1_COMPARISON.md)](docs/V2_VS_V1_COMPARISON.md)
- [NIDS v2.0 系统架构与核心数学原理 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)
- [v2.0 实测性能基准报告 (docs/BENCHMARK_REPORT.md)](docs/BENCHMARK_REPORT.md)
- [Zeek 6/7/8 部署与流量接入指南 (docs/ZEEK_DEPLOYMENT.md)](docs/ZEEK_DEPLOYMENT.md)

---

## 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and related follow-up study *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考该文献的模糊聚类思想，并经 v1.0 工程现代化与 v2.0 端到端深度度量重构演化为当前的 `Deep-DFC Hybrid Cascade` 架构）。
2. Yury Gorishniy et al., *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
3. Yury Gorishniy, Ivan Rubachev, and Artem Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
4. Albert Gu and Tri Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*, COLM 2024.
5. Anastasios N. Angelopoulos and Stephen Bates, *"Conformal Prediction: A Gentle Introduction"*, Foundations and Trends in Machine Learning, 2023.
6. Scott M. Lundberg et al., *"From local explanations to global understanding with explainable AI for trees (TreeSHAP)"*, Nature Machine Intelligence, 2020.
7. Nour Moustafa and Jill Slay, *"UNSW-NB15: a comprehensive data set for network intrusion detection systems"*, MilCIS, 2015.
8. Iman Sharafaldin et al., *"Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy (CICDDoS2019)"*, IEEE ICCST, 2019.
9. Communications Security Establishment (CSE) & Canadian Institute for Cybersecurity (CIC), *"A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018)"*, 2018.
