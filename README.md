# NIDS v2.0 — 基于 Deep-DFC 深度模糊原型与异构双范式级联的网络入侵检测系统

[![Version](https://img.shields.io/badge/Release-v2.0.1-10b981.svg)](https://github.com/fuChenLueYing/NIDS)
[![Architecture](https://img.shields.io/badge/Engine-Deep--DFC%20Hybrid%20Cascade-6366f1.svg)](docs/ARCHITECTURE.md)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20CMake-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/Python-3.12%20%2F%20PyTorch%20%2B%20GBDT-EE4C2C.svg)](pyproject.toml)
[![Zeek](https://img.shields.io/badge/Sensor-Zeek%207%2F8%20JA4%2B%20%2F%20QUIC-0A9396.svg)](zeek/scripts/nids_features.zeek)
[![ONNX](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED.svg)](src/nids/models/deep_dfc_net.py)

**NIDS v2.0 (`v2.0.1`)** 是在 v1.0（`AFCM-MoE`）基础上迭代重构的现代网络入侵检测引擎。系统保留模糊聚类软归属核心思想，将底层重构为**端到端可微双池各向异性深度度量模糊原型 (`Deep-DFC`)**，结合 **Zeek 6/7/8 `JA4/JA4S/QUIC/DoH` 遥测 + C++20/Python 严格因果 76 维零碰撞流聚合与 10s 无身份归纳主机图谱 + Stage-0 极速早退 + 原生 `NaN` `LightGBM/CatBoost` + `PLR-TabM` (ICLR 2025) + 双向 `Selective-SSM` + 严格四分集 `Split Conformal` + `TreeSHAP` + `MITRE ATT&CK` + 真实多切分 `ADWIN/PSI` + 安全加固 SOC v2.0 看板**。

---

## 核心特性（v2.0.1）

1. **76 维零碰撞严格因果特征体系 + 原生 `NaN` / 缺失掩码双模态预处理** ([schema.py](src/nids/features/schema.py), [preprocessor.py](src/nids/features/preprocessor.py))
   - 消除跨库槽位冲突，不同传感器/数据集缺失字段保留 IEEE 754 `NaN`；
   - 离线 Python 流式适配器与在线 C++20 `StreamFeatureAggregator` 统一采用**严格因果滚动时间窗 `[t - W, t]`**（2s 突发窗 + 10s 归纳主机扇出图谱），禁止同桶内未来流泄漏；CSE-CIC-IDS2018 评测采用按天/按类**时序切分 + 10s 隔离带 (Embargo)**。

2. **Zeek 6/7/8 加密遥测与 C++20 归纳主机图谱** ([zeek/](zeek/), [cpp/](cpp/))
   - [nids_features.zeek](zeek/scripts/nids_features.zeek) 采集 TLS 1.3 `JA4/JA4S`、QUIC (HTTP/3)、DoH 启发式与精确 TCP 握手 RTT；
   - C++20 [feature_aggregator.cpp](cpp/src/feature_aggregator.cpp) 与 Python 端 76 维特征（含 `NaN` 掩码、确定性 FNV-1a 哈希与 10s 归纳图谱度数）经跨语言一致性测试验证严格等价。

3. **核心算法：`Deep-DFC` 各向异性双池模糊原型 + 异构双范式级联** ([models/](src/nids/models/))
   - **Stage 0（批量均摊 `< 2 µs/流` 快筛闸门）**：轻量 `LightGBM` 快速放行明确正常流（高正常占比 95%–99% 下 CPU 实测加速 **1.68×–2.18×**；高攻击占比场景可按配置关闭避免额外开销）；
   - **Stage 1A（原生 `NaN` 异构双树）**：`LightGBM` + `CatBoost` 拟合协议硬边界与跨库缺失路由；
   - **Stage 1B（单图导出 `deep_dfc.onnx`）**：整合 `PLR-TabM`（ICLR 2025）、覆盖全序列双端池化的双向 `Selective-SSM` 与**逐原型逐维对角各向异性精度 `Deep-DFC` 双池 Student-t 模糊原型**（保留径向距离语义，无定半径超球坍缩）；
   - **四重防投毒在线无标注 EMA 原型自适应**：在独立验证集上数据驱动标定门槛；实测在吸收 **51.2%–58.0%** 温和正常业务漂移的同时，对 1,000 条攻击投毒流实现 **100% 拒绝**（实验压测结论）。

4. **开放集评估、可解释与 SOC 安全闭环** ([runtime/](src/nids/runtime/), [index.html](src/nids/web/index.html))
   - **严格四分集 Split Conformal**（训练 / 早停融合验证 / 独立 Conformal 校准 / 留出测试）：在可交换 (i.i.d.) 假设下具备 $1-\alpha$ 有限样本覆盖界，在真实跨天/时序分布漂移下如实审计经验覆盖率与 95% Wilson 置信区间；
   - **按需 `TreeSHAP` + `MITRE ATT&CK v15+`**：仅对告警流调用（实测批处理 `11.8–20.9 ms/告警`，单条 `p50 54–96 ms`），并由测试强制验证 `method == "TreeSHAP"`；
   - **真实多切分 `ADWIN` (Bifet & Gavaldà 2007) + 拉普拉斯平滑 `PSI`** 在线概念漂移检测；
   - **SOC 安全加固**：前端全量 HTML 转义 + CSP/安全响应头防止存储型 XSS，REST/WebSocket 支持 `--api-key` (`NIDS_API_KEY`) 鉴权与严格 `Origin` 白名单（防 CSWSH）。

---

## 同一严格因果测试集（SHA-256 验证）v2.0 vs v1.0 实测汇总

> 下表为 **100% 相同严格因果 76 维测试集**（通过 `nids benchmark` 一键复现，含 SHA-256 指纹校验）上的 `v1.0 (AFCM-MoE)` 与 `v2.0 (Deep-DFC Hybrid Cascade)` 公平对比。**注意区分任务粒度**：CIC-DDoS2019 规范映射后为 2 类二分类，不与 6/8/10 类多分类的 Macro-F1 直接混比。

| 评测集（粒度 / 测试流数） | 版本 | Accuracy | Macro-F1 | Weighted-F1 | Binary DR | Binary FPR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **UNSW-NB15** *(8 类多分类 / 82,332)* | v1.0 | **77.04%** | 49.52% | 77.63% | 97.09% | **22.91%** | 0.9805 | 0.9859 |
| | **v2.0** | 74.94% | **52.16%** | **77.65%** | **98.48%** | 28.71% | **0.9826** | **0.9873** |
| **CSE-CIC-IDS2018** *(6 类时序+10s隔离 / 82,823)* | v1.0 | **89.03%** | 81.79% | **88.55%** | 91.05% | **1.71%** | 0.9822 | 0.9832 |
| | **v2.0** | 87.92% | **81.84%** | 87.82% | **92.16%** | 2.85% | **0.9854** | **0.9856** |
| **CIC-DDoS2019** *(2 类二分类跨天 / 152,353)* | v1.0 | **99.88%** | **99.79%** | **99.88%** | 99.98% | **0.62%** | 0.999985 | 0.999997 |
| | **v2.0** | 99.78% | 99.60% | 99.78% | 99.98% | 1.24% | **0.999990** | **0.999998** |
| **三库联合 10 类** *(10 类 / 317,508)* | v1.0 | **90.86%** | **73.16%** | **91.77%** | 97.84% | **9.48%** | 0.9942 | 0.9973 |
| | **v2.0** | 89.62% | 72.12% | 90.98% | **98.31%** | 12.40% | **0.9946** | **0.9974** |

- **同源对比客观解读**：当 v1.0 同样接入 v2.0 构建的 76 维零碰撞因果特征时，两者在闭集指标上各有侧重——**v2.0 在全部 4 个基准上均取得更高的 `ROC-AUC`、`PR-AUC` 与攻击检出率 `DR`**（并额外留出 12% 训练样本用于独立 Conformal 校准，且在 UNSW 难类 `DoS_DDoS` F1 达 v1.0 的 2.02×、CIC-IDS2018 `Infiltration` F1 +5.84%），同时提供 v1.0 不具备的**真实 LOAO 未知攻击零日检测（纯几何 OOD AUC `0.9895`、捕获率 `87.16%`）、±15% 对抗微扰鲁棒性（DR 仅降 `0.08%`）、防投毒在线 EMA（正常漂移接受率 `58.0%` + 投毒拒绝率 `100%`）、Stage-0 高正常占比加速（最高 `2.18×`）与 TreeSHAP 可解释闭环**；v1.0 在同源 76 维下的默认阈值 FPR 偏低。
- 完整正负面数据、分布漂移下 Conformal 实测覆盖率、Stage-0 高攻击占比开销分析与 LOAO 细节请见 [docs/V2_VS_V1_COMPARISON.md](docs/V2_VS_V1_COMPARISON.md) 与 [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)。

---

## 目录结构

```text
NIDS/
├── CMakeLists.txt / CMakePresets.json   # 跨平台 CMake + C++20 / OpenMP 构建配置
├── pyproject.toml                       # PEP 621 Python 包（PyTorch/LightGBM/CatBoost/SHAP/FastAPI/ONNX）
├── Dockerfile / docker-compose.yml      # Zeek 7 + NIDS v2.0 一键容器编排
├── .github/workflows/ci.yml             # C++20 (Windows/Ubuntu) + Python 全套 CI
├── configs/                             # v2.0 系统配置 (default.yaml) 与数据集定义 (datasets.yaml)
├── cpp/                                 # C++20 核心引擎（76 维严格因果流聚合器、10s 归纳图谱、AFCM++、CTest）
├── zeek/                                # Zeek 6/7/8 遥测套件 (JA4/JA4S、QUIC/DoH、TCP RTT、10s 归纳度数)
├── src/nids/                            # Python 核心包（特征、严格因果适配器、Deep-DFC Cascade、evaluation 基准框架、SOC v2.0）
├── tests/                               # 19 项 Pytest 自动化测试（含严格因果窗、时序隔离切分、留出集 Conformal、TreeSHAP、XSS/Origin 防护）
├── artifacts/                           # 同源 SHA-256 实测基准 JSON 报告与轻量检查点元数据
└── docs/                                # 架构原理、v2.0 vs v1.0 对比报告、基准报告与 Zeek 部署指南
```

---

## 快速开始（干净克隆可完整复现）

> **说明**：为保持 Git 仓库轻量，模型大权重文件（`.pt` / `.onnx` / `.cbm` / LightGBM `.txt`）已由 `.gitignore` 排除，仅保留元信息 JSON。**全新克隆仓库后，请先执行步骤 3 生成演示模型（约 15 秒）或使用真实数据集训练，再运行步骤 4 的 `replay` / `serve`。**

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

### 3. 训练模型或一键复现全套同源基准
```bash
# 快速端到端训练演示模型（合成 Zeek 流量，干净克隆立即可跑，~15 秒）
nids train --dataset synthetic --save-dir artifacts/checkpoints/demo

# 使用本地真实数据集训练（支持 CSV / Parquet / 官方 Zip 零落盘严格因果流式抽取）
nids train --dataset unsw_nb15 --data-dir /path/to/unsw_nb15 --save-dir artifacts/checkpoints/unsw_nb15
nids train --dataset combined --data-dir /path/to/datasets_root --save-dir artifacts/checkpoints/latest

# 一键复现同源 SHA-256 的 v1.0 vs v2.0 基准、微基准、LOAO 零日与对抗/EMA 压测
nids benchmark --data-dir /path/to/datasets_root --output-json artifacts/benchmark_results_v2.json
```

### 4. 回放 Zeek 流量与启动安全加固的 SOC v2.0 实时看板
```bash
# 使用步骤 3 生成的检查点（如 demo 或 latest）回放仿真 Zeek JSONL
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/demo --generate-demo

# 启动 SOC v2.0 监控看板（默认仅监听 127.0.0.1；跨网段暴露时务必启用 --api-key 与 --allowed-origin）
nids serve --model-dir artifacts/checkpoints/demo --host 127.0.0.1 --port 8088
# 示例（启用访问控制）：
# nids serve --model-dir artifacts/checkpoints/demo --host 0.0.0.0 --port 8088 --api-key "$NIDS_API_KEY" --allowed-origin "https://soc.example.internal"
```

### 5. 运行全套自动化测试与代码检查
```bash
pytest
ruff check src tests
```

---

## 技术文档导航
- [v2.0 vs v1.0 全面演进与同源实测对比报告 (docs/V2_VS_V1_COMPARISON.md)](docs/V2_VS_V1_COMPARISON.md)
- [NIDS v2.0 系统架构与核心数学原理 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)
- [v2.0 实测性能基准与审计报告 (docs/BENCHMARK_REPORT.md)](docs/BENCHMARK_REPORT.md)
- [Zeek 6/7/8 部署与安全接入指南 (docs/ZEEK_DEPLOYMENT.md)](docs/ZEEK_DEPLOYMENT.md)

---

## 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and related follow-up study *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考该文献的模糊聚类思想，并经 v1.0 工程现代化与 v2.0 端到端深度度量重构演化为当前的 `Deep-DFC Hybrid Cascade` 架构）。
2. Yury Gorishniy et al., *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
3. Yury Gorishniy, Ivan Rubachev, and Artem Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
4. Albert Gu and Tri Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*, COLM 2024.
5. Anastasios N. Angelopoulos and Stephen Bates, *"Conformal Prediction: A Gentle Introduction"*, Foundations and Trends in Machine Learning, 2023.
6. Albert Bifet and Ricard Gavaldà, *"Learning from Time-Changing Data with Adaptive Windowing (ADWIN)"*, SIAM SDM, 2007.
7. Scott M. Lundberg et al., *"From local explanations to global understanding with explainable AI for trees (TreeSHAP)"*, Nature Machine Intelligence, 2020.
8. Nour Moustafa and Jill Slay, *"UNSW-NB15: a comprehensive data set for network intrusion detection systems"*, MilCIS, 2015.
9. Iman Sharafaldin et al., *"Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy (CICDDoS2019)"*, IEEE ICCST, 2019.
10. Communications Security Establishment (CSE) & Canadian Institute for Cybersecurity (CIC), *"A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018)"*, 2018.
