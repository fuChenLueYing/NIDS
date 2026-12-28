# NIDS v2.0 — 网络入侵检测系统

[![Release](https://img.shields.io/badge/Release-v2.0.1-10b981.svg)](https://github.com/fuChenLueYing/NIDS)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20CMake-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Zeek](https://img.shields.io/badge/Sensor-Zeek%206%2F7%2F8-0A9396.svg)](zeek/scripts/nids_features.zeek)
[![ONNX](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED.svg)](src/nids/models/deep_dfc_net.py)

本项目是一个基于流特征的网络入侵检测系统（当前版本 `v2.0.1`），在 `v1.0`（`AFCM-MoE`）基础上进行了特征体系、模型结构与运行时组件的迭代。

系统将 **Zeek 连接日志采集**、**C++20 / Python 76 维流特征聚合**、**梯度提升树（LightGBM、CatBoost）与神经网络（含模糊原型层）级联融合**、**Split Conformal 不确定样本拒识**、**TreeSHAP 告警特征解释**、**ADWIN/PSI 分布漂移监测** 以及 **FastAPI + WebSocket 监控看板** 整合在同一个可跨平台构建的代码仓库中。

> **说明**：本文档与仓库报告中列出的所有准确率、检出率、误报率、AUC、覆盖率、加速比与延迟数值，**均为离线公开数据集与合成压力测试中的实验测试数据**，仅用于说明模型在对应测试条件下的表现，不代表真实生产网络中的固定承诺值。

---

## 当前已实现的主要功能

1. **统一 76 维特征与因果时间窗口聚合**（[schema.py](src/nids/features/schema.py)、[preprocessor.py](src/nids/features/preprocessor.py)、[feature_aggregator.cpp](cpp/src/feature_aggregator.cpp)）
   - 将网络流映射为固定顺序的 76 维数值特征，覆盖基础传输信息、双向包量/字节数、速率与包间隔统计、TCP 标志计数、L7 基础信号、包长/RTT/TTL/TCP 窗口字段以及时间窗口统计。
   - 不同数据源未采集到的字段保持为 `NaN`（不强行填 0 也不复用其他列）：树模型直接使用原生 `NaN` 分裂；深度分支使用稳健标准化值并额外输入 76 维二值缺失掩码。
   - 离线 Python 适配器与在线 C++20 聚合器均使用严格因果滚动窗口 `[t - W, t]`（2 秒连接/错误率统计、10 秒源出度与目的入度对数扇出统计、最近 100 条连接同服务占比），不把源/目的 IP 地址本身输入模型。

2. **Zeek 6/7/8 日志脚本与跨平台 C++20 核心**（[zeek/](zeek/)、[cpp/](cpp/)）
   - [nids_features.zeek](zeek/scripts/nids_features.zeek) 采集连接统计、TCP 握手时延（SYN 到 SYN-ACK 与建连耗时）、TLS/DNS/HTTP 基础字段、基于端口/服务名的 QUIC 标记、基于常见域名/URI 模式的 DoH 启发式标记，以及简化的 JA4/JA4S 风格握手摘要字符串（注：非完整 FoxIO JA4+ 规范实现，不含 ALPN 与扩展列表哈希）。
   - `nids-core` 使用标准 CMake + C++20 构建，支持 Linux、macOS 与 Windows；经单元测试验证，其 76 维聚合输出与 Python 端在 `NaN` 位置和数值上保持一致。

3. **v2.0 级联检测引擎（代码名称：`Deep-DFC Hybrid Cascade`）**（[src/nids/models/](src/nids/models/)）
   - **Stage 0 快速筛选**：使用轻量二分类 `LightGBM` 识别高置信正常流；在离线测试中高正常流比例（95%–99%）下可缩短推理耗时，但在低正常流比例或部分整批测试中可能引入额外开销，运行时可通过配置开关启停。
   - **Stage 1A 树分支**：多分类 `LightGBM` 与 `CatBoost`，直接处理缺失值 `NaN`。
   - **Stage 1B 深度分支**：由周期数值嵌入与参数共享集成（`PLR-TabM`）、作用于 7 组特征的双向线性状态空间模块（`Selective-SSM` 简化实现）以及末端模糊原型层（`Deep-DFC`）组成，可整体导出为单个 ONNX 文件（`deep_dfc.onnx`）。原型层维护 6 个正常原型与 12 个攻击原型，采用逐原型逐维缩放的 Student-t 核计算软归属度。
   - **元融合与可选在线原型微调**：在验证集上拟合对数线性融合权重与温度缩放；可选的在线无标注 EMA 正常原型更新默认关闭，开启后仅接受满足高置信、低模糊熵、安全半径与锚点漂移上限 4 项数值条件的样本。
   - 保留 `v1.0`（`AFCM-MoE`）训练与加载路径，可通过 `--engine afcm_moe` 在同一份数据上做对照实验。

4. **拒识、解释、漂移监测与 Web 看板**（[src/nids/runtime/](src/nids/runtime/)、[index.html](src/nids/web/index.html)）
   - **严格四分集 Split Conformal**：训练过程将训练数据切分为拟合折、早停/融合验证折、以及全程未参与训练和选模的独立校准折；在独立校准折上计算非一致性分位数并结合 OOD 评分触发 `ZeroDay_Abstain` 拒识。
   - **告警特征解释与 ATT&CK 映射**：仅对触发告警的流调用 `shap.TreeExplainer`（针对 LightGBM 分支）提取前 5 个主要影响特征，并按预测类别映射常见 MITRE ATT&CK 战术与技术编号。
   - **分布漂移监测**：实现了多切分滑动窗口 `ADWIN`（监测拒识率与原型偏离变化）与拉普拉斯平滑 `PSI`（监测核心特征分布偏移）。
   - **基础安全防护**：Web 看板所有动态文本经 HTML 转义并附带 `CSP` / `X-Frame-Options` / `X-Content-Type-Options` 响应头；REST 与 WebSocket 支持可选 `--api-key`（`NIDS_API_KEY`）鉴权，WebSocket 校验 `Origin` 白名单。

---

## 离线测试中数据摘要（v2.0 vs v1.0，同一严格因果 76 维测试集）

> 下表全部为本机环境（NVIDIA GeForce RTX 3060 Laptop GPU + CPU ONNX Runtime）在**完全相同测试集（SHA-256 校验）**上的**离线测试中数据**，可通过 `nids benchmark` 复现。原始结果文件见 [artifacts/benchmark_results_v2.json](artifacts/benchmark_results_v2.json)。  
> **注意粒度差异**：`CIC-DDoS2019` 映射后仅有 `Benign` 和 `DoS_DDoS` 两类（二分类），不应与 6/8/10 类多分类的 Macro-F1 直接对比。

| 评测数据集（类别粒度 / 测试样本数） | 版本 | Accuracy | Macro-F1 | Weighted-F1 | Binary DR | Binary FPR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **UNSW-NB15** *(8 类多分类 / 82,332)* | v1.0 | **77.04%** | 49.52% | 77.63% | 97.09% | **22.91%** | 0.9805 | 0.9859 |
| | v2.0 | 74.94% | **52.16%** | **77.65%** | **98.48%** | 28.71% | **0.9826** | **0.9873** |
| **CSE-CIC-IDS2018** *(6 类时序+10s隔离 / 82,823)* | v1.0 | **89.03%** | 81.79% | **88.55%** | 91.05% | **1.71%** | 0.9822 | 0.9832 |
| | v2.0 | 87.92% | **81.84%** | 87.82% | **92.16%** | 2.85% | **0.9854** | **0.9856** |
| **CIC-DDoS2019** *(2 类二分类跨天 / 152,353)* | v1.0 | **99.88%** | **99.79%** | **99.88%** | 99.98% | **0.62%** | 0.999985 | 0.999997 |
| | v2.0 | 99.78% | 99.60% | 99.78% | 99.98% | 1.24% | **0.999990** | **0.999998** |
| **三库联合** *(10 类多分类 / 317,508)* | v1.0 | **90.86%** | **73.16%** | **91.77%** | 97.84% | **9.48%** | 0.9942 | 0.9973 |
| | v2.0 | 89.62% | 72.12% | 90.98% | **98.31%** | 12.40% | **0.9946** | **0.9974** |

### 关键实验观察与限制（测试中数据）
- **同源闭集对比**：当 v1.0 同样使用 76 维因果特征时，v2.0 在全部 4 组测试上取得了更高的 `ROC-AUC`、`PR-AUC` 和攻击检出率 `DR`，且在 UNSW-NB15 上 Macro-F1 高 2.64 个百分点；而 v1.0 在默认零偏置阈值下误报率（FPR）偏低，在三库联合测试中 Accuracy/Macro-F1 略高约 1 个百分点（v2.0 额外保留了 12% 训练样本专门用于 Conformal 校准）。
- **留出集 Conformal 覆盖率（$\alpha = 0.05$）**：在真实跨天/时序切分测试中，因测试分布与校准分布存在偏移，实测经验覆盖率为 **81.18%–90.43%**，低于独立同分布假设下的 95% 目标值。
- **扩展压测（离线测试中数据）**：UNSW 留出 `Reconnaissance` 零日测试纯几何 OOD ROC-AUC 为 `0.9895`、总捕获率 `87.16%`；在线 EMA 离线压测中温和正常漂移接受率为 `51.2%–58.0%`，测试攻击样本接受率为 `0/1,000`；CPU 上 Stage-0 批均摊延迟 `1.26–1.76 µs/流`（单流 Python 调用 `p50 115–125 µs`），TreeSHAP 批处理每条告警 `11.82–20.91 ms`（单条 `p50 54–96 ms`）。
- 完整逐类指标、负面结果与边界说明请见 [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) 与 [docs/V2_VS_V1_COMPARISON.md](docs/V2_VS_V1_COMPARISON.md)。

---

## 目录结构

```text
NIDS/
├── CMakeLists.txt / CMakePresets.json   # 跨平台 C++20 构建与安装配置
├── pyproject.toml                       # Python 包定义与依赖
├── Dockerfile / docker-compose.yml      # 容器化构建与 Zeek + NIDS 编排
├── .github/workflows/ci.yml             # Windows / Linux / macOS CI 流程
├── configs/                             # 默认参数 (default.yaml) 与数据集说明 (datasets.yaml)
├── cpp/                                 # C++20 核心代码（76 维因果流聚合器、AFCM++、单元测试）
├── zeek/                                # Zeek 6/7/8 采集脚本
├── src/nids/                            # Python 源码（特征、数据集适配、模型、评估基准、API 与看板）
├── tests/                               # 20 项 Pytest 自动化测试
├── artifacts/                           # 测试基准 JSON 与检查点元信息（不含大模型权重）
└── docs/                                # 架构说明、基准报告、v2.0 vs v1.0 对比与部署指南
```

---

## 快速开始（支持 Linux / macOS / Windows 干净克隆）

> **关于模型权重**：为控制仓库体积，`.pt` / `.onnx` / `.cbm` / LightGBM `.txt` 等二进制/大权重文件已写入 `.gitignore`，全新克隆后 `artifacts/checkpoints/` 内仅含 JSON 元信息。请先运行步骤 3 训练演示模型（约 15 秒）或使用自有数据集训练，再运行 `replay` / `serve`；若权重缺失，`nids serve` 会安全启动并在 `/api/health` 返回 `model_not_loaded`。

### 1. 安装 Python 环境与依赖
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate

# 按本机环境安装 PyTorch（CPU 示例；有 NVIDIA GPU 可替换为对应 CUDA 源）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### 2. 编译并测试 C++20 核心程序（可选，用于离线高速聚合与跨语言测试）
```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DNIDS_BUILD_TESTS=ON
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```
> 若已执行 `cmake --install build/release` 将 `nids-core` 安装到 `PATH`，或设置了环境变量 `NIDS_CPP_BINARY`，Python 侧会自动发现并复用它。

### 3. 训练模型或复现离线基准
```bash
# 快速端到端演示：使用合成 Zeek 流量训练小型检查点（无需下载外部数据集）
nids train --dataset synthetic --save-dir artifacts/checkpoints/demo

# 使用本地公开数据集训练（支持 unsw_nb15 / cicddos2019 / cicids2018 / combined）
nids train --dataset unsw_nb15 --data-dir /path/to/unsw_nb15 --save-dir artifacts/checkpoints/unsw_nb15
nids train --dataset combined --data-dir /path/to/datasets_root --save-dir artifacts/checkpoints/latest

# 使用本地三库原始目录复现完整同源 v1.0 vs v2.0 基准与压测
nids benchmark --data-dir /path/to/datasets_root --output-json artifacts/benchmark_results_v2.json
```

### 4. 回放日志与启动 Web 服务
```bash
# 生成仿真 Zeek 日志并回放输出 ECS 告警
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/demo --generate-demo

# 启动本机 Web 看板与 API (http://127.0.0.1:8088)
nids serve --model-dir artifacts/checkpoints/demo --host 127.0.0.1 --port 8088

# 如需跨机访问，请启用 API Key 与 Origin 白名单：
# nids serve --model-dir artifacts/checkpoints/demo --host 0.0.0.0 --port 8088 --api-key "$NIDS_API_KEY" --allowed-origins "https://soc.example.internal"
```

### 5. 运行自动化测试与静态检查
```bash
ruff check src tests
pytest
```

---

## 相关文档
- [系统架构与实现说明 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)
- [离线性能基准与审计报告 (docs/BENCHMARK_REPORT.md)](docs/BENCHMARK_REPORT.md)
- [v2.0 与 v1.0 对比分析 (docs/V2_VS_V1_COMPARISON.md)](docs/V2_VS_V1_COMPARISON.md)
- [Zeek 与 Docker 部署指南 (docs/ZEEK_DEPLOYMENT.md)](docs/ZEEK_DEPLOYMENT.md)

---

## 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and related follow-up study *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考该文献中的模糊聚类与神经网络结合思路，现已迭代演化为当前的 v2.0 代码架构）。
2. Yury Gorishniy et al., *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
3. Yury Gorishniy, Ivan Rubachev, and Artem Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
4. Albert Gu and Tri Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*, COLM 2024.
5. Anastasios N. Angelopoulos and Stephen Bates, *"Conformal Prediction: A Gentle Introduction"*, Foundations and Trends in Machine Learning, 2023.
6. Albert Bifet and Ricard Gavaldà, *"Learning from Time-Changing Data with Adaptive Windowing (ADWIN)"*, SIAM SDM, 2007.
7. Scott M. Lundberg et al., *"From local explanations to global understanding with explainable AI for trees (TreeSHAP)"*, Nature Machine Intelligence, 2020.
8. Nour Moustafa and Jill Slay, *"UNSW-NB15: a comprehensive data set for network intrusion detection systems"*, MilCIS, 2015.
9. Iman Sharafaldin et al., *"Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy (CICDDoS2019)"*, IEEE ICCST, 2019.
10. Communications Security Establishment (CSE) & Canadian Institute for Cybersecurity (CIC), *"A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018)"*, 2018.
