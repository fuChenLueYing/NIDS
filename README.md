# NIDS v2.0 — 网络入侵检测系统

[![Release](https://img.shields.io/badge/Release-v2.0.3-10b981.svg)](https://github.com/fuChenLueYing/NIDS)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2F%20CMake-00599C.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Zeek](https://img.shields.io/badge/Sensor-Zeek%206%2F7%2F8-0A9396.svg)](zeek/scripts/nids_features.zeek)
[![ONNX](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED.svg)](src/nids/models/deep_dfc_net.py)

本项目是一个基于流特征的网络入侵检测系统（当前版本 `v2.0.3`），在 `v1.0`（`AFCM-MoE`，现已暂停维护）基础上进行了特征体系、模型结构、运行时安全与工程可移植性迭代。

系统包含 **Zeek 连接日志采集脚本**、**C++20 / Python 76 维流特征聚合器**、**梯度提升树（LightGBM、CatBoost）与神经网络（含模糊原型层）级联融合引擎**、**Split Conformal 拒识模块**、**TreeSHAP 告警解释**、**ADWIN 风格均值漂移与 PSI 监测** 以及 **支持鉴权的 FastAPI + WebSocket 监控看板**。

> **重要声明**：本文档与仓库报告中列出的所有分类指标、AUC、覆盖率、加速比与延迟数值，**均为本地测试环境在离线公开数据集（其中 CIC 系列为配额抽样子集）与合成压力测试中的测试中数据**，不代表真实生产网络中的固定表现；完整复现结果仍依赖于原始数据集、训练权重与目标硬件环境。

---

## 当前已实现的主要功能（v2.0.3）

1. **统一 76 维特征与事件时间因果窗口近似**（[schema.py](src/nids/features/schema.py)、[preprocessor.py](src/nids/features/preprocessor.py)、[feature_aggregator.cpp](cpp/src/feature_aggregator.cpp)）
   - 将流记录映射到固定的 76 维特征表，数据源未提供的列保持为 `NaN`（树模型直接使用原生 `NaN` 分裂，深度分支额外输入 76 维二值缺失掩码）。
   - **各数据源窗口口径说明（详见 [ARCHITECTURE.md](docs/ARCHITECTURE.md)）**：
     - **在线 C++20 / Python 聚合器**：采用事件时间水位线与最小堆淘汰维护 2 秒/10 秒滚动窗口及最近 100 条连接统计；乱序迟到记录按其自身 `[t - W, t]`（2 秒/10 秒）及 `ev.ts <= t`（100 流）统计，不计入相对未来事件，已过期迟到记录不污染水位线窗口；默认忽略 Zeek 侧 `&create_expire` 计数以避免双重统计，且不将 IP 地址输入模型；
     - **离线 CIC 数据集**：按原始 `Timestamp` 跨 chunk 传递 10 秒尾部状态后计算事件时间因果窗口近似；
     - **离线 UNSW-NB15**：原始数据无流时间戳，对应窗口槽位使用数据集自带的最近 100 连接统计列（`ct_dst_ltm` / `ct_src_ltm` 等）作为代理特征，并非真实 2 秒/10 秒时间窗。

2. **Zeek 6/7/8 采集脚本、日志监听与跨平台 C++20 核心**（[zeek/](zeek/)、[cpp/](cpp/)、[stream.py](src/nids/runtime/stream.py)）
   - [nids_features.zeek](zeek/scripts/nids_features.zeek) 采集基础流统计、TCP 握手时延、TLS/DNS/HTTP 字段、基于规则的 QUIC/DoH 标记以及简化的 JA4/JA4S 风格握手摘要（注：非完整 FoxIO JA4+ 规范实现，不含 ALPN 与扩展列表哈希）。
   - 后台 Zeek 日志监听（`tail_zeek_log` + `TailCursor`）仅在服务启动时文件**已存在**的情况下从尾部开始，后创建的文件从偏移 `0` 读取；采用逐行字节偏移推进、单条记录检测异常隔离（在 `/api/health` 记录 `record_errors` 而不重启跳过同块后续行）与持久化游标恢复，处理半行写入、轮转/截断与损坏 JSON 行。
   - `nids-core` 使用标准 CMake + C++20 构建，支持 Linux、macOS 与 Windows。

3. **v2.0 级联检测引擎（代码名称：`Deep-DFC Hybrid Cascade`）**（[src/nids/models/](src/nids/models/)）
   - **Stage 0 快速筛选 + 预截断越界前置拦截**：在执行 Stage-0 早退前先计算预截断输入越界分，越界异常流禁止早退；运行时不再屏蔽早退流的 OOD/Conformal 检查，且早退流命中 OOD 或 Conformal 拒识时 `is_zero_day_anomaly` 字段与最终告警标签保持一致。早退开关可按场景启停。
   - **Stage 1A 树分支**：多分类 `LightGBM` 与 `CatBoost`（原生处理 `NaN`）。
   - **Stage 1B 深度分支与 ONNX 契约**：由 `PLR-TabM`、作用于 7 组特征的双向线性状态空间模块（简化实现）与 `Deep-DFC` Student-t 模糊原型层（6 正常原型 + 12 攻击原型，逐原型逐维缩放权重）组成，使用 PyTorch `dynamo=True, external_data=False` 导出为内嵌权重的真正单文件 `deep_dfc.onnx`（不生成 `.onnx.data` sidecar）。完整性检查会校验历史外部权重文件是否存在；ONNX 加载失败时自动回退 `deep_dfc.pt`。
   - **在线 EMA 原型微调（默认关闭，需加载 `deep_dfc.pt`）**：启用或已发生原型更新时，Stage-1B 自动由静态 ONNX 切换为动态 PyTorch 推理，确保 EMA 更新真实作用于后续检测结果；回滚至初始锚点后恢复 ONNX 后端。若检查点为 ONNX-only（不含 `deep_dfc.pt`），则拒绝开启 EMA（API 返回 HTTP `400`），绝不实例化未训练随机网络。
   - 保留 `v1.0`（`AFCM-MoE`，已暂停进一步维护，权重文件 `afcm_moe.pt` / `nids_afcm_moe.onnx`）加载兼容路径。

4. **拒识、解释、漂移监测与安全边界**（[src/nids/runtime/](src/nids/runtime/)、[index.html](src/nids/web/index.html)）
   - **纯全局四分集 Split Conformal**：在全程未参与训练、早停与融合的独立校准折上计算全局有限样本分位数 `q_hat`（默认 `mode="global"`，移除了旧版混用部分类别阈值与 `0.995` 人工截断），并严格区分“Conformal 集合覆盖率”与“OOD 触发拒识”。
   - **告警解释与降级观测**：对告警流调用 `shap.TreeExplainer`（针对 LightGBM）；将依赖缺失、初始化异常、运行异常区分记录，暴露于 `/api/health` 的 `explainer` 字段，并在降级为 `FeatureDeviation` 时写入 `fallback_reason`。
   - **双路可恢复漂移监测**：拉普拉斯平滑 `PSI` + ADWIN 风格有界滑窗均值突变检测器，分别监测拒识率与原型偏离度；流量恢复稳定后自动从 `drifting` 恢复为 `stable`。
   - **鉴权与看板兼容 + fail-closed**：非回环地址（如 `0.0.0.0`）未设置 `--api-key` / `NIDS_API_KEY` 时默认拒绝启动（除非隔离实验环境显式传 `--allow-insecure-no-auth`）；内置 Web 看板支持输入并保存在 `sessionStorage` 的 API Key，REST 携带 `X-API-Key`，WebSocket 采用握手后首帧 JSON 认证（密钥不进入 URL），全部动态输出经 HTML 转义并附带 CSP 安全头。

---

## 离线测试中数据摘要（v2.0 实测 vs 历史 v1.0 参考值）

> 以下均为本机环境（RTX 3060 Laptop GPU + CPU ONNX Runtime）在公开数据集上的**离线测试中数据**（见 [artifacts/benchmark_results_v2.json](artifacts/benchmark_results_v2.json)）。其中 **UNSW-NB15** 为官方全量分割，**CIC-DDoS2019** 与 **CSE-CIC-IDS2018** 为**配额抽样子集**（详见 [BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)）。
> **评测口径说明**：`v2.0.3` 通过 `nids benchmark --eval-only` 在不重训模型权重的前提下，对 4 组本地权重执行纯推理复评并写入权重指纹清单（`checkpoint_manifest`）。因 `v1.0` 已暂停维护，表中 `v1.0` 列为**历史 v1.0 参考值**（UNSW 测试集与 v2.0 SHA-256 一致；CIC 系列 v2.0 采用跨 chunk 10 秒尾部特征而历史 v1.0 参考值沿用旧特征批处理，并非逐条特征完全同源输入）。

| 评测数据集（类型 / 测试样本数） | 版本 | Accuracy | Macro-F1 | Weighted-F1 | Binary DR | Binary FPR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **UNSW-NB15** *(官方全量 8 类 / 82,332)* | 历史 v1.0 参考 | **77.04%** | 49.52% | 77.63% | 97.09% | **22.91%** | 0.9805 | 0.9859 |
| | v2.0 | 74.94% | **52.16%** | **77.65%** | **98.48%** | 28.71% | **0.9826** | **0.9873** |
| **CSE-CIC-IDS2018** *(配额抽样 6 类时序 / 82,823)* | 历史 v1.0 参考 | **89.03%** | 81.79% | **88.55%** | 91.05% | **1.71%** | 0.9822 | 0.9832 |
| | v2.0 | 87.92% | **81.84%** | 87.82% | **92.16%** | 2.85% | **0.9854** | **0.9856** |
| **CIC-DDoS2019** *(配额抽样 2 类二分类 / 152,353)* | 历史 v1.0 参考 | **99.88%** | **99.79%** | **99.88%** | 99.98% | **0.62%** | 0.999985 | 0.999997 |
| | v2.0 | 99.79% | 99.62% | 99.79% | 99.98% | 1.18% | **0.999990** | **0.999998** |
| **三库合并** *(10 类 / 317,508)* | 历史 v1.0 参考 | **90.86%** | **73.16%** | **91.77%** | 97.84% | **9.48%** | 0.9942 | 0.9973 |
| | v2.0 | 89.62% | 72.12% | 90.98% | **98.31%** | 12.39% | **0.9946** | **0.9974** |

- **纯全局 Split Conformal 与早退攻击分流审计（测试中数据，$\alpha=0.05$）**：Full 路径实测覆盖率为 `91.97%`（UNSW）、`90.81%`（CIC-IDS2018）、`88.71%`（CIC-DDoS2019）、`93.25%`（三库合并）；默认 Early-Exit 路径下，明确拆分**攻击早退路由率**与**最终早退漏检率**：UNSW 两者均为 `0.0000%`；CIC-DDoS2019 路由率为 `0.0086%`，但全部 `0.0086%` 均被 Conformal 护栏挽救，**最终早退漏检率为 `0.0000%`**；CIC-IDS2018 与三库合并最终早退漏检率分别为 `0.4326%` 与 `0.2401%`。
- **LOAO 留出测试客观说明（UNSW `Reconnaissance`）**：测试中总捕获率 `87.16%` 全部来自监督分类器向其他攻击类的跨类泛化，纯 OOD/Conformal 在当时 `0.02%` 正常拒识阈值下带来的**独立新增捕获率为 `0.00%`**（纯几何 OOD 连续排序 ROC-AUC 为 `0.9895`）。
- 更多逐类数据、EMA 推理差分、延迟测试与局限性请见 [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) 与 [docs/V2_VS_V1_COMPARISON.md](docs/V2_VS_V1_COMPARISON.md)。

---

## 目录结构

```text
NIDS/
├── CMakeLists.txt / CMakePresets.json   # 跨平台 C++20 构建与安装配置
├── pyproject.toml                       # Python 包定义与核心依赖版本范围
├── Dockerfile / docker-compose.yml      # 容器化构建与 Zeek + NIDS 编排
├── .github/workflows/ci.yml             # Windows/Linux/macOS C++ + Python(ruff/mypy/pytest) + Docker CI
├── configs/                             # 默认参数 (default.yaml) 与数据集说明 (datasets.yaml)
├── cpp/                                 # C++20 核心代码（最小堆因果聚合器、AFCM++、单元测试）
├── zeek/                                # Zeek 6/7/8 采集脚本与 zkg.meta
├── src/nids/                            # Python 源码（特征、数据集、模型、基准、运行时 API 与看板）
├── tests/                               # Pytest 自动化回归与异步监听测试
├── artifacts/                           # 测试基准 JSON 与检查点元信息（不含大模型权重）
└── docs/                                # 架构说明、基准报告、v2.0 vs v1.0 对比与部署指南
```

---

## 快速开始（支持 Linux / macOS / Windows 干净克隆）

> **关于模型权重**：`.pt` / `.onnx` / `.cbm` / LightGBM `.txt` 权重文件未随 Git 分发。请先执行步骤 3 训练演示模型（约 15 秒）或自有数据集模型；若权重缺失，`nids serve` 会安全启动并在 `/api/health` 返回 `model_not_loaded`。

### 1. 安装环境与依赖
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate

pip install "torch>=2.5,<2.11" --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

### 2. 编译并测试 C++20 核心程序（可选）
```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DNIDS_BUILD_TESTS=ON
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

### 3. 训练模型或复现离线基准
```bash
# 快速演示：使用合成 Zeek 流量训练小型检查点
nids train --dataset synthetic --save-dir artifacts/checkpoints/demo

# 使用本地公开数据集训练
nids train --dataset combined --data-dir /path/to/datasets_root --save-dir artifacts/checkpoints/latest

# 使用已有检查点执行纯推理复评（不重训也不覆盖权重，直接复现 eval-only 报告数据）
nids benchmark --data-dir /path/to/datasets_root --mode sample --eval-only \
  --checkpoints-root artifacts/checkpoints --output-json artifacts/benchmark_results_v2.json

# 从头训练并重跑基准（--mode sample 为配额抽样子集，--mode full 为全量读取；可加 --skip-v1 跳过 v1.0）
nids benchmark --data-dir /path/to/datasets_root --mode sample --output-json artifacts/benchmark_results_v2.json
```

### 4. 回放日志与启动 Web 服务
```bash
# 生成仿真 Zeek 日志并回放
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/demo --generate-demo

# 本机启动 Web 看板 (http://127.0.0.1:8088)
nids serve --model-dir artifacts/checkpoints/demo --host 127.0.0.1 --port 8088

# 跨机监听（fail-closed：必须配置 --api-key / NIDS_API_KEY）
nids serve --model-dir artifacts/checkpoints/demo --host 0.0.0.0 --port 8088 \
  --api-key "$NIDS_API_KEY" --allowed-origins "https://soc.example.internal"
```

### 5. 运行静态检查、类型检查与自动化测试
```bash
ruff check src tests
mypy src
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
