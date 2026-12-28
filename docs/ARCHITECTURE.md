# NIDS v2.0 系统架构与实现说明（`v2.0.1`）

本文档严格按照当前仓库已实现的代码，说明 **NIDS v2.0** 从流量日志采集、76 维特征构建、多分支模型推理到拒识、解释、漂移监测与 Web 展示的完整流程。

---

## 一、总体处理流程

```mermaid
flowchart TD
    A["网络流量 / PCAP"] --> B["Zeek 采集脚本 (nids_features.zeek)<br/>连接统计、TCP 握手时延、TLS/DNS/HTTP、简化 JA4/JA4S、QUIC/DoH 标记"]
    B --> C["76 维因果特征聚合 (C++20 / Python)<br/>2 秒与 10 秒严格因果滚动窗口 + 最近 100 条连接统计（缺失保持 NaN）"]
    C --> D["双模式预处理器 (FlowFeaturePreprocessor)<br/>仅在训练拟合折统计参数，并计算预截断越界幅度 e(x)"]

    D -->|"保留原生 NaN"| S0["Stage 0: 轻量二分类 LightGBM 筛选（可开关）<br/>若 P(Attack) 低于验证集标定阈值则直接放行"]
    S0 -->|"高置信正常流"| PASS["直接输出 Benign"]

    S0 -->|"其余流"| S1A["Stage 1A: 梯度提升树分支<br/>多分类 LightGBM + CatBoost（原生处理 NaN）"]
    D -->|"稳健缩放值 + 76 维缺失掩码"| S1B["Stage 1B: 深度分支 (PyTorch / ONNX 分块推理)"]

    subgraph DeepBranch["Stage 1B 深度网络（单文件导出 deep_dfc.onnx）"]
        M1["PLR 周期数值嵌入 + TabM 参数共享集成 (K=8)"]
        M2["作用于 7 组特征的双向线性状态空间模块 (Selective-SSM 简化版)"]
        M3["Deep-DFC 模糊原型层<br/>6 个正常原型 + 12 个攻击原型（Student-t 软归属，可选在线 EMA 微调）"]
        M1 --> M3
        M2 --> M3
    end

    S1B --> DeepBranch
    S1A --> FUSE["对数线性加权融合 + 温度缩放<br/>(w_lgbm, w_catboost, w_dfc, T)"]
    M3 --> FUSE

    FUSE --> CONF["Stage 2: Split Conformal 拒识 + 三项 OOD 综合打分<br/>(最近正常原型距离 + 模糊熵 + 预截断输入越界幅度)"]
    CONF --> EXP["告警解释与映射：按需 TreeSHAP Top-5 + MITRE ATT&CK 查表"]
    EXP --> SOC["FastAPI + WebSocket 监控看板 / ECS 日志 / ADWIN+PSI 漂移状态"]
```

---

## 二、76 维统一特征与因果时间窗口

v2.0 将不同数据源的网络流统一映射到固定的 76 个特征列（定义见 [schema.py](../src/nids/features/schema.py) 与 [types.hpp](../cpp/include/nids/types.hpp)）。某个数据源未提供的列保持为 IEEE 754 `NaN`，不再借用其他列或强行补 0。

| 列索引 | 特征分组 | 维数 | 实际包含字段 |
|---|---|---:|---|
| `0..11` | `basic_flow_transport` | 12 | 持续时长、协议/服务/连接状态编码、归一化源/目的端口、知名/临时端口标志、内外网标志、Land 标志、丢包字节 |
| `12..23` | `volume_asymmetry` | 12 | 双向字节数、总字节数、双向包数、总包数、IP 层字节数、发起方字节/包占比、双向平均包长 |
| `24..31` | `rate_timing_burst` | 8 | 总速率、双向字节速率、包速率、平均包间隔、包长不对称度、包头占比、突发乘积项 |
| `32..39` | `tcp_flags_state` | 8 | SYN/ACK/FIN/RST/PSH/URG 计数、`SYN/(ACK+1)`、`RST/(TotalPkts+1)` |
| `40..49` | `l7_encrypted_context` | 10 | TLS/DNS/HTTP 存在标志与字符串香农熵、QUIC 标志（服务名为 `quic` 或 UDP/443）、DoH 启发式标志（常见公共 DoH 域名/URI 规则）、简化 JA4/JA4S 字符串的 FNV-1a 哈希桶 |
| `50..68` | `packet_timing_tcp_deep` | 19 | 包长 Max/Min/Std、前后向包长统计、包间隔 Std/Max/Min、源/目的 TTL、TCP 握手 RTT 与 SYN-ACK 时延、初始 TCP 窗口、最小前向段长、Active/Idle 均值、`ct_state_ttl`（Zeek 仅输出部分字段，其余保持 `NaN`） |
| `69..75` | `inductive_window_graph` | 7 | 2 秒严格因果窗口内的目的连接数、SYN/REJ 错误率、源连接数与目的端口多样性；最近 100 条连接同服务占比；10 秒严格因果窗口内的主机连接扇出度 $\ln(1 + d_{\text{out}}) + \ln(1 + d_{\text{in}})$（源出度为不同目的 IP 数，目的入度为不同源 IP 数，**不把 IP 地址输入模型**） |

### 离线与在线窗口一致性及预处理（[preprocessor.py](../src/nids/features/preprocessor.py)）
- **因果滚动窗口**：离线 Python 适配器（[cicddos2019.py](../src/nids/datasets/cicddos2019.py)）和在线 C++20 聚合器（[feature_aggregator.cpp](../cpp/src/feature_aggregator.cpp)）均按 `[t - W, t]` 统计，单条流只使用当前及更早时间的记录，不使用未来流。
- **双模式输出**：
  - 给树模型 (`transform_for_gbdt`)：按训练集分位数温和截断极端值，保留原生 `np.nan`；
  - 给深度分支 (`transform_with_mask`)：经偏态 `signed_log1p` 和中位数/IQR 稳健缩放后截断至 `[-10, 10]`，缺失位置填 0，同时输出 76 维二值缺失掩码 `missing_mask`；
  - **预截断输入越界幅度 (`compute_input_exceedance`)**：在截断前统计原始值超出训练集 `[q_low, q_high]` 范围的程度与稀有列异常激活度 $e(\mathbf{x}) \ge 0$，供后续 OOD 评分使用。

---

## 三、模型分支与数学实现

### 1. Stage 0 与 Stage 1A（梯度提升树，[gbdt_branch.py](../src/nids/models/gbdt_branch.py)）
- **Stage 0**：轻量二分类 `LightGBM`（默认 90 棵树），在验证集上按目标攻击召回率（默认 `0.996`）标定放行阈值 `safe_attack_prob_threshold`（限制在 `[0.005, 0.12]`）。当 `enable_early_exit=True` 且流攻击概率低于阈值时直接输出 `Benign`。
- **Stage 1A**：多分类 `LightGBM` 与 `CatBoost`（均在原生 `NaN` 上训练），采用温和的样本加权防止稀有攻击类别被完全淹没，同时保持正常类权重不低于 `1.0`。

### 2. Stage 1B（深度分支，[deep_dfc_net.py](../src/nids/models/deep_dfc_net.py)、[temporal_ssm.py](../src/nids/models/temporal_ssm.py)、[deep_dfc.py](../src/nids/models/deep_dfc.py)）
深度分支接收 `(features, missing_mask)` 并整体导出为单个 ONNX 文件 `deep_dfc.onnx`（CPU 推理时按 `batch_size=4096` 分块避免大批量内存峰值）：
1. **PLR-TabM 主干**：对连续数值做周期性正余弦嵌入（PLR），结合 8 成员参数共享集成（TabM），将缺失掩码显式融入编码。
2. **7 组特征双向状态空间模块 (`Selective-SSM` 简化实现)**：将 76 维特征按上述 7 个语义分组映射为长度 $L = 7$ 的序列，分别做前向和反向离散线性状态扫描，并取序列均值与末端状态的平均作为正反向摘要（覆盖全部 7 个分组）。注：这是面向 7 组表格特征的纯 PyTorch/ONNX 可导出简化实现，并非面向长序列文本的定制 CUDA Mamba 内核。
3. **模糊原型层 (`Deep-DFC`)**：
   - 将主干表征经 $\mathbf{z}_i = 6 \cdot \tanh(\frac{1}{4}\mathbf{W}\mathbf{h}_i + \mathbf{b}) \in (-6, 6)^{64}$ 映射到有界度量空间（不做定半径单位球面归一化，以保留样本距正常中心的径向距离）；
   - 维护 6 个正常原型与 12 个攻击原型（共 $P = 18$）。每个原型 $k$ 学习独立的逐维正缩放权重（对角精度向量）$\boldsymbol{\pi}_k \in \mathbb{R}_+^{64}$ 与 Student-t 自由度 $\nu_k \ge 1$：
     $$d_{ik}^2 = \frac{1}{D}\sum_{d=1}^{D} \pi_{kd}(z_{id} - p_{kd})^2, \qquad q_{ik} = \left(1 + \frac{d_{ik}^2}{\nu_k}\right)^{-\frac{\nu_k + 1}{2}}, \qquad u_{ik} = \frac{q_{ik}}{\sum_{j=1}^{P} q_{ij}}$$
   - 训练损失包含分类 Focal 损失、TabM 各成员辅助损失、正常/攻击双池拉近推远间隔损失、原型负载均衡 KL 损失与原型间分离惩罚。

### 3. 校准融合、OOD 打分与可选在线 EMA
- **元融合 (`CalibratedMetaFusion`)**：在独立验证折 `val` 上拟合 `LightGBM`、`CatBoost`、`Deep-DFC` 的对数线性融合权重与温度系数 $T$。
- **综合 OOD 评分**：结合最近正常原型距离 $d_{\min}^{\text{benign}}$、模糊隶属香农熵 $H(\mathbf{u})$ 以及预截断输入越界幅度 $e(\mathbf{x})$，以验证集正常流的均值和标准差归一化后加权求和，阈值取验证集正常流指定分位数（默认 99%）。
- **可选在线 EMA 正常原型微调（默认关闭）**：仅当 `enable_ema_adaptation=True` 时生效，对输入批次依次检查 4 项条件后才允许小步更新正常原型：
  1. Stage-0 与融合后的联合正常概率 $\ge$ 验证集标定门限（下限 0.90）；
  2. 模糊熵 $\le$ 验证集正常流 90 分位；
  3. 距最近正常原型的距离 $\le 1.25$ 倍验证集标定半径；
  4. 更新后单原型相对训练初始锚点的 L2 偏移不超过 `0.45`（超出则投影回球面），并支持通过 API 一键回滚至初始锚点。

---

## 四、四分集 Split Conformal、解释、漂移监测与安全设计

1. **严格四分集与 Split Conformal（[v2_trainer.py](../src/nids/training/v2_trainer.py)、[conformal.py](../src/nids/runtime/conformal.py)）**：
   - 训练阶段将数据切分为 `fit`（约 76%，仅拟合预处理器与模型）、`val`（约 12%，早停、Stage-0 阈值、元融合与原型半径标定）、`conformal_cal`（约 12%，**专门用于计算 Split Conformal 分位数 $\hat{q}_{1-\alpha}$**）以及独立留出 `test`。
   - **适用前提**：Split Conformal 的有限样本覆盖率下界 $\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$ 仅在测试样本与校准样本满足可交换性（独立同分布）时成立；当存在跨天或时序分布变化时，实测覆盖率会下降（具体测试数据见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)）。
2. **告警特征解释与 ATT&CK 映射（[explain.py](../src/nids/runtime/explain.py)）**：
   - 仅对触发告警的流调用 `shap.TreeExplainer` 解释 `LightGBM` 分支输出，返回贡献最大的前 5 个特征以及最近原型偏离倍数；若运行环境不可用 `shap`，才会退回至按标准化特征绝对值排序并明确标记 `method="FeatureDeviation"`。
   - MITRE ATT&CK 字段为基于预测类别的静态查表映射，供分析人员参考。
3. **在线漂移监测（[drift.py](../src/nids/runtime/drift.py)）**：
   - `AdwinDetector` 按 Bifet & Gavaldà (2007) 在滑动窗内遍历合法切分点并用 Bernstein/Hoeffding 界检测均值突变，触发后自动丢弃旧窗口前缀；
   - 关键特征分布偏移通过带 `+0.5` 拉普拉斯平滑的 PSI 计算，避免小样本空桶导致数值失真。
4. **Web 看板与 API 安全（[api.py](../src/nids/runtime/api.py)、[index.html](../src/nids/web/index.html)）**：
   - 入口清理不可信日志字段中的控制字符与换行并限长；前端所有动态插入 DOM 的字段经过 `escapeHtml()` 转义，HTTP 响应附带 `Content-Security-Policy`、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`。
   - 支持通过 `--api-key` / `NIDS_API_KEY` 启用恒定时间密钥校验；WebSocket `/ws/alerts` 校验 `Origin`（默认仅允许同源及 `localhost` / `127.0.0.1` / `::1`，可通过 `--allowed-origins` / `NIDS_ALLOWED_ORIGINS` 扩展）。

---

## 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and related follow-up study *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考该文献的模糊聚类思想，现已重构演化为当前的 v2.0 架构）。
2. Yury Gorishniy et al., *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
3. Yury Gorishniy, Ivan Rubachev, and Artem Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
4. Albert Gu and Tri Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*, COLM 2024.
5. Anastasios N. Angelopoulos and Stephen Bates, *"Conformal Prediction: A Gentle Introduction"*, Foundations and Trends in Machine Learning, 2023.
6. Albert Bifet and Ricard Gavaldà, *"Learning from Time-Changing Data with Adaptive Windowing (ADWIN)"*, SIAM SDM, 2007.
7. Scott M. Lundberg et al., *"From local explanations to global understanding with explainable AI for trees (TreeSHAP)"*, Nature Machine Intelligence, 2020.
8. Nour Moustafa and Jill Slay, *"UNSW-NB15: a comprehensive data set for network intrusion detection systems"*, MilCIS, 2015.
9. Iman Sharafaldin et al., *"Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy (CICDDoS2019)"*, IEEE ICCST, 2019.
10. CSE & CIC, *"A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018)"*, 2018.
