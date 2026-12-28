# NIDS v2.0 系统架构与核心数学原理 (`Deep-DFC Hybrid Cascade`)

**NIDS v2.0 (`v2.0.1`)** 在 v1.0（`AFCM-MoE`）基础上重构为 **严格因果 76 维特征 + 端到端可微双池各向异性深度模糊原型 + 异构双范式级联 + 四分集统计护栏 + 实时可解释与漂移闭环** 架构。

---

## 一、端到端数据流架构

```mermaid
flowchart TD
    A["高速网络镜像 / PCAP"] --> B["Zeek 6/7/8 遥测脚本 (nids_features.zeek)<br/>L3/L4 + TLS 1.3 JA4/JA4S + QUIC/DoH + TCP RTT + 10s 归纳度数"]
    B --> C["C++20 / Python 76 维严格因果流聚合器<br/>因果滑动窗 [t-2s, t] + [t-10s, t] 归纳主机图谱 + 100 流环形窗 (缺失置 NaN)"]
    C --> D["双模态零泄漏预处理器 (FlowFeaturePreprocessor v2.0)<br/>同时输出预截断输入越界幅度 e(x)"]

    D -->|"原生 NaN float32 矩阵"| S0["Stage 0: LightGBM 极速早退闸门 (批均摊 &lt;2 µs/流)<br/>校验 P(Attack) &lt; τ_safe"]
    S0 -->|"明确正常流 (高正常占比场景可选早退)"| PASS["快速放行"]

    S0 -->|"可疑 / 模糊 / 攻击流"| S1A["Stage 1A: 原生 NaN 异构双树<br/>LightGBM (叶子生长) + CatBoost (对称树)"]
    D -->|"稳健缩放 + 二值缺失掩码"| S1B["Stage 1B: DeepDfcNeuralBranch (ONNX 分块 / CUDA)"]

    subgraph DeepBranch["Stage 1B 深度引擎 (单图导出 deep_dfc.onnx)"]
        M1["PLR 周期数值嵌入 + ICLR 2025 TabM 共享集成 (K=8)"]
        M2["跨 7 大特征家族双向 Selective-SSM (全序列双端+均值池化)"]
        M3["Deep-DFC 可微双池对角各向异性 Student-t 模糊原型层<br/>6 正常业务原型 + 12 攻击原型 + 数据驱动防投毒在线 EMA"]
        M1 --> M3
        M2 --> M3
    end

    S1B --> DeepBranch
    S1A --> FUSE["温度校准 Log-Linear 元融合<br/>(w_lgbm, w_catboost, w_dfc, T)"]
    M3 --> FUSE

    FUSE --> CONF["Stage 2: 独立校准折 Split Conformal + 三源 OOD 融合<br/>(各向异性原型距离 σ + 模糊熵 + 预截断输入越界 e(x))"]
    CONF --> EXP["按需 TreeSHAP Top-5 + 原型偏离证据 + MITRE ATT&CK v15+"]
    EXP --> SOC["安全加固 FastAPI + WebSocket SOC v2.0 看板<br/>(XSS 转义 + API Key + Origin 白名单 + 多切分 ADWIN/PSI)"]
```

---

## 二、76 维零碰撞严格因果规范特征与双模态预处理

相比 v1.0 的 52 维特征，v2.0 消除跨库语义槽位冲突（缺失字段严格保留 IEEE 754 `NaN`），扩展为 **7 大语义家族共 76 维**：

| 序号范围 | 特征家族 | 维度 | 核心内容与因果语义 |
|---|---|---:|---|
| `0..11` | `basic_flow_transport` | 12 | 持续时长、协议/服务/连接状态编码、归一化源/目的端口（缺失置 `NaN`）、内外网标记、Land 标志、丢包字节 |
| `12..23` | `volume_asymmetry` | 12 | 双向字节数、包数、IP 字节数、上下行占比、平均包长 |
| `24..31` | `rate_timing_burst` | 8 | 字节速率、包速率、平均 IAT、包长不对称度、头部载荷比、突发强度 |
| `32..39` | `tcp_flags_state` | 8 | SYN/ACK/FIN/RST/PSH/URG 计数、`SYN/(ACK+1)` 与 `RST/(Pkts+1)` |
| `40..49` | `l7_encrypted_context` | 10 | TLS/DNS/HTTP 存在性与香农熵，新增 `quic_present`、`doh_suspect`、确定性 FNV-1a `ja4_hash_bucket` & `ja4s_hash_bucket` |
| `50..68` | `packet_timing_tcp_deep` | 19 | 包长 Max/Min/Std、前后向包长分布、IAT Std/Max/Min、`src_ttl`/`dst_ttl`、实测 `tcp_rtt_ms`/`tcp_synack_ms`、初始 TCP 窗口、`fwd_seg_size_min`、Active/Idle Mean、`ct_state_ttl` |
| `69..75` | `inductive_window_graph` | 7 | **严格因果滚动窗 `[t - 2s, t]`**（目的连接数、SYN/REJ 错误率、源连接数与端口扇出）、100 流同服务率、**严格因果 `[t - 10s, t]` 无身份归纳主机图谱联合扇出** $\ln(1 + d_{\text{out}}) + \ln(1 + d_{\text{in}})$ |

### 离线与在线因果一致性及双模态预处理器 (`FlowFeaturePreprocessor`)
- 离线 Python 适配器（[cicddos2019.py](../src/nids/datasets/cicddos2019.py)）通过 `np.searchsorted` 前缀和与均摊 $O(N)$ 双指针引用计数窗口精确复现 C++20 [feature_aggregator.cpp](../cpp/src/feature_aggregator.cpp) 的严格因果语义，保证单流仅依赖当前及历史记录。
- 预处理器仅在训练折 `fit` 拟合分位数与稳健缩放参数：
  - **GBDT 分支 (`transform_for_gbdt`)**：温和截断极端值并保留原生 `np.nan`；
  - **深度分支 (`transform_with_mask`)**：输出稳健缩放矩阵 $\tilde{\mathbf{x}} \in [-10, 10]^{76}$ 与二值缺失掩码 $\mathbf{m} \in \{0, 1\}^{76}$；
  - **预截断输入越界度量 (`compute_input_exceedance`)**：在分位数截断之前计算原始特征越出训练集 `[q_low, q_high]` 范围的幅度及稀有特征新激活度 $e(\mathbf{x}) \ge 0$，防止极端畸变 OOD 样本经截断与周期嵌入后折叠回正常区域。

---

## 三、核心算法重构：`Deep-DFC` 对角各向异性双池模糊原型与双向 Selective-SSM

### 1. 跨 7 特征家族双向 `Selective-SSM` ([temporal_ssm.py](../src/nids/models/temporal_ssm.py))
将 76 维特征按 7 个语义家族投影为长度 $L = 7$ 的 Token 序列，分别执行前向扫描 $\mathbf{H}_{\text{fwd}}$ 与翻转序列反向扫描 $\mathbf{H}_{\text{bwd\_rev}}$，并采用覆盖全序列全部 Token 的显式双端+均值池化：
$$\mathbf{r}_{\text{fwd}} = \frac{1}{2}\left(\bar{\mathbf{h}}_{\text{fwd}} + \mathbf{h}_{\text{fwd}, L}\right), \qquad \mathbf{r}_{\text{bwd}} = \frac{1}{2}\left(\bar{\mathbf{h}}_{\text{bwd\_rev}} + \mathbf{h}_{\text{bwd\_rev}, L}\right)$$
其中 $\mathbf{h}_{\text{bwd\_rev}, L}$ 经完整反向扫描汇总了全部 $L$ 个家族信息，修正了早期仅读取反转首步的截断问题。

### 2. 有界径向度量空间与逐维对角各向异性 Student-t 模糊原型 ([deep_dfc.py](../src/nids/models/deep_dfc.py))
骨干表征经光滑有界非线性投影 $\mathbf{z}_i = 6 \cdot \tanh\left(\frac{1}{4}\mathbf{W}\mathbf{h}_i + \mathbf{b}\right) \in (-6, 6)^{64}$（**移除定半径 L2 超球面归一化，完整保留样本到正常原型的径向距离语义**）。双池原型 $\mathcal{P} = \mathcal{P}_{\text{benign}} \cup \mathcal{P}_{\text{attack}}$（$6 + 12 = 18$）为每个原型 $k$ 配备独立可学习**逐维对角精度向量** $\boldsymbol{\pi}_k \in \mathbb{R}_+^{64}$ 与自由度 $\nu_k \ge 1$：

$$d_{ik,\text{aniso}}^2 = \frac{1}{D}\sum_{d=1}^{D} \pi_{kd}\,(z_{id} - p_{kd})^2, \qquad q_{ik} = \left(1 + \frac{d_{ik,\text{aniso}}^2}{\nu_k}\right)^{-\frac{\nu_k + 1}{2}}, \qquad u_{ik} = \frac{q_{ik}}{\sum_{j=1}^{P} q_{ij}}$$

三源几何+输入开放集 OOD 评分由验证集正常流均值与标准差归一化融合：
$$\text{OOD}(\mathbf{x}_i) = w_d \cdot \max\left(\frac{d_{\min}^{\text{benign}} - \mu_d}{\sigma_d}, 0\right) + w_h \cdot \max\left(\frac{H(\mathbf{u}_i) - \mu_h}{\sigma_h}, 0\right) + 0.5 \cdot \max\left(\frac{e(\mathbf{x}_i) - \mu_e}{\sigma_e}, 0\right)$$

### 3. 防原型坍缩联合损失与数据驱动防投毒在线 EMA
- 训练目标联合优化 Focal 分类损失、TabM 成员辅助损失及 `Deep-DFC` 双池 Pull/Push Margin + 池内均衡 KL + 原型分离正则；
- 在线 EMA 原型自适应 (`update_benign_prototypes_ema`) 的 4 道防投毒护栏（联合 Benign 置信门限、验证集 90 分位模糊熵门限、各向异性安全扩张半径 $1.25 r_k$、锚点漂移硬球投影 $\|\mathbf{p}_k - \mathbf{p}_k^{\text{anchor}}\|_2 \le \delta_{\max}$）全部在独立验证集上数据驱动标定，既能吸收温和正常业务漂移（实验压测接受率 51%–58%），又能拦截异常攻击样本混入。

---

## 四、严格四分集 Split Conformal、真实 ADWIN/PSI 与 SOC 安全边界

1. **严格四分集 Split Conformal (`src/nids/runtime/conformal.py`)**：  
   在训练、早停与融合全过程绝对未见的独立校准折 `conformal_cal` 上计算非一致性分位数 $\hat{q}_{1-\alpha}$。**理论边界**：在测试样本与校准样本满足可交换性 (i.i.d.) 假设时，覆盖率满足有限样本分布无关下界 $\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$；面对真实跨天/时序分布漂移时，经验覆盖率会相应回落（见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) 第四节实测审计），需结合在线漂移监测触发重校准。
2. **按需 TreeSHAP + MITRE ATT&CK (`src/nids/runtime/explain.py`)**：  
   仅对告警流调用 `shap.TreeExplainer`（实测 `11.8–20.9 ms/告警`），输出 Top-5 驱动特征、原型偏离证据与 MITRE ATT&CK v15+ 战术编号；测试强制校验 `method == "TreeSHAP"`。
3. **真实多切分 ADWIN + 拉普拉斯平滑 PSI (`src/nids/runtime/drift.py`)**：  
   `AdwinDetector` 基于 Bifet & Gavaldà (SDM 2007) 实现滑动窗内全部合法切分点扫描与调和均值 Bernstein/Hoeffding 界检验，检测到分布突变时自动收缩历史旧窗口；特征分布 PSI 采用 Jeffreys/Laplace (`+0.5`) 平滑消除小样本空桶虚警。
4. **SOC Web / API 安全加固 (`src/nids/runtime/api.py`, `src/nids/web/index.html`)**：  
   前端全部不可信网络字段经 `escapeHtml()` 转义并配合 `CSP` / `X-Frame-Options` / `X-Content-Type-Options` 响应头防御存储型 XSS；REST 与 WebSocket 支持可选 `X-API-Key` (`NIDS_API_KEY`) 鉴权及严格 `Origin` 白名单（拦截非法跨站 WebSocket 劫持返回 WS `1008`）。

---

## 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and related follow-up study *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考该文献的模糊聚类思想，v2.0 仅保留模糊原型软归属理念并对底层算法进行了端到端深度度量重构）。
2. Yury Gorishniy et al., *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
3. Yury Gorishniy, Ivan Rubachev, and Artem Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
4. Albert Gu and Tri Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*, COLM 2024.
5. Anastasios N. Angelopoulos and Stephen Bates, *"Conformal Prediction: A Gentle Introduction"*, Foundations and Trends in Machine Learning, 2023.
6. Albert Bifet and Ricard Gavaldà, *"Learning from Time-Changing Data with Adaptive Windowing (ADWIN)"*, SIAM SDM, 2007.
7. Scott M. Lundberg et al., *"From local explanations to global understanding with explainable AI for trees (TreeSHAP)"*, Nature Machine Intelligence, 2020.
8. Nour Moustafa and Jill Slay, *"UNSW-NB15: a comprehensive data set for network intrusion detection systems"*, MilCIS, 2015.
9. Iman Sharafaldin et al., *"Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy (CICDDoS2019)"*, IEEE ICCST, 2019.
10. CSE & CIC, *"A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018)"*, 2018.
