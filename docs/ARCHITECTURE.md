# NIDS v2.0 系统架构与核心数学原理 (`Deep-DFC Hybrid Cascade`)

**NIDS v2.0** 面向 2026+ 真实高速加密企业网络与云原生实战环境设计，从 v1.0 的单范式 `AFCM-MoE` 全面演进为 **端到端可微深度度量模糊原型 + 异构双范式级联 + 零日统计护栏 + 实时可解释闭环** 架构。

---

## 一、端到端数据流架构

```mermaid
flowchart TD
    A["高速网络镜像 / PCAP"] --> B["Zeek 6/7/8 遥测脚本 (nids_features.zeek)<br/>L3/L4 + TLS 1.3 JA4/JA4S + QUIC/DoH + TCP RTT + 10s 归纳度数"]
    B --> C["C++20 / Python 76 维零碰撞流聚合器<br/>2s 突发窗 + 10s 无身份归纳主机图谱 + 100 流环形窗 (缺失严格置 NaN)"]
    C --> D["双模态零泄漏预处理器 (FlowFeaturePreprocessor v2.0)"]

    D -->|"原生 NaN float32 矩阵"| S0["Stage 0: LightGBM 极速早退闸门 (&lt;10 µs)<br/>校验 P(Attack) &lt; τ_safe"]
    S0 -->|"明确正常流 (生产 80%+ 早退)"| PASS["极速放行 (抗 10G+ DDoS 洪泛)"]

    S0 -->|"可疑 / 模糊 / 攻击流"| S1A["Stage 1A: 原生 NaN 异构双树<br/>LightGBM (叶子生长) + CatBoost (对称树)"]
    D -->|"稳健缩放 + 二值缺失掩码"| S1B["Stage 1B: DeepDfcNeuralBranch (ONNX / CUDA)"]

    subgraph DeepBranch["Stage 1B 深度引擎 (单图导出 deep_dfc.onnx)"]
        M1["PLR 周期数值嵌入 + ICLR 2025 TabM 共享集成 (K=8)"]
        M2["跨 7 大特征家族双向 Selective-SSM (线性 O(L) 状态空间)"]
        M3["Deep-DFC 可微双池 Student-t 模糊原型层<br/>6 正常业务原型 + 12 攻击原型 + 防投毒在线 EMA"]
        M1 --> M3
        M2 --> M3
    end

    S1B --> DeepBranch
    S1A --> FUSE["温度校准 Log-Linear 元融合<br/>(w_lgbm, w_catboost, w_dfc, T)"]
    M3 --> FUSE

    FUSE --> CONF["Stage 2: Split Conformal 零日安全拒识护栏<br/>(分布无关误差界 α + 原型距离 σ + 模糊熵)"]
    CONF --> EXP["毫秒级 TreeSHAP Top-5 + 原型偏离证据 + MITRE ATT&CK v15+"]
    EXP --> SOC["FastAPI + WebSocket SOC v2.0 看板 / ECS 告警 / PSI+ADWIN 漂移监控"]
```

---

## 二、76 维零碰撞规范特征空间与双模态预处理

相比 v1.0 的 52 维特征，v2.0 彻底消除跨库语义槽位冲突（如 UNSW-NB15 缺失端口、CIC 缺失 TTL/RTT 均严格输出 IEEE 754 `NaN` 而非错位填充），扩展为 **7 大语义家族共 76 维**：

| 序号范围 | 特征家族 | 维度 | 核心内容与 v2.0 新增突破 |
|---|---|---:|---|
| `0..11` | `basic_flow_transport` | 12 | 持续时长、协议/服务/连接状态编码、归一化源/目的端口（缺失置 `NaN`）、内外网标记、Land 标志、丢包字节 |
| `12..23` | `volume_asymmetry` | 12 | 双向字节数、包数、IP 字节数、上下行占比、平均包长 |
| `24..31` | `rate_timing_burst` | 8 | 字节速率、包速率、平均 IAT、包长不对称度、头部载荷比、突发强度 |
| `32..39` | `tcp_flags_state` | 8 | SYN/ACK/FIN/RST/PSH/URG 计数、`SYN/(ACK+1)` 与 `RST/(Pkts+1)` |
| `40..49` | `l7_encrypted_context` | 10 | TLS/DNS/HTTP 存在性与香农熵，**新增 `quic_present`、`doh_suspect`、确定性 FNV-1a `ja4_hash_bucket` & `ja4s_hash_bucket`** |
| `50..68` | `packet_timing_tcp_deep` | 19 | **全新补齐**：包长 Max/Min/Std、前后向包长分布、IAT Std/Max/Min、`src_ttl`/`dst_ttl`、实测 `tcp_rtt_ms`/`tcp_synack_ms`、初始 TCP 窗口、`fwd_seg_size_min`、Active/Idle Mean、`ct_state_ttl` |
| `69..75` | `inductive_window_graph` | 7 | 2s 目的连接数、SYN/REJ 错误率、源连接数与端口扇出、100 流同服务率、**新增 10s 无身份归纳主机图谱联合扇出 $\ln(1 + d_{\text{out}}) + \ln(1 + d_{\text{in}})$** |

### 双模态零泄漏预处理器 (`FlowFeaturePreprocessor`)
所有分位数截断、偏态 `signed_log1p` 与稳健中位数/IQR 缩放均仅在训练集有限非 `NaN` 观测值上拟合：
- **GBDT 分支 (`transform_for_gbdt`)**：温和截断极端值，**严格保留原生 `np.nan`**，让 `LightGBM` / `CatBoost` 在每个分裂节点学习最优缺失路由；
- **深度分支 (`transform_with_mask`)**：输出稳健标准化矩阵 $\tilde{\mathbf{x}} \in [-10, 10]^{76}$ 与二值缺失掩码 $\mathbf{m} \in \{0, 1\}^{76}$（缺失位归零，由 `PLR-Mask` 与 `Selective-SSM` 显式感知缺失态）。

---

## 三、核心算法重构：`Deep-DFC` 可微双池模糊原型引擎

v2.0 彻底抛弃传统两阶段固定欧氏距离 AFCM，仅保留**「网络流量软隶属于多个重叠行为原型、远离全部正常原型即为未知异常」**的模糊聚类核心哲学，在端到端深度学习框架下重构为 **`Deep-DFC` (`src/nids/models/deep_dfc.py`)**：

### 1. 深度度量投影与各向异性重尾 Student-t 模糊隶属度
骨干网络融合 `PLR-TabM`（周期数值嵌入 + ICLR 2025 参数共享 BatchEnsemble）与跨 7 家族线性 `Selective-SSM` 后，将特征投影至有界紧致度量超球面 $\mathbf{z}_i = \phi_\theta(\mathbf{x}_i, \mathbf{m}_i) \in \mathbb{R}^{64}$。维护语义解耦的双池可学习原型 $\mathcal{P} = \mathcal{P}_{\text{benign}} \cup \mathcal{P}_{\text{attack}}$（默认 $6 + 12 = 18$ 个），为每个原型配备独立可学习自由度 $\nu_k \ge 1$ 与核锐度尺度 $s_k > 0$：

$$d_{ik}^2 = \|\mathbf{z}_i - \mathbf{p}_k\|_2^2, \qquad q_{ik} = \left(1 + \frac{d_{ik}^2}{\nu_k s_k}\right)^{-\frac{\nu_k + 1}{2}}, \qquad u_{ik} = \frac{q_{ik}}{\sum_{j=1}^{P} q_{ij}}$$

Student-t 重尾核天然抵抗 DDoS 极端离群值，同时输出三个正交几何异常信号：
1. **最近正常原型距离与偏离倍数**：$d_{\min}^{\text{benign}}(\mathbf{z}_i) = \min_{k \in \mathcal{P}_{\text{benign}}} \|\mathbf{z}_i - \mathbf{p}_k\|_2$ 及相对验证集正常均值的偏离倍数 $\sigma_i$；
2. **归一化模糊隶属香农熵**：$H(\mathbf{u}_i) = -\frac{1}{\ln P}\sum_{k=1}^{P} u_{ik} \ln u_{ik} \in [0, 1]$（对抗微扰与模糊交界样本触发熵骤升）；
3. **正常业务原型池质量**：$M_{\text{benign}}(\mathbf{z}_i) = \sum_{k \in \mathcal{P}_{\text{benign}}} u_{ik}$。

### 2. 防原型坍缩联合损失 (`DeepDfcLoss`)
端到端训练同步最小化：
$$\mathcal{L} = \mathcal{L}_{\text{Focal}}(\hat{\mathbf{y}}_{\text{fused}}, y) + \lambda_m \frac{1}{K_{\text{ens}}}\sum_{e=1}^{K_{\text{ens}}} \mathcal{L}_{\text{Focal}}(\hat{\mathbf{y}}^{(e)}_{\text{TabM}}, y) + \lambda_p \left(\mathcal{L}_{\text{margin}}^{\text{dual}} + \mathcal{L}_{\text{balance}}^{\text{KL}} + \mathcal{L}_{\text{sep}}\right)$$
- **双池 Pull/Push Margin 损失**：拉近正常流至最近正常原型，强力将攻击流推离全部正常原型超球；
- **池内负载均衡 KL 正则**：防止所有正常或攻击样本塌缩至单一原型；
- **原型分离惩罚**：保持原型间最小欧氏间距，形成细粒度业务/攻击子原型。

### 3. 四重防投毒在线无标注 EMA 原型自适应
面向跨网段冷启动与业务概念漂移，`DeepDfcPrototypeLayer.update_benign_prototypes_ema` 支持在线微调正常原型 $\mathbf{p}_k \leftarrow (1 - \eta)\mathbf{p}_k + \eta \bar{\mathbf{z}}_k$，同时强制施加 **4 道防投毒护栏**：
1. **双高置信闸门**：仅接受 Stage-0 与 Stage-1 联合 Benign 概率 $\ge 0.985$ 的流；
2. **自适应低模糊熵闸门**：拒绝处于原型交界带的高熵流；
3. **安全扩张半径约束**：仅接受落入验证集锁定半径 $1.25 r_k$ 内的流，直接丢弃远端离群投毒点；
4. **锚点硬球投影限幅**：单原型累计漂移严格限制在 $\|\mathbf{p}_k - \mathbf{p}_k^{\text{anchor}}\|_2 \le \delta_{\max}$ 内，并支持通过 API 一键回滚至训练锚点。

---

## 四、Split Conformal 零日护栏、TreeSHAP 与概念漂移闭环

1. **Split Conformal Prediction (`src/nids/runtime/conformal.py`)**：
   在独立校准集上计算非一致性分 $s_i = 1 - \hat{p}(y_i | \mathbf{x}_i)$ 与有限样本分位数 $\hat{q}_{1-\alpha}$，保证任意新流真实类别落入预测集 $\mathcal{C}(\mathbf{x}) = \{k : 1 - \hat{p}(k|\mathbf{x}) \le \hat{q}_{1-\alpha}\}$ 的概率满足分布无关下界 $\mathbb{P}(Y \in \mathcal{C}(X)) \ge 1 - \alpha$。当预测集为空或几何 OOD 越界时触发 `ZeroDay_Abstain` 安全拒识。
2. **毫秒级 TreeSHAP + MITRE ATT&CK (`src/nids/runtime/explain.py`)**：
   仅对触发告警的流按需调用 `shap.TreeExplainer`（正常流零归因开销），输出 Top-5 驱动特征、Deep-DFC 原型偏离证据及 MITRE ATT&CK v15+ 战术/技术编号。
3. **在线概念漂移监测 (`src/nids/runtime/drift.py`)**：
   结合关键特征滑动窗口 **PSI** 与双子窗 Hoeffding **ADWIN** 拒识率突变检验，实时在 SOC v2.0 看板展示漂移健康状态。

---

## 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and related follow-up study *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考该文献的模糊聚类思想，v2.0 仅保留模糊原型软归属理念并对底层算法进行了端到端深度度量重构）。
2. Yury Gorishniy et al., *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
3. Yury Gorishniy, Ivan Rubachev, and Artem Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
4. Albert Gu and Tri Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*, COLM 2024.
5. Anastasios N. Angelopoulos and Stephen Bates, *"Conformal Prediction: A Gentle Introduction"*, Foundations and Trends in Machine Learning, 2023.
6. Scott M. Lundberg et al., *"From local explanations to global understanding with explainable AI for trees (TreeSHAP)"*, Nature Machine Intelligence, 2020.
7. Nour Moustafa and Jill Slay, *"UNSW-NB15: a comprehensive data set for network intrusion detection systems"*, MilCIS, 2015.
8. Iman Sharafaldin et al., *"Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy (CICDDoS2019)"*, IEEE ICCST, 2019.
9. CSE & CIC, *"A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018)"*, 2018.
