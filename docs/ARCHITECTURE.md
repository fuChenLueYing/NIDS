# NIDS v1.0.1 系统架构与技术原理

本文档描述维护分支中 **NIDS v1.0.1** 的 52 维 AFCM-MoE 架构、C++20 核心引擎、
OOD 启发式告警和实时链路。v2 Deep-DFC 不在此分支范围内。

---

## 1. 系统分层架构

```mermaid
flowchart LR
    subgraph Telemetry["1. 流量遥测层 (Zeek 6/7/8)"]
        NIC["镜像网卡 / PCAP"] --> ZEEK["Zeek nids_features.zeek"]
        ZEEK --> JSONL["结构化 JSONL 日志流\n(L3/L4 + TLS/DNS/HTTP + 窗口)"]
    end

    subgraph CppCore["2. C++20 高性能核心 (Visual Studio MSVC + OpenMP)"]
        JSONL --> AGG["O(1) 滑动窗特征聚合器\nStreamFeatureAggregator\n(52 维规范特征)"]
        AGG --> AFCMCPP["AFCM++ OpenMP 引擎\n(afcm.json 跨语言互通)"]
    end

    subgraph Engine["3. AFCM-MoE 三阶段推理引擎 (PyTorch / 单图 ONNX)"]
        AGG --> PREP["FlowFeaturePreprocessor\n(Winsorize + Signed-Log1p + RobustScaler)"]
        PREP --> S1["Stage I: AfcmLayer\n高斯核隶属度 U + 核距离 D_K"]
        S1 --> S2["Stage II: 8×SE-ResMLP 残差注意力专家"]
        S1 --> S3["Stage III: FuzzyGatedMetaFusion\n动态模糊门控元融合"]
        S2 --> S3
        S1 --> OOD["Zero-Day OOD 异常检测器\n(最小核距离 + 预测熵)"]
        S3 --> OOD
    end

    subgraph Ops["4. 实时告警与安全运营 (SOC)"]
        OOD --> ECS["ECS JSONL 告警落盘\n(对接 ELK/Wazuh/Splunk)"]
        OOD --> API["FastAPI REST + WebSocket"]
        API --> UI["SOC 实时威胁感知看板"]
    end
```

---

## 2. 统一 52 维规范特征体系（6 大特征家族）

系统在 C++20 与 Python 之间固定了 52 个列位置。**固定位置不等于跨数据源物理语义完全一致**：
UNSW-NB15 与 CICFlowMeter 的部分列由代理量或零填充得到，而在线 Zeek 使用自身遥测。
因此下表是 v1 的兼容特征契约；用它训练的联合模型不能直接宣称为在线 Zeek 等价模型。

| 特征家族 | 维度 | 核心特征组成 | 检测作用 |
|---|---:|---|---|
| 1. 基础流与传输层 | 12 | `duration`, `proto_id`, `service_id`, `conn_state_id`, 源/目的端口归一化、知名/临时端口标识、内外网方向标识、`land_flag`, `missed_bytes` | 识别非常规服务端口、状态异常连接、Land 报文与丢包异常 |
| 2. 流量体量与双向不对称 | 12 | `orig_bytes`, `resp_bytes`, `total_bytes`, `orig_pkts`, `resp_pkts`, `total_pkts`, 双向 IP 字节、发起方字节/包占比、双向平均包长 | 精准识别 DNS/NTP/SSDP/MSSQL 反射放大 DDoS、单向洪泛与异常数据外泄 |
| 3. 速率、时序与突发统计 | 8 | `bytes_per_sec`, `pkts_per_sec`, 双向吞吐速率、`mean_iat_ms`, `pkt_len_asymmetry`, 报文头/载荷比、`burst_intensity` | 区分高并发 DDoS、慢速连接耗尽（Slowloris/SlowHTTPTest）与正常突发流量 |
| 4. TCP 状态与标志位细粒度 | 8 | `syn_count`, `ack_count`, `fin_count`, `rst_count`, `psh_count`, `urg_count`, `syn_ack_ratio`, `rst_to_pkt_ratio` | 捕获 SYN Flood、半开端口扫描、暴力破解高频 RST 与畸形标志位注入 |
| 5. L7 应用层深度上下文 | 6 | `tls_present`, `tls_sni_entropy`, `dns_present`, `dns_query_entropy`, `http_present`, `http_uri_entropy` | 面向现代加密流量与应用层协议，识别 DGA/C2、DNS 隧道与 SQLi/XSS 攻击 |
| 6. 滑动时间窗行为图谱 | 6 | 2 秒目的主机连接数、SYN/REJ 错误率、源主机连接数、源主机目的端口扇出率、近 100 连接同服务比例 | 以 $O(1)$ 均摊复杂度实时捕获扫描扩散、横向移动与多源协同攻击 |

### 数值预处理流水线 (`FlowFeaturePreprocessor`)
1. **异常值清洗**：将 `NaN` 与 `±Inf` 映射为安全有限边界；
2. **分位数软截断（Winsorization）**：按 `[0.05%, 99.95%]` 训练集分位数截断极端长尾离群点；
3. **重尾自动对数压缩**：自动检测高动态范围偏态特征并施加 `signed_log1p(x) = sign(x)·ln(1 + |x|)`；
4. **鲁棒标准化**：基于训练集中位数与 IQR（IQR 为 0 时平滑回退标准差）缩放并限幅至 `[-10, 10]`，参数全部以可读 JSON 持久化，无 pickle 安全隐患。

---

## 3. 核心算法与数学建模

### 3.1 Stage I：核自适应模糊 C 均值聚类（AFCM++）

采用高斯 Mercer 核 $K(\mathbf{x}, \mathbf{v}) = \exp(-\beta \|\mathbf{x} - \mathbf{v}\|_2^2)$，诱导核空间距离平方：

$$D_K(\mathbf{x}_i, \mathbf{v}_j) = 1 - K(\mathbf{x}_i, \mathbf{v}_j) = -\mathrm{expm1}\!\left(-\beta \|\mathbf{x}_i - \mathbf{v}_j\|_2^2\right)$$

通过 $-\mathrm{expm1}(-z)$ 保证 $z \to 0$ 时的数值精度。最小化核模糊目标函数：

$$J_{\mathrm{AFCM}}(U, V) = \sum_{i=1}^{N} \sum_{j=1}^{C} u_{ij}^m \, D_K(\mathbf{x}_i, \mathbf{v}_j), \qquad \sum_{j=1}^{C} u_{ij} = 1,\; m > 1$$

其解析迭代更新式为：

$$u_{ij} = \frac{\left(d_{\min,i} / D_K(\mathbf{x}_i, \mathbf{v}_j)\right)^{\frac{1}{m-1}}}{\sum_{k=1}^{C} \left(d_{\min,i} / D_K(\mathbf{x}_i, \mathbf{v}_k)\right)^{\frac{1}{m-1}}}, \qquad \mathbf{v}_j = \frac{\sum_{i=1}^{N} u_{ij}^m K(\mathbf{x}_i, \mathbf{v}_j) \mathbf{x}_i}{\sum_{i=1}^{N} u_{ij}^m K(\mathbf{x}_i, \mathbf{v}_j)}$$

其中：
- $d_{\min,i} = \min_k D_K(\mathbf{x}_i, \mathbf{v}_k)$ 用于防溢出缩放（比值恒位于 $(0, 1]$），并对 $d_{\min,i} \le 10^{-15}$ 的重合中心点提供零除保护；
- 核带宽 $\beta$ 默认采用中位数距离策略 $\beta = 1 / \mathrm{median}_i(\|\mathbf{x}_i - \bar{\mathbf{x}}\|_2^2)$，对重尾流量更具稳健性；
- 初始化采用 K-Means++ 启发式采样，并以 $\max_{i,j} |u_{ij}^{(t)} - u_{ij}^{(t-1)}| \le \varepsilon$ 作为收敛判据；
- 同步计算 **Partition Coefficient (PC)**、**Partition Entropy (PE)** 与 **Xie-Beni Index (XB)** 聚类有效性指标，模型序列化为跨 C++20/Python 互通的 `afcm.json`。

### 3.2 Stage II：残差通道注意力专家网络（SE-ResMLP）

针对 AFCM++ 划分的 $C = 8$ 个模糊子空间，分别构建独立的深度表格专家网络 `SEResTabularExpert`：
- 输入投影：`Linear(D, 192) → LayerNorm → SiLU`；
- 3 层残差 SE 块：每块由 `LayerNorm → Linear → SiLU → Dropout → Linear` 叠加 **Squeeze-and-Excitation (SE)** 逐样本特征门控通道注意力构成，使每个专家自动聚焦当前模糊簇内最具判别力的特征子集；
- **软模糊加权训练**：第 $c$ 个专家在训练时按 $w_{ic} = 0.15 + 0.85 \cdot u_{ic}^{1.5}$ 对全量样本软加权，既突出局部模糊簇专长，又避免稀缺攻击因硬切分样本过少而欠拟合；
- **不平衡损失函数**：采用基于有效样本数（Effective Number of Samples）平滑加权的 **Multi-Class Focal Loss**（$\gamma = 2.0$，标签平滑 $0.03$），配合 **AdamW + CosineAnnealingLR + 梯度裁剪 + FP16 AMP + Macro-F1 早停**。

### 3.3 Stage III：动态模糊门控元融合与零日 OOD 检测

将 $C$ 个专家的类别 logits $\mathbf{z}_1(\mathbf{x}), \dots, \mathbf{z}_C(\mathbf{x}) \in \mathbb{R}^K$ 与 AFCM++ 输出联合送入 `FuzzyGatedMetaFusion`：

1. **静态模糊加权基线**：$\mathbf{z}_{\mathrm{fuzzy}} = \sum_{c=1}^{C} u_c(\mathbf{x}) \mathbf{z}_c(\mathbf{x})$；
2. **上下文动态门控修正**：门控网络依据 $[\mathbf{x}, \mathbf{u}(\mathbf{x}), \mathbf{D}_K(\mathbf{x})]$ 预测对数权重残差 $\Delta \mathbf{g}$，得到 $\tilde{\mathbf{u}} = \mathrm{softmax}(\log(\mathbf{u} + \varepsilon) + \Delta \mathbf{g})$ 与 $\mathbf{z}_{\mathrm{gated}} = \sum_{c=1}^{C} \tilde{u}_c \mathbf{z}_c(\mathbf{x})$；
3. **残差元分类头**：拼接 $\mathbf{z}_{\mathrm{fuzzy}}$、$\mathbf{z}_{\mathrm{gated}}$、专家概率标准差 $\sigma(\mathbf{p}_{1:C})$、$\mathbf{u}$、$\mathbf{D}_K$ 及全局特征编码 $h_{\mathrm{global}}(\mathbf{x})$，以可学习残差系数输出最终 logits：
   $$\mathbf{z}_{\mathrm{final}} = \mathbf{z}_{\mathrm{gated}} + \alpha \cdot f_{\mathrm{meta}}(\cdot)$$
4. **OOD 启发式异常告警**：基于验证集正常流量的最小高斯核距离 $d_{\min}(\mathbf{x})$ 与预测香农熵 $H(\mathbf{p}(\mathbf{x}))$ 计算标准化异常分：
   $$S_{\mathrm{OOD}}(\mathbf{x}) = w_d \frac{d_{\min}(\mathbf{x}) - \mu_d}{\sigma_d} + w_e \frac{H(\mathbf{p}(\mathbf{x})) - \mu_e}{\sigma_e}$$
超过验证集正常流 99% 分位阈值 $\tau$ 的流量触发 `ZeroDay_Anomaly` 告警。该阈值是启发式
尾部分数，没有独立未知攻击测试集，不能解释为已保证的零日检出率；同一验证集还用于早停，
因此阈值在分布外样本上的表现需要另行校准和评测。

---

## 4. 跨语言工程架构与生产部署链路

- **C++20 核心引擎 (`nids-core`)**：提供 `afcm-fit`、`afcm-predict`、`aggregate-zeek` 与 `benchmark` 子命令，支持 Visual Studio MSVC OpenMP 与 Linux GCC/Clang 双平台构建；
- **单图 ONNX 导出**：将 `AfcmLayer + 8×SEResTabularExpert + FuzzyGatedMetaFusion` 导出为单个动态批大小计算图 `nids_afcm_moe.onnx`，由 ONNX Runtime 直接执行生产推理；
- **实时服务与安全运营对接**：FastAPI + WebSocket 服务输出 Elastic Common Schema (ECS) 格式 JSONL 告警日志，可直接对接 ELK、Wazuh、Splunk 或内置 SOC 实时监控看板。

---

## 5. 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考文献）。
2. Kuo-Lung Wu and Miin-Shen Yang, *"Alternative c-means clustering algorithms"*, Pattern Recognition, 35(10): 2267–2278, 2002.
3. Tsung-Yi Lin et al., *"Focal Loss for Dense Object Detection"*, ICCV, 2017.
4. Yin Cui et al., *"Class-Balanced Loss Based on Effective Number of Samples"*, CVPR, 2019.
5. Jie Hu, Li Shen, and Gang Sun, *"Squeeze-and-Excitation Networks"*, CVPR, 2018.
