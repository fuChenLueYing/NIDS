# NIDS v2.1 系统架构与实现说明（`v2.1.2`）

本文档严格按照当前仓库已实现的代码，说明 **NIDS v2.1** 的流量采集、76 维特征构建、级联模型推理、贝叶斯先验还原与逐分支校准融合、拒识、解释、漂移监测与 Web 看板安全设计。

---

## 一、总体处理流程

```mermaid
flowchart TD
    A["网络流量 / PCAP"] --> B["Zeek 采集脚本 (nids_features.zeek)<br/>连接统计、TCP 握手时延、TLS/DNS/HTTP、简化 JA4/JA4S、QUIC/DoH 标记"]
    B --> C["76 维特征聚合 (C++20 / Python)<br/>事件时间水位线 + 最小堆 2s/10s 滚动窗口 + 100 流统计（缺失保持 NaN）"]
    C --> D["双模式预处理器 (FlowFeaturePreprocessor)<br/>仅在训练拟合折统计参数，并先计算预截断输入越界幅度 e(x)"]

    D -->|"原生 NaN + 越界预检"| S0["Stage 0: 轻量二分类 LightGBM（可开关）<br/>越界流强制禁止早退；仅通过预检且低攻击概率的流早退"]
    S0 -->|"通过越界预检的高置信正常流"| CONF
    S0 -->|"其余流及全部越界流"| S1A["Stage 1A: 梯度提升树分支<br/>LightGBM + CatBoost（原生 NaN + 方案 B 贝叶斯先验还原）"]
    D -->|"稳健缩放值 + 76 维缺失掩码"| S1B["Stage 1B: 深度分支<br/>默认 ONNX 分块推理；启用/更新 EMA 时自动切换动态 PyTorch"]

    subgraph DeepBranch["Stage 1B 深度网络（dynamo + external_data=False 单文件 deep_dfc.onnx）"]
        M1["PLR 周期数值嵌入（带频率平滑正则）+ TabM 参数共享集成 (K=8)"]
        M2["作用于 7 组特征的双向线性状态空间模块 (Selective-SSM 简化版)"]
        M3["Deep-DFC 模糊原型层<br/>8 正常原型 + 12 攻击原型（Student-t 软归属 + 精度正则，可选在线 EMA）"]
        M1 --> M3
        M2 --> M3
    end

    S1B --> DeepBranch
    S1A --> FUSE["逐分支独立温度对齐 + 校准概率凸组合融合"]
    M3 --> FUSE
    FUSE --> CONF["Stage 2: 纯全局 Split Conformal + 三项 OOD 评分（覆盖全部流）"]
    CONF --> EXP["告警解释与映射：按需 TreeSHAP Top-5 + 显式降级追踪 + MITRE ATT&CK 查表"]
    EXP --> SOC["鉴权加固 FastAPI + WebSocket 看板 / ECS 日志 / 双路可恢复漂移监测"]
```

---

## 二、76 维统一特征与各数据源窗口口径

系统将流记录映射为固定的 76 个特征列（定义见 [schema.py](../src/nids/features/schema.py) 与 [types.hpp](../cpp/include/nids/types.hpp)），缺失列保持 IEEE 754 `NaN`。

| 列索引 | 特征分组 | 维数 | 实际包含字段 |
|---|---|---:|---|
| `0..11` | `basic_flow_transport` | 12 | 持续时长、协议/服务/连接状态编码、归一化源/目的端口、知名/临时端口标志、内外网标志、Land 标志、丢包字节 |
| `12..23` | `volume_asymmetry` | 12 | 双向字节数、总字节数、双向包数、总包数、IP 层字节数、发起方字节/包占比、双向平均包长 |
| `24..31` | `rate_timing_burst` | 8 | 总速率、双向字节速率、包速率、平均包间隔、包长不对称度、包头占比、突发乘积项 |
| `32..39` | `tcp_flags_state` | 8 | SYN/ACK/FIN/RST/PSH/URG 计数、`SYN/(ACK+1)`、`RST/(TotalPkts+1)` |
| `40..49` | `l7_encrypted_context` | 10 | TLS/DNS/HTTP 存在标志与香农熵、QUIC 标志（服务名为 `quic` 或 UDP/443）、DoH 启发式标志（规则匹配）、简化 JA4/JA4S 字符串的 FNV-1a 哈希桶 |
| `50..68` | `packet_timing_tcp_deep` | 19 | 包长 Max/Min/Std、前后向包长统计、包间隔 Std/Max/Min、源/目的 TTL、TCP 握手 RTT 与 SYN-ACK 时延、初始 TCP 窗口、最小前向段长、Active/Idle 均值、`ct_state_ttl` |
| `69..75` | `inductive_window_graph` | 7 | 窗口连接数、SYN/REJ 错误率、源连接数与端口多样性、近 100 流同服务占比、源出度+目的入度对数扇出度（不输入 IP 地址本身） |

### 逐数据源窗口真实口径（避免跨源口径混淆）

1. **在线实时流（C++20 `StreamFeatureAggregator` 与 Python `ZeekStreamExtractor`）**：
   - 维护单调递增事件时间水位线 `watermark_ts` 与按 `(ts, seq)` 排序的最小堆，淘汰 `< watermark_ts - W`（2 秒与 10 秒）的过期事件；
   - **乱序迟到记录的严格自身事件时间口径**：顺序到达记录走 $O(1)$ 哈希快路径；当遇到乱序迟到记录（`ts < watermark_ts`）时，超出水位线窗（`ts < watermark_ts - W`）的记录不写入水位线窗且仅计入自身，仍在水位线窗内的轻度迟到记录按自身 `[ts - W, ts]`（2 秒/10 秒）及 `ev.ts <= ts`（最近 100 条连接）过滤统计，**绝不计入 `ev.ts > ts` 的相对未来事件**；
   - 默认以聚合器自身窗口作为唯一统计来源（`use_external_window_hints=False`），不与 Zeek 脚本的 `&create_expire` 粗略计数双重叠加。
2. **离线 CIC-DDoS2019 / CSE-CIC-IDS2018（[cicddos2019.py](../src/nids/datasets/cicddos2019.py)）**：
   - 属于**事件时间因果近似**：在未降采样的流块上按 `Timestamp` 计算 `[t - W, t]` 窗口，并在相邻 CSV chunk 之间传递尾部 10 秒（最多 20,000 行）上下文以减少块边界截断。
3. **离线 UNSW-NB15（[unsw_nb15.py](../src/nids/datasets/unsw_nb15.py)）**：
   - UNSW-NB15 官方 CSV 不含流时间戳，槽位 `69..75` 直接使用数据自带的最近 100 连接统计列（`ct_dst_ltm`、`ct_src_ltm`、`ct_src_dport_ltm`、`ct_dst_src_ltm`、`ct_srv_dst`）作为代理特征，**并非 2 秒/10 秒墙钟时间窗**。

---

## 三、模型分支、早退安全边界与在线 EMA 联动

### 1. Stage 0 早退边界与 Stage 1A 树分支（[cascade_hybrid.py](../src/nids/models/cascade_hybrid.py)、[gbdt_branch.py](../src/nids/models/gbdt_branch.py)）

- **越界前置拦截**：在执行 Stage-0 之前先计算预截断输入越界幅度 `input_exc`；若越界 Z-Score $\ge 3.0$ 或其 OOD 分量超过阈值，**强制禁止早退**，送入 Stage-1 完整模型与 Conformal 评判。
- **不屏蔽告警与标志位一致**：运行时对全部流统一执行 Conformal 与 OOD 判定，不再对 `stage0_exited` 流做告警屏蔽；早退流命中 OOD 或 Conformal 拒识时，`is_zero_day_anomaly` 字段与最终预测类别（`ZeroDay_Anomaly` / `ZeroDay_Abstain`）及 ECS 输出保持一致。
- **Stage 1A（方案 B 贝叶斯先验还原 + 跨日抗过拟合正则）**：多分类 `LightGBM`（`max_depth=9`、`min_child_samples=60`、`feature_fraction=0.72`、`reg_lambda=5.0`）与 `CatBoost`（`l2_leaf_reg=6.0`）直接处理 `NaN`。训练与验证集早停传入一致的温和类别权重 $w_c \in [1.0, 2.5]$（消除早停错配），推理输出端按贝叶斯定理执行精确先验还原 $P(c\mid x) \propto P_w(c\mid x)/w_c$（持久化于 `gbdt_meta.json`，同时向下兼容未记录 `class_weights` 的历史检查点）。

### 2. Stage 1B 深度分支、单文件 ONNX 契约与动态 EMA 切换（[deep_dfc_net.py](../src/nids/models/deep_dfc_net.py)、[onnx_export.py](../src/nids/models/onnx_export.py)、[deep_dfc.py](../src/nids/models/deep_dfc.py)）

- 深度分支组合 `PLR-TabM`（$K=8$ 共享参数集成，附 PLR 频率 L2 平滑正则以抑制跨时段协变量偏移震荡）、作用于 7 组特征的双向线性状态空间模块（简化实现）和 `Deep-DFC` Student-t 模糊原型层（8 正常原型 + 12 攻击原型，逐原型逐维正精度向量 $\boldsymbol{\pi}_k \in \mathbb{R}_+^{64}$ 附 L2 精度正则，避免正常原型盆地收缩过窄；`dfc_loss_weight=0.12`），使用 `torch.onnx.export(..., dynamo=True, external_data=False)` 将全部权重内嵌导出为**真正单文件 `deep_dfc.onnx`**（不生成 `.onnx.data` sidecar；若覆盖旧导出会清理残留 `.onnx.data`）。
- **逐分支独立温度对齐与校准概率融合（[cascade_hybrid.py](../src/nids/models/cascade_hybrid.py)）**：在 `val` 折上先分别为 `LightGBM`、`CatBoost`、`Deep-DFC` 拟合独立温度系数 $(T_{\text{lgbm}}, T_{\text{cb}}, T_{\text{dfc}})$，对齐无平滑 GBDT 与带 Focal/Label-Smoothing 深度分支的概率量纲；再在概率空间拟合凸组合权重与后置温度（`fusion_mode="calibrated_linear_prob"`），防止单分支在分布偏移下通过极小对数概率硬否决其余分支（同时向下兼容历史 `log_linear` 检查点）。
- **检查点完整性与容错回退**：`is_valid_onnx_artifact` 会解析 ONNX 图并核验任何声明的外部权重文件（兼容旧导出拆分格式）；若 ONNX 文件损坏或缺少 sidecar 且目录中存在 `deep_dfc.pt`（或 v1 `afcm_moe.pt`），加载器会记录警告并自动回退至 PyTorch 权重而不崩溃。
- **ONNX-only 与在线 EMA 保护**：`DeepDfcHybridCascade.load()` 仅在 `deep_dfc.pt` 存在时才实例化并加载 `DeepDfcNeuralBranch`（不会在 ONNX-only 检查点上构造未训练随机网络）。默认关闭在线 EMA；当已加载 `deep_dfc.pt` 且启用/触发过 EMA 更新时，自动切换至动态 PyTorch 推理（`backend` 变为 `pytorch-live-ema-...+gbdt`），回滚锚点后恢复 `onnxruntime+gbdt`；在 ONNX-only 检查点上尝试启用 EMA 会直接拒绝并返回明确错误（HTTP `400` / `RuntimeError`）。

---

## 四、Split Conformal、解释降级、漂移恢复与安全设计

1. **自适应四分集纯全局 Split Conformal（[conformal.py](../src/nids/runtime/conformal.py)、[v2_trainer.py](../src/nids/training/v2_trainer.py)）**：
   - 训练内部按 `fit / val / conformal_cal / test` 四分集切分，其中大数据集将 `val` 设为 `min(10%, 50,000)`、`conformal_cal` 设为 `min(8%, 20,000)`，在不破坏 100% 校准独立性的前提下将拟合样本比例恢复至 `82%–89%`。
   - 默认 `mode="global"` 使用纯全局有限样本分位数 `q_hat`（已删除旧版混用部分类别阈值与 `0.995` 人工截断），并可选 `mode="mondrian"` 使用完整逐类分位数。
   - 输出明确区分 `empty_set_abstained`（纯 Conformal 空集）与 `geo_ood_abstained`（额外 OOD 触发）。有限样本覆盖率下界 $1-\alpha$ 仅在测试与校准分布可交换（i.i.d.）时成立，真实分布变化下覆盖率会回落。
2. **告警解释与显式降级观测（[explain.py](../src/nids/runtime/explain.py)）**：
   - 仅对告警流调用 `shap.TreeExplainer` 解释 LightGBM 分支；显式区分 `ready`、`missing_dependency`、`init_error`、`runtime_error` 状态并暴露于 `/api/health`，发生降级时在告警解释中附带 `fallback_reason`。
3. **双路 ADWIN 风格均值漂移监测与自动恢复（[drift.py](../src/nids/runtime/drift.py)）**：
   - 基于有界环形窗逐点（`step=1`）扫描与左右子窗合并方差的 Bernstein/Hoeffding 界实现 ADWIN 风格均值突变检测（注：并非标准无界指数直方图压缩版 ADWIN），分别监测 **Conformal 拒识率** 与 **Deep-DFC 原型偏离度**，并配合拉普拉斯平滑 `PSI`。
   - 漂移状态由当前窗口状态决定，不再被历史累计漂移次数永久锁死；当流量回归稳定后状态自动恢复为 `stable`。
4. **鉴权、检查点完整性校验、看板兼容与 fail-closed（[api.py](../src/nids/runtime/api.py)、[detector.py](../src/nids/runtime/detector.py)、[index.html](../src/nids/web/index.html)、[cli.py](../src/nids/cli.py)）**：
   - 非回环地址（如 `0.0.0.0`）未设置 `--api-key` / `NIDS_API_KEY` 时默认拒绝启动（fail-closed）；
   - **可信检查点安全边界与解析前校验**：LightGBM 文本模型解析与 TreeSHAP 依赖可信本地检查点（上游 `CVE-2026-92786`），生产部署必须将模型检查点视为受保护资产并限制目录写权限。系统在 `is_complete_checkpoint()`、`nids serve`/`nids replay` 与 `RealtimeNidsDetector` 中均于调用 `onnx.load_model()` 或解析任何模型文件**之前**先执行 `verify_checkpoint_checksums()`，严格校验 `schema_version`、`model_meta.json` 及当前引擎所需与磁盘现存的全部权重/元数据文件覆盖范围；高安全部署应通过 `--checksum-manifest` / `NIDS_CHECKPOINT_MANIFEST` 指定位于检查点目录之外的只读受保护清单（不单独依赖目录内可重写 JSON 证明可信性）；
   - Web 看板将用户输入的密钥保存在 `sessionStorage`，全部 REST 请求携带 `X-API-Key`，WebSocket 在握手后通过首帧 `{"type": "auth", "api_key": "..."}` 认证（密钥不放入 URL）；页面全部动态文本经 `escapeHtml()` 转义并下发 CSP 响应头。

---

## 参考文献 (References)

1. Gang Wang, Jinxing Hao, Jian Ma, and Lihua Huang, *"A new approach to intrusion detection using Artificial Neural Networks and fuzzy clustering"*, Expert Systems with Applications, 2010; and related follow-up study *"Alternative Fuzzy C-means Clustering (AFCM) and Artificial Neural Networks (ANN) for building a robust intrusion detection engine"*（本项目早期原型阶段参考该文献的模糊聚类思想，现已重构演化为当前的 v2.x 引擎系列架构，当前版本 `v2.1.2`）。
2. Yury Gorishniy et al., *"TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling"*, ICLR 2025.
3. Yury Gorishniy, Ivan Rubachev, and Artem Babenko, *"On Embeddings for Numerical Features in Tabular Deep Learning"*, NeurIPS 2022.
4. Albert Gu and Tri Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*, COLM 2024.
5. Anastasios N. Angelopoulos and Stephen Bates, *"Conformal Prediction: A Gentle Introduction"*, Foundations and Trends in Machine Learning, 2023.
6. Albert Bifet and Ricard Gavaldà, *"Learning from Time-Changing Data with Adaptive Windowing (ADWIN)"*, SIAM SDM, 2007.
7. Scott M. Lundberg et al., *"From local explanations to global understanding with explainable AI for trees (TreeSHAP)"*, Nature Machine Intelligence, 2020.
8. Nour Moustafa and Jill Slay, *"UNSW-NB15: a comprehensive data set for network intrusion detection systems"*, MilCIS, 2015.
9. Iman Sharafaldin et al., *"Developing Realistic Distributed Denial of Service (DDoS) Attack Dataset and Taxonomy (CICDDoS2019)"*, IEEE ICCST, 2019.
10. CSE & CIC, *"A Realistic Cyber Defense Dataset (CSE-CIC-IDS2018)"*, 2018.
