# NIDS v2.0 Zeek 6/7/8 现代全加密遥测与实时流量接入指南

本指南说明如何在 Linux、WSL2 或 Docker 环境中部署 **Zeek 6/7/8** 传感器，将覆盖 **TLS 1.3 JA4/JA4S、QUIC (HTTP/3)、DoH、TCP 握手 RTT 与 10s 无身份归纳主机图谱** 的结构化 JSONL 遥测流接入 **NIDS v2.0 (`Deep-DFC Hybrid Cascade`)** 引擎。

---

## 1. 方式一：Docker Compose 一键部署（推荐）

在 Linux 主机或 Windows WSL2 中直接执行：

```bash
export NIDS_CAPTURE_IFACE=eth0
docker compose up -d --build
```

启动后：
- `zeek-sensor` 容器加载 [zeek/scripts/local-nids.zeek](../zeek/scripts/local-nids.zeek)（`v2.0.0`），向 `./logs/zeek/nids_features.log` 实时输出含 JA4/JA4S、QUIC/DoH、TCP RTT 与 10s 主机出入度统计的 JSONL 流；
- `nids-engine` 容器自动启动 FastAPI + WebSocket **SOC v2.0 实时态势看板**，访问 `http://localhost:8088` 即可监控 Stage-0 早退效率、零日 Conformal 拒识、PSI 漂移状态、TreeSHAP 归因与 MITRE ATT&CK 战术态势。

---

## 2. 方式二：原生 Linux / WSL2 安装 Zeek 7 运行

### 安装 Zeek 7 (Ubuntu 24.04)
```bash
echo 'deb http://download.opensuse.org/repositories/security:/zeek/xUbuntu_24.04/ /' | sudo tee /etc/apt/sources.list.d/security:zeek.list
curl -fsSL https://download.opensuse.org/repositories/security:/zeek/xUbuntu_24.04/Release.key | gpg --dearmor | sudo tee /etc/apt/trusted.gpg.d/security_zeek.gpg > /dev/null
sudo apt update && sudo apt install -y zeek-7.0
export PATH="/opt/zeek/bin:$PATH"
```

### 离线分析 PCAP 并执行 76 维特征聚合与批量检测
```bash
# 1. 使用 Zeek v2.0 套件解析 PCAP 生成 nids_features.log (JSONL)
zeek -C -r capture.pcap ./zeek/scripts/local-nids.zeek

# 2. (可选) 使用 C++20 核心引擎高速聚合为 76 维零碰撞特征矩阵（缺失槽位规范输出 nan）
./build/release/nids-core aggregate-zeek \
  --input nids_features.log \
  --output features_76d.csv

# 3. 使用 NIDS v2.0 (Stage-0 早退 + GBDT + Deep-DFC ONNX + Conformal + TreeSHAP) 回放并落盘 ECS 告警
nids replay \
  --input-file nids_features.log \
  --model-dir artifacts/checkpoints/latest \
  --alert-log logs/alerts.ecs.jsonl
```

### 实时监听网卡并启动 SOC v2.0 看板
```bash
mkdir -p logs/zeek && cd logs/zeek
sudo zeek -C -i eth0 /path/to/NIDS/zeek/scripts/local-nids.zeek
```

在检测引擎侧启动 API 与 SOC v2.0 看板：
```bash
nids serve --model-dir artifacts/checkpoints/latest --host 127.0.0.1 --port 8088
```

---

## 3. 在线实战运维接口 (REST & WebSocket)

| 接口 | 方法 | 说明 |
|---|---|---|
| `/` | `GET` | SOC v2.0 实时威胁感知看板（含点击告警展开 TreeSHAP Top-5 与原型偏离证据） |
| `/api/health` | `GET` | 查询引擎版本 (`2.0`)、后端 (`onnxruntime+gbdt`)、76 维特征、双池原型数与 Conformal $\alpha$ |
| `/api/detect/zeek` | `POST` | 批量提交 Zeek JSONL 记录，实时返回 ECS v2.0 + MITRE ATT&CK + TreeSHAP 归因结果 |
| `/api/drift` | `GET` | 查询在线特征分布 PSI 与 ADWIN 拒识率突变监控报告 |
| `/api/ema/toggle` | `POST` | 动态开关带四重防投毒护栏的在线无标注 EMA 正常原型自适应 |
| `/api/ema/reset` | `POST` | 一键将在线微调后的正常业务原型回滚至训练锁定锚点 |
| `/ws/alerts` | `WS` | 毫秒级实时推送最新威胁告警、Stage-0 早退指标与概念漂移状态 |

---

## 4. 离线仿真流量快速验证

```bash
# 生成含 TLS 1.3 JA4/JA4S、QUIC、DoH 与多攻击谱系的仿真 Zeek JSONL 并完成端到端回放
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/latest --generate-demo

# 启动 SOC v2.0 实时监控看板（页面右上角支持一键实时回放演示与 EMA 自适应切换）
nids serve --model-dir artifacts/checkpoints/latest --port 8088
```
