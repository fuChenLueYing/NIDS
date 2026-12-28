# NIDS v1.0 Zeek 6/7/8 生产部署与实时流量接入指南

本指南说明如何在 Linux、WSL2 或 Docker 环境中部署 **Zeek 6/7/8** 传感器，并将实时连接与 L7（TLS/DNS/HTTP）遥测日志接入 **NIDS v1.0 (AFCM-MoE)** 引擎。

---

## 1. 方式一：Docker Compose 一键部署（推荐）

在 Linux 主机或 Windows WSL2 中直接执行：

```bash
export NIDS_CAPTURE_IFACE=eth0
docker compose up -d --build
```

启动后：
- `zeek-sensor` 容器自动加载 `zeek/scripts/local-nids.zeek`，向 `./logs/zeek/nids_features.log` 实时输出 JSONL 结构化特征流；
- `nids-engine` 容器自动启动 FastAPI + WebSocket SOC 看板，浏览器访问 `http://localhost:8088` 即可实时监控告警。

---

## 2. 方式二：原生 Linux / WSL2 安装 Zeek 7 运行

### 安装 Zeek 7 (Ubuntu 24.04)
```bash
echo 'deb http://download.opensuse.org/repositories/security:/zeek/xUbuntu_24.04/ /' | sudo tee /etc/apt/sources.list.d/security:zeek.list
curl -fsSL https://download.opensuse.org/repositories/security:/zeek/xUbuntu_24.04/Release.key | gpg --dearmor | sudo tee /etc/apt/trusted.gpg.d/security_zeek.gpg > /dev/null
sudo apt update && sudo apt install -y zeek-7.0
export PATH="/opt/zeek/bin:$PATH"
```

### 离线分析 PCAP 并执行批量检测
```bash
# 1. 使用 Zeek 套件解析 PCAP 生成结构化 nids_features.log (JSONL)
zeek -C -r capture.pcap ./zeek/scripts/local-nids.zeek

# 2. (可选) 使用 C++20 核心引擎高速聚合为 52 维特征矩阵
./build/release/nids-core aggregate-zeek \
  --input nids_features.log \
  --output features_52d.csv

# 3. 使用单图 ONNX Runtime 执行端到端检测并落盘 ECS 标准告警
nids replay \
  --input-file nids_features.log \
  --model-dir artifacts/checkpoints/latest \
  --alert-log logs/alerts.ecs.jsonl
```

### 实时监听网卡并启动 SOC 看板
```bash
mkdir -p logs/zeek && cd logs/zeek
sudo zeek -C -i eth0 /path/to/NIDS/zeek/scripts/local-nids.zeek
```

在检测引擎侧启动 API 与监控看板：
```bash
nids serve --model-dir artifacts/checkpoints/latest --host 127.0.0.1 --port 8088
```

---

## 3. 离线仿真流量快速回放与验证

```bash
# 自动生成仿真多攻击 Zeek JSONL 并执行 ONNX 高速回放与 ECS 告警落盘
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/latest --generate-demo

# 启动 SOC 实时监控看板（页面右上角支持一键实时攻击流回放演示）
nids serve --model-dir artifacts/checkpoints/latest --port 8088
```
