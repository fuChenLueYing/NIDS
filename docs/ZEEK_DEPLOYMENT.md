# NIDS v2.0 Zeek 6/7/8 现代加密遥测与安全接入指南

本指南说明如何在 Linux、WSL2 或 Docker 环境中部署 **Zeek 6/7/8** 传感器，将覆盖 **TLS 1.3 JA4/JA4S、QUIC (HTTP/3)、DoH、TCP 握手 RTT 与 10s 无身份归纳主机图谱** 的结构化 JSONL 遥测流安全接入 **NIDS v2.0 (`Deep-DFC Hybrid Cascade`, `v2.0.1`)** 引擎。

> **干净克隆提示**：Git 仓库不包含大模型二进制权重文件（`.pt` / `.onnx` / `.cbm` / LightGBM `.txt`）。首次部署前请先执行 `nids train --dataset synthetic --save-dir artifacts/checkpoints/demo`（快速演示）或使用真实数据集训练生成 `artifacts/checkpoints/latest`。

---

## 1. 方式一：Docker Compose 一键部署（推荐）

在 Linux 主机或 Windows WSL2 中先训练或挂载检查点目录，然后执行：

```bash
export NIDS_CAPTURE_IFACE=eth0
export NIDS_API_KEY="replace-with-strong-random-secret"
docker compose up -d --build
```

启动后：
- `zeek-sensor` 容器加载 [zeek/scripts/local-nids.zeek](../zeek/scripts/local-nids.zeek)，向 `./logs/zeek/nids_features.log` 实时输出含 JA4/JA4S、QUIC/DoH、TCP RTT 与 10s 主机出入度统计的 JSONL 流；
- `nids-engine` 容器自动启动安全加固的 FastAPI + WebSocket **SOC v2.0 实时态势看板**（默认 `http://127.0.0.1:8088`）。

---

## 2. 方式二：原生 Linux / WSL2 安装 Zeek 7 运行

### 安装 Zeek 7 (Ubuntu 24.04)
```bash
echo 'deb http://download.opensuse.org/repositories/security:/zeek/xUbuntu_24.04/ /' | sudo tee /etc/apt/sources.list.d/security:zeek.list
curl -fsSL https://download.opensuse.org/repositories/security:/zeek/xUbuntu_24.04/Release.key | gpg --dearmor | sudo tee /etc/apt/trusted.gpg.d/security_zeek.gpg > /dev/null
sudo apt update && sudo apt install -y zeek-7.0
export PATH="/opt/zeek/bin:$PATH"
```

### 离线分析 PCAP 并执行严格因果 76 维特征聚合与批量检测
```bash
# 1. 使用 Zeek v2.0 套件解析 PCAP 生成 nids_features.log (JSONL)
zeek -C -r capture.pcap ./zeek/scripts/local-nids.zeek

# 2. (可选) 使用 C++20 核心引擎高速执行严格因果 76 维特征聚合（缺失槽位规范输出 nan）
./build/release/nids-core aggregate-zeek \
  --input nids_features.log \
  --output features_76d.csv

# 3. 使用已训练检查点回放并落盘含 TreeSHAP 与 MITRE ATT&CK 的 ECS 告警
nids replay \
  --input-file nids_features.log \
  --model-dir artifacts/checkpoints/latest \
  --alert-log logs/alerts.ecs.jsonl
```

### 实时监听网卡并启动安全加固的 SOC v2.0 看板
```bash
mkdir -p logs/zeek && cd logs/zeek
sudo zeek -C -i eth0 /path/to/NIDS/zeek/scripts/local-nids.zeek
```

在检测引擎侧启动 API 与 SOC v2.0 看板：
```bash
# 仅本机环回访问（默认最安全配置）
nids serve --model-dir artifacts/checkpoints/latest --host 127.0.0.1 --port 8088

# 跨网段 / 容器网络暴露时，必须配置 API Key 与可信 Origin 白名单（防止未授权调用与 CSWSH）
nids serve \
  --model-dir artifacts/checkpoints/latest \
  --host 0.0.0.0 \
  --port 8088 \
  --api-key "$NIDS_API_KEY" \
  --allowed-origin "https://soc.example.internal"
```

---

## 3. 安全控制与在线运维接口 (REST & WebSocket)

### 安全机制说明
- **XSS 防护**：所有来自不可信日志的 IP、服务、协议、JA4 指纹及解释字段在入库阶段过滤控制字符并限长，前端渲染统一经 `escapeHtml()` 转义，HTTP 响应默认附带 `Content-Security-Policy`、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`。
- **API 鉴权**：通过 `--api-key` 或环境变量 `NIDS_API_KEY` 开启后，全部 `/api/*`（`/api/health` 除外）需携带请求头 `X-API-Key: <key>`（采用 `hmac.compare_digest` 恒定时间比对）；`/ws/alerts` 支持 `X-API-Key` 请求头或 `?api_key=<key>` 查询参数。
- **WebSocket 来源校验**：`/ws/alerts` 默认仅允许同源环回地址（`http(s)://127.0.0.1:*`、`http(s)://localhost:*`、`http(s)://[::1]:*`）或 `--allowed-origin` / `NIDS_ALLOWED_ORIGINS` 白名单中的 Origin，非法跨站 Origin 直接以 WS 关闭码 `1008` 拒绝。

### 接口一览

| 接口 | 方法 | 说明 |
|---|---|---|
| `/` | `GET` | SOC v2.0 实时威胁感知看板（点击告警展开 TreeSHAP Top-5 与原型偏离证据） |
| `/api/health` | `GET` | 查询引擎版本、后端 (`onnxruntime+gbdt`)、76 维特征、双池原型数与 Conformal $\alpha$ |
| `/api/detect/zeek` | `POST` | 批量提交 Zeek JSONL 记录，实时返回 ECS v2.0 + MITRE ATT&CK + TreeSHAP 归因结果 |
| `/api/drift` | `GET` | 查询在线特征分布（拉普拉斯平滑 PSI）与多切分 ADWIN 拒识率突变监控报告 |
| `/api/ema/toggle` | `POST` | 动态开关带四重防投毒护栏的在线无标注 EMA 正常原型自适应 |
| `/api/ema/reset` | `POST` | 一键将在线微调后的正常业务原型回滚至训练锁定锚点 |
| `/ws/alerts` | `WS` | 实时推送最新威胁告警、Stage-0 早退指标与概念漂移状态 |

---

## 4. 离线仿真与基准复现命令

```bash
# 1. 快速训练演示模型并回放仿真 Zeek 流量（干净克隆立即可运行）
nids train --dataset synthetic --save-dir artifacts/checkpoints/demo
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/demo --generate-demo
nids serve --model-dir artifacts/checkpoints/demo --host 127.0.0.1 --port 8088

# 2. 在本地三大真实数据集目录上一键复现全量同源 v1.0 vs v2.0 基准与压测
nids benchmark --data-dir /path/to/datasets_root --output-json artifacts/benchmark_results_v2.json
```
