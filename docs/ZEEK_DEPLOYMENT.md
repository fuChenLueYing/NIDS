# Zeek 与 Docker 部署及接入指南（`v2.0.1`）

本文档说明如何在 Linux、WSL2 或 Docker 中运行 Zeek 6/7/8 采集脚本，并将生成的 JSONL 日志接入 NIDS 检测服务。

> **重要前提（干净克隆说明）**：Git 仓库不包含大模型二进制权重文件（`.pt` / `.onnx` / `.cbm` / LightGBM `.txt`）。部署或启动服务前，请先准备模型权重目录（可在本机或容器内运行 `nids train --dataset synthetic --save-dir artifacts/checkpoints/demo` 做快速演示，或使用真实数据集训练至 `artifacts/checkpoints/latest`）。若检查点目录缺少权重，`nids serve` 不会崩溃，而是以 `model_not_loaded` 状态启动并对检测接口返回 HTTP `503`。

---

## 一、Zeek 脚本实际采集的内容

[zeek/scripts/nids_features.zeek](../zeek/scripts/nids_features.zeek) 会在连接结束时向 `nids_features.log` 写入单行 JSON，包含：
- 基础五元组、协议、服务、连接状态、`history`、持续时长、双向字节/包数、内外网标记；
- TCP 握手时延（`tcp_synack_ms` 与 `tcp_rtt_ms`，非 TCP 或未见完整握手时为 `-1.0`，聚合器会转换为 `NaN`）；
- TLS/DNS/HTTP 基础字段与字符串香农熵；
- **简化的 JA4 / JA4S 风格握手摘要**（基于 TLS 版本、是否有 SNI、非 GREASE 排序密码套件哈希与扩展计数拼接；注：并非完整的 FoxIO JA4+ 实现，不含 ALPN 与扩展列表哈希）；
- 基于规则的辅助标记：`quic_present`（服务为 `quic` 或 UDP/443）、`doh_suspect`（匹配常见公共 DoH 域名或 URI 路径）；
- Zeek 侧 `&create_expire` 滑动窗统计（2 秒连接/错误数、10 秒源出度与目的入度计数）。

---

## 二、方式一：Docker Compose 启动（推荐在 Linux / WSL2 使用）

先确保 `./artifacts/checkpoints/latest` 中已有训练好的权重文件（或修改 `NIDS_MODEL_DIR` 指向已训练目录），然后运行：

```bash
export NIDS_CAPTURE_IFACE=eth0
# 默认仅映射本机 127.0.0.1:8088；如需跨机访问请同时设置 NIDS_BIND_ADDR=0.0.0.0 与 NIDS_API_KEY
export NIDS_API_KEY="replace-with-strong-random-secret"
docker compose up -d --build
```

默认编排行为（见 [docker-compose.yml](../docker-compose.yml)）：
- `zeek-sensor` 使用 `zeek/zeek:7.0` 镜像加载 [local-nids.zeek](../zeek/scripts/local-nids.zeek)，将日志写入 `./logs/zeek/nids_features.log`；
- `nids-engine` 使用 [Dockerfile](../Dockerfile) 在镜像内编译 C++20 `nids-core` 并安装到 `/usr/local/bin/nids-core`，同时通过环境变量 `NIDS_ZEEK_LOG=/app/logs/zeek/nids_features.log` 在后台增量读取 Zeek 日志、落盘 ECS 告警并通过 Web 看板推送。

---

## 三、方式二：原生 Linux / WSL2 安装 Zeek 运行

### 1. 安装 Zeek 7（Ubuntu 24.04 示例）
```bash
echo 'deb http://download.opensuse.org/repositories/security:/zeek/xUbuntu_24.04/ /' | sudo tee /etc/apt/sources.list.d/security:zeek.list
curl -fsSL https://download.opensuse.org/repositories/security:/zeek/xUbuntu_24.04/Release.key | gpg --dearmor | sudo tee /etc/apt/trusted.gpg.d/security_zeek.gpg > /dev/null
sudo apt update && sudo apt install -y zeek-7.0
export PATH="/opt/zeek/bin:$PATH"
```

### 2. 离线解析 PCAP 并回放检测
```bash
# 1. 解析 PCAP 生成 nids_features.log (JSONL)
zeek -C -r capture.pcap ./zeek/scripts/local-nids.zeek

# 2. (可选) 使用 C++20 nids-core 将 JSONL 聚合为 76 维特征 CSV（缺失槽位输出 nan）
./build/release/nids-core aggregate-zeek \
  --input nids_features.log \
  --output features_76d.csv

# 3. 使用已训练检查点回放日志并输出 ECS 告警
nids replay \
  --input-file nids_features.log \
  --model-dir artifacts/checkpoints/latest \
  --alert-log logs/alerts.ecs.jsonl
```

### 3. 实时抓包并启动 Web 监控服务
```bash
# 终端 1：启动 Zeek 实时采集
mkdir -p logs/zeek && cd logs/zeek
sudo zeek -C -i eth0 /path/to/NIDS/zeek/scripts/local-nids.zeek

# 终端 2：启动检测服务并监听 Zeek 日志（默认仅绑定本机 127.0.0.1）
nids serve \
  --model-dir artifacts/checkpoints/latest \
  --zeek-log logs/zeek/nids_features.log \
  --host 127.0.0.1 \
  --port 8088
```

如需暴露到非本机网络，务必启用密钥认证和 Origin 白名单：
```bash
nids serve \
  --model-dir artifacts/checkpoints/latest \
  --zeek-log logs/zeek/nids_features.log \
  --host 0.0.0.0 \
  --port 8088 \
  --api-key "$NIDS_API_KEY" \
  --allowed-origins "https://soc.example.internal"
```

---

## 四、环境变量、安全控制与 HTTP / WebSocket 接口

### 支持的环境变量（`nids serve`）
- `NIDS_MODEL_DIR`：模型检查点目录（默认 `artifacts/checkpoints/latest`）
- `NIDS_ALERT_LOG`：ECS 告警落盘路径（默认 `logs/alerts.ecs.jsonl`）
- `NIDS_ZEEK_LOG`：可选，后台增量监听的 Zeek JSONL 文件路径
- `NIDS_API_KEY`：可选，启用后所有 `/api/*`（`/api/health` 除外）需携带请求头 `X-API-Key: <key>`；`/ws/alerts` 支持 `X-API-Key` 请求头或 `?token=<key>` / `?api_key=<key>` 查询参数
- `NIDS_ALLOWED_ORIGINS`：可选，逗号分隔的 WebSocket `Origin` 白名单（默认仅放行同源与 `localhost` / `127.0.0.1` / `::1`，非法跨站来源返回 WS 关闭码 `1008`）

### 接口列表

| 路径 | 方法 | 说明 |
|---|---|---|
| `/` | `GET` | Web 监控看板（HTML 输出均经转义，附带 CSP 与安全响应头） |
| `/api/health` | `GET` | 返回服务状态（`ok` 或 `model_not_loaded`）、引擎版本、后端类型、特征维数与类别列表 |
| `/api/metrics` | `GET` | 返回当前累计流量、告警计数、早退率与类别分布 |
| `/api/alerts` | `GET` | 返回最近告警列表（默认最多 100 条，上限 500 条） |
| `/api/detect/zeek` | `POST` | 批量提交 Zeek JSON 记录并返回检测结果与告警解释 |
| `/api/replay/demo` | `POST` | 生成并检测一批合成 Zeek 记录用于页面演示 |
| `/api/drift` | `GET` | 返回当前 PSI 与 ADWIN 漂移状态以及最近一次 EMA 更新记录 |
| `/api/ema/toggle` | `POST` | 动态开关在线 EMA 正常原型微调（默认关闭） |
| `/api/ema/reset` | `POST` | 将在线微调后的正常原型恢复为训练初始锚点 |
| `/api/reset` | `POST` | 重置内存统计计数与漂移运行窗口 |
| `/ws/alerts` | `WS` | 推送最新检测指标、漂移状态与告警事件 |

---

## 五、无真实网卡时的快速验证命令

```bash
# 1. 训练小型演示检查点（使用合成流量）
nids train --dataset synthetic --save-dir artifacts/checkpoints/demo

# 2. 生成并回放仿真 Zeek JSONL
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/demo --generate-demo

# 3. 启动本机看板
nids serve --model-dir artifacts/checkpoints/demo --host 127.0.0.1 --port 8088
```
