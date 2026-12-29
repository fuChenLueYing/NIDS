# Zeek 与 Docker 部署及接入指南（`v2.1.3`）

本文档说明如何在 Linux、WSL2 或 Docker 中运行 Zeek 6/7/8 采集脚本，并将 JSONL 日志安全接入 NIDS 检测服务。

> **重要前提（干净克隆与检查点文件说明）**：Git 仓库不包含模型二进制权重文件（`.pt` / `.onnx` / `.cbm` / LightGBM `.txt`）。部署前请先准备检查点目录（演示可运行 `nids train --dataset synthetic --save-dir artifacts/checkpoints/demo`）。若权重缺失，`nids serve` 不会崩溃，而是以 `model_not_loaded` 状态启动并在检测接口返回 HTTP `503`。新版导出生成内嵌权重的单文件 `deep_dfc.onnx`（无 `.onnx.data` sidecar）；若仅部署 `deep_dfc.onnx` 而不包含 `deep_dfc.pt`，在线推理正常工作，但在线 EMA 微调不可启用（`/api/ema/toggle` 返回 HTTP `400`）。

---

## 一、Zeek 脚本实际采集的内容与窗口说明

[zeek/scripts/nids_features.zeek](../zeek/scripts/nids_features.zeek) 在连接结束时向 `nids_features.log` 写入单行 JSON，包含：

- 基础五元组、协议、服务、连接状态、`history`、持续时长、双向字节/包数、内外网标记；
- TCP 握手时延（`tcp_synack_ms` 与 `tcp_rtt_ms`，未观测到完整握手时为 `-1.0`，由聚合器转为 `NaN`）；
- TLS/DNS/HTTP 基础字段与字符串香农熵；
- **简化的 JA4 / JA4S 风格握手摘要**（在连接结束时根据 TLS 版本、SNI 存在标记、排序非 GREASE 密码套件哈希与扩展计数拼接；注：非完整 FoxIO JA4+ 实现，不含 ALPN 与扩展列表哈希）；
- 基于规则的辅助标记：`quic_present`（服务为 `quic` 或 UDP/443）、`doh_suspect`（常见公共 DoH 域名/URI 模式匹配）；
- Zeek 侧 `&create_expire` 窗口字段仅作为粗略辅助记录保留；**在线 C++20 / Python 聚合器默认以自身事件时间水位线 + 最小堆窗口作为唯一口径**，避免与 Zeek 表项过期计数双重叠加。

---

## 二、方式一：Docker Compose 启动（Linux / WSL2）

容器内 `nids serve` 监听 `0.0.0.0:8088`，受 fail-closed 安全策略保护，**必须设置强随机 `NIDS_API_KEY`**（除非在隔离测试环境显式设置 `NIDS_ALLOW_INSECURE_NO_AUTH=true`）。

```bash
export NIDS_CAPTURE_IFACE=eth0
export NIDS_API_KEY="replace-with-strong-random-secret"
# 默认宿主机仅映射 127.0.0.1:8088；如需外部主机访问再设置 NIDS_BIND_ADDR=0.0.0.0 与 NIDS_ALLOWED_ORIGINS
docker compose up -d --build
```

编排说明（[docker-compose.yml](../docker-compose.yml)）：

- `zeek-sensor` 运行 `zeek/zeek:7.0`，将日志输出至 `./logs/zeek/nids_features.log`；
- `nids-engine` 使用 [Dockerfile](../Dockerfile) 构建并安装 `/usr/local/bin/nids-core`，以只读方式挂载 `./artifacts:/app/artifacts:ro` 保护模型检查点，后台通过 `NIDS_ZEEK_LOG` 增量监听 Zeek 日志（若服务先于日志文件启动，文件创建后会从字节偏移 `0` 读取，不丢失首批记录；按行推进字节游标并隔离单条记录检测异常，避免重启跳行，异常计数 `record_errors` 与状态见 `/api/health` 的 `zeek_watcher`）。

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

# 2. (可选) 使用 C++20 nids-core 聚合为 76 维特征 CSV（缺失输出 nan）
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

# 终端 2：仅本机环回访问（免密钥）
nids serve \
  --model-dir artifacts/checkpoints/latest \
  --zeek-log logs/zeek/nids_features.log \
  --host 127.0.0.1 \
  --port 8088

# 或跨机暴露（fail-closed：必须配置 --api-key 与可信 Origin 白名单）
nids serve \
  --model-dir artifacts/checkpoints/latest \
  --zeek-log logs/zeek/nids_features.log \
  --host 0.0.0.0 \
  --port 8088 \
  --api-key "$NIDS_API_KEY" \
  --allowed-origins "https://soc.example.internal"
```

---

## 四、环境变量、鉴权方式与 HTTP / WebSocket 接口

### 支持的环境变量（`nids serve`）

- `NIDS_MODEL_DIR`：模型检查点目录（默认 `artifacts/checkpoints/latest`）
- `NIDS_ALERT_LOG`：ECS 告警落盘路径（默认 `logs/alerts.ecs.jsonl`）
- `NIDS_ZEEK_LOG`：可选，后台增量监听的 Zeek JSONL 文件路径
- `NIDS_API_KEY`：API 访问密钥。启用后：
  - 除 `/` 与 `/api/health` 外，全部 REST 接口校验 `X-API-Key` 请求头；
  - `/ws/alerts` 支持非浏览器客户端使用 `X-API-Key` 握手头，或由浏览器看板在握手后发送首帧 JSON `{"type": "auth", "api_key": "<key>"}`（密钥不出现在 URL 中）；
  - 内置 Web 看板检测到 `auth_required=true` 后自动弹出密钥输入框，仅保存在当前标签页 `sessionStorage`。
- `NIDS_ALLOWED_ORIGINS`：逗号分隔的 WebSocket `Origin` 白名单（默认仅放行同源及 `localhost` / `127.0.0.1` / `::1`，非法来源返回 WS 关闭码 `1008`）
- `NIDS_ALLOW_INSECURE_NO_AUTH`：默认 `false`（非本地地址无密钥时拒绝启动）；仅隔离实验环境可设为 `true`
- `NIDS_VERIFY_CHECKPOINT_MANIFEST`：设为 `true`（或 CLI 传入 `--verify-checksum`）时，强制要求检查点在任何 ONNX/LightGBM/PyTorch 解析前通过全文件覆盖的 SHA-256 完整性校验；
- `NIDS_CHECKPOINT_MANIFEST`：可选（或 CLI 传入 `--checksum-manifest`），指定位于检查点目录之外的只读受保护 SHA-256 校验清单路径（指定后自动启用严格校验）；**安全边界提示**：LightGBM 文本模型解析与 TreeSHAP 假定检查点来自可信构建来源（`CVE-2026-92786`），生产部署请务必将模型目录设为只读并使用外部受保护构建清单校验。

### 接口列表

| 路径 | 方法 | 说明 |
|---|---|---|
| `/` | `GET` | Web 监控看板（支持 `sessionStorage` 鉴权、HTML 转义与 CSP 安全头） |
| `/api/health` | `GET` | 返回服务状态、引擎版本、当前推理后端、`has_pytorch_weights`、`checkpoint_integrity`、`explainer` 降级观测与 `zeek_watcher` 监听状态（含 `record_errors`） |
| `/api/metrics` | `GET` | 返回累计流量、告警计数、早退率与类别分布 |
| `/api/alerts` | `GET` | 返回最近告警列表（默认 100 条，上限 500 条） |
| `/api/detect/zeek` | `POST` | 批量提交 Zeek JSON 记录并返回检测结果与告警解释 |
| `/api/replay/demo` | `POST` | 生成并检测一批合成 Zeek 记录用于演示 |
| `/api/drift` | `GET` | 返回 PSI 与双路 ADWIN 风格（拒识率 + 原型偏离）漂移状态及最近 EMA 更新统计 |
| `/api/ema/toggle` | `POST` | 动态开关在线 EMA 原型微调（默认关闭；需检查点包含 `deep_dfc.pt`，否则返回 HTTP `400`；开启后深度分支切至动态 PyTorch 推理） |
| `/api/ema/reset` | `POST` | 将在线微调后的正常原型恢复为训练初始锚点并恢复 ONNX 后端 |
| `/api/reset` | `POST` | 重置内存统计计数与漂移运行窗口 |
| `/ws/alerts` | `WS` | 推送最新检测指标、漂移状态与告警事件 |

---

## 五、无真实网卡时的快速验证命令

```bash
nids train --dataset synthetic --save-dir artifacts/checkpoints/demo
nids replay --input-file logs/sample_zeek.jsonl --model-dir artifacts/checkpoints/demo --generate-demo
nids serve --model-dir artifacts/checkpoints/demo --host 127.0.0.1 --port 8088
```
