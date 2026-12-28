# NIDS v1.0.1 维护说明

`release/v1.0.1` 从 `v1.0.0` 标签派生，仅维护 v1 的 52 维 AFCM-MoE 架构，不合并
`master` 上的 v2 Deep-DFC 实现。`master` 与旧标签均保持不变。

## 本维护版已修复

- 修复 Docker 多阶段构建复制 `nids-core` 的错误路径，并增加容器构建检查。
- 仓库不再暗示附带可用权重：缺少 `nids_afcm_moe.onnx`/`afcm_moe.pt` 时给出明确错误；
  看板仍可启动并通过 `/api/health` 报告缺少模型。
- 增加 `configs/smoke.yaml`，使使用者能在 CPU 上训练一个小型合成演示检查点后再启动
  `serve`/`replay`，无需伪造或提交生产权重。
- 限制检测 API 的批量规模，验证 IP、端口、时间戳、字符串长度及有限数值；模型计算移到
  工作线程，避免阻塞事件循环。
- 看板动态内容统一进行 HTML 转义，修复告警字段造成的存储型 DOM XSS；响应增加基础安全头。
- 修复 Zeek JSONL 尾随半行被提前吞掉的问题，未完成的行会保留到下次轮询。
- C++ 与 Python 在线特征提取器只使用事件级滑动队列生成 46–50 维窗口特征，不再把
  Zeek `&create_expire` 的近似汇总通过 `max()` 混入结果。
- 基准训练脚本统一输出 `afcm_moe_v1`，同时保留 `legacy_afcm_ann`，并在元数据中写入
  实际设备和维护版版本号。
- CI 增加 `master`/维护分支/标签触发、手动触发、跨语言测试前的 C++ 构建，以及 Docker
  构建冒烟作业。
- 移除脚本中的个人目录与固定 Visual Studio 路径；补充 MIT `LICENSE` 文件。

## 保留的历史限制

以下问题无法在不重新设计特征/训练并重新评测的情况下安全修复，因此本维护版明确记录，
不继续宣称其已被解决：

1. v1 的 52 个位置并非在所有数据源间具有相同物理语义。例如第 4–7 维在 UNSW 与 CIC
   中来源不同，第 46–51 维在 UNSW/CIC 中使用代理量，而在线 Zeek 使用真实滑动窗口。
   三库联合结果只能视为历史基准，不能直接等同于在线 Zeek 部署精度。
2. `artifacts/benchmark_results.json` 是 v1.0.0 的历史报告，继续保留供追踪；其中不含
   新版脚本输出的完整 legacy 对比字段。未取得原始数据和 GPU 环境前，本维护分支不修改
   这些历史数字，也不提供重新训练后的模型权重。
3. OOD/零日检测仍是基于验证集正常流尾部统计的启发式告警，没有未知攻击独立测试集，
   不应作为已量化零日召回率的产品指标。
4. CSE-CIC-IDS2018 的单数据集/联合评测属于分层抽样后的随机划分；只有 CIC-DDoS2019
   的 01-12→03-11 实验属于跨天泛化测试。

## 快速验证

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

nids train --dataset synthetic --max-samples 1200 \
  --config-path configs/smoke.yaml --save-dir artifacts/checkpoints/demo
nids replay --input-file logs/sample_zeek.jsonl \
  --model-dir artifacts/checkpoints/demo --generate-demo
nids serve --model-dir artifacts/checkpoints/demo
```

上述流程仅用于功能冒烟测试，不代表真实网络检测性能。
