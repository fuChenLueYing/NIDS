"""NIDS v2.1 统一命令行工具 (`nids`)。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from nids.config import load_config
from nids.datasets import (
    CicDdos2019Adapter,
    CicIds2017Adapter,
    CicIds2018Adapter,
    UnswNb15Adapter,
    build_synthetic_bundle,
    combine_canonical_bundles,
    load_processed_bundle_npz,
    write_sample_zeek_jsonl,
)
from nids.evaluation import run_full_benchmark_suite
from nids.runtime.api import create_app
from nids.runtime.detector import (
    CHECKPOINT_CHECKSUM_FILENAME,
    RealtimeNidsDetector,
    is_complete_checkpoint,
    verify_checkpoint_checksums,
)
from nids.runtime.stream import replay_zeek_jsonl
from nids.training import AfcmMoeTrainer, DeepDfcCascadeTrainer

app = typer.Typer(
    name="nids",
    help="NIDS v2.1 — Deep-DFC 级联网络入侵检测命令行工具",
    no_args_is_help=True,
)
console = Console()


def _resolve_dataset_subdir(root: Path, *candidates: str) -> str:
    """在区分大小写的文件系统（Linux/macOS）上兼容常见数据集子目录命名。"""
    for name in candidates:
        p = root / name
        if p.exists():
            return str(p)
    return str(root / candidates[0])


def _load_or_cache(
    name: str,
    mode: Literal["canonical", "native"],
    data_dir: str | None,
    max_samples: int | None,
    seed: int,
):
    if name not in ("unsw_nb15", "cicddos2019", "cicids2018", "cicids2017"):
        raise typer.BadParameter(f"不支持的数据集选项: {name}")

    if data_dir is not None:
        p = Path(data_dir)
        if p.suffix.lower() == ".npz":
            if not p.is_file():
                raise FileNotFoundError(f"指定的 NPZ 缓存文件不存在: {p}")
            return load_processed_bundle_npz(p)

    if data_dir is None:
        cache = Path(f"data/processed/{name}_canonical.npz")
        if mode == "canonical" and cache.exists():
            return load_processed_bundle_npz(cache)

    if name == "unsw_nb15":
        target = data_dir or "data/raw/unsw_nb15"
        return UnswNb15Adapter().load(
            data_dir=target, mode=mode, max_samples_per_split=max_samples, seed=seed
        )
    if name == "cicddos2019":
        target = data_dir or "data/raw/cicddos2019"
        return CicDdos2019Adapter().load(
            data_dir=target, mode=mode, max_samples_per_split=max_samples, seed=seed
        )
    if name == "cicids2018":
        target = data_dir or "data/raw/cicids2018"
        return CicIds2018Adapter().load(
            data_dir=target, mode=mode, max_samples_per_split=max_samples, seed=seed
        )
    target = data_dir or "data/raw/cicids2017"
    return CicIds2017Adapter().load(
        data_dir=target, mode=mode, max_samples_per_split=max_samples, seed=seed
    )


@app.command()
def train(
    dataset: str = typer.Option(
        "combined",
        help="训练数据集: unsw_nb15 | cicddos2019 | cicids2018 | cicids2017 | combined | synthetic",
    ),
    data_dir: str | None = typer.Option(
        None,
        help="可选本地数据集目录或 .npz 缓存路径（未指定时默认读取 data/raw/<dataset>）",
    ),
    mode: Literal["canonical", "native"] = typer.Option(
        "canonical",
        help="特征空间模式: canonical (统一 76 维零碰撞特征) | native (单数据集原生特征)",
    ),
    engine: Literal["deep_dfc_cascade", "afcm_moe"] = typer.Option(
        "deep_dfc_cascade",
        help="核心算法引擎: deep_dfc_cascade (v2.x 引擎系列) | afcm_moe (v1.0 基线)",
    ),
    config_path: str | None = typer.Option(
        None,
        help="可选 YAML 配置文件路径（未指定时优先读取当前目录 configs/default.yaml，否则使用内置默认配置）",
    ),
    save_dir: str = typer.Option("artifacts/checkpoints/latest", help="模型与 ONNX 保存目录"),
    max_samples: int | None = typer.Option(None, help="每个 split 的最大抽样数"),
) -> None:
    """执行 NIDS v2.1 (Deep-DFC Hybrid Cascade) 或 v1.0 (AFCM-MoE) GPU 训练、校准与 ONNX 导出。"""
    cfg = load_config(config_path)
    cfg.project.engine = engine

    if dataset == "synthetic":
        bundle = build_synthetic_bundle(num_records=max_samples or 4000, seed=cfg.project.seed)
    elif dataset == "combined":
        root = Path(data_dir) if data_dir else None
        bundles = [
            _load_or_cache(
                "unsw_nb15",
                "canonical",
                _resolve_dataset_subdir(root, "unsw_nb15", "UNSW_NB15") if root else None,
                max_samples,
                cfg.project.seed,
            ),
            _load_or_cache(
                "cicddos2019",
                "canonical",
                _resolve_dataset_subdir(root, "cicddos2019", "CIC-DDoS2019") if root else None,
                max_samples,
                cfg.project.seed,
            ),
            _load_or_cache(
                "cicids2018",
                "canonical",
                _resolve_dataset_subdir(root, "cicids2018", "CIC-IDS-2018") if root else None,
                max_samples,
                cfg.project.seed,
            ),
        ]
        bundle = combine_canonical_bundles(bundles, seed=cfg.project.seed)
    else:
        bundle = _load_or_cache(dataset, mode, data_dir, max_samples, cfg.project.seed)

    if engine == "deep_dfc_cascade":
        artifacts = DeepDfcCascadeTrainer(cfg).fit_and_evaluate(
            bundle, save_dir=save_dir, export_onnx=True
        )
        r = artifacts.eval_report
        r_fast = artifacts.eval_report_early_exit
        title = f"NIDS v2.1 Deep-DFC Hybrid Cascade 评估结果 ({bundle.dataset_name})"
        elapsed_sec = artifacts.train_seconds
    else:
        v1_art = AfcmMoeTrainer(cfg).fit_and_evaluate(bundle, save_dir=save_dir, export_onnx=True)
        r = v1_art.eval_report
        r_fast = None
        title = f"NIDS v1.0 AFCM-MoE 评估结果 ({bundle.dataset_name})"
        elapsed_sec = v1_art.train_wall_sec

    table = Table(title=title)
    table.add_column("指标", style="cyan")
    table.add_column("数值", style="bold green")
    table.add_row("准确率 (Accuracy)", f"{r.accuracy * 100:.2f}%")
    table.add_row("宏平均 F1 (Macro-F1)", f"{r.macro_f1 * 100:.2f}%")
    table.add_row("加权 F1 (Weighted-F1)", f"{r.weighted_f1 * 100:.2f}%")
    table.add_row("攻击检出率 (Binary DR)", f"{r.binary_detection_rate * 100:.2f}%")
    table.add_row("误报率 (Binary FPR)", f"{r.binary_false_positive_rate * 100:.2f}%")
    table.add_row("ROC-AUC / PR-AUC", f"{r.binary_roc_auc:.4f} / {r.binary_pr_auc:.4f}")
    table.add_row("全量推理吞吐 (Flows/s)", f"{r.throughput_flows_per_sec:,.0f} flows/s")
    if r_fast is not None:
        table.add_row(
            "Stage-0 早退加速模式",
            f"Macro-F1 {r_fast.macro_f1 * 100:.2f}% | {r_fast.throughput_flows_per_sec:,.0f} flows/s",
        )
    table.add_row("训练总耗时", f"{elapsed_sec:.2f} s")
    console.print(table)


@app.command()
def replay(
    input_file: str = typer.Option("logs/sample_zeek.jsonl", help="Zeek JSONL 日志路径"),
    model_dir: str = typer.Option(
        "artifacts/checkpoints/latest",
        envvar="NIDS_MODEL_DIR",
        help="模型检查点目录（需包含已训练权重文件）",
    ),
    alert_log: str = typer.Option(
        "logs/alerts.ecs.jsonl",
        envvar="NIDS_ALERT_LOG",
        help="ECS 告警输出文件",
    ),
    generate_demo: bool = typer.Option(False, help="若输入文件不存在则自动生成仿真 Zeek 日志"),
    verify_checksum: bool = typer.Option(
        False,
        "--verify-checksum",
        envvar="NIDS_VERIFY_CHECKPOINT_MANIFEST",
        help="强制要求检查点通过 SHA-256 完整性校验（默认检查目录内 checkpoint_sha256.json）",
    ),
    checksum_manifest: str | None = typer.Option(
        None,
        "--checksum-manifest",
        envvar="NIDS_CHECKPOINT_MANIFEST",
        help="可选：外部受保护只读 SHA-256 校验清单路径（指定后强制启用严格校验）",
    ),
) -> None:
    """回放 Zeek JSONL 流量日志并生成含 TreeSHAP 与 MITRE ATT&CK 的 ECS 威胁告警。"""
    ckpt = Path(model_dir)
    if verify_checksum or checksum_manifest is not None or (ckpt / CHECKPOINT_CHECKSUM_FILENAME).is_file():
        try:
            verify_checkpoint_checksums(
                ckpt,
                require_manifest=verify_checksum,
                manifest_path=checksum_manifest,
            )
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[bold red][SECURITY ERROR] {exc}[/bold red]")
            raise typer.Exit(code=2) from exc

    if not is_complete_checkpoint(
        ckpt,
        verify_checksum=verify_checksum,
        manifest_path=checksum_manifest,
    ):
        raise typer.BadParameter(
            f"目录 '{model_dir}' 缺少模型权重文件（Git 仓库不打包二进制权重）。"
            "请先运行 `nids train --dataset synthetic --save-dir artifacts/checkpoints/demo` "
            "或使用真实数据集训练后再执行回放。"
        )
    src = Path(input_file)
    if not src.exists() and generate_demo:
        write_sample_zeek_jsonl(src, num_records=500)
        console.print(f"[cyan]已生成仿真 Zeek 日志: {src}[/cyan]")

    detector = RealtimeNidsDetector(
        ckpt,
        verify_checksum=verify_checksum,
        checksum_manifest=checksum_manifest,
    )
    summary = replay_zeek_jsonl(detector, input_path=src, alert_log_path=alert_log)
    console.print_json(json.dumps(summary, ensure_ascii=False))


@app.command()
def benchmark(
    data_dir: str = typer.Option(..., help="包含三大原始数据集子目录的根目录路径"),
    config_path: str | None = typer.Option(
        None,
        help="可选 YAML 配置文件路径（未指定时优先读取当前目录 configs/default.yaml，否则使用内置默认配置）",
    ),
    output_json: str = typer.Option(
        "artifacts/benchmark_results_v2.json", help="对比基准 JSON 输出路径"
    ),
    checkpoints_root: str = typer.Option("artifacts/checkpoints", help="模型检查点保存根目录"),
    cache_dir: str | None = typer.Option(None, help="可选临时压缩 NPZ 缓存目录"),
    mode: Literal["sample", "full"] = typer.Option(
        "sample",
        help="数据集读取模式: sample (默认配额抽样子集，可在单机数十分钟内完成) | full (无配额全量读取，耗时与内存占用显著提高)",
    ),
    eval_only: bool = typer.Option(
        False,
        "--eval-only",
        help="仅加载 checkpoints_root 下已有完整检查点执行纯推理复评与压测，不重新训练也不覆盖权重",
    ),
    skip_v1: bool = typer.Option(False, help="若设置则仅运行 v2.x 基准，跳过 v1.0 复跑"),
) -> None:
    """运行三库基准、Full/Early-Exit 双路径 Conformal 审计与压测（支持 --eval-only 纯推理复现）。"""
    cfg = load_config(config_path)
    try:
        run_full_benchmark_suite(
            data_dir=data_dir,
            cfg=cfg,
            output_json=output_json,
            checkpoints_root=checkpoints_root,
            cache_dir=cache_dir,
            run_v1_baseline=not skip_v1,
            sampling_mode=mode,
            eval_only=eval_only,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red][BENCHMARK ERROR] {exc}[/bold red]")
        if isinstance(exc, ValueError):
            console.print(
                "[yellow][HINT] 若由旧版缓存或参数不匹配的 NPZ 缓存触发，请删除 --cache-dir 下对应 .npz "
                "缓存文件（或改用新目录）后重新运行 `nids benchmark` 重建缓存。[/yellow]"
            )
        raise typer.Exit(code=2) from exc
    console.print(f"[bold green]完整基准与压测结果已写入: {output_json}[/bold green]")


@app.command()
def serve(
    model_dir: str = typer.Option(
        "artifacts/checkpoints/latest",
        envvar="NIDS_MODEL_DIR",
        help="模型检查点目录（支持通过 NIDS_MODEL_DIR 环境变量指定）",
    ),
    alert_log: str = typer.Option(
        "logs/alerts.ecs.jsonl",
        envvar="NIDS_ALERT_LOG",
        help="ECS 告警日志输出路径",
    ),
    zeek_log: str | None = typer.Option(
        None,
        envvar="NIDS_ZEEK_LOG",
        help="可选：后台增量监听的 Zeek JSONL 日志路径（例如 logs/zeek/nids_features.log）",
    ),
    host: str = typer.Option("127.0.0.1", help="监听地址（绑定非本地地址时强制要求 --api-key）"),
    port: int = typer.Option(8088, help="监听端口"),
    api_key: str | None = typer.Option(
        None, envvar="NIDS_API_KEY", help="API 访问密钥（非本地监听时必须配置）"
    ),
    allowed_origins: str = typer.Option(
        "",
        envvar="NIDS_ALLOWED_ORIGINS",
        help="逗号分隔的 WebSocket Origin 白名单（默认允许同源与本地回环）",
    ),
    allow_insecure_no_auth: bool = typer.Option(
        False,
        envvar="NIDS_ALLOW_INSECURE_NO_AUTH",
        help="显式允许非本地监听不设 API Key（仅限隔离实验环境，默认拒绝启动 fail-closed）",
    ),
    verify_checksum: bool = typer.Option(
        False,
        "--verify-checksum",
        envvar="NIDS_VERIFY_CHECKPOINT_MANIFEST",
        help="强制要求检查点通过 SHA-256 完整性校验（默认检查目录内 checkpoint_sha256.json）",
    ),
    checksum_manifest: str | None = typer.Option(
        None,
        "--checksum-manifest",
        envvar="NIDS_CHECKPOINT_MANIFEST",
        help="可选：外部受保护只读 SHA-256 校验清单路径（指定后强制启用严格校验）",
    ),
) -> None:
    """启动 FastAPI 入侵检测 API 与 Web 监控看板。"""
    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        if not allow_insecure_no_auth:
            console.print(
                "[bold red][SECURITY ERROR] 拒绝启动：监听非回环地址 "
                f"'{host}' 但未配置 --api-key / NIDS_API_KEY。"
                "请设置强随机密钥，或在隔离实验环境显式传入 --allow-insecure-no-auth。[/bold red]"
            )
            raise typer.Exit(code=2)
        console.print(
            "[bold yellow][SECURITY WARNING] 已通过 --allow-insecure-no-auth 允许无认证非本地监听，"
            "切勿暴露至不可信网络。[/bold yellow]"
        )
    ckpt = Path(model_dir)
    if verify_checksum or checksum_manifest is not None or (ckpt / CHECKPOINT_CHECKSUM_FILENAME).is_file():
        try:
            verify_checkpoint_checksums(
                ckpt,
                require_manifest=verify_checksum,
                manifest_path=checksum_manifest,
            )
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[bold red][SECURITY ERROR] {exc}[/bold red]")
            raise typer.Exit(code=2) from exc

    if not is_complete_checkpoint(
        ckpt,
        verify_checksum=verify_checksum,
        manifest_path=checksum_manifest,
    ):
        console.print(
            f"[bold yellow][NOTICE] 检查点目录 '{model_dir}' 缺少模型权重文件，"
            "服务将以 model_not_loaded 状态启动。请先执行 `nids train` 生成权重。[/bold yellow]"
        )
    origins = [o.strip() for o in allowed_origins.split(",") if o.strip()]
    api_app = create_app(
        model_dir=ckpt,
        alert_log_path=alert_log,
        api_key=api_key,
        allowed_origins=origins,
        zeek_log_path=zeek_log,
        verify_checkpoint_checksum=verify_checksum,
        checksum_manifest=checksum_manifest,
    )
    console.print(f"[bold green]NIDS Web 服务已启动: http://{host}:{port}[/bold green]")
    uvicorn.run(api_app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
