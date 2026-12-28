"""NIDS v1.0 统一命令行工具 (`nids`)。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from nids import __version__
from nids.config import load_config
from nids.datasets import (
    CicDdos2019Adapter,
    CicIds2017Adapter,
    CicIds2018Adapter,
    UnswNb15Adapter,
    build_synthetic_bundle,
    combine_canonical_bundles,
    download_dataset,
    load_processed_bundle_npz,
    write_sample_zeek_jsonl,
)
from nids.runtime.api import create_app
from nids.runtime.detector import RealtimeNidsDetector
from nids.runtime.stream import replay_zeek_jsonl
from nids.training import AfcmMoeTrainer, train_and_evaluate_legacy_baseline

app = typer.Typer(
    name="nids",
    help=f"NIDS v{__version__} — AFCM-MoE + Zeek + C++20 网络入侵检测系统",
    no_args_is_help=True,
)
console = Console()


def _default_model_dir() -> str:
    return os.environ.get("NIDS_MODEL_DIR", "artifacts/checkpoints/latest")


def _default_alert_log() -> str:
    return os.environ.get("NIDS_ALERT_LOG", "logs/alerts.ecs.jsonl")


def _load_or_cache(name: str, mode: Literal["canonical", "native"], max_samples: int | None, seed: int):
    cache = Path(f"data/processed/{name}_canonical.npz")
    if mode == "canonical" and cache.exists():
        return load_processed_bundle_npz(cache)
    if name == "unsw_nb15":
        return UnswNb15Adapter().load(mode=mode, max_samples_per_split=max_samples, seed=seed)
    if name == "cicddos2019":
        return CicDdos2019Adapter().load(mode=mode, max_samples_per_split=max_samples, seed=seed)
    if name == "cicids2018":
        return CicIds2018Adapter().load(mode=mode, max_samples_per_split=max_samples, seed=seed)
    if name == "cicids2017":
        return CicIds2017Adapter().load(mode=mode, max_samples_per_split=max_samples, seed=seed)
    raise typer.BadParameter(f"不支持的数据集选项: {name}")


@app.command()
def download(
    dataset: str = typer.Option(
        "unsw_nb15",
        help="要下载的数据集: unsw_nb15 | cicddos2019 | cicids2017 | all",
    ),
    max_files: int | None = typer.Option(None, help="限制多文件分片数"),
) -> None:
    """从公开镜像拉取数据集（如已使用本地数据集则无需运行）。"""
    targets = ["unsw_nb15", "cicddos2019", "cicids2017"] if dataset == "all" else [dataset]
    for name in targets:
        out_dir = download_dataset(name, max_files=max_files)
        console.print(f"[bold green]✓ {name} 就绪: {out_dir}[/bold green]")


@app.command()
def train(
    dataset: str = typer.Option(
        "combined",
        help="训练数据集: unsw_nb15 | cicddos2019 | cicids2018 | cicids2017 | combined | synthetic",
    ),
    mode: Literal["canonical", "native"] = typer.Option(
        "canonical",
        help="特征空间模式: canonical (统一 52 维 Zeek 特征) | native (单数据集原生特征)",
    ),
    config_path: str = typer.Option("configs/default.yaml", help="YAML 配置文件路径"),
    save_dir: str = typer.Option("artifacts/checkpoints/latest", help="模型与 ONNX 保存目录"),
    max_samples: int | None = typer.Option(None, help="每个 split 的最大抽样数"),
    compare_legacy: bool = typer.Option(False, help="同时运行旧版 AFCM-ANN 基线进行对比"),
) -> None:
    """执行三阶段 AFCM-MoE GPU 训练、测试评测与单图 ONNX 导出。"""
    cfg = load_config(config_path)

    if dataset == "synthetic":
        bundle = build_synthetic_bundle(num_records=max_samples or 4000, seed=cfg.project.seed)
    elif dataset == "combined":
        bundles = [
            _load_or_cache("unsw_nb15", "canonical", max_samples, cfg.project.seed),
            _load_or_cache("cicddos2019", "canonical", max_samples, cfg.project.seed),
            _load_or_cache("cicids2018", "canonical", max_samples, cfg.project.seed),
        ]
        bundle = combine_canonical_bundles(bundles, seed=cfg.project.seed)
    else:
        bundle = _load_or_cache(dataset, mode, max_samples, cfg.project.seed)

    trainer = AfcmMoeTrainer(cfg)
    artifacts = trainer.fit_and_evaluate(bundle, save_dir=save_dir, export_onnx=True)
    r = artifacts.eval_report

    table = Table(title=f"NIDS v{__version__} 评估结果 ({bundle.dataset_name})")
    table.add_column("指标", style="cyan")
    table.add_column("数值", style="bold green")
    table.add_row("准确率 (Accuracy)", f"{r.accuracy * 100:.2f}%")
    table.add_row("宏平均 F1 (Macro-F1)", f"{r.macro_f1 * 100:.2f}%")
    table.add_row("加权 F1 (Weighted-F1)", f"{r.weighted_f1 * 100:.2f}%")
    table.add_row("攻击检出率 (Binary DR)", f"{r.binary_detection_rate * 100:.2f}%")
    table.add_row("误报率 (Binary FPR)", f"{r.binary_false_positive_rate * 100:.2f}%")
    table.add_row("ROC-AUC / PR-AUC", f"{r.binary_roc_auc:.4f} / {r.binary_pr_auc:.4f}")
    table.add_row("吞吐量 (Flows/s)", f"{r.throughput_flows_per_sec:,.0f} flows/s")
    table.add_row("训练总耗时", f"{artifacts.train_wall_sec:.2f} s")
    console.print(table)

    if compare_legacy:
        console.print("[yellow]正在运行旧版 AFCM-ANN (11维+4x14 MLP+SGD/MSE) 基线对比...[/yellow]")
        leg = train_and_evaluate_legacy_baseline(bundle, device_pref=cfg.project.device, seed=cfg.project.seed)
        console.print(
            f"[magenta]旧版基线[/magenta]: Acc={leg.accuracy * 100:.2f}%, "
            f"Macro-F1={leg.macro_f1 * 100:.2f}%, DR={leg.binary_detection_rate * 100:.2f}%, "
            f"FPR={leg.binary_false_positive_rate * 100:.2f}%"
        )


@app.command()
def replay(
    input_file: str = typer.Option("logs/sample_zeek.jsonl", help="Zeek JSONL 日志路径"),
    model_dir: str = typer.Option(_default_model_dir(), help="模型检查点目录"),
    alert_log: str = typer.Option(_default_alert_log(), help="ECS 告警输出文件"),
    generate_demo: bool = typer.Option(False, help="若输入文件不存在则自动生成仿真 Zeek 日志"),
) -> None:
    """回放 Zeek JSONL 流量日志并生成 ECS 威胁告警。"""
    src = Path(input_file)
    if not src.exists() and generate_demo:
        write_sample_zeek_jsonl(src, num_records=500)
        console.print(f"[cyan]已生成仿真 Zeek 日志: {src}[/cyan]")

    detector = RealtimeNidsDetector(model_dir)
    summary = replay_zeek_jsonl(detector, input_path=src, alert_log_path=alert_log)
    console.print_json(json.dumps(summary, ensure_ascii=False))


@app.command()
def serve(
    model_dir: str = typer.Option(_default_model_dir(), help="模型检查点目录"),
    host: str = typer.Option(os.environ.get("NIDS_HOST", "127.0.0.1"), help="监听地址"),
    port: int = typer.Option(int(os.environ.get("NIDS_PORT", "8088")), help="监听端口"),
) -> None:
    """启动 FastAPI 实时入侵检测 API 与 Web SOC 监控看板。"""
    api_app = create_app(model_dir=model_dir)
    console.print(f"[bold green]NIDS v{__version__} SOC 看板已启动: http://{host}:{port}[/bold green]")
    uvicorn.run(api_app, host=host, port=int(port), log_level="info")


if __name__ == "__main__":
    app()
