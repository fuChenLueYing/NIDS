"""NIDS v1.0 三大基准数据集训练与新旧引擎对比脚本。

依次执行四组真实大规模实验，并导出生产检查点 (`artifacts/checkpoints/latest`) 与单图 ONNX：
  1. UNSW-NB15 (官方 175K 训练 / 82K 测试, 9 类现代综合攻击)
  2. CIC-DDoS2019 (01-12 训练日 / 03-11 跨天测试日, 多向量反射/放大 DDoS)
  3. CIC-IDS-2018 (10 天全谱系企业攻击: DoS/DDoS/BruteForce/WebAttack/Infiltration/Bot)
  4. 三库统一 52 维联合生产模型 (UNSW-NB15 + CIC-DDoS2019 + CIC-IDS-2018 -> latest)
每组均在同一数据划分上与旧版 AFCM-ANN（11 维特征 + 4×14 双极 Sigmoid MLP + SGD/MSE）
进行量化对比。该脚本用于生成带 legacy 基线的新报告结构；v1.0.0 的历史 JSON 保留原样。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from nids import __version__
from nids.config import load_config
from nids.datasets import combine_canonical_bundles, load_processed_bundle_npz
from nids.models.onnx_export import OnnxNidsSession
from nids.training import AfcmMoeTrainer, train_and_evaluate_legacy_baseline

console = Console()


def _run_onnx_latency_bench(onnx_path: Path, x_test_scaled) -> dict[str, float]:
    sess = OnnxNidsSession(onnx_path, providers=["CPUExecutionProvider"])
    sess.predict(x_test_scaled[:256])
    t0 = time.perf_counter()
    batch_size = 2048
    n = len(x_test_scaled)
    for start in range(0, n, batch_size):
        sess.predict(x_test_scaled[start : start + batch_size])
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return {
        "samples": n,
        "elapsed_sec": round(elapsed, 4),
        "throughput_flows_per_sec": round(n / elapsed, 2),
        "latency_us_per_flow": round((elapsed * 1e6) / max(n, 1), 2),
    }


def _run_experiment(cfg, name: str, bundle, save_dir: str, legacy_epochs: int = 25) -> dict:
    console.rule(f"[bold cyan]实验: {name} | train={len(bundle.y_train):,}, test={len(bundle.y_test):,}, dims={bundle.num_features}")
    trainer = AfcmMoeTrainer(cfg)
    modern = trainer.fit_and_evaluate(bundle, save_dir=save_dir, export_onnx=True)
    legacy = train_and_evaluate_legacy_baseline(
        bundle,
        device_pref=cfg.project.device,
        epochs=legacy_epochs,
        seed=cfg.project.seed,
    )
    onnx_bench = _run_onnx_latency_bench(
        Path(save_dir) / "nids_afcm_moe.onnx",
        modern.preprocessor.transform(bundle.x_test),
    )
    return {
        "train_samples": int(len(bundle.y_train)),
        "test_samples": int(len(bundle.y_test)),
        "raw_label_counts": bundle.raw_label_counts,
        "afcm_metrics": {
            "beta": modern.afcm.beta_,
            "iterations": modern.afcm.metrics_.iterations if modern.afcm.metrics_ else 0,
            "partition_coefficient": modern.afcm.metrics_.partition_coefficient if modern.afcm.metrics_ else 0.0,
            "xie_beni_index": modern.afcm.metrics_.xie_beni_index if modern.afcm.metrics_ else 0.0,
        },
        "afcm_moe_v1": modern.eval_report.to_dict(),
        "legacy_afcm_ann": legacy.to_dict(),
        "train_wall_sec": round(modern.train_wall_sec, 2),
        "onnx_max_diff": modern.onnx_max_diff,
        "onnx_cpu_bench": onnx_bench,
        "device": str(trainer.device),
    }


def main() -> None:
    cfg = load_config("configs/default.yaml")
    proc_dir = Path("data/processed")

    unsw_bundle = load_processed_bundle_npz(proc_dir / "unsw_nb15_canonical.npz")
    ddos_bundle = load_processed_bundle_npz(proc_dir / "cicddos2019_canonical.npz")
    ids18_bundle = load_processed_bundle_npz(proc_dir / "cicids2018_canonical.npz")
    combined_bundle = combine_canonical_bundles([unsw_bundle, ddos_bundle, ids18_bundle], seed=cfg.project.seed)

    results: dict = {
        "version": __version__,
        "architecture": "AFCM-MoE (52-dim canonical)",
        "experiments": {},
    }

    results["experiments"]["unsw_nb15"] = _run_experiment(
        cfg, "UNSW-NB15 (Official Split)", unsw_bundle, "artifacts/checkpoints/unsw_nb15"
    )
    results["device"] = results["experiments"]["unsw_nb15"]["device"]
    results["experiments"]["cicddos2019"] = _run_experiment(
        cfg, "CIC-DDoS2019 (01-12 Train -> 03-11 Cross-Day Test)", ddos_bundle, "artifacts/checkpoints/cicddos2019"
    )
    results["experiments"]["cicids2018"] = _run_experiment(
        cfg, "CSE-CIC-IDS2018 (10-Day Multi-Attack)", ids18_bundle, "artifacts/checkpoints/cicids2018"
    )
    results["experiments"]["combined_3datasets"] = _run_experiment(
        cfg,
        "Combined Unified Production (UNSW-NB15 + CIC-DDoS2019 + CIC-IDS-2018)",
        combined_bundle,
        "artifacts/checkpoints/latest",
    )

    out_json = Path("artifacts/benchmark_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    table = Table(
        title=f"NIDS v{__version__} (AFCM-MoE 52维) vs Legacy AFCM-ANN (11维) 基准对比"
    )
    table.add_column("数据集", style="cyan")
    table.add_column("模型架构", style="white")
    table.add_column("Accuracy", justify="right")
    table.add_column("Macro-F1", justify="right", style="bold green")
    table.add_column("Weighted-F1", justify="right")
    table.add_column("Binary DR", justify="right")
    table.add_column("Binary FPR", justify="right")
    table.add_column("ROC-AUC", justify="right")

    for ds_key, exp in results["experiments"].items():
        for tag, r in [
            ("Legacy AFCM-ANN (11维)", exp["legacy_afcm_ann"]),
            ("Modern AFCM-MoE (52维)", exp["afcm_moe_v1"]),
        ]:
            table.add_row(
                ds_key,
                tag,
                f"{r['accuracy'] * 100:.2f}%",
                f"{r['macro_f1'] * 100:.2f}%",
                f"{r['weighted_f1'] * 100:.2f}%",
                f"{r['binary_detection_rate'] * 100:.2f}%",
                f"{r['binary_false_positive_rate'] * 100:.2f}%",
                f"{r['binary_roc_auc']:.4f}",
            )
    console.print(table)
    console.print(f"[bold green]✓ 完整基准数据已保存至: {out_json}[/bold green]")


if __name__ == "__main__":
    main()
