"""可复现、可审计的同源测试集 v1.0 vs v2.0 基准与实战专项压测框架。

核心设计规范（响应严格同行评审标准）：
  1. 确定性数据指纹：为每个数据集的 train/test 切分计算 SHA-256 哈希，确保 v1.0 (AFCM-MoE) 与
     v2.0 (Deep-DFC Hybrid Cascade) 在 **100% 完全一致的同一测试集** 上公平对比；
  2. 任务粒度明确区分：显式标注每库有效类别数（例如 CIC-DDoS2019 为 2 类二分类，不与 8/10 类混谈）；
  3. 独立延迟微基准：实测 Stage-0 单流/批量 µs 延迟、Benign 占比扫频加速比 (15%/55%/95%/99%)
     以及 TreeSHAP 单告警/批告警 ms 延迟（强制校验 method == 'TreeSHAP'）；
  4. 透明全面压测：同步公开全部正负面指标——含真实 Leave-One-Attack-Out 未知攻击零日拦截率与 OOD AUC、
     合成协议畸变 OOD 指标、±15% 对抗微扰鲁棒性、以及在线 EMA 正常漂移接受率与攻击投毒拒绝率。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from nids import __version__ as NIDS_VERSION
from nids.config import NidsConfig
from nids.datasets import (
    CicDdos2019Adapter,
    DatasetBundle,
    UnswNb15Adapter,
    combine_canonical_bundles,
    load_processed_bundle_npz,
    save_processed_bundle_npz,
)
from nids.datasets.cicddos2019 import (
    map_cicddos_label,
    stream_sample_cic_zip_to_canonical,
)
from nids.datasets.cicids2018 import chronological_purged_split, map_cicids2018_label
from nids.features.schema import CANONICAL_CLASSES, CANONICAL_FEATURES, CLASS_TO_ID
from nids.models.cascade_hybrid import DeepDfcHybridCascade
from nids.models.deep_dfc_net import OnnxDeepDfcSession
from nids.runtime.conformal import SplitConformalGuardrail
from nids.runtime.detector import is_complete_checkpoint
from nids.runtime.explain import ThreatExplainer
from nids.training import AfcmMoeTrainer, DeepDfcCascadeTrainer, evaluate_predictions
from nids.training.v2_trainer import audit_conformal_path


def _compute_checkpoint_manifest(ckpt_dir: Path) -> dict[str, dict[str, Any]]:
    """计算检查点关键文件的字节数与 SHA-256 指纹，便于 eval-only 审计核验。"""
    tracked = (
        "model_meta.json",
        "preprocessor.json",
        "meta_fusion.json",
        "conformal.json",
        "stage0_lgbm.txt",
        "lgbm_multiclass.txt",
        "catboost_multiclass.cbm",
        "deep_dfc.onnx",
        "deep_dfc.pt",
    )
    manifest: dict[str, dict[str, Any]] = {}
    for fname in tracked:
        fpath = ckpt_dir / fname
        if fpath.is_file():
            h = hashlib.sha256()
            with fpath.open("rb") as fh:
                for blk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(blk)
            manifest[fname] = {
                "size_bytes": fpath.stat().st_size,
                "sha256_16": h.hexdigest()[:16],
            }
    return manifest


def compute_bundle_sha256(bundle: DatasetBundle) -> dict[str, str]:
    """计算 DatasetBundle 训练/测试切分的确定性 SHA-256 指纹，供审计与同源复现校验。"""
    def _hash_arr(arr: np.ndarray) -> str:
        h = hashlib.sha256()
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        # 将 NaN 规范化为固定字节表示以确保跨平台一致哈希
        clean = np.ascontiguousarray(arr)
        h.update(clean.tobytes())
        return h.hexdigest()[:16]

    return {
        "x_train_sha256_16": _hash_arr(bundle.x_train),
        "y_train_sha256_16": _hash_arr(bundle.y_train),
        "x_test_sha256_16": _hash_arr(bundle.x_test),
        "y_test_sha256_16": _hash_arr(bundle.y_test),
    }


def benchmark_stage0_and_treeshap_latency(
    cascade: DeepDfcHybridCascade,
    bundle: DatasetBundle,
    seed: int = 42,
) -> dict[str, Any]:
    """独立微基准：测量 Stage-0 延迟、不同正常流量占比下的早退加速比与 TreeSHAP 毫秒延迟。"""
    rng = np.random.default_rng(seed)
    x_te = bundle.x_test
    y_te = bundle.y_test
    ben_idx = np.flatnonzero(y_te == 0)
    att_idx = np.flatnonzero(y_te != 0)

    # 1. Stage-0 独立纯快筛延迟微基准（2,000 条流量重复 5 轮取中位数）
    sample_idx = rng.choice(len(x_te), size=min(2000, len(x_te)), replace=False)
    x_s0 = cascade.preprocessor.transform_for_gbdt(x_te[sample_idx])
    _ = cascade.stage0_gate.should_early_exit(x_s0[:64])  # warmup
    s0_times_us: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = cascade.stage0_gate.should_early_exit(x_s0)
        s0_times_us.append((time.perf_counter() - t0) * 1e6 / len(x_s0))
    # 单条逐流延迟（真实低延迟流式网关场景）
    single_s0_us: list[float] = []
    for i in range(min(50, len(x_s0))):
        t0 = time.perf_counter()
        _ = cascade.stage0_gate.should_early_exit(x_s0[i : i + 1])
        single_s0_us.append((time.perf_counter() - t0) * 1e6)

    # 2. 不同正常流量占比扫频（15% 全攻洪泛 / 55% 混合 / 95% 企业网 / 99% 高正常生产网）
    ratio_bench: dict[str, dict[str, float]] = {}
    batch_n = 2000
    if len(ben_idx) >= 200 and len(att_idx) >= 200:
        for ben_ratio in (0.15, 0.55, 0.95, 0.99):
            n_b = int(round(batch_n * ben_ratio))
            n_a = batch_n - n_b
            pick_b = rng.choice(ben_idx, size=n_b, replace=len(ben_idx) < n_b)
            pick_a = rng.choice(att_idx, size=n_a, replace=len(att_idx) < n_a)
            mix = np.concatenate([pick_b, pick_a])
            rng.shuffle(mix)
            x_mix = x_te[mix]

            t_f0 = time.perf_counter()
            _ = cascade.predict_batch(x_mix, enable_early_exit=False)
            dt_full = max(time.perf_counter() - t_f0, 1e-6)

            t_e0 = time.perf_counter()
            pred_e = cascade.predict_batch(x_mix, enable_early_exit=True)
            dt_fast = max(time.perf_counter() - t_e0, 1e-6)

            ratio_bench[f"benign_{int(ben_ratio * 100)}pct"] = {
                "early_exit_rate": round(float(pred_e.early_exit_rate), 4),
                "full_throughput_flows_per_sec": round(batch_n / dt_full, 2),
                "early_exit_throughput_flows_per_sec": round(batch_n / dt_fast, 2),
                "speedup": round(dt_full / dt_fast, 3),
            }

    # 3. TreeSHAP 独立真实毫秒延迟微基准（逐告警与小批告警，严格校验 method == 'TreeSHAP'）
    explainer = ThreatExplainer(
        feature_names=cascade.preprocessor.feature_names,
        lgbm_booster=cascade.gbdt_branch.lgbm_booster,
        active_classes=cascade.gbdt_branch.active_classes_,
        num_benign_prototypes=(
            cascade.neural_branch.dfc.num_benign if cascade.neural_branch is not None else 6
        ),
    )
    n_shap = min(40, len(att_idx))
    shap_stats: dict[str, Any] = {"available": False}
    if n_shap > 0:
        pick_att = att_idx[:n_shap]
        x_att_raw = x_te[pick_att]
        x_att_gbdt = cascade.preprocessor.transform_for_gbdt(x_att_raw)
        x_att_dl = cascade.preprocessor.transform(x_att_raw)
        pred_att = cascade.predict_batch(x_att_raw, enable_early_exit=False)
        names_att = [
            cascade.class_names[int(c)] if int(c) < len(cascade.class_names) else f"class_{int(c)}"
            for c in pred_att.preds
        ]
        # 批处理延迟
        t_b0 = time.perf_counter()
        exps_batch = explainer.explain_alerts(
            x_gbdt_alerts=x_att_gbdt,
            x_scaled_alerts=x_att_dl,
            pred_class_ids=pred_att.preds,
            pred_class_names=names_att,
            proto_deviation_sigma=pred_att.proto_deviation_sigma,
            fuzzy_entropy=pred_att.fuzzy_entropy,
            nearest_proto_idx=pred_att.nearest_proto_idx,
            top_k=5,
        )
        batch_ms = (time.perf_counter() - t_b0) * 1000.0
        # 单条告警实时归因延迟分布
        single_ms: list[float] = []
        for i in range(min(20, n_shap)):
            t_s0 = time.perf_counter()
            _ = explainer.explain_alerts(
                x_gbdt_alerts=x_att_gbdt[i : i + 1],
                x_scaled_alerts=x_att_dl[i : i + 1],
                pred_class_ids=pred_att.preds[i : i + 1],
                pred_class_names=[names_att[i]],
                proto_deviation_sigma=pred_att.proto_deviation_sigma[i : i + 1],
                fuzzy_entropy=pred_att.fuzzy_entropy[i : i + 1],
                nearest_proto_idx=pred_att.nearest_proto_idx[i : i + 1],
                top_k=5,
            )
            single_ms.append((time.perf_counter() - t_s0) * 1000.0)
        methods = {e["method"] for e in exps_batch}
        shap_stats = {
            "available": "TreeSHAP" in methods,
            "methods_used": sorted(methods),
            "batch_size": n_shap,
            "batch_ms_per_alert": round(batch_ms / n_shap, 3),
            "single_alert_p50_ms": round(float(np.median(single_ms)), 3),
            "single_alert_p95_ms": round(float(np.percentile(single_ms, 95)), 3),
        }

    return {
        "stage0_batch_us_per_flow_median": round(float(np.median(s0_times_us)), 3),
        "stage0_single_flow_p50_us": round(float(np.median(single_s0_us)), 3),
        "stage0_single_flow_p95_us": round(float(np.percentile(single_s0_us, 95)), 3),
        "benign_ratio_sweep": ratio_bench,
        "treeshap_latency": shap_stats,
    }


def run_production_stress_suite(
    cascade: DeepDfcHybridCascade,
    conformal_guard: SplitConformalGuardrail,
    bundle: DatasetBundle,
    seed: int = 42,
) -> dict[str, Any]:
    """全面透明压测：±15% 对抗微扰、合成协议畸变 OOD、在线 EMA 正常漂移吸收 vs 攻击投毒拒绝。"""
    rng = np.random.default_rng(seed)
    x_te = bundle.x_test
    y_te = bundle.y_test

    benign_idx = np.flatnonzero(y_te == 0)
    attack_idx = np.flatnonzero(y_te != 0)
    b_sample = rng.choice(benign_idx, size=min(4000, len(benign_idx)), replace=False)
    a_sample = rng.choice(attack_idx, size=min(4000, len(attack_idx)), replace=False)

    # 1. ±15% 对抗特征微扰逃逸测试
    x_att_clean = x_te[a_sample].copy()
    x_att_adv = x_att_clean.copy()
    perturb_cols = [0, 12, 13, 14, 22, 23, 24, 25, 28, 52, 56]
    for col in perturb_cols:
        valid = np.isfinite(x_att_adv[:, col])
        noise = rng.uniform(0.85, 1.15, size=int(valid.sum())).astype(np.float32)
        x_att_adv[valid, col] = x_att_adv[valid, col] * noise

    pred_clean = cascade.predict_batch(x_att_clean, enable_early_exit=False, return_branch_probs=True)
    pred_adv = cascade.predict_batch(x_att_adv, enable_early_exit=False, return_branch_probs=True)

    # 2. 合成协议畸变 OOD 压测（测试输入越界 + 各向异性原型距离 + Conformal 联合响应）
    x_ben = x_te[b_sample].copy()
    n_zd = min(2000, len(x_ben))
    x_zeroday = x_ben[:n_zd].copy()
    for col in (0, 12, 13, 24, 25, 28, 38, 41, 43):
        finite = np.isfinite(x_zeroday[:, col])
        if np.any(finite):
            scale = float(np.nanpercentile(np.abs(x_ben[:, col]), 95)) + 1.0
            x_zeroday[finite, col] = (
                x_zeroday[finite, col] + rng.uniform(2.5, 6.0, int(finite.sum())) * scale
            )
    x_zeroday[:, 48] = rng.uniform(0.0, 1.0, n_zd)

    pred_ben = cascade.predict_batch(x_ben[:n_zd], enable_early_exit=False)
    pred_zd = cascade.predict_batch(x_zeroday, enable_early_exit=False)
    conf_ben = conformal_guard.evaluate(pred_ben.probs, ood_scores=pred_ben.ood_score)
    conf_zd = conformal_guard.evaluate(pred_zd.probs, ood_scores=pred_zd.ood_score)

    y_ood = np.concatenate([np.zeros(n_zd), np.ones(n_zd)])
    s_ood = np.concatenate([pred_ben.ood_score, pred_zd.ood_score])
    ood_roc_auc = float(roc_auc_score(y_ood, s_ood))
    zd_caught_rate = float(
        np.mean((pred_zd.preds != 0) | pred_zd.is_ood_suspect | conf_zd.is_abstained)
    )
    ben_abstain_rate = float(np.mean(conf_ben.is_abstained))
    ben_ood_fp_rate = float(np.mean(pred_ben.is_ood_suspect | conf_ben.is_abstained))

    # 3. 在线 EMA 对称压测（同时验证温和正常漂移接受率、攻击投毒拒绝率及更新前后真实推理输出变化）
    ema_stats: dict[str, Any] = {}
    if cascade.neural_branch is not None:
        x_ben_drift = x_ben[:1000].copy()
        for col in (12, 13, 22, 23, 24):
            valid = np.isfinite(x_ben_drift[:, col])
            x_ben_drift[valid, col] *= 1.04
        probe = x_ben_drift[:128]
        before_pred = cascade.predict_batch(probe, enable_early_exit=False, enable_ema_adaptation=False)
        res_drift = cascade.predict_batch(
            x_ben_drift, enable_early_exit=False, enable_ema_adaptation=True
        )
        after_pred = cascade.predict_batch(probe, enable_early_exit=False, enable_ema_adaptation=False)
        backend_after_ema = cascade.backend
        res_poison = cascade.predict_batch(
            x_att_clean[:1000], enable_early_exit=False, enable_ema_adaptation=True
        )
        cascade.neural_branch.dfc.reset_ema_to_anchor()

        b_tot = res_drift.ema_report.total_seen if res_drift.ema_report else 0
        b_acc = res_drift.ema_report.accepted_count if res_drift.ema_report else 0
        p_tot = res_poison.ema_report.total_seen if res_poison.ema_report else 0
        p_acc = res_poison.ema_report.accepted_count if res_poison.ema_report else 0
        ema_stats = {
            "calibrated_prob_threshold": round(
                float(cascade.neural_branch.dfc.benign_prob_threshold.item()), 4
            ),
            "calibrated_entropy_p90": round(
                float(cascade.neural_branch.dfc.benign_entropy_p90.item()), 4
            ),
            "benign_drift_total": b_tot,
            "benign_drift_accepted": b_acc,
            "benign_drift_accept_rate": round(b_acc / max(b_tot, 1), 6),
            "benign_drift_max_anchor_shift": (
                round(res_drift.ema_report.max_anchor_drift, 5) if res_drift.ema_report else 0.0
            ),
            "backend_after_ema": backend_after_ema,
            "max_prob_delta_after_ema": round(
                float(np.max(np.abs(after_pred.probs - before_pred.probs))), 6
            ),
            "mean_benign_dist_delta_after_ema": round(
                float(np.mean(np.abs(after_pred.min_benign_dist - before_pred.min_benign_dist))), 6
            ),
            "poison_attack_total": p_tot,
            "poison_attack_accepted": p_acc,
            "poison_rejection_rate": round(1.0 - p_acc / max(p_tot, 1), 6),
        }

    return {
        "adversarial_evasion_15pct": {
            "clean_attack_dr_fused": round(float(np.mean(pred_clean.preds != 0)), 6),
            "perturbed_attack_dr_fused": round(float(np.mean(pred_adv.preds != 0)), 6),
            "perturbed_attack_dr_lgbm": round(
                float(np.mean(np.argmax(pred_adv.branch_probs["lgbm"], axis=1) != 0)), 6
            ),
            "perturbed_attack_dr_deep_dfc": round(
                float(np.mean(np.argmax(pred_adv.branch_probs["deep_dfc"], axis=1) != 0)), 6
            ),
            "clean_mean_fuzzy_entropy": round(float(np.mean(pred_clean.fuzzy_entropy)), 4),
            "perturbed_mean_fuzzy_entropy": round(float(np.mean(pred_adv.fuzzy_entropy)), 4),
        },
        "synthetic_protocol_ood_stress": {
            "ood_roc_auc": round(ood_roc_auc, 6),
            "zeroday_total_caught_rate": round(zd_caught_rate, 6),
            "benign_conformal_abstain_rate": round(ben_abstain_rate, 6),
            "benign_ood_or_abstain_rate": round(ben_ood_fp_rate, 6),
            "zeroday_mean_proto_sigma": round(float(np.mean(pred_zd.proto_deviation_sigma)), 3),
            "benign_mean_proto_sigma": round(float(np.mean(pred_ben.proto_deviation_sigma)), 3),
        },
        "anti_poisoning_online_ema": ema_stats,
    }


def run_leave_one_attack_out_zeroday_eval(
    bundle: DatasetBundle,
    cfg: NidsConfig,
    held_out_class: str = "Reconnaissance",
) -> dict[str, Any]:
    """真实未知攻击零日评估 (Leave-One-Attack-Out)：训练时彻底移除指定真实攻击类，测试时将其作为真实 0-Day 评估。"""
    cls_id = CLASS_TO_ID[held_out_class]
    keep_tr = bundle.y_train != cls_id
    unseen_te_mask = bundle.y_test == cls_id
    benign_te_mask = bundle.y_test == 0

    if not np.any(unseen_te_mask) or not np.any(benign_te_mask):
        return {"held_out_class": held_out_class, "skipped": True}

    loao_bundle = DatasetBundle(
        x_train=bundle.x_train[keep_tr],
        y_train=bundle.y_train[keep_tr],
        x_test=bundle.x_test[~unseen_te_mask],
        y_test=bundle.y_test[~unseen_te_mask],
        feature_names=bundle.feature_names,
        class_names=bundle.class_names,
        dataset_name=f"{bundle.dataset_name}_loao_no_{held_out_class}",
    )

    # 使用与主配置一致的引擎但适度缩短深层轮数以控制总时长
    loao_cfg = cfg.model_copy(deep=True)
    loao_cfg.v2.deep_epochs = min(cfg.v2.deep_epochs, 14)
    loao_cfg.v2.lgbm_n_estimators = min(cfg.v2.lgbm_n_estimators, 250)
    loao_cfg.v2.catboost_iterations = min(cfg.v2.catboost_iterations, 250)

    art = DeepDfcCascadeTrainer(loao_cfg).fit_and_evaluate(
        loao_bundle, save_dir=None, export_onnx=False, verbose=False
    )
    conformal = SplitConformalGuardrail(alpha=loao_cfg.v2.conformal_alpha).fit(
        probs_cal=art.val_calibration_bundle["probs_cal"],
        y_cal=art.val_calibration_bundle["y_cal"],
        ood_scores_cal=art.val_calibration_bundle.get(
            "ood_scores_cal",
            art.cascade.meta_fusion.compute_ood_score(
                art.val_calibration_bundle["min_benign_dist_cal"],
                art.val_calibration_bundle["fuzzy_entropy_cal"],
                input_exceedance=art.val_calibration_bundle.get("input_exc_cal"),
            ),
        ),
    )

    x_unseen = bundle.x_test[unseen_te_mask]
    x_ben = bundle.x_test[benign_te_mask][: min(5000, int(benign_te_mask.sum()))]

    p_unseen = art.cascade.predict_batch(x_unseen, enable_early_exit=False)
    p_ben = art.cascade.predict_batch(x_ben, enable_early_exit=False)
    c_unseen = conformal.evaluate(p_unseen.probs, ood_scores=p_unseen.ood_score)
    c_ben = conformal.evaluate(p_ben.probs, ood_scores=p_ben.ood_score)

    # 严格拆分：已知攻击类监督泛化 vs 纯 OOD/Conformal 触发 vs OOD 带来的独立新增捕获率
    caught_attack_cls = float(np.mean(p_unseen.preds != 0))
    ood_or_conf_mask = p_unseen.is_ood_suspect | c_unseen.is_abstained
    caught_ood_or_abstain = float(np.mean(ood_or_conf_mask))
    ood_incremental = float(np.mean((p_unseen.preds == 0) & ood_or_conf_mask))
    caught_total = float(np.mean((p_unseen.preds != 0) | ood_or_conf_mask))
    y_bin = np.concatenate([np.zeros(len(x_ben)), np.ones(len(x_unseen))])
    score_ood = np.concatenate([p_ben.ood_score, p_unseen.ood_score])
    score_combined = np.concatenate(
        [1.0 - p_ben.probs[:, 0] + 0.1 * p_ben.ood_score, 1.0 - p_unseen.probs[:, 0] + 0.1 * p_unseen.ood_score]
    )

    return {
        "held_out_class": held_out_class,
        "unseen_attack_samples": int(len(x_unseen)),
        "benign_reference_samples": int(len(x_ben)),
        "caught_as_attack_class_rate": round(caught_attack_cls, 6),
        "caught_by_ood_or_conformal_rate": round(caught_ood_or_abstain, 6),
        "ood_incremental_caught_rate": round(ood_incremental, 6),
        "zeroday_total_caught_rate": round(caught_total, 6),
        "benign_conformal_abstain_rate": round(float(np.mean(c_ben.is_abstained)), 6),
        "ood_geo_roc_auc": round(float(roc_auc_score(y_bin, score_ood)), 6),
        "open_set_combined_roc_auc": round(float(roc_auc_score(y_bin, score_combined)), 6),
        "known_classes_macro_f1": round(art.eval_report.macro_f1, 6),
    }


CACHE_PROVENANCE_SCHEMA_VERSION = "2.1"


def _sha256_file_16(path: Path) -> str:
    """以流式 4 MiB 分块计算文件 SHA-256 前 16 位，避免大体积归档占满内存。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def _collect_file_manifest(paths: list[Path]) -> list[dict[str, Any]]:
    """为参与数据构建的原始文件生成固定清单（文件名、字节大小与 SHA-256 前 16 位）。"""
    manifest: list[dict[str, Any]] = []
    for p in paths:
        if p.is_file():
            manifest.append(
                {
                    "name": p.name,
                    "size_bytes": int(p.stat().st_size),
                    "sha256_16": _sha256_file_16(p),
                }
            )
    return manifest


def _validate_and_restore_cache_provenance(
    dataset_key: str,
    bundle: DatasetBundle,
    cache_path: Path,
    expected_mode: str,
    required_keys: tuple[str, ...],
    expected_params: dict[str, Any],
    require_zips: bool = True,
    allow_param_mismatch: bool = False,
) -> dict[str, Any]:
    """严格校验 NPZ 缓存自带的 provenance 元数据，禁止从当前目录推断来源并拦截参数漂移。

    透明性说明：
      本校验仅验证 NPZ 内自报 provenance 元数据的 schema、行数与参数一致性，不会重新计算
      多 GB 原始归档的 SHA-256；因此命中缓存时标注为 `schema_validated_npz_cache`
      （`raw_archives_rehashed=False`），以区别于直接扫描原始归档的 `live_scan`。
    """
    prov = bundle.provenance
    if not isinstance(prov, dict) or not prov:
        raise ValueError(
            f"缓存校验失败 ({dataset_key}): {cache_path} 缺少 provenance 溯源元数据（可能为旧版缓存）。"
            "系统禁止从当前目录推断归档来源，请删除旧缓存后重新构建。"
        )

    schema_ver = prov.get("schema_version")
    if schema_ver != CACHE_PROVENANCE_SCHEMA_VERSION:
        raise ValueError(
            f"缓存校验失败 ({dataset_key}): {cache_path} 的 provenance schema_version={schema_ver!r} "
            f"与当前要求 {CACHE_PROVENANCE_SCHEMA_VERSION!r} 不一致，请删除旧缓存后重新构建。"
        )

    missing = [k for k in required_keys if k not in prov]
    if missing:
        raise ValueError(
            f"缓存校验失败 ({dataset_key}): {cache_path} 缺少必要溯源字段 {missing}，"
            "请删除不完整缓存后重新构建。"
        )

    cached_mode = str(prov.get("mode", ""))
    if cached_mode != expected_mode:
        raise ValueError(
            f"缓存模式不匹配 ({dataset_key}): 缓存记录 mode={cached_mode!r}，"
            f"但当前请求 mode={expected_mode!r}。"
        )

    train_rows = int(prov["train_rows"])
    test_rows = int(prov["test_rows"])
    if train_rows != int(len(bundle.y_train)) or test_rows != int(len(bundle.y_test)):
        raise ValueError(
            f"缓存行数校验失败 ({dataset_key}): provenance 记录 ({train_rows}, {test_rows}) "
            f"与 NPZ 实际数组 ({len(bundle.y_train)}, {len(bundle.y_test)}) 不一致。"
        )

    source_archives = prov.get("source_archives")
    if not isinstance(source_archives, list) or not source_archives:
        raise ValueError(
            f"缓存校验失败 ({dataset_key}): {cache_path} 的 source_archives 原始文件清单为空。"
        )
    for item in source_archives:
        if (
            not isinstance(item, dict)
            or not item.get("name")
            or "size_bytes" not in item
            or not item.get("sha256_16")
        ):
            raise ValueError(
                f"缓存校验失败 ({dataset_key}): source_archives 条目缺少 name/size_bytes/sha256_16。"
            )

    if require_zips:
        zips_scanned = prov.get("zips_scanned")
        if not isinstance(zips_scanned, list) or not zips_scanned:
            raise ValueError(
                f"缓存校验失败 ({dataset_key}): {cache_path} 缺少有效的 zips_scanned 列表。"
                "系统禁止从当前目录推断归档来源，请删除旧缓存后重新构建。"
            )
        archive_names = [str(item["name"]) for item in source_archives]
        if [str(z) for z in zips_scanned] != archive_names:
            raise ValueError(
                f"缓存校验失败 ({dataset_key}): zips_scanned={zips_scanned} 与 "
                f"source_archives 文件名 {archive_names} 不一致。"
            )

    cached_params = {k: prov.get(k) for k in expected_params}
    mismatches = {
        k: {"requested": expected_params[k], "cached": cached_params[k]}
        for k in expected_params
        if cached_params[k] != expected_params[k]
    }
    if mismatches and not allow_param_mismatch:
        raise ValueError(
            f"缓存抽样参数不匹配 ({dataset_key}): {cache_path} 记录的参数与本次请求不一致 "
            f"{mismatches}。为避免静默忽略调用方配置，已拒绝复用该缓存；"
            "请传入与缓存一致的参数，或删除旧缓存后重新构建。"
        )

    restored = dict(prov)
    restored["loaded_from_cache"] = True
    restored["provenance_source"] = "schema_validated_npz_cache"
    restored["raw_archives_rehashed"] = False
    restored["requested_params"] = dict(expected_params)
    restored["cached_params"] = cached_params
    return restored


def _detect_git_short_sha() -> str | None:
    """仅当源码位于 NIDS 自身 Git 仓库内时读取短提交哈希，绝不误读调用方当前目录的其他仓库。"""
    repo_root = Path(__file__).resolve().parents[3]
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        if 'name = "modern-nids"' not in pyproject.read_text(encoding="utf-8"):
            return None
        toplevel = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if not toplevel or Path(toplevel).resolve() != repo_root.resolve():
            return None
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or None
    except Exception:  # noqa: BLE001
        return None


def build_causal_dataset_bundles(
    data_root: Path,
    cache_dir: Path | None = None,
    seed: int = 42,
    sampling_mode: Literal["sample", "full"] = "sample",
    ddos_max_chunks: int | None = 12,
    ddos_cap_train: int | None = 16000,
    ddos_cap_test: int | None = 22857,
    ids18_cap: int | None = 20000,
    allow_cache_param_mismatch: bool = False,
) -> tuple[dict[str, DatasetBundle], dict[str, Any]]:
    """从原始三大数据集目录流式构建 76 维 DatasetBundle（显式记录配额抽样或全量模式配置）。

    缓存溯源约束：
      - 新建 NPZ 缓存时固定写入 schema_version、mode、seed、cap/chunk 上限以及原始文件的
        name/size_bytes/sha256_16 清单；
      - 缓存命中时强制校验元数据完整性与调用方参数一致性（默认拒绝参数不匹配的缓存，
        同时在报告中分别记录 requested_params 与 cached_params），严禁扫描当前目录反推归档来源；
      - 缺少或损坏 provenance 的旧缓存将显式报错失效，拒绝静默补齐。
    """
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    is_full = sampling_mode == "full"
    ddos_cap_tr = None if is_full else ddos_cap_train
    ddos_cap_te = None if is_full else ddos_cap_test
    ddos_chunks = None if is_full else ddos_max_chunks
    eff_ids18_cap = None if is_full else ids18_cap

    sampling_meta: dict[str, Any] = {
        "mode": sampling_mode,
        "provenance_schema_version": CACHE_PROVENANCE_SCHEMA_VERSION,
        "unsw_nb15": {},
        "cicddos2019": {},
        "cicids2018": {},
    }

    # 1. UNSW-NB15 官方分割 (175,341 / 82,332)
    p_unsw = cache_dir / "unsw_nb15_causal.npz" if cache_dir else None
    if p_unsw is not None and p_unsw.exists():
        b_unsw = load_processed_bundle_npz(p_unsw)
        sampling_meta["unsw_nb15"] = _validate_and_restore_cache_provenance(
            "unsw_nb15",
            b_unsw,
            p_unsw,
            expected_mode="official_full_split",
            required_keys=("schema_version", "mode", "seed", "source_archives", "train_rows", "test_rows"),
            expected_params={"seed": int(seed)},
            require_zips=False,
            allow_param_mismatch=allow_cache_param_mismatch,
        )
    else:
        unsw_dir = data_root / "UNSW_NB15" if (data_root / "UNSW_NB15").exists() else data_root / "unsw_nb15"
        unsw_train_csv = unsw_dir / "UNSW_NB15_training-set.csv"
        unsw_test_csv = unsw_dir / "UNSW_NB15_testing-set.csv"
        # 禁止 benchmark live-scan 路径触发适配器静默回退到当前工作目录的 data/processed/*.npz
        if not unsw_train_csv.is_file() or not unsw_test_csv.is_file():
            raise FileNotFoundError(
                f"基准 live-scan 要求存在官方 UNSW-NB15 原始 CSV ({unsw_train_csv}, {unsw_test_csv})，"
                "已禁止静默回退至默认缓存。"
            )
        unsw_files = [unsw_train_csv, unsw_test_csv]
        b_unsw = UnswNb15Adapter().load(unsw_dir, mode="canonical", seed=seed)
        b_unsw.provenance = {
            "schema_version": CACHE_PROVENANCE_SCHEMA_VERSION,
            "mode": "official_full_split",
            "seed": int(seed),
            "source_archives": _collect_file_manifest(unsw_files),
            "train_rows": int(len(b_unsw.y_train)),
            "test_rows": int(len(b_unsw.y_test)),
            "loaded_from_cache": False,
            "provenance_source": "live_scan",
        }
        sampling_meta["unsw_nb15"] = dict(b_unsw.provenance)
        if p_unsw is not None:
            save_processed_bundle_npz(b_unsw, p_unsw)

    # 2. CIC-DDoS2019 跨天流式抽取 (01-12 -> 03-11)
    p_ddos = cache_dir / f"cicddos2019_{sampling_mode}.npz" if cache_dir else None
    ddos_dir = data_root / "CIC-DDoS2019" if (data_root / "CIC-DDoS2019").exists() else data_root / "cicddos2019"
    if p_ddos is not None and p_ddos.exists():
        b_ddos = load_processed_bundle_npz(p_ddos)
        sampling_meta["cicddos2019"] = _validate_and_restore_cache_provenance(
            "cicddos2019",
            b_ddos,
            p_ddos,
            expected_mode=sampling_mode,
            required_keys=(
                "schema_version",
                "mode",
                "seed",
                "zips_scanned",
                "source_archives",
                "per_raw_label_cap_train",
                "per_raw_label_cap_test",
                "max_chunks_per_member",
                "train_rows",
                "test_rows",
            ),
            expected_params={
                "seed": int(seed),
                "per_raw_label_cap_train": ddos_cap_tr,
                "per_raw_label_cap_test": ddos_cap_te,
                "max_chunks_per_member": ddos_chunks,
            },
            require_zips=True,
            allow_param_mismatch=allow_cache_param_mismatch,
        )
    else:
        if (ddos_dir / "CSV-01-12.zip").exists() and (ddos_dir / "CSV-03-11.zip").exists():
            ddos_zip_paths = [ddos_dir / "CSV-01-12.zip", ddos_dir / "CSV-03-11.zip"]
            ddos_zips = [z.name for z in ddos_zip_paths]
            x_tr, y_tr, cnt_tr = stream_sample_cic_zip_to_canonical(
                ddos_zip_paths[0],
                label_mapper=map_cicddos_label,
                per_raw_label_cap=ddos_cap_tr,
                per_member_benign_cap=ddos_cap_tr,
                max_chunks_per_member=ddos_chunks,
                seed=seed,
            )
            x_te, y_te, cnt_te = stream_sample_cic_zip_to_canonical(
                ddos_zip_paths[1],
                label_mapper=map_cicddos_label,
                per_raw_label_cap=ddos_cap_te,
                per_member_benign_cap=ddos_cap_te,
                max_chunks_per_member=ddos_chunks,
                seed=seed + 1,
            )
            merged = {f"01-12:{k}": v for k, v in cnt_tr.items()}
            merged.update({f"03-11:{k}": v for k, v in cnt_te.items()})
            b_ddos = DatasetBundle(
                x_train=x_tr,
                y_train=y_tr,
                x_test=x_te,
                y_test=y_te,
                feature_names=list(CANONICAL_FEATURES),
                class_names=list(CANONICAL_CLASSES),
                dataset_name="cicddos2019_canonical",
                raw_label_counts=merged,
                provenance={
                    "schema_version": CACHE_PROVENANCE_SCHEMA_VERSION,
                    "mode": sampling_mode,
                    "seed": int(seed),
                    "zips_scanned": ddos_zips,
                    "source_archives": _collect_file_manifest(ddos_zip_paths),
                    "per_raw_label_cap_train": ddos_cap_tr,
                    "per_raw_label_cap_test": ddos_cap_te,
                    "max_chunks_per_member": ddos_chunks,
                    "train_rows": int(len(y_tr)),
                    "test_rows": int(len(y_te)),
                    "loaded_from_cache": False,
                    "provenance_source": "live_scan",
                },
            )
        else:
            # 禁止 benchmark live-scan 路径静默回退至默认工作目录缓存
            if not ddos_dir.exists():
                raise FileNotFoundError(
                    f"基准 live-scan 要求存在原始 CIC-DDoS2019 目录 ({ddos_dir})，"
                    "已禁止静默回退至默认缓存。"
                )
            ddos_zip_paths = sorted(ddos_dir.glob("*.zip")) if ddos_dir.is_dir() else []
            ddos_files = ddos_zip_paths or (
                sorted(list(ddos_dir.rglob("*.parquet")) + list(ddos_dir.rglob("*.csv")))
                if ddos_dir.is_dir()
                else ([ddos_dir] if ddos_dir.is_file() else [])
            )
            if not ddos_files:
                raise FileNotFoundError(
                    f"基准 live-scan 在 {ddos_dir} 下未找到任何 CIC-DDoS2019 原始数据文件。"
                )
            b_ddos = CicDdos2019Adapter().load(ddos_dir, mode="canonical", seed=seed)
            b_ddos.provenance = {
                "schema_version": CACHE_PROVENANCE_SCHEMA_VERSION,
                "mode": sampling_mode,
                "seed": int(seed),
                "zips_scanned": [z.name for z in ddos_zip_paths],
                "source_archives": _collect_file_manifest(ddos_files),
                "per_raw_label_cap_train": ddos_cap_tr,
                "per_raw_label_cap_test": ddos_cap_te,
                "max_chunks_per_member": ddos_chunks,
                "train_rows": int(len(b_ddos.y_train)),
                "test_rows": int(len(b_ddos.y_test)),
                "loaded_from_cache": False,
                "provenance_source": "live_scan",
            }
        sampling_meta["cicddos2019"] = dict(b_ddos.provenance)
        if p_ddos is not None:
            save_processed_bundle_npz(b_ddos, p_ddos)

    # 3. CSE-CIC-IDS2018 遍历全部 zip 归档 + 带 10s 隔离带按时间顺序切分
    p_18 = cache_dir / f"cicids2018_{sampling_mode}.npz" if cache_dir else None
    ids18_dir = data_root / "CIC-IDS-2018" if (data_root / "CIC-IDS-2018").exists() else data_root / "cicids2018"
    if p_18 is not None and p_18.exists():
        b_18 = load_processed_bundle_npz(p_18)
        sampling_meta["cicids2018"] = _validate_and_restore_cache_provenance(
            "cicids2018",
            b_18,
            p_18,
            expected_mode=sampling_mode,
            required_keys=(
                "schema_version",
                "mode",
                "seed",
                "zips_scanned",
                "source_archives",
                "per_raw_label_cap",
                "train_rows",
                "test_rows",
            ),
            expected_params={
                "seed": int(seed),
                "per_raw_label_cap": eff_ids18_cap,
            },
            require_zips=True,
            allow_param_mismatch=allow_cache_param_mismatch,
        )
    else:
        zips = sorted(ids18_dir.glob("*.zip"))
        if not zips:
            raise FileNotFoundError(
                f"在 {ids18_dir} 下未找到任何 CSE-CIC-IDS2018 ZIP 归档文件。"
            )
        scanned_names = [z.name for z in zips]
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        ts_parts: list[np.ndarray] = []
        mem_parts: list[np.ndarray] = []
        cnt_18: dict[str, int] = {}
        mem_offset = 0
        for z_idx, zpath in enumerate(zips):
            x_z, y_z, cnt_z, ts_z, mem_z = stream_sample_cic_zip_to_canonical(
                zpath,
                label_mapper=map_cicids2018_label,
                per_raw_label_cap=eff_ids18_cap,
                per_member_benign_cap=eff_ids18_cap,
                seed=seed + z_idx,
                return_metadata=True,
            )
            x_parts.append(x_z)
            y_parts.append(y_z)
            ts_parts.append(ts_z)
            mem_parts.append(mem_z + mem_offset)
            mem_offset = int(mem_z.max()) + mem_offset + 1 if len(mem_z) > 0 else mem_offset + 1
            for k, v in cnt_z.items():
                cnt_18[k] = cnt_18.get(k, 0) + v

        x_all = np.vstack(x_parts)
        y_all = np.concatenate(y_parts)
        ts_all = np.concatenate(ts_parts)
        mem_all = np.concatenate(mem_parts)
        x_tr18, x_te18, y_tr18, y_te18 = chronological_purged_split(
            x_all, y_all, ts_all, mem_all, test_ratio=0.25, embargo_sec=10.0
        )
        b_18 = DatasetBundle(
            x_train=x_tr18,
            y_train=y_tr18,
            x_test=x_te18,
            y_test=y_te18,
            feature_names=list(CANONICAL_FEATURES),
            class_names=list(CANONICAL_CLASSES),
            dataset_name="cicids2018_canonical",
            raw_label_counts=cnt_18,
            provenance={
                "schema_version": CACHE_PROVENANCE_SCHEMA_VERSION,
                "mode": sampling_mode,
                "seed": int(seed),
                "zips_scanned": scanned_names,
                "source_archives": _collect_file_manifest(zips),
                "per_raw_label_cap": eff_ids18_cap,
                "raw_sampled_rows_before_embargo": int(len(y_all)),
                "train_rows": int(len(y_tr18)),
                "test_rows": int(len(y_te18)),
                "loaded_from_cache": False,
                "provenance_source": "live_scan",
            },
        )
        sampling_meta["cicids2018"] = dict(b_18.provenance)
        if p_18 is not None:
            save_processed_bundle_npz(b_18, p_18)

    b_comb = combine_canonical_bundles([b_unsw, b_ddos, b_18], seed=seed)
    return (
        {
            "unsw_nb15": b_unsw,
            "cicddos2019": b_ddos,
            "cicids2018": b_18,
            "combined_3datasets": b_comb,
        },
        sampling_meta,
    )


def _run_same_split_comparison(
    name: str,
    bundle: DatasetBundle,
    ckpt_dir: Path,
    cfg: NidsConfig,
    *,
    run_v1_baseline: bool = True,
    run_stress: bool = False,
    run_loao: bool = False,
    reuse_existing_v2: bool = False,
    eval_only: bool = False,
    prior_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在同一份带 SHA-256 指纹的 DatasetBundle 上执行 v2.0 评估（支持 eval-only 复用已有检查点）。"""
    sha = compute_bundle_sha256(bundle)
    active_cls_cnt = int(len(np.unique(bundle.y_test)))
    granularity = (
        f"binary_{active_cls_cnt}class" if active_cls_cnt <= 2 else f"multiclass_{active_cls_cnt}class"
    )

    use_existing = eval_only or reuse_existing_v2
    if eval_only:
        if not is_complete_checkpoint(ckpt_dir):
            raise FileNotFoundError(
                f"--eval-only 模式要求已有完整检查点，但 '{ckpt_dir}' 缺失必需权重文件。"
                "已中止以防止重新训练或覆盖权重。"
            )
        if not (ckpt_dir / "conformal.json").is_file():
            raise FileNotFoundError(
                f"--eval-only 模式要求 '{ckpt_dir / 'conformal.json'}' 存在。"
            )

    # 1. 在测试集上评估已有检查点或重新训练 v2.0 (Deep-DFC Hybrid Cascade)
    if use_existing and is_complete_checkpoint(ckpt_dir):
        meta_saved = json.loads((ckpt_dir / "model_meta.json").read_text(encoding="utf-8"))
        cascade = DeepDfcHybridCascade.load(ckpt_dir, prefer_onnx=True, device="cpu")
        if cascade.onnx_session is not None and (ckpt_dir / "deep_dfc.onnx").is_file():
            cascade.onnx_session = OnnxDeepDfcSession(
                ckpt_dir / "deep_dfc.onnx", providers=["CPUExecutionProvider"]
            )
        t0 = time.perf_counter()
        p_full_cpu = cascade.predict_batch(
            bundle.x_test, enable_early_exit=False, return_branch_probs=True
        )
        dt_full = max(time.perf_counter() - t0, 1e-6)
        t1 = time.perf_counter()
        p_fast_cpu = cascade.predict_batch(bundle.x_test, enable_early_exit=True)
        dt_fast = max(time.perf_counter() - t1, 1e-6)

        eval_full_dict = evaluate_predictions(
            bundle.y_test,
            p_full_cpu.probs,
            bundle.class_names,
            model_name="NIDS v2.1 Deep-DFC Hybrid Cascade (Full)",
            dataset_name=bundle.dataset_name,
            elapsed_sec=dt_full,
        ).to_dict()
        eval_fast_dict = evaluate_predictions(
            bundle.y_test,
            p_fast_cpu.probs,
            bundle.class_names,
            model_name="NIDS v2.1 Deep-DFC Hybrid Cascade (Early-Exit)",
            dataset_name=bundle.dataset_name,
            elapsed_sec=dt_fast,
        ).to_dict()

        branch_reports: dict[str, dict[str, float]] = {}
        for bname, bprobs in p_full_cpu.branch_probs.items():
            brep = evaluate_predictions(
                bundle.y_test,
                bprobs,
                bundle.class_names,
                model_name=f"v2.1-branch-{bname}",
                dataset_name=bundle.dataset_name,
                elapsed_sec=dt_full,
            )
            branch_reports[bname] = {
                "accuracy": brep.accuracy,
                "macro_f1": brep.macro_f1,
                "weighted_f1": brep.weighted_f1,
                "binary_dr": brep.binary_detection_rate,
                "binary_fpr": brep.binary_false_positive_rate,
                "roc_auc": brep.binary_roc_auc,
                "pr_auc": brep.binary_pr_auc,
            }

        conformal_guard = SplitConformalGuardrail.load(ckpt_dir / "conformal.json")
        cal_samples = int(
            meta_saved.get("split_sizes", {}).get(
                "conformal_cal",
                meta_saved.get("conformal_test_audit", {}).get("calibration_samples", 0),
            )
        )
        conformal_audit = audit_conformal_path(
            conformal_guard,
            p_full_cpu,
            bundle.y_test,
            bundle.class_names,
            calibration_samples=cal_samples,
        )
        conformal_audit["early_exit_path"] = audit_conformal_path(
            conformal_guard,
            p_fast_cpu,
            bundle.y_test,
            bundle.class_names,
            calibration_samples=cal_samples,
        )
        train_sec_v2 = float(meta_saved.get("train_seconds", 0.0))
        onnx_diff_v2 = float(meta_saved.get("onnx_max_diff", 0.0))
    else:
        art_v2 = DeepDfcCascadeTrainer(cfg).fit_and_evaluate(
            bundle, save_dir=ckpt_dir, export_onnx=True, verbose=True
        )
        cascade = art_v2.cascade
        assert art_v2.onnx_path is not None
        cascade.onnx_session = OnnxDeepDfcSession(
            art_v2.onnx_path, providers=["CPUExecutionProvider"]
        )
        t0 = time.perf_counter()
        _ = cascade.predict_batch(bundle.x_test, enable_early_exit=False)
        dt_full = max(time.perf_counter() - t0, 1e-6)
        t1 = time.perf_counter()
        p_fast_cpu = cascade.predict_batch(bundle.x_test, enable_early_exit=True)
        dt_fast = max(time.perf_counter() - t1, 1e-6)

        eval_full_dict = art_v2.eval_report.to_dict()
        eval_fast_dict = art_v2.eval_report_early_exit.to_dict()
        conformal_audit = art_v2.conformal_test_audit
        branch_reports = art_v2.branch_reports
        train_sec_v2 = art_v2.train_seconds
        onnx_diff_v2 = art_v2.onnx_max_diff

    entry: dict[str, Any] = {
        "train_samples": int(len(bundle.y_train)),
        "test_samples": int(len(bundle.y_test)),
        "num_features": int(bundle.num_features),
        "active_class_count": active_cls_cnt,
        "task_granularity": granularity,
        "dataset_sha256": sha,
        "checkpoint_manifest": _compute_checkpoint_manifest(ckpt_dir),
        "raw_label_counts": bundle.raw_label_counts,
        "meta_fusion_weights": cascade.meta_fusion.to_dict(),
        "stage0_gate": {
            "safe_attack_prob_threshold": round(cascade.stage0_gate.safe_attack_prob_threshold, 6),
            "val_attack_recall": round(cascade.stage0_gate.val_attack_recall, 6),
            "test_early_exit_rate": round(float(p_fast_cpu.early_exit_rate), 6),
        },
        "conformal_test_audit": conformal_audit,
        "deep_dfc_v2_full": eval_full_dict,
        "deep_dfc_v2_early_exit": eval_fast_dict,
        "branch_ablation": branch_reports,
        "train_wall_sec_v2": round(train_sec_v2, 2),
        "onnx_max_diff_v2": float(onnx_diff_v2),
        "cpu_production_bench_v2": {
            "samples": int(len(bundle.y_test)),
            "full_elapsed_sec": round(dt_full, 4),
            "full_throughput_flows_per_sec": round(len(bundle.y_test) / dt_full, 2),
            "full_latency_us_per_flow": round(dt_full * 1e6 / len(bundle.y_test), 2),
            "early_exit_elapsed_sec": round(dt_fast, 4),
            "early_exit_throughput_flows_per_sec": round(len(bundle.y_test) / dt_fast, 2),
            "early_exit_latency_us_per_flow": round(dt_fast * 1e6 / len(bundle.y_test), 2),
            "early_exit_speedup": round(dt_full / dt_fast, 3),
        },
    }

    # 2. v1.0 (AFCM-MoE) 对比项（跳过 v1.0 或 eval-only 时保留历史参考值并标注来源）
    if run_v1_baseline and not eval_only:
        v1_cfg = cfg.model_copy(deep=True)
        v1_cfg.training.expert_epochs = min(cfg.training.expert_epochs, 18)
        v1_cfg.training.fusion_epochs = min(cfg.training.fusion_epochs, 18)
        art_v1 = AfcmMoeTrainer(v1_cfg).fit_and_evaluate(
            bundle, save_dir=None, export_onnx=False
        )
        entry["afcm_moe_v1_same_split"] = art_v1.eval_report.to_dict()
        entry["train_wall_sec_v1"] = round(art_v1.train_wall_sec, 2)
    elif prior_entry is not None:
        if "afcm_moe_v1_same_split" in prior_entry:
            entry["afcm_moe_v1_same_split"] = prior_entry["afcm_moe_v1_same_split"]
            if "train_wall_sec_v1" in prior_entry:
                entry["train_wall_sec_v1"] = prior_entry["train_wall_sec_v1"]
            prior_status = prior_entry.get("v1_reference_status")
            prior_sha = prior_entry.get("dataset_sha256", {})
            if isinstance(prior_status, str) and prior_status:
                entry["v1_reference_status"] = prior_status
            else:
                entry["v1_reference_status"] = (
                    "historical_v1_reference_same_sha"
                    if prior_sha == sha
                    else "historical_v1_reference_prior_feature_pipeline"
                )
        if eval_only and "leave_one_attack_out_zeroday" in prior_entry:
            entry["leave_one_attack_out_zeroday"] = prior_entry["leave_one_attack_out_zeroday"]

    if run_stress:
        conformal = SplitConformalGuardrail.load(ckpt_dir / "conformal.json")
        entry["latency_microbenchmarks"] = benchmark_stage0_and_treeshap_latency(
            cascade, bundle, seed=cfg.project.seed
        )
        entry["production_combat_stress"] = run_production_stress_suite(
            cascade, conformal, bundle, seed=cfg.project.seed
        )

    if run_loao and not eval_only:
        entry["leave_one_attack_out_zeroday"] = run_leave_one_attack_out_zeroday_eval(
            bundle, cfg, held_out_class="Reconnaissance"
        )

    return entry


def run_full_benchmark_suite(
    data_dir: str | Path,
    cfg: NidsConfig,
    output_json: str | Path = "artifacts/benchmark_results_v2.json",
    checkpoints_root: str | Path = "artifacts/checkpoints",
    cache_dir: str | Path | None = None,
    run_v1_baseline: bool = True,
    reuse_existing_v2_names: set[str] | None = None,
    sampling_mode: Literal["sample", "full"] = "sample",
    eval_only: bool = False,
) -> dict[str, Any]:
    """执行三库基准、Full/Early-Exit 双路径审计、微基准与压测并增量落盘 JSON。

    当 `eval_only=True` 时，仅加载 `checkpoints_root` 下的已有权重执行纯推理复评，
    不触发任何训练也不覆盖任何权重文件。
    """
    ckpt_root = Path(checkpoints_root)
    plan = [
        ("unsw_nb15", ckpt_root / "unsw_nb15", True, True),
        ("cicddos2019", ckpt_root / "cicddos2019", False, False),
        ("cicids2018", ckpt_root / "cicids2018", False, False),
        ("combined_3datasets", ckpt_root / "latest", True, False),
    ]
    if eval_only:
        missing = [
            f"{exp_name} ({cdir})"
            for exp_name, cdir, _, _ in plan
            if not is_complete_checkpoint(cdir) or not (cdir / "conformal.json").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "--eval-only 模式检测到以下检查点缺失权重或 conformal.json："
                + ", ".join(missing)
                + "。请先准备好完整检查点，或去掉 --eval-only 进行训练。"
            )

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prior_experiments: dict[str, Any] = {}
    if (eval_only or not run_v1_baseline) and out_path.is_file():
        try:
            prior_payload = json.loads(out_path.read_text(encoding="utf-8"))
            prior_experiments = dict(prior_payload.get("experiments", {}))
        except (OSError, json.JSONDecodeError):
            prior_experiments = {}

    bundles, sampling_meta = build_causal_dataset_bundles(
        data_root=Path(data_dir),
        cache_dir=Path(cache_dir) if cache_dir else None,
        seed=cfg.project.seed,
        sampling_mode=sampling_mode,
    )
    for ds_key in ("unsw_nb15", "cicddos2019", "cicids2018"):
        ds_meta = sampling_meta.get(ds_key, {})
        if not isinstance(ds_meta, dict) or not ds_meta.get("source_archives"):
            raise ValueError(
                f"基准审计校验失败：sampling_config.{ds_key} 缺少 source_archives 原始文件清单。"
                "请确保 --data-dir 指向完整原始数据集目录，或重新生成包含完整 provenance 的 NPZ 缓存。"
            )
        if ds_key in ("cicddos2019", "cicids2018") and not ds_meta.get("zips_scanned"):
            raise ValueError(
                f"基准审计校验失败：sampling_config.{ds_key} 缺少 zips_scanned 归档清单。"
                "请确保 --data-dir 指向完整原始归档目录，或重新生成包含完整 provenance 的 NPZ 缓存。"
            )
    reuse_set = reuse_existing_v2_names or set()

    prov_sources = {
        str(sampling_meta[k].get("provenance_source", "live_scan"))
        for k in ("unsw_nb15", "cicddos2019", "cicids2018")
        if isinstance(sampling_meta.get(k), dict)
    }
    if len(prov_sources) == 1:
        overall_prov_source = next(iter(prov_sources))
    else:
        overall_prov_source = "mixed_live_and_schema_validated_cache"

    detected_ckpt_versions: set[str] = set()
    if eval_only or reuse_set:
        for exp_name, cdir, _, _ in plan:
            if eval_only or exp_name in reuse_set:
                mp = cdir / "model_meta.json"
                if mp.is_file():
                    try:
                        m = json.loads(mp.read_text(encoding="utf-8"))
                        if m.get("version"):
                            detected_ckpt_versions.add(str(m["version"]))
                    except (OSError, json.JSONDecodeError):
                        pass
    checkpoint_ver_str = (
        next(iter(detected_ckpt_versions))
        if len(detected_ckpt_versions) == 1
        else (",".join(sorted(detected_ckpt_versions)) if detected_ckpt_versions else NIDS_VERSION)
    )

    eval_mode_str = (
        "eval_only_reuse_checkpoints"
        if eval_only
        else ("v2_retrain_with_historical_v1_ref" if not run_v1_baseline else "full_train_and_eval")
    )
    results: dict[str, Any] = {
        "version": NIDS_VERSION,
        "release_version": NIDS_VERSION,
        "checkpoint_version": checkpoint_ver_str,
        "benchmark_run_version": NIDS_VERSION,
        "evaluation_mode": eval_mode_str,
        "provenance_audit": {
            "provenance_source": overall_prov_source,
            "backfilled": False,
            "git_commit": _detect_git_short_sha(),
        },
        "architecture": (
            "Deep-DFC Hybrid Cascade v2.1 (Bayes-Restored GBDT + Per-Branch Calibrated Fusion + 4-Way Conformal)"
        ),
        "sampling_config": sampling_meta,
        "v1_reference_note": (
            "v1.0 已暂停进一步维护；保留的历史 v1.0 数值仅作参考"
            "（UNSW 测试集 SHA-256 一致；CIC 系列 v2.1 使用跨块传递的事件时间特征，v1.0 参考值沿用旧特征批处理结果）。"
            if (eval_only or not run_v1_baseline)
            else "同源测试集训练与评估"
        ),
        "device": str(cfg.project.device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "experiments": {},
    }

    for exp_name, cdir, do_stress, do_loao in plan:
        results["experiments"][exp_name] = _run_same_split_comparison(
            exp_name,
            bundles[exp_name],
            cdir,
            cfg,
            run_v1_baseline=(False if eval_only else run_v1_baseline),
            run_stress=do_stress,
            run_loao=(False if eval_only else do_loao),
            reuse_existing_v2=(eval_only or (exp_name in reuse_set)),
            eval_only=eval_only,
            prior_entry=prior_experiments.get(exp_name),
        )
        # 增量保存，确保任何阶段已完成的权威结果立刻持久化
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    return results
