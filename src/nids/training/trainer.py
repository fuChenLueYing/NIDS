"""Modern NIDS 2.0 三阶段 GPU 混合精度训练引擎 + 旧版 AFCM-ANN 基线训练器。

训练流程：
  Stage I   : 在标准化训练集上拟合 AFCM++ 核模糊聚类（支持 GPU 与 C++20 双引擎），生成软隶属度矩阵 U 与核距离 D_K；
  Stage II  : 为每个模糊簇训练独立 `SEResTabularExpert`（采用软模糊加权 Focal Loss + AdamW + 余弦退火 + AMP 混合精度）；
  Stage III : 冻结或协同微调专家特征，训练 `FuzzyGatedMetaFusion` 动态模糊门控元融合网络，并校准 OOD 零日异常阈值；
  Export    : 持久化 Preprocessor JSON、AFCM++ JSON、PyTorch Checkpoint 并导出端到端单图 ONNX。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rich.console import Console
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from nids.config import NidsConfig
from nids.datasets.base import DatasetBundle
from nids.features.preprocessor import FlowFeaturePreprocessor
from nids.features.schema import CANONICAL_FEATURE_DIM, LEGACY_11_FEATURE_INDICES
from nids.models.afcm import AfcmClusterer
from nids.models.afcm_moe import AfcmMoeModel, LegacyShallowAnn, OodCalibration
from nids.models.losses import WeightedFocalLoss, compute_class_weights
from nids.models.onnx_export import export_model_to_onnx
from nids.training.evaluator import EvaluationReport, evaluate_predictions

console = Console()


def resolve_device(device_pref: str = "auto") -> torch.device:
    """自动解析最优计算设备（优先 NVIDIA CUDA GPU）。"""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def set_global_seed(seed: int) -> None:
    """固定 NumPy 与 PyTorch 随机种子以保证实验严格可复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainingArtifacts:
    """一次完整训练产出的全部工件与评估报告。"""

    model: AfcmMoeModel
    preprocessor: FlowFeaturePreprocessor
    afcm: AfcmClusterer
    ood_calibration: OodCalibration
    eval_report: EvaluationReport
    checkpoint_dir: Path | None = None
    onnx_path: Path | None = None
    onnx_max_diff: float = 0.0
    train_wall_sec: float = 0.0


class AfcmMoeTrainer:
    """三阶段 AFCM-MoE 现代化 GPU 混合精度训练管线。"""

    def __init__(self, config: NidsConfig) -> None:
        self.config = config
        self.device = resolve_device(config.project.device)
        self.use_amp = bool(config.training.use_amp and self.device.type == "cuda")

    def _make_loader(
        self,
        *tensors: np.ndarray,
        batch_size: int,
        shuffle: bool,
    ) -> DataLoader:
        ds = TensorDataset(*[torch.from_numpy(t) for t in tensors])
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    @torch.no_grad()
    def _predict_probs(self, model: AfcmMoeModel, x: np.ndarray, batch_size: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        probs_list: list[np.ndarray] = []
        dk_list: list[np.ndarray] = []
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start : start + batch_size]).to(self.device, dtype=torch.float32)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                _, probs, _, min_dk = model(xb)
            probs_list.append(probs.float().cpu().numpy())
            dk_list.append(min_dk.float().cpu().numpy())
        return np.vstack(probs_list), np.concatenate(dk_list)

    def _train_single_expert(
        self,
        expert: nn.Module,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        sample_w_tr: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        criterion: WeightedFocalLoss,
        cluster_idx: int,
    ) -> float:
        cfg = self.config.training
        expert.to(self.device)
        optimizer = torch.optim.AdamW(
            expert.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg.expert_epochs, 1), eta_min=cfg.learning_rate * 0.05
        )
        scaler = torch.amp.GradScaler(enabled=self.use_amp)

        use_gpu_resident = (
            self.device.type == "cuda"
            and (x_tr.nbytes + x_val.nbytes) < 500 * 1024 * 1024
        )
        if use_gpu_resident:
            x_tr_g = torch.from_numpy(x_tr.astype(np.float32, copy=False)).to(self.device)
            y_tr_g = torch.from_numpy(y_tr.astype(np.int64, copy=False)).to(self.device)
            w_tr_g = torch.from_numpy(sample_w_tr.astype(np.float32, copy=False)).to(self.device)
            x_va_g = torch.from_numpy(x_val.astype(np.float32, copy=False)).to(self.device)
            n_tr_g = x_tr_g.size(0)
            n_va_g = x_va_g.size(0)
        else:
            train_loader = self._make_loader(
                x_tr.astype(np.float32),
                y_tr.astype(np.int64),
                sample_w_tr.astype(np.float32),
                batch_size=cfg.batch_size,
                shuffle=True,
            )

        best_f1 = -1.0
        best_state = copy.deepcopy(expert.state_dict())
        patience_left = cfg.early_stopping_patience

        for _epoch in range(cfg.expert_epochs):
            expert.train()
            if use_gpu_resident:
                perm = torch.randperm(n_tr_g, device=self.device)
                for start in range(0, n_tr_g, cfg.batch_size):
                    idx_b = perm[start : start + cfg.batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                        logits = expert(x_tr_g[idx_b])
                        loss = criterion(logits, y_tr_g[idx_b], sample_weights=w_tr_g[idx_b])
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(expert.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
            else:
                for xb, yb, wb in train_loader:
                    xb = xb.to(self.device, non_blocking=True)
                    yb = yb.to(self.device, non_blocking=True)
                    wb = wb.to(self.device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                        logits = expert(xb)
                        loss = criterion(logits, yb, sample_weights=wb)

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(expert.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()

            scheduler.step()

            # 在验证集上按 Macro-F1 进行早停选择
            expert.eval()
            val_preds: list[np.ndarray] = []
            with torch.no_grad():
                if use_gpu_resident:
                    for start in range(0, n_va_g, 4096):
                        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                            val_preds.append(
                                torch.argmax(expert(x_va_g[start : start + 4096]), dim=-1).cpu().numpy()
                            )
                else:
                    for start in range(0, len(x_val), 2048):
                        xv = torch.from_numpy(x_val[start : start + 2048]).to(self.device, dtype=torch.float32)
                        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                            val_preds.append(torch.argmax(expert(xv), dim=-1).cpu().numpy())
            y_val_pred = np.concatenate(val_preds)
            val_f1 = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))

            if val_f1 > best_f1 + 1e-4:
                best_f1 = val_f1
                best_state = copy.deepcopy(expert.state_dict())
                patience_left = cfg.early_stopping_patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        expert.load_state_dict(best_state)
        console.print(f"  [dim]Stage II Expert #{cluster_idx} best val Macro-F1 = {best_f1:.4f}[/dim]")
        return best_f1

    def _train_fusion_stage(
        self,
        model: AfcmMoeModel,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        criterion: WeightedFocalLoss,
    ) -> float:
        cfg = self.config.training
        model.to(self.device)

        # 预先批量缓存冻结专家的 logits 与 AFCM 隶属度，使 Stage III 元融合训练提速 6~10 倍！
        @torch.no_grad()
        def _cache_stage2_outputs(x_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            model.eval()
            ex_list, u_list, dk_list = [], [], []
            for start in range(0, len(x_arr), 2048):
                xb = torch.from_numpy(x_arr[start : start + 2048]).to(self.device, dtype=torch.float32)
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    u_b, dk_b = model.afcm(xb)
                    ex_b = model.forward_experts(xb)
                ex_list.append(ex_b.float().cpu().numpy())
                u_list.append(u_b.float().cpu().numpy())
                dk_list.append(dk_b.float().cpu().numpy())
            return np.vstack(ex_list), np.vstack(u_list), np.vstack(dk_list)

        ex_tr, u_tr, dk_tr = _cache_stage2_outputs(x_tr)
        ex_val, u_val, dk_val = _cache_stage2_outputs(x_val)

        optimizer = torch.optim.AdamW(
            model.fusion.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg.fusion_epochs, 1), eta_min=cfg.learning_rate * 0.05
        )
        scaler = torch.amp.GradScaler(enabled=self.use_amp)

        loader = self._make_loader(
            x_tr.astype(np.float32),
            ex_tr.astype(np.float32),
            u_tr.astype(np.float32),
            dk_tr.astype(np.float32),
            y_tr.astype(np.int64),
            batch_size=cfg.batch_size,
            shuffle=True,
        )

        best_f1 = -1.0
        best_state = copy.deepcopy(model.fusion.state_dict())
        patience_left = cfg.early_stopping_patience

        for _epoch in range(cfg.fusion_epochs):
            model.fusion.train()
            for xb, exb, ub, dkb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                exb = exb.to(self.device, non_blocking=True)
                ub = ub.to(self.device, non_blocking=True)
                dkb = dkb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                    logits = model.fusion(xb, exb, ub, dkb)
                    loss = criterion(logits, yb)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.fusion.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()

            model.fusion.eval()
            val_preds: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(x_val), 2048):
                    xv = torch.from_numpy(x_val[start : start + 2048]).to(self.device, dtype=torch.float32)
                    exv = torch.from_numpy(ex_val[start : start + 2048]).to(self.device, dtype=torch.float32)
                    uv = torch.from_numpy(u_val[start : start + 2048]).to(self.device, dtype=torch.float32)
                    dkv = torch.from_numpy(dk_val[start : start + 2048]).to(self.device, dtype=torch.float32)
                    with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                        val_preds.append(torch.argmax(model.fusion(xv, exv, uv, dkv), dim=-1).cpu().numpy())
            y_val_pred = np.concatenate(val_preds)
            val_f1 = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))

            if val_f1 > best_f1 + 1e-4:
                best_f1 = val_f1
                best_state = copy.deepcopy(model.fusion.state_dict())
                patience_left = cfg.early_stopping_patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        model.fusion.load_state_dict(best_state)
        console.print(f"[green]✓ Stage III Fuzzy-Gated Meta-Fusion best val Macro-F1 = {best_f1:.4f}[/green]")
        return best_f1

    def _calibrate_ood(
        self,
        model: AfcmMoeModel,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> OodCalibration:
        """在验证集正常流量上校准零日/未知攻击 (OOD) 异常阈值。"""
        probs, min_dk = self._predict_probs(model, x_val)
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)

        benign_mask = y_val == 0
        ref_dk = min_dk[benign_mask] if np.sum(benign_mask) >= 20 else min_dk
        ref_ent = entropy[benign_mask] if np.sum(benign_mask) >= 20 else entropy

        cal = OodCalibration(
            dist_mean=float(np.mean(ref_dk)),
            dist_std=float(np.std(ref_dk) + 1e-6),
            entropy_mean=float(np.mean(ref_ent)),
            entropy_std=float(np.std(ref_ent) + 1e-6),
            dist_weight=self.config.ood.kernel_distance_weight,
            entropy_weight=self.config.ood.entropy_weight,
        )
        benign_scores = cal.score(ref_dk, ref_ent)
        cal.threshold = float(np.percentile(benign_scores, self.config.ood.percentile_threshold))
        return cal

    def fit_and_evaluate(
        self,
        bundle: DatasetBundle,
        save_dir: str | Path | None = None,
        export_onnx: bool = True,
    ) -> TrainingArtifacts:
        """执行完整三阶段训练、验证、测试评测与 ONNX 生产导出。"""
        t_start = time.perf_counter()
        set_global_seed(self.config.project.seed)

        console.print(
            f"[bold cyan]=== 启动 Modern NIDS 2.0 AFCM-MoE 训练 ({bundle.dataset_name}) | "
            f"Device: {self.device} | AMP: {self.use_amp} ===[/bold cyan]"
        )

        # 1. 仅在训练集拟合预处理器（彻底杜绝数据泄漏）
        preprocessor = FlowFeaturePreprocessor(
            feature_names=bundle.feature_names,
            scaler_type=self.config.features.scaler,
            log1p_skew_threshold=self.config.features.log1p_skew_threshold,
            clip_quantile_low=self.config.features.clip_quantile_low,
            clip_quantile_high=self.config.features.clip_quantile_high,
        )
        x_train_all = preprocessor.fit_transform(bundle.x_train)
        x_test = preprocessor.transform(bundle.x_test)

        # 分层切分训练/验证集
        uniq, cnts = np.unique(bundle.y_train, return_counts=True)
        strat = bundle.y_train if np.all(cnts >= 2) and len(uniq) > 1 else None
        x_tr, x_val, y_tr, y_val = train_test_split(
            x_train_all,
            bundle.y_train,
            test_size=self.config.training.val_split,
            random_state=self.config.project.seed,
            stratify=strat,
        )

        # 2. Stage I: AFCM++ 核模糊聚类（仅输入特征 X，修复旧版把标签当第 12 维的严重泄漏！）
        console.print(
            f"[cyan][Stage I][/cyan] 拟合 AFCM++ (C={self.config.afcm.num_clusters}, "
            f"m={self.config.afcm.fuzziness}, beta={self.config.afcm.beta_strategy})..."
        )
        afcm = AfcmClusterer(
            num_clusters=self.config.afcm.num_clusters,
            fuzziness=self.config.afcm.fuzziness,
            max_iter=self.config.afcm.max_iter,
            epsilon=self.config.afcm.epsilon,
            beta_strategy=self.config.afcm.beta_strategy,
            init_method=self.config.afcm.init_method,
            seed=self.config.project.seed,
            device=self.device,
        )
        # 在 CUDA 可用时直接用 RTX GPU 极速拟合，CPU 模式下自动启用 C++20 OpenMP 加速
        use_cpp = bool(self.config.afcm.use_cpp_accelerator and self.device.type == "cpu")
        afcm.fit(x_tr, sample_size=self.config.afcm.sample_size, use_cpp=use_cpp)
        u_tr, _ = afcm.predict_membership(x_tr)
        if afcm.metrics_ is not None:
            console.print(
                f"[green]✓ Stage I AFCM++ 完成[/green]: iters={afcm.metrics_.iterations}, "
                f"beta={afcm.beta_:.5f}, PC={afcm.metrics_.partition_coefficient:.4f}, "
                f"XB={afcm.metrics_.xie_beni_index:.4f}"
            )

        # 3. 初始化完整三阶段模型与类别平衡 Focal Loss
        model = AfcmMoeModel(
            afcm_layer=afcm.to_torch_layer(),
            in_features=bundle.num_features,
            num_classes=bundle.num_classes,
            expert_hidden_dim=self.config.model.expert_hidden_dim,
            expert_num_blocks=self.config.model.expert_num_blocks,
            expert_dropout=self.config.model.expert_dropout,
            fusion_hidden_dim=self.config.model.fusion_hidden_dim,
            fusion_dropout=self.config.model.fusion_dropout,
            use_global_skip=self.config.model.use_global_skip,
        )
        class_weights = compute_class_weights(y_tr, num_classes=bundle.num_classes)
        criterion = WeightedFocalLoss(
            gamma=self.config.training.focal_gamma,
            class_weights=class_weights,
            label_smoothing=self.config.training.label_smoothing,
        ).to(self.device)

        # 4. Stage II: 为每个模糊簇训练独立 SE-ResMLP 专家
        # 采用软模糊样本加权 (0.15 + 0.85 * u_ic^1.5)，既凸显当前模糊簇专长，又保留稀缺攻击可见性
        console.print(f"[cyan][Stage II][/cyan] 训练 {afcm.num_clusters} 个模糊子空间残差注意力专家...")
        for c_idx in range(afcm.num_clusters):
            if self.config.model.use_soft_cluster_weighting:
                w_c = 0.15 + 0.85 * np.power(np.clip(u_tr[:, c_idx], 0.0, 1.0), 1.5)
            else:
                hard_mask = (np.argmax(u_tr, axis=1) == c_idx).astype(np.float32)
                w_c = np.where(hard_mask > 0, 1.0, 0.05)
            self._train_single_expert(
                expert=model.experts[c_idx],
                x_tr=x_tr,
                y_tr=y_tr,
                sample_w_tr=w_c,
                x_val=x_val,
                y_val=y_val,
                criterion=criterion,
                cluster_idx=c_idx,
            )

        # 5. Stage III: 动态模糊门控元融合网络 + OOD 零日异常校准
        console.print("[cyan][Stage III][/cyan] 训练动态模糊门控元融合分类器与零日异常阈值校准...")
        self._train_fusion_stage(model, x_tr, y_tr, x_val, y_val, criterion)
        ood_cal = self._calibrate_ood(model, x_val, y_val)

        # 6. 测试集全面评测（含真实端到端吞吐计时）
        t_inf0 = time.perf_counter()
        test_probs, _ = self._predict_probs(model, x_test)
        inf_sec = time.perf_counter() - t_inf0

        report = evaluate_predictions(
            y_true=bundle.y_test,
            probs=test_probs,
            class_names=bundle.class_names,
            model_name="Modern AFCM-MoE 2.0",
            dataset_name=bundle.dataset_name,
            elapsed_sec=inf_sec,
        )

        # 7. 持久化检查点与单图 ONNX 导出
        ckpt_dir: Path | None = None
        onnx_path: Path | None = None
        onnx_diff = 0.0
        if save_dir is not None:
            ckpt_dir = Path(save_dir)
            preprocessor.save(ckpt_dir)
            model.save_checkpoint(
                directory=ckpt_dir,
                afcm_clusterer=afcm,
                class_names=bundle.class_names,
                feature_names=bundle.feature_names,
                ood_calibration=ood_cal,
            )
            report.save_json(ckpt_dir / "eval_report.json")
            if export_onnx:
                onnx_path, onnx_diff = export_model_to_onnx(
                    model=model,
                    onnx_path=ckpt_dir / "nids_afcm_moe.onnx",
                    verify=True,
                )
                model.to(self.device)
                console.print(f"[green]✓ ONNX 单图导出成功[/green]: {onnx_path} (max_diff={onnx_diff:.2e})")

        wall_sec = time.perf_counter() - t_start
        return TrainingArtifacts(
            model=model,
            preprocessor=preprocessor,
            afcm=afcm,
            ood_calibration=ood_cal,
            eval_report=report,
            checkpoint_dir=ckpt_dir,
            onnx_path=onnx_path,
            onnx_max_diff=onnx_diff,
            train_wall_sec=wall_sec,
        )


def train_and_evaluate_legacy_baseline(
    bundle: DatasetBundle,
    device_pref: str = "auto",
    epochs: int = 35,
    seed: int = 42,
) -> EvaluationReport:
    """在完全相同的数据集划分上复现旧版论文架构（11 维特征 + 4 簇硬切分 + 14 隐元双极 Sigmoid MLP + SGD/MSE）。

    用于与 Modern NIDS 2.0 (AFCM-MoE + 52 维特征) 进行科学公平的量化对比实验。
    """
    set_global_seed(seed)
    device = resolve_device(device_pref)

    # 若数据集为 76 维规范模式，抽取对应的 11 维精简特征子集用于消融实验
    if bundle.num_features == CANONICAL_FEATURE_DIM:
        idx = list(LEGACY_11_FEATURE_INDICES)
        x_tr_raw = bundle.x_train[:, idx]
        x_te_raw = bundle.x_test[:, idx]
        feat_names = [bundle.feature_names[i] for i in idx]
    else:
        feat_cnt = min(11, bundle.num_features)
        x_tr_raw = bundle.x_train[:, :feat_cnt]
        x_te_raw = bundle.x_test[:, :feat_cnt]
        feat_names = bundle.feature_names[:feat_cnt]

    # 基础标准缩放（防止 MSE 在未经处理的 1e8 字节数上直接爆炸为 NaN，仍严格复现旧版架构与 SGD/MSE）
    prep = FlowFeaturePreprocessor(feat_names, scaler_type="standard")
    x_tr = prep.fit_transform(x_tr_raw)
    x_te = prep.transform(x_te_raw)

    num_clusters = 4
    num_classes = bundle.num_classes

    # Stage I: 经典 4 簇方差倒数 AFCM
    afcm = AfcmClusterer(
        num_clusters=num_clusters,
        fuzziness=2.0,
        max_iter=80,
        beta_strategy="variance",
        init_method="random",
        seed=seed,
        device=device,
    )
    afcm.fit(x_tr, sample_size=min(len(x_tr), 10000))
    u_tr, _ = afcm.predict_membership(x_tr)
    u_te, _ = afcm.predict_membership(x_te)

    # 旧版双极 one-hot 标签编码: {-1, +1}
    y_tr_bipolar = np.full((len(bundle.y_train), num_classes), -1.0, dtype=np.float32)
    y_tr_bipolar[np.arange(len(bundle.y_train)), bundle.y_train] = 1.0

    # Stage II: 硬划分 4 个极浅三层 ANN (11 -> 14 -> K, SGD lr=0.01, momentum=0.2, MSE)
    hard_clusters = np.argmax(u_tr, axis=1)
    stage2_models: list[LegacyShallowAnn] = []
    for c_idx in range(num_clusters):
        mask = hard_clusters == c_idx
        if np.sum(mask) < 32:
            mask = np.ones(len(x_tr), dtype=bool)
        net = LegacyShallowAnn(x_tr.shape[1], hidden_dim=14, out_dim=num_classes).to(device)
        opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.2)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr[mask]), torch.from_numpy(y_tr_bipolar[mask])),
            batch_size=256,
            shuffle=True,
        )
        net.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = F.mse_loss(net(xb), yb)
                loss.backward()
                opt.step()
        net.eval()
        stage2_models.append(net)

    @torch.no_grad()
    def _stage2_weighted(x_arr: np.ndarray, u_arr: np.ndarray) -> np.ndarray:
        outs = []
        for start in range(0, len(x_arr), 2048):
            xb = torch.from_numpy(x_arr[start : start + 2048]).to(device)
            ub = torch.from_numpy(u_arr[start : start + 2048]).to(device)
            stacked = torch.stack([m(xb) for m in stage2_models], dim=1)  # (B, 4, K)
            weighted = torch.sum(stacked * ub.unsqueeze(-1), dim=1)
            outs.append(weighted.cpu().numpy())
        return np.vstack(outs).astype(np.float32)

    s3_x_tr = _stage2_weighted(x_tr, u_tr)

    # Stage III: 旧版极浅融合网络 (K -> 13 -> K, SGD + MSE)
    stage3_net = LegacyShallowAnn(num_classes, hidden_dim=13, out_dim=num_classes).to(device)
    opt3 = torch.optim.SGD(stage3_net.parameters(), lr=0.01, momentum=0.2)
    loader3 = DataLoader(
        TensorDataset(torch.from_numpy(s3_x_tr), torch.from_numpy(y_tr_bipolar)),
        batch_size=256,
        shuffle=True,
    )
    stage3_net.train()
    for _ in range(epochs):
        for xb, yb in loader3:
            xb, yb = xb.to(device), yb.to(device)
            opt3.zero_grad()
            loss = F.mse_loss(stage3_net(xb), yb)
            loss.backward()
            opt3.step()

    stage3_net.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        s3_x_te = _stage2_weighted(x_te, u_te)
        raw_scores = stage3_net(torch.from_numpy(s3_x_te).to(device)).cpu().numpy()
        probs = F.softmax(torch.from_numpy(raw_scores), dim=-1).numpy()
    elapsed = time.perf_counter() - t0

    return evaluate_predictions(
        y_true=bundle.y_test,
        probs=probs,
        class_names=bundle.class_names,
        model_name="Legacy AFCM-ANN Baseline (11-feat, 4x14 MLP, SGD/MSE)",
        dataset_name=bundle.dataset_name,
        elapsed_sec=elapsed,
    )
