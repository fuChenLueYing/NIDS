"""原生 NaN 异构树分支：Stage-0 极速早退闸门 (LightGBM) + Stage-1 双树精判 (LightGBM + CatBoost)。

核心特性：
  1. 完整利用 76 维零碰撞特征的原生 `NaN` 语义：LightGBM 与 CatBoost 在每个分裂节点独立学习
     最优缺失值路由方向，彻底告别跨库假填 0；
  2. Stage-0 极速快筛 (< 10 us/flow)：轻量浅层二分类 LightGBM，验证集上按极高召回率自动校准安全早退阈值，
     生产环境中可直接放行 75%~85% 明确正常流量，抵抗 10G+ DDoS 反制洪泛；
  3. 自动兼容任意规范类别子集（如 CIC-DDoS2019 仅 2 类、UNSW-NB15 8 类、联合三库 10 类），
     输出统一 `(N, num_classes)` 全局规范概率矩阵；
  4. 零 pickle 原生模型持久化（LightGBM `.txt` + CatBoost `.cbm` + JSON 元数据），并原生暴露 Booster 供 TreeSHAP 毫秒归因。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier, Pool


def compute_class_weight_map(
    y: np.ndarray,
    active_classes: list[int],
    power: float = 0.25,
    max_weight: float = 2.5,
) -> dict[int, float]:
    """计算各类训练样本权重映射（供方案 B：训练提权 + 验证集同权早停 + 推理精确贝叶斯还原）。"""
    counts = {c: int(np.sum(y == c)) for c in active_classes}
    if not counts:
        return {}
    ref_cnt = float(max(counts.get(0, 0), int(np.median(list(counts.values()))), 1))
    weight_map: dict[int, float] = {}
    for c, cnt in counts.items():
        if cnt <= 0 or c == 0:
            weight_map[c] = 1.0
        else:
            ratio = ref_cnt / float(cnt)
            weight_map[c] = float(np.clip(np.power(max(ratio, 1.0), power), 1.0, max_weight))
    return weight_map


def _compute_balanced_sample_weights(
    y: np.ndarray,
    active_classes: list[int],
    max_weight: float = 2.5,
    power: float = 0.25,
) -> np.ndarray:
    """生成逐样本训练权重数组（搭配推理端 -log(w_c) 贝叶斯还原消除先验偏移）。"""
    weight_map = compute_class_weight_map(
        y, active_classes, power=power, max_weight=max_weight
    )
    weights = np.ones(len(y), dtype=np.float32)
    for c, w in weight_map.items():
        weights[y == c] = w
    return weights


@dataclass
class Stage0Config:
    """Stage-0 极速早退快筛闸门超参数。"""

    n_estimators: int = 90
    num_leaves: int = 31
    max_depth: int = 6
    learning_rate: float = 0.08
    target_attack_recall: float = 0.996
    min_safe_threshold: float = 0.005
    max_safe_threshold: float = 0.12
    seed: int = 42


class Stage0FastGate:
    """Stage-0 极速二分类 LightGBM 早退闸门（保护后端深度模型免遭 10G+ 突发洪泛击穿）。"""

    def __init__(self, cfg: Stage0Config | None = None) -> None:
        self.cfg = cfg or Stage0Config()
        self.booster: lgb.Booster | None = None
        self.safe_attack_prob_threshold: float = 0.02
        self.val_attack_recall: float = 1.0
        self.val_early_exit_rate: float = 0.0

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        num_threads: int = -1,
    ) -> Stage0FastGate:
        """在原生 NaN 特征上训练轻量级二分类早退树，并在验证集上校准安全放行阈值。"""
        y_tr_bin = (y_train != 0).astype(np.int32)
        y_va_bin = (y_val != 0).astype(np.int32)

        # 对攻击样本轻度加权，优先保障极高召回率，宁可交给 Stage-1 精判也绝不漏放攻击
        pos_cnt = max(int(y_tr_bin.sum()), 1)
        neg_cnt = max(int(len(y_tr_bin) - pos_cnt), 1)
        scale_pos = float(np.clip(np.sqrt(neg_cnt / pos_cnt) * 1.35, 1.0, 6.0))

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "num_leaves": self.cfg.num_leaves,
            "max_depth": self.cfg.max_depth,
            "learning_rate": self.cfg.learning_rate,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "min_child_samples": 30,
            "scale_pos_weight": scale_pos,
            "verbose": -1,
            "n_jobs": num_threads,
            "seed": self.cfg.seed,
            "force_col_wise": True,
        }
        dtrain = lgb.Dataset(x_train, label=y_tr_bin, free_raw_data=False)
        dval = lgb.Dataset(x_val, label=y_va_bin, reference=dtrain, free_raw_data=False)
        self.booster = lgb.train(
            params,
            dtrain,
            num_boost_round=self.cfg.n_estimators,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)],
        )

        # 验证集阈值校准：寻找满足攻击召回率 >= target_attack_recall 的最大安全放行阈值
        val_probs = self.predict_attack_prob(x_val)
        attack_probs = val_probs[y_va_bin == 1]
        if len(attack_probs) > 0:
            q = max(0.0, 1.0 - self.cfg.target_attack_recall)
            raw_thresh = float(np.quantile(attack_probs, q))
            self.safe_attack_prob_threshold = float(
                np.clip(raw_thresh, self.cfg.min_safe_threshold, self.cfg.max_safe_threshold)
            )
            self.val_attack_recall = float(np.mean(attack_probs >= self.safe_attack_prob_threshold))
        else:
            self.safe_attack_prob_threshold = self.cfg.min_safe_threshold
            self.val_attack_recall = 1.0

        self.val_early_exit_rate = float(np.mean(val_probs < self.safe_attack_prob_threshold))
        return self

    def predict_attack_prob(self, x_gbdt: np.ndarray) -> np.ndarray:
        """返回每条流属于攻击类别的 Stage-0 快速概率 P(Attack) in [0, 1]。"""
        if self.booster is None:
            raise RuntimeError("Stage0FastGate 尚未训练")
        arr = np.asarray(x_gbdt, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        probs = np.asarray(self.booster.predict(arr), dtype=np.float32)
        return np.clip(probs, 0.0, 1.0)

    def should_early_exit(self, x_gbdt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (safe_benign_mask, stage0_attack_probs)。"""
        attack_probs = self.predict_attack_prob(x_gbdt)
        safe_mask = attack_probs < self.safe_attack_prob_threshold
        return safe_mask, attack_probs

    def save(self, directory: str | Path) -> None:
        if self.booster is None:
            raise RuntimeError("Stage0FastGate 尚未训练，无法保存")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(out_dir / "stage0_lgbm.txt"))
        meta = {
            "safe_attack_prob_threshold": self.safe_attack_prob_threshold,
            "val_attack_recall": self.val_attack_recall,
            "val_early_exit_rate": self.val_early_exit_rate,
            "target_attack_recall": self.cfg.target_attack_recall,
        }
        (out_dir / "stage0_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> Stage0FastGate:
        in_dir = Path(directory)
        gate = cls()
        gate.booster = lgb.Booster(model_file=str(in_dir / "stage0_lgbm.txt"))
        meta = json.loads((in_dir / "stage0_meta.json").read_text(encoding="utf-8"))
        gate.safe_attack_prob_threshold = float(meta["safe_attack_prob_threshold"])
        gate.val_attack_recall = float(meta.get("val_attack_recall", 1.0))
        gate.val_early_exit_rate = float(meta.get("val_early_exit_rate", 0.0))
        return gate


@dataclass
class GbdtHyperConfig:
    """Stage-1 LightGBM + CatBoost 原生 NaN 异构树分支超参数（含抗跨日过拟合正则与方案 B 贝叶斯还原）。"""

    lgbm_n_estimators: int = 500
    lgbm_num_leaves: int = 63
    lgbm_max_depth: int = 9
    lgbm_learning_rate: float = 0.05
    lgbm_min_child_samples: int = 60
    lgbm_feature_fraction: float = 0.72
    lgbm_reg_alpha: float = 0.5
    lgbm_reg_lambda: float = 5.0
    use_catboost: bool = True
    catboost_iterations: int = 550
    catboost_depth: int = 6
    catboost_learning_rate: float = 0.07
    catboost_l2_leaf_reg: float = 6.0
    catboost_task_type: str = "AUTO"  # AUTO: 大样本 CUDA 自动 GPU 加速，小样本或无 GPU 自动 CPU
    early_stopping_rounds: int = 40
    apply_bayes_deweighting: bool = True
    seed: int = 42


class GbdtEnsembleBranch:
    """原生 NaN 多分类双树集成（LightGBM + CatBoost，训练提权 + 验证同权早停 + 推理精确贝叶斯还原）。"""

    def __init__(self, num_classes: int, cfg: GbdtHyperConfig | None = None) -> None:
        self.num_classes = int(num_classes)
        self.cfg = cfg or GbdtHyperConfig()
        self.active_classes_: list[int] = []
        self.class_weights_: dict[int, float] = {}
        self.apply_bayes_deweighting_: bool = bool(self.cfg.apply_bayes_deweighting)
        self.lgbm_booster: lgb.Booster | None = None
        self.catboost_model: CatBoostClassifier | None = None

    def _apply_bayes_prior_restore(self, probs: np.ndarray) -> np.ndarray:
        """方案 B 推理端精确贝叶斯先验还原：P(c|x) ∝ P_weighted(c|x) / w_c（等价于对数几率减 log w_c）。"""
        if not self.apply_bayes_deweighting_ or not self.class_weights_:
            return probs
        inv_w = np.ones(self.num_classes, dtype=np.float64)
        for cls_id, w in self.class_weights_.items():
            if 0 <= cls_id < self.num_classes and w > 0.0:
                inv_w[cls_id] = 1.0 / float(w)
        restored = probs.astype(np.float64, copy=False) * inv_w[None, :]
        row_sum = np.maximum(restored.sum(axis=1, keepdims=True), 1e-12)
        return (restored / row_sum).astype(np.float32, copy=False)

    def _expand_probs(self, local_probs: np.ndarray) -> np.ndarray:
        """将局部连续类别概率矩阵无损映射回全局 `num_classes` 规范概率空间，并按需执行贝叶斯先验还原。"""
        n = local_probs.shape[0]
        full = np.zeros((n, self.num_classes), dtype=np.float32)
        if len(self.active_classes_) == 1:
            full[:, self.active_classes_[0]] = 1.0
            return full
        if local_probs.ndim == 1 or local_probs.shape[1] == 1:
            p1 = np.clip(local_probs.reshape(-1), 0.0, 1.0)
            full[:, self.active_classes_[0]] = 1.0 - p1
            full[:, self.active_classes_[1]] = p1
            return self._apply_bayes_prior_restore(full)
        for local_idx, global_cls in enumerate(self.active_classes_):
            full[:, global_cls] = local_probs[:, local_idx]
        row_sum = np.maximum(full.sum(axis=1, keepdims=True), 1e-8)
        full = (full / row_sum).astype(np.float32, copy=False)
        return self._apply_bayes_prior_restore(full)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        num_threads: int = -1,
    ) -> GbdtEnsembleBranch:
        """在原生 NaN 矩阵上训练 LightGBM 与 CatBoost（方案 B：训练/验证同权早停 + 推理精确贝叶斯还原）。"""
        present = sorted(int(c) for c in np.unique(y_train))
        self.active_classes_ = present
        cls_to_local = {c: i for i, c in enumerate(present)}
        n_active = len(present)

        y_tr_local = np.array([cls_to_local[int(c)] for c in y_train], dtype=np.int32)
        # 过滤验证集中极端情况下可能未在训练集出现的标签（做防御保护）
        val_valid_mask = np.isin(y_val, present)
        x_va_use = x_val[val_valid_mask]
        y_va_raw = y_val[val_valid_mask]
        y_va_use = np.array([cls_to_local[int(c)] for c in y_va_raw], dtype=np.int32)

        # 方案 B：记录精确每类权重，训练集与验证集使用完全一致的样本权重以消除早停错配
        self.class_weights_ = compute_class_weight_map(y_train, present)
        self.apply_bayes_deweighting_ = bool(self.cfg.apply_bayes_deweighting)
        sample_w_tr = np.array(
            [self.class_weights_[int(c)] for c in y_train], dtype=np.float32
        )
        sample_w_va = (
            np.array([self.class_weights_[int(c)] for c in y_va_raw], dtype=np.float32)
            if len(y_va_raw) > 0
            else np.empty(0, dtype=np.float32)
        )

        # 1. 训练 LightGBM（原生 NaN 分支 + 抗跨日过拟合正则 + 验证集同权早停）
        is_binary = n_active == 2
        eff_min_child = min(self.cfg.lgbm_min_child_samples, max(10, len(x_train) // 25))
        lgb_params: dict[str, Any] = {
            "objective": "binary" if is_binary else "multiclass",
            "metric": "binary_logloss" if is_binary else "multi_logloss",
            "boosting_type": "gbdt",
            "num_leaves": self.cfg.lgbm_num_leaves,
            "max_depth": self.cfg.lgbm_max_depth,
            "learning_rate": self.cfg.lgbm_learning_rate,
            "feature_fraction": self.cfg.lgbm_feature_fraction,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "min_child_samples": eff_min_child,
            "reg_alpha": self.cfg.lgbm_reg_alpha,
            "reg_lambda": self.cfg.lgbm_reg_lambda,
            "verbose": -1,
            "n_jobs": num_threads,
            "seed": self.cfg.seed,
            "force_col_wise": True,
        }
        if not is_binary:
            lgb_params["num_class"] = n_active

        dtrain = lgb.Dataset(x_train, label=y_tr_local, weight=sample_w_tr, free_raw_data=False)
        valid_sets: list[lgb.Dataset] = []
        callbacks: list[Any] = []
        if len(y_va_use) > 0:
            dval = lgb.Dataset(
                x_va_use,
                label=y_va_use,
                weight=sample_w_va,
                reference=dtrain,
                free_raw_data=False,
            )
            valid_sets = [dval]
            callbacks = [
                lgb.early_stopping(stopping_rounds=self.cfg.early_stopping_rounds, verbose=False)
            ]

        self.lgbm_booster = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=self.cfg.lgbm_n_estimators,
            valid_sets=valid_sets if valid_sets else None,
            callbacks=callbacks if callbacks else None,
        )

        # 2. 训练 CatBoost（对称树天然正则 + 验证集同权 Pool 早停 + CUDA GPU 自动加速）
        if self.cfg.use_catboost and n_active >= 2:
            cb_loss = "Logloss" if is_binary else "MultiClass"
            use_gpu = False
            mode_str = self.cfg.catboost_task_type.upper()
            if mode_str == "GPU":
                use_gpu = True
            elif mode_str == "AUTO" and len(x_train) >= 15000:
                try:
                    import torch

                    use_gpu = bool(torch.cuda.is_available())
                except Exception:
                    use_gpu = False

            cb_kwargs: dict[str, Any] = {
                "loss_function": cb_loss,
                "iterations": self.cfg.catboost_iterations,
                "depth": self.cfg.catboost_depth,
                "learning_rate": self.cfg.catboost_learning_rate,
                "l2_leaf_reg": self.cfg.catboost_l2_leaf_reg,
                "random_seed": self.cfg.seed,
                "verbose": False,
                "allow_writing_files": False,
                "nan_mode": "Min",
            }
            if use_gpu:
                cb_kwargs["task_type"] = "GPU"
            else:
                cb_kwargs["thread_count"] = num_threads

            train_pool = Pool(x_train, label=y_tr_local, weight=sample_w_tr)
            val_pool = (
                Pool(x_va_use, label=y_va_use, weight=sample_w_va)
                if len(y_va_use) > 0 and len(np.unique(y_va_use)) == n_active
                else None
            )
            try:
                cb = CatBoostClassifier(**cb_kwargs)
                fit_kwargs: dict[str, Any] = {}
                if val_pool is not None:
                    fit_kwargs["eval_set"] = val_pool
                    fit_kwargs["early_stopping_rounds"] = self.cfg.early_stopping_rounds
                cb.fit(train_pool, **fit_kwargs)
                self.catboost_model = cb
            except Exception:
                # 若 GPU 显存受限或环境异常，自动回退多核 CPU 训练确保绝对稳健
                cb_kwargs.pop("task_type", None)
                cb_kwargs["thread_count"] = num_threads
                cb = CatBoostClassifier(**cb_kwargs)
                fit_kwargs = {}
                if val_pool is not None:
                    fit_kwargs["eval_set"] = val_pool
                    fit_kwargs["early_stopping_rounds"] = self.cfg.early_stopping_rounds
                cb.fit(train_pool, **fit_kwargs)
                self.catboost_model = cb

        return self

    def predict_lgbm_proba(self, x_gbdt: np.ndarray) -> np.ndarray:
        if self.lgbm_booster is None:
            raise RuntimeError("LightGBM 分支尚未训练")
        arr = np.asarray(x_gbdt, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        raw = np.asarray(self.lgbm_booster.predict(arr), dtype=np.float32)
        return self._expand_probs(raw)

    def predict_catboost_proba(self, x_gbdt: np.ndarray) -> np.ndarray | None:
        if self.catboost_model is None:
            return None
        arr = np.asarray(x_gbdt, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        raw = np.asarray(self.catboost_model.predict_proba(arr), dtype=np.float32)
        return self._expand_probs(raw)

    def save(self, directory: str | Path) -> None:
        if self.lgbm_booster is None:
            raise RuntimeError("GbdtEnsembleBranch 尚未训练，无法保存")
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.lgbm_booster.save_model(str(out_dir / "lgbm_multiclass.txt"))
        has_catboost = self.catboost_model is not None
        if self.catboost_model is not None:
            self.catboost_model.save_model(str(out_dir / "catboost_multiclass.cbm"), format="cbm")
        meta = {
            "num_classes": self.num_classes,
            "active_classes": self.active_classes_,
            "has_catboost": has_catboost,
            "apply_bayes_deweighting": self.apply_bayes_deweighting_,
            "class_weights": {str(c): float(w) for c, w in self.class_weights_.items()},
        }
        (out_dir / "gbdt_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> GbdtEnsembleBranch:
        in_dir = Path(directory)
        meta = json.loads((in_dir / "gbdt_meta.json").read_text(encoding="utf-8"))
        branch = cls(num_classes=int(meta["num_classes"]))
        branch.active_classes_ = [int(c) for c in meta["active_classes"]]
        raw_cw = meta.get("class_weights", {})
        branch.class_weights_ = {int(k): float(v) for k, v in raw_cw.items()}
        # 向下兼容旧版检查点：未记录 class_weights 时默认关闭去权，避免改变历史权重行为
        branch.apply_bayes_deweighting_ = bool(
            meta.get("apply_bayes_deweighting", bool(branch.class_weights_))
        )
        branch.lgbm_booster = lgb.Booster(model_file=str(in_dir / "lgbm_multiclass.txt"))
        cb_path = in_dir / "catboost_multiclass.cbm"
        if bool(meta.get("has_catboost", False)) and cb_path.exists():
            cb = CatBoostClassifier()
            cb.load_model(str(cb_path), format="cbm")
            branch.catboost_model = cb
        return branch
