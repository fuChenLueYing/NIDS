"""面向网络流量重尾分布与跨库原生缺失值的工业级双模态特征预处理器 (v2.0)。

针对异构双范式（GBDT + Deep-DFC / PLR-TabM）提供零泄漏预处理流水线：
  1. 严格区分「真实观测值 0」与「跨传感器/跨库缺失值 NaN」（所有统计量仅在有限非 NaN 观测值上拟合）；
  2. 分位数软截断 (Winsorization) + 高偏态特征自动 `signed_log1p` 压缩；
  3. 双模态输出：
     - `transform_for_gbdt(x)`：保留原生 `np.nan`，让 LightGBM / CatBoost 原生学习最优缺失分支路由；
     - `transform_with_mask(x)`：输出稳健标准化后的 `(x_scaled, missing_mask)`，让神经网络通过缺失掩码
       显式感知异构数据源边界而不受假填值误导；
     - `transform(x)`：向后兼容接口，直接返回 `x_scaled`。
  4. 零 pickle 纯 JSON 无损持久化，支持跨语言复现。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler


class FlowFeaturePreprocessor:
    """支持原生 NaN 语义、缺失掩码与零泄漏 JSON 持久化的流量特征预处理器。"""

    def __init__(
        self,
        feature_names: list[str] | tuple[str, ...],
        scaler_type: Literal["robust", "quantile", "standard"] = "robust",
        log1p_skew_threshold: float = 2.0,
        clip_quantile_low: float = 0.0005,
        clip_quantile_high: float = 0.9995,
    ) -> None:
        self.feature_names = list(feature_names)
        self.scaler_type = scaler_type
        self.log1p_skew_threshold = log1p_skew_threshold
        self.clip_quantile_low = clip_quantile_low
        self.clip_quantile_high = clip_quantile_high

        self.clip_low_: np.ndarray | None = None
        self.clip_high_: np.ndarray | None = None
        self.log_mask_: np.ndarray | None = None
        self.scaler_: RobustScaler | QuantileTransformer | StandardScaler | None = None
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.impute_values_: np.ndarray | None = None
        self.observed_rate_: np.ndarray | None = None
        self.fitted_: bool = False

    @staticmethod
    def _to_2d_float64_preserve_nan(x: np.ndarray) -> np.ndarray:
        """转换为二维 float64，并将 ±Inf 统一视作缺失值 NaN（保留原始 NaN 语义）。"""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        out = arr.copy()
        out[~np.isfinite(out)] = np.nan
        return out

    @staticmethod
    def _signed_log1p(arr: np.ndarray) -> np.ndarray:
        return np.sign(arr) * np.log1p(np.abs(arr))

    def fit(self, x: np.ndarray) -> FlowFeaturePreprocessor:
        """仅在训练集有效非 NaN 观测值上拟合截断边界、偏态掩码与稳健缩放参数。"""
        arr = self._to_2d_float64_preserve_nan(x)
        n_rows, n_cols = arr.shape
        if n_cols != len(self.feature_names):
            raise ValueError(
                f"特征列数不匹配: 输入 {n_cols} 列，配置 {len(self.feature_names)} 列"
            )

        clip_low = np.zeros(n_cols, dtype=np.float64)
        clip_high = np.zeros(n_cols, dtype=np.float64)
        log_mask = np.zeros(n_cols, dtype=bool)
        center = np.zeros(n_cols, dtype=np.float64)
        scale = np.ones(n_cols, dtype=np.float64)
        impute_values = np.zeros(n_cols, dtype=np.float64)
        observed_rate = np.zeros(n_cols, dtype=np.float64)

        for j in range(n_cols):
            col = arr[:, j]
            valid_mask = np.isfinite(col)
            valid_cnt = int(valid_mask.sum())
            observed_rate[j] = valid_cnt / max(n_rows, 1)

            if valid_cnt == 0:
                # 某数据源整列缺失（例如单库训练时无 JA4），安全保持零中心与单位尺度
                continue

            valid = col[valid_mask]
            lo = float(np.quantile(valid, self.clip_quantile_low))
            hi = float(np.quantile(valid, self.clip_quantile_high))
            clip_low[j] = lo
            clip_high[j] = hi

            clipped = np.clip(valid, lo, hi)
            col_max = float(np.max(np.abs(clipped)))
            col_std = float(np.std(clipped)) + 1e-12
            col_mean = float(np.mean(clipped))
            skew_proxy = float(np.abs(np.mean(((clipped - col_mean) / col_std) ** 3)))
            use_log = bool(col_max > 10.0 and skew_proxy > self.log1p_skew_threshold)
            log_mask[j] = use_log

            transformed = self._signed_log1p(clipped) if use_log else clipped
            med = float(np.median(transformed))
            impute_values[j] = float(np.median(clipped))

            if self.scaler_type == "standard":
                mu = float(np.mean(transformed))
                sd = float(np.std(transformed))
                center[j] = mu
                scale[j] = sd if sd > 1e-8 else 1.0
            else:
                q25 = float(np.quantile(transformed, 0.25))
                q75 = float(np.quantile(transformed, 0.75))
                iqr = q75 - q25
                sd = float(np.std(transformed))
                center[j] = med
                scale[j] = iqr if iqr > 1e-8 else (sd if sd > 1e-8 else 1.0)

        self.clip_low_ = clip_low
        self.clip_high_ = clip_high
        self.log_mask_ = log_mask
        self.center_ = center
        self.scale_ = scale
        self.impute_values_ = impute_values
        self.observed_rate_ = observed_rate
        self.scaler_ = None

        if self.scaler_type == "quantile":
            # 对 quantile 模式先按列用中位数填充再拟合 QuantileTransformer
            filled = arr.copy()
            for j in range(n_cols):
                m = ~np.isfinite(filled[:, j])
                if np.any(m):
                    filled[m, j] = impute_values[j]
            filled = np.clip(filled, clip_low, clip_high)
            if np.any(log_mask):
                filled[:, log_mask] = self._signed_log1p(filled[:, log_mask])
            qt = QuantileTransformer(
                n_quantiles=min(1000, filled.shape[0]),
                output_distribution="normal",
                random_state=42,
            )
            qt.fit(filled)
            self.scaler_ = qt

        self.fitted_ = True
        return self

    def transform_for_gbdt(self, x: np.ndarray) -> np.ndarray:
        """输出供 LightGBM / CatBoost 使用的特征矩阵：温和截断极端值但严格保留原生 NaN。"""
        if not self.fitted_:
            raise RuntimeError("FlowFeaturePreprocessor 尚未拟合，请先调用 fit()")
        assert self.clip_low_ is not None and self.clip_high_ is not None

        arr = self._to_2d_float64_preserve_nan(x)
        nan_mask = np.isnan(arr)
        # 仅在有效观测值上应用分位数截断，缺失位置严格维持 NaN
        out = np.where(nan_mask, np.nan, np.clip(arr, self.clip_low_, self.clip_high_))
        return out.astype(np.float32, copy=False)

    def transform_with_mask(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """输出供神经网络使用的 (标准化矩阵 x_scaled, 二值缺失掩码 missing_mask)。

        `missing_mask` 中 `1.0` 表示原始输入缺失/非有限值，`0.0` 表示观测到有效值。
        缺失位置在 `x_scaled` 中严格置为 `0.0`（即稳健分布中心），零梯度污染。
        """
        if not self.fitted_:
            raise RuntimeError("FlowFeaturePreprocessor 尚未拟合，请先调用 fit()")
        assert self.clip_low_ is not None and self.clip_high_ is not None
        assert self.log_mask_ is not None

        arr = self._to_2d_float64_preserve_nan(x)
        nan_mask = np.isnan(arr)
        missing_mask = nan_mask.astype(np.float32)

        # 用训练集有效观测中位数临时填充以便向量化变换，随后将缺失位置精准归零
        impute = (
            self.impute_values_
            if self.impute_values_ is not None
            else np.zeros(arr.shape[1], dtype=np.float64)
        )
        filled = np.where(nan_mask, impute[None, :], arr)
        clipped = np.clip(filled, self.clip_low_, self.clip_high_)
        if np.any(self.log_mask_):
            clipped[:, self.log_mask_] = self._signed_log1p(clipped[:, self.log_mask_])

        if self.scaler_ is not None:
            out = self.scaler_.transform(clipped)
        else:
            assert self.center_ is not None and self.scale_ is not None
            out = (clipped - self.center_) / self.scale_

        # 缺失槽位严格置为 0.0，配合 missing_mask 传递给 PLR-TabM / Deep-DFC
        out = np.where(nan_mask, 0.0, out)
        out = np.clip(np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        return out.astype(np.float32, copy=False), missing_mask

    def transform(self, x: np.ndarray) -> np.ndarray:
        """向后兼容接口：将原始流量特征矩阵转换为标准化后的 float32 矩阵。"""
        scaled, _ = self.transform_with_mask(x)
        return scaled

    def compute_input_exceedance(self, x: np.ndarray) -> np.ndarray:
        """计算原始特征超出训练集分位数范围的输入空间稳健越界异常分（防止神经网络 clip/周期折叠漏检极端 OOD）。

        对每个观测到的有限特征值，衡量其超出 [clip_low_, clip_high_] 边界的相对对数幅度，
        并结合训练期观测率极低列的突发激活，输出非负越界分 (N,) float32。
        """
        if not self.fitted_:
            raise RuntimeError("FlowFeaturePreprocessor 尚未拟合，请先调用 fit()")
        assert self.clip_low_ is not None and self.clip_high_ is not None

        arr = self._to_2d_float64_preserve_nan(x)
        finite = np.isfinite(arr)
        span = np.maximum(self.clip_high_ - self.clip_low_, 1.0)

        above = np.where(finite, np.maximum(arr - self.clip_high_[None, :], 0.0), 0.0)
        below = np.where(finite, np.maximum(self.clip_low_[None, :] - arr, 0.0), 0.0)
        rel_exc = np.log1p((above + below) / span[None, :])

        # 若某特征在训练集极少出现 (observed_rate < 0.005) 却突然在测试流激活（如未知新协议字段），附加轻度异常脉冲
        novel_presence = np.zeros_like(rel_exc)
        if self.observed_rate_ is not None:
            rare_cols = self.observed_rate_ < 0.005
            if np.any(rare_cols):
                novel_presence[:, rare_cols] = finite[:, rare_cols].astype(np.float64) * 1.5

        per_feat = rel_exc + novel_presence
        # 融合所有维度的均方根越界与最大单维越界，避免单维噪声同时灵敏捕捉多维畸变
        rms_exc = np.sqrt(np.mean(per_feat * per_feat, axis=1))
        max_exc = np.max(per_feat, axis=1)
        return (rms_exc + 0.35 * max_exc).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """拟合并转换训练集特征。"""
        return self.fit(x).transform(x)

    def save(self, directory: str | Path) -> Path:
        """将预处理器参数持久化为可读 JSON（零 pickle 依赖，跨语言可移植）。"""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / "preprocessor.json"

        if self.scaler_ is not None:
            raise NotImplementedError(
                "生产导出模式推荐使用 robust 或 standard 缩放器以保证零 pickle 跨语言兼容"
            )

        payload = {
            "version": "2.0",
            "feature_names": self.feature_names,
            "scaler_type": self.scaler_type,
            "log1p_skew_threshold": self.log1p_skew_threshold,
            "clip_quantile_low": self.clip_quantile_low,
            "clip_quantile_high": self.clip_quantile_high,
            "clip_low": self.clip_low_.tolist() if self.clip_low_ is not None else [],
            "clip_high": self.clip_high_.tolist() if self.clip_high_ is not None else [],
            "log_mask": self.log_mask_.astype(int).tolist() if self.log_mask_ is not None else [],
            "center": self.center_.tolist() if self.center_ is not None else [],
            "scale": self.scale_.tolist() if self.scale_ is not None else [],
            "impute_values": (
                self.impute_values_.tolist() if self.impute_values_ is not None else []
            ),
            "observed_rate": (
                self.observed_rate_.tolist() if self.observed_rate_ is not None else []
            ),
        }
        meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, path: str | Path) -> FlowFeaturePreprocessor:
        """从 JSON 文件恢复预处理器实例（兼容 v1.0 与 v2.0 序列化格式）。"""
        meta_path = Path(path)
        if meta_path.is_dir():
            meta_path = meta_path / "preprocessor.json"
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        proc = cls(
            feature_names=payload["feature_names"],
            scaler_type=payload["scaler_type"],
            log1p_skew_threshold=payload["log1p_skew_threshold"],
            clip_quantile_low=payload["clip_quantile_low"],
            clip_quantile_high=payload["clip_quantile_high"],
        )
        proc.clip_low_ = np.asarray(payload["clip_low"], dtype=np.float64)
        proc.clip_high_ = np.asarray(payload["clip_high"], dtype=np.float64)
        proc.log_mask_ = np.asarray(payload["log_mask"], dtype=bool)
        proc.center_ = np.asarray(payload["center"], dtype=np.float64)
        proc.scale_ = np.asarray(payload["scale"], dtype=np.float64)
        n_cols = len(proc.feature_names)
        raw_imp = payload.get("impute_values")
        proc.impute_values_ = (
            np.asarray(raw_imp, dtype=np.float64)
            if raw_imp and len(raw_imp) == n_cols
            else np.zeros(n_cols, dtype=np.float64)
        )
        raw_obs = payload.get("observed_rate")
        proc.observed_rate_ = (
            np.asarray(raw_obs, dtype=np.float64)
            if raw_obs and len(raw_obs) == n_cols
            else np.ones(n_cols, dtype=np.float64)
        )
        proc.fitted_ = True
        return proc
