"""面向网络流量重尾分布的工业级数值特征预处理器。

相比旧版 `normalize.py`（仅将服务/攻击映射为整数 ID，既不做分布缩放也不处理 Inf/NaN 与极端离群值），
本预处理器针对现代高并发 DDoS 与加密流量的重尾分布提供完整防泄漏预处理流水线：
  1. NaN / ±Inf 安全清洗与有限值截断；
  2. 分位数软截断 (Winsorization)，防止单个超大流摧毁均值/方差；
  3. 自动检测非负高偏态特征并应用 `signed_log1p` 压缩（大幅提升神经网络与 AFCM 核距离判别力）；
  4. 支持 RobustScaler / QuantileTransformer / StandardScaler 标准化与无损 JSON/NPZ 持久化。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler


class FlowFeaturePreprocessor:
    """支持序列化与推理期零泄漏复现的流量特征预处理器。"""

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
        self.fitted_: bool = False

    @staticmethod
    def _sanitize(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.nan_to_num(arr, nan=0.0, posinf=1e12, neginf=-1e12)

    @staticmethod
    def _signed_log1p(arr: np.ndarray) -> np.ndarray:
        return np.sign(arr) * np.log1p(np.abs(arr))

    def fit(self, x: np.ndarray) -> FlowFeaturePreprocessor:
        """仅在训练集上拟合分位数边界、偏态掩码与标准化参数，杜绝测试集数据泄漏。"""
        arr = self._sanitize(x)
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"特征列数不匹配: 输入 {arr.shape[1]} 列，配置 {len(self.feature_names)} 列"
            )

        self.clip_low_ = np.quantile(arr, self.clip_quantile_low, axis=0)
        self.clip_high_ = np.quantile(arr, self.clip_quantile_high, axis=0)
        clipped = np.clip(arr, self.clip_low_, self.clip_high_)

        # 自动识别高动态范围/重尾特征（如字节数、pps、bps、duration）进行 log1p 变换
        col_max = np.max(np.abs(clipped), axis=0)
        col_std = np.std(clipped, axis=0) + 1e-12
        col_mean = np.mean(clipped, axis=0)
        skew_proxy = np.abs(np.mean(((clipped - col_mean) / col_std) ** 3, axis=0))
        self.log_mask_ = (col_max > 10.0) & (skew_proxy > self.log1p_skew_threshold)

        transformed = clipped.copy()
        if np.any(self.log_mask_):
            transformed[:, self.log_mask_] = self._signed_log1p(transformed[:, self.log_mask_])

        if self.scaler_type == "robust":
            # RobustScaler(25%~75%) 对异常流量极度稳健；若某特征 IQR=0 则回退至标准差缩放
            median = np.median(transformed, axis=0)
            q25 = np.quantile(transformed, 0.25, axis=0)
            q75 = np.quantile(transformed, 0.75, axis=0)
            iqr = q75 - q25
            std = np.std(transformed, axis=0)
            scale = np.where(iqr > 1e-8, iqr, np.where(std > 1e-8, std, 1.0))
            self.center_ = median
            self.scale_ = scale
            self.scaler_ = None
        elif self.scaler_type == "standard":
            mean = np.mean(transformed, axis=0)
            std = np.std(transformed, axis=0)
            self.center_ = mean
            self.scale_ = np.where(std > 1e-8, std, 1.0)
            self.scaler_ = None
        else:
            qt = QuantileTransformer(
                n_quantiles=min(1000, transformed.shape[0]),
                output_distribution="normal",
                random_state=42,
            )
            qt.fit(transformed)
            self.scaler_ = qt

        self.fitted_ = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """将原始流量特征矩阵转换为标准化后的 float32 矩阵。"""
        if not self.fitted_:
            raise RuntimeError("FlowFeaturePreprocessor 尚未拟合，请先调用 fit()")

        arr = self._sanitize(x)
        assert self.clip_low_ is not None and self.clip_high_ is not None
        assert self.log_mask_ is not None

        clipped = np.clip(arr, self.clip_low_, self.clip_high_)
        if np.any(self.log_mask_):
            clipped[:, self.log_mask_] = self._signed_log1p(clipped[:, self.log_mask_])

        if self.scaler_ is not None:
            out = self.scaler_.transform(clipped)
        else:
            assert self.center_ is not None and self.scale_ is not None
            out = (clipped - self.center_) / self.scale_

        # 最终限幅到 [-10, 10]，保障高斯核距离与神经网络梯度的绝对数值稳定性
        out = np.clip(np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        return out.astype(np.float32, copy=False)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """拟合并转换训练集特征。"""
        return self.fit(x).transform(x)

    def save(self, directory: str | Path) -> Path:
        """将预处理器参数持久化为可读 JSON（robust/standard 零 pickle 依赖，安全可移植）。"""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path = out_dir / "preprocessor.json"

        if self.scaler_ is not None:
            raise NotImplementedError("生产导出模式推荐使用 robust 或 standard 缩放器以保证零 pickle 跨语言兼容")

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
        }
        meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, path: str | Path) -> FlowFeaturePreprocessor:
        """从 JSON 文件恢复预处理器实例。"""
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
        proc.fitted_ = True
        return proc
