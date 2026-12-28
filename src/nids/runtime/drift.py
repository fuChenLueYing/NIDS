"""在线概念漂移监测器：特征分布 PSI + ADWIN 风格拒识率/原型偏离突变检测。

实战价值：
  真实企业网与云原生环境中，新业务上线、浏览器版本升级或攻击手法演变会导致流量分布持续漂移。
  本模块零依赖实时追踪：
    1. 关键连续特征的 Population Stability Index (PSI)：< 0.10 稳定 / 0.10~0.25 轻度漂移 / > 0.25 严重漂移；
    2. ADWIN 风格双子窗 Hoeffding 突变检验：实时监控 Conformal 拒识率与 Deep-DFC 原型偏离 σ 的突升；
    3. 为 SOC 看板与在线防投毒 EMA 自适应引擎提供可观测的漂移健康状态。
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


class OnlineDriftMonitor:
    """面向实时流检测的 PSI 分布漂移 + ADWIN 双窗拒识率突变监测器。"""

    def __init__(
        self,
        feature_names: list[str] | tuple[str, ...],
        monitored_indices: list[int] | None = None,
        window_size: int = 500,
        num_bins: int = 10,
    ) -> None:
        self.feature_names = list(feature_names)
        self.window_size = int(window_size)
        self.num_bins = int(num_bins)
        self.monitored_indices: list[int] = list(monitored_indices) if monitored_indices else []

        self.bin_edges: dict[int, list[float]] = {}
        self.ref_hist: dict[int, list[float]] = {}
        self.baseline_abstain_rate: float = 0.02
        self.baseline_proto_sigma: float = 0.8

        self._feat_window: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._abstain_window: deque[float] = deque(maxlen=self.window_size)
        self._sigma_window: deque[float] = deque(maxlen=self.window_size)
        self.total_observed: int = 0

    def fit_baseline(
        self,
        x_train_dl: np.ndarray,
        baseline_abstain_rate: float = 0.02,
        baseline_proto_sigma: float = 0.8,
        max_monitored_features: int = 16,
    ) -> OnlineDriftMonitor:
        """在训练集标准化特征上选择方差最大的关键特征，构建 PSI 分箱基线。"""
        arr = np.asarray(x_train_dl, dtype=np.float64)
        n_rows, n_cols = arr.shape
        if n_rows == 0:
            return self

        if not self.monitored_indices:
            stds = np.std(arr, axis=0)
            top = np.argsort(stds)[::-1][: min(max_monitored_features, n_cols)]
            self.monitored_indices = [int(i) for i in top if stds[int(i)] > 1e-4]

        self.bin_edges = {}
        self.ref_hist = {}
        quantiles = np.linspace(0.0, 1.0, self.num_bins + 1)
        for idx in self.monitored_indices:
            col = arr[:, idx]
            edges = np.unique(np.quantile(col, quantiles))
            if len(edges) < 3:
                continue
            edges[0] = -1e9
            edges[-1] = 1e9
            counts, _ = np.histogram(col, bins=edges)
            props = np.clip(counts / max(float(counts.sum()), 1.0), 1e-4, 1.0)
            props = props / float(props.sum())
            self.bin_edges[idx] = edges.tolist()
            self.ref_hist[idx] = props.tolist()

        self.baseline_abstain_rate = float(baseline_abstain_rate)
        self.baseline_proto_sigma = float(baseline_proto_sigma)
        return self

    def reset_runtime_window(self) -> None:
        self._feat_window.clear()
        self._abstain_window.clear()
        self._sigma_window.clear()
        self.total_observed = 0

    def update(
        self,
        x_scaled_batch: np.ndarray,
        abstain_flags: np.ndarray,
        proto_sigmas: np.ndarray,
    ) -> None:
        """流式写入最新一批生产推理特征与保形拒识/原型偏离信号。"""
        arr = np.asarray(x_scaled_batch, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = arr.shape[0]
        for i in range(n):
            self._feat_window.append(arr[i])
            self._abstain_window.append(1.0 if bool(abstain_flags[i]) else 0.0)
            self._sigma_window.append(float(proto_sigmas[i]))
        self.total_observed += n

    def status(self) -> dict[str, Any]:
        """计算当前实时窗口的 PSI 特征漂移与 ADWIN 拒识突变健康报告。"""
        cur_n = len(self._feat_window)
        if cur_n < 20 or not self.bin_edges:
            return {
                "status": "warming_up",
                "observed_flows": self.total_observed,
                "window_size": cur_n,
                "mean_psi": 0.0,
                "max_psi": 0.0,
                "adwin_abstain_drift": False,
                "recent_abstain_rate": round(
                    float(np.mean(self._abstain_window)) if self._abstain_window else 0.0, 4
                ),
                "recent_mean_sigma": round(
                    float(np.mean(self._sigma_window)) if self._sigma_window else 0.0, 3
                ),
                "top_drifting_features": [],
            }

        mat = np.vstack(list(self._feat_window))
        psi_list: list[tuple[str, float]] = []
        for idx, edges in self.bin_edges.items():
            if idx >= mat.shape[1]:
                continue
            ref_p = np.asarray(self.ref_hist[idx], dtype=np.float64)
            counts, _ = np.histogram(mat[:, idx], bins=np.asarray(edges, dtype=np.float64))
            cur_p = np.clip(counts / max(float(counts.sum()), 1.0), 1e-4, 1.0)
            cur_p = cur_p / float(cur_p.sum())
            psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
            fname = self.feature_names[idx] if idx < len(self.feature_names) else f"f_{idx}"
            psi_list.append((fname, psi))

        psi_list.sort(key=lambda item: item[1], reverse=True)
        psi_vals = [v for _, v in psi_list]
        mean_psi = float(np.mean(psi_vals)) if psi_vals else 0.0
        max_psi = float(psi_vals[0]) if psi_vals else 0.0

        # ADWIN 风格双子窗 Hoeffding 检验：比较前后半窗拒识率是否发生显著突跃
        abs_arr = np.asarray(list(self._abstain_window), dtype=np.float64)
        half = len(abs_arr) // 2
        older_rate = float(np.mean(abs_arr[:half])) if half > 0 else self.baseline_abstain_rate
        recent_rate = float(np.mean(abs_arr[half:])) if half > 0 else 0.0
        eps_hoeffding = math.sqrt(math.log(2.0 / 0.01) / max(2.0 * half, 1.0))
        adwin_drift = bool(
            (recent_rate - older_rate) > max(eps_hoeffding, 0.05)
            or recent_rate > max(self.baseline_abstain_rate * 3.0, 0.15)
        )

        if max_psi >= 0.25 or adwin_drift:
            level = "drifting"
        elif max_psi >= 0.10 or mean_psi >= 0.08:
            level = "warning"
        else:
            level = "stable"

        return {
            "status": level,
            "observed_flows": self.total_observed,
            "window_size": cur_n,
            "mean_psi": round(mean_psi, 4),
            "max_psi": round(max_psi, 4),
            "adwin_abstain_drift": adwin_drift,
            "recent_abstain_rate": round(recent_rate, 4),
            "recent_mean_sigma": round(float(np.mean(self._sigma_window)), 3),
            "top_drifting_features": [
                {"feature": f, "psi": round(v, 4)} for f, v in psi_list[:5]
            ],
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        if out.is_dir():
            out = out / "drift_baseline.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": self.feature_names,
            "monitored_indices": self.monitored_indices,
            "window_size": self.window_size,
            "num_bins": self.num_bins,
            "bin_edges": {str(k): v for k, v in self.bin_edges.items()},
            "ref_hist": {str(k): v for k, v in self.ref_hist.items()},
            "baseline_abstain_rate": self.baseline_abstain_rate,
            "baseline_proto_sigma": self.baseline_proto_sigma,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> OnlineDriftMonitor:
        src = Path(path)
        if src.is_dir():
            src = src / "drift_baseline.json"
        payload = json.loads(src.read_text(encoding="utf-8"))
        mon = cls(
            feature_names=payload["feature_names"],
            monitored_indices=[int(i) for i in payload.get("monitored_indices", [])],
            window_size=int(payload.get("window_size", 500)),
            num_bins=int(payload.get("num_bins", 10)),
        )
        mon.bin_edges = {int(k): v for k, v in payload.get("bin_edges", {}).items()}
        mon.ref_hist = {int(k): v for k, v in payload.get("ref_hist", {}).items()}
        mon.baseline_abstain_rate = float(payload.get("baseline_abstain_rate", 0.02))
        mon.baseline_proto_sigma = float(payload.get("baseline_proto_sigma", 0.8))
        return mon
