"""在线概念漂移监测器：拉普拉斯平滑 PSI + ADWIN 风格有界滑窗均值突变检测器。

功能与实现边界说明：
  1. 关键连续特征的 Population Stability Index (PSI)：带 +0.5 拉普拉斯平滑，
     < 0.10 稳定 / 0.10~0.25 告警 / >= 0.25 漂移；
  2. ADWIN 风格有界滑窗均值突变检测器 (`AdwinDetector`)：在有界缓冲窗内逐切分点 (step=1)
     使用左右子窗联合方差与调和有效样本量的 Bernstein/Hoeffding 界检测均值突变并自动丢弃过期前缀；
     注：这是基于有界环形缓冲的 ADWIN 风格实现，而非标准无界指数直方图压缩结构。
  3. 双路独立监测 + 可恢复状态机：分别对 Conformal 拒识率与 Deep-DFC 原型偏离度运行均值突变检测；
     漂移状态仅反映当前窗口与最近冷却期状态，流量回归稳定后会自动从 `drifting` 恢复为 `stable`。
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


class AdwinDetector:
    """ADWIN 风格有界滑窗均值突变检测器（逐点向量化切分扫描 + 自动丢弃过期前缀）。"""

    def __init__(
        self,
        delta: float = 0.01,
        max_window: int = 512,
        min_subwindow: int = 24,
        step: int = 1,
    ) -> None:
        self.delta = float(delta)
        self.max_window = int(max_window)
        self.min_subwindow = int(min_subwindow)
        self.step = max(1, int(step))
        self._window: deque[float] = deque(maxlen=self.max_window)
        self.drift_detected: bool = False
        self.total_drifts: int = 0
        self.last_cut_gap: float = 0.0
        self.samples_since_last_drift: int = 0

    def reset(self) -> None:
        self._window.clear()
        self.drift_detected = False
        self.total_drifts = 0
        self.last_cut_gap = 0.0
        self.samples_since_last_drift = 0

    @property
    def width(self) -> int:
        return len(self._window)

    @property
    def mean(self) -> float:
        if not self._window:
            return 0.0
        return float(np.mean(self._window))

    def update(self, values: np.ndarray | list[float]) -> bool:
        """写入新观测序列并执行全切分点扫描；若检测到显著均值变化则截断过期旧前缀。"""
        self.drift_detected = False
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        for v in arr:
            self._window.append(float(v))

        n = len(self._window)
        if n < self.min_subwindow * 2:
            self.samples_since_last_drift += len(arr)
            return False

        buf = np.asarray(self._window, dtype=np.float64)
        csum = np.concatenate([[0.0], np.cumsum(buf)])
        csum2 = np.concatenate([[0.0], np.cumsum(buf * buf)])
        total_sum = float(csum[-1])
        total_sum2 = float(csum2[-1])

        splits = np.arange(self.min_subwindow, n - self.min_subwindow + 1, self.step, dtype=np.int64)
        n0 = splits.astype(np.float64)
        n1 = float(n) - n0
        s0 = csum[splits]
        s1 = total_sum - s0
        mu0 = s0 / n0
        mu1 = s1 / n1

        # 计算左右子窗各自的经验方差并以样本量加权合并，避免全局混合方差失真
        var0 = np.maximum(csum2[splits] / n0 - mu0 * mu0, 0.0)
        var1 = np.maximum((total_sum2 - csum2[splits]) / n1 - mu1 * mu1, 0.0)
        pooled_var = np.maximum((n0 * var0 + n1 * var1) / float(n), 1e-6)

        m = 1.0 / (1.0 / n0 + 1.0 / n1)
        delta_prime = self.delta / math.log(max(n, 2) + 1.0)
        log_term = math.log(2.0 / max(delta_prime, 1e-12))
        eps_cut = np.sqrt((2.0 / m) * pooled_var * log_term) + (2.0 / (3.0 * m)) * log_term
        gaps = np.abs(mu1 - mu0)

        hits = np.flatnonzero(gaps >= eps_cut)
        if len(hits) > 0:
            best_rel = int(hits[int(np.argmax(gaps[hits]))])
            best_cut = int(splits[best_rel])
            best_gap = float(gaps[best_rel])
            for _ in range(best_cut):
                self._window.popleft()
            self.drift_detected = True
            self.total_drifts += 1
            self.last_cut_gap = best_gap
            self.samples_since_last_drift = 0
            return True

        self.last_cut_gap = 0.0
        self.samples_since_last_drift += len(arr)
        return False


class OnlineDriftMonitor:
    """在线特征分布 PSI + 双路 ADWIN 风格均值突变监测器（拒识率 + 原型偏离，支持自动恢复）。"""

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
        self._abstain_adwin = AdwinDetector(
            delta=0.01, max_window=self.window_size, min_subwindow=24, step=1
        )
        self._sigma_adwin = AdwinDetector(
            delta=0.01, max_window=self.window_size, min_subwindow=24, step=1
        )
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
        self._abstain_adwin.reset()
        self._sigma_adwin.reset()
        self._sigma_window.clear()
        self.total_observed = 0

    def update(
        self,
        x_scaled_batch: np.ndarray,
        abstain_flags: np.ndarray,
        proto_sigmas: np.ndarray,
    ) -> None:
        """流式写入最新一批推理特征、拒识标记与原型偏离度，驱动双路突变检测。"""
        arr = np.asarray(x_scaled_batch, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n = arr.shape[0]
        abs_vals = np.asarray(abstain_flags, dtype=np.float64).reshape(-1)
        sig_vals = np.asarray(proto_sigmas, dtype=np.float64).reshape(-1)
        for i in range(n):
            self._feat_window.append(arr[i])
            self._sigma_window.append(float(sig_vals[i]))
        self._abstain_adwin.update(abs_vals)
        # 将非负原型偏离归一化至 [0, 1] 区间供有界 Bernstein/Hoeffding 界检验
        self._sigma_adwin.update(np.clip(sig_vals / 5.0, 0.0, 1.0))
        self.total_observed += n

    def status(self) -> dict[str, Any]:
        """计算当前窗口状态：支持漂移触发与稳定流量后的自动恢复（不因历史累计漂移永久锁死）。"""
        cur_n = len(self._feat_window)
        recent_sigma = float(np.mean(self._sigma_window)) if self._sigma_window else 0.0
        if cur_n < 20 or not self.bin_edges:
            return {
                "status": "warming_up",
                "observed_flows": self.total_observed,
                "window_size": cur_n,
                "adwin_window_width": self._abstain_adwin.width,
                "adwin_total_drifts": self._abstain_adwin.total_drifts,
                "adwin_sigma_window_width": self._sigma_adwin.width,
                "adwin_sigma_total_drifts": self._sigma_adwin.total_drifts,
                "mean_psi": 0.0,
                "max_psi": 0.0,
                "adwin_abstain_drift": False,
                "adwin_sigma_drift": False,
                "recent_abstain_rate": round(self._abstain_adwin.mean, 4),
                "recent_mean_sigma": round(recent_sigma, 3),
                "top_drifting_features": [],
            }

        mat = np.vstack(list(self._feat_window))
        psi_list: list[tuple[str, float]] = []
        for idx, edges in self.bin_edges.items():
            if idx >= mat.shape[1]:
                continue
            ref_p = np.asarray(self.ref_hist[idx], dtype=np.float64)
            counts, _ = np.histogram(mat[:, idx], bins=np.asarray(edges, dtype=np.float64))
            k_bins = float(len(ref_p))
            cur_p = (counts.astype(np.float64) + 0.5) / (float(counts.sum()) + 0.5 * k_bins)
            psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
            fname = self.feature_names[idx] if idx < len(self.feature_names) else f"f_{idx}"
            psi_list.append((fname, psi))

        psi_list.sort(key=lambda item: item[1], reverse=True)
        psi_vals = [v for _, v in psi_list]
        mean_psi = float(np.mean(psi_vals)) if psi_vals else 0.0
        max_psi = float(psi_vals[0]) if psi_vals else 0.0

        recent_rate = self._abstain_adwin.mean
        abstain_threshold = max(self.baseline_abstain_rate * 3.0, 0.15)
        sigma_threshold = max(self.baseline_proto_sigma * 2.5, 2.0)

        # 基于当前窗口的触发与恢复逻辑：
        # 1) 刚发生切分突变且当前均值高于基线；或 2) 当前窗口均值仍显著超出正常基线。
        # 当后续稳定流量使均值回落到正常基线以内且无新上升切分时，自动恢复为 False。
        abstain_drift = bool(
            (self._abstain_adwin.drift_detected and recent_rate > max(self.baseline_abstain_rate * 1.5, 0.05))
            or recent_rate > abstain_threshold
        )
        sigma_drift = bool(
            (self._sigma_adwin.drift_detected and recent_sigma > max(self.baseline_proto_sigma * 1.5, 1.2))
            or recent_sigma > sigma_threshold
        )

        if max_psi >= 0.25 or abstain_drift or sigma_drift:
            level = "drifting"
        elif max_psi >= 0.10 or mean_psi >= 0.08:
            level = "warning"
        else:
            level = "stable"

        return {
            "status": level,
            "observed_flows": self.total_observed,
            "window_size": cur_n,
            "adwin_window_width": self._abstain_adwin.width,
            "adwin_total_drifts": self._abstain_adwin.total_drifts,
            "adwin_sigma_window_width": self._sigma_adwin.width,
            "adwin_sigma_total_drifts": self._sigma_adwin.total_drifts,
            "mean_psi": round(mean_psi, 4),
            "max_psi": round(max_psi, 4),
            "adwin_abstain_drift": abstain_drift,
            "adwin_sigma_drift": sigma_drift,
            "recent_abstain_rate": round(recent_rate, 4),
            "recent_mean_sigma": round(recent_sigma, 3),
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
