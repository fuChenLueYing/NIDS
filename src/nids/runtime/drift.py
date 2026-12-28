"""在线概念漂移监测器：特征分布 PSI + 自适应滑动窗口 ADWIN (Bifet & Gavaldà, SDM 2007)。

实战价值：
  1. 关键连续特征的 Population Stability Index (PSI)：< 0.10 稳定 / 0.10~0.25 轻度漂移 / >= 0.25 严重漂移；
  2. 真实 ADWIN (Adaptive Windowing) 检测器：对保形拒识流与原型偏离流动态扫描多尺度切分点 W = W0 · W1，
     依据精确调和窗长 Hoeffding/Bernstein 界检验 |mu(W0) - mu(W1)| >= eps_cut，一旦触发即自动丢弃
     过期子窗 W0 并发出概念漂移预警，而非简单固定半窗比较。
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


class AdwinDetector:
    """基于 Bifet & Gavaldà (SDM 2007) 的真实自适应多切分点 ADWIN 概念漂移检测器。"""

    def __init__(
        self,
        delta: float = 0.01,
        max_window: int = 512,
        min_subwindow: int = 24,
        step: int = 8,
    ) -> None:
        self.delta = float(delta)
        self.max_window = int(max_window)
        self.min_subwindow = int(min_subwindow)
        self.step = max(1, int(step))
        self._window: deque[float] = deque(maxlen=self.max_window)
        self.drift_detected: bool = False
        self.total_drifts: int = 0
        self.last_cut_gap: float = 0.0

    def reset(self) -> None:
        self._window.clear()
        self.drift_detected = False
        self.total_drifts = 0
        self.last_cut_gap = 0.0

    @property
    def width(self) -> int:
        return len(self._window)

    @property
    def mean(self) -> float:
        if not self._window:
            return 0.0
        return float(np.mean(self._window))

    def update(self, values: np.ndarray | list[float]) -> bool:
        """写入新观测序列并执行多尺度切分检验；若检测到显著分布变化则自动收缩旧子窗。"""
        self.drift_detected = False
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        for v in arr:
            self._window.append(float(v))

        n = len(self._window)
        if n < self.min_subwindow * 2:
            return False

        buf = np.asarray(self._window, dtype=np.float64)
        # 使用前缀和在 O(|W|) 内完成所有候选切分点均值与方差评估
        csum = np.concatenate([[0.0], np.cumsum(buf)])
        csum2 = np.concatenate([[0.0], np.cumsum(buf * buf)])
        total_sum = float(csum[-1])
        total_var = max(float(csum2[-1] / n - (total_sum / n) ** 2), 1e-6)
        delta_prime = self.delta / math.log(max(n, 2) + 1.0)

        best_cut = -1
        best_gap = 0.0
        for split in range(self.min_subwindow, n - self.min_subwindow + 1, self.step):
            n0 = float(split)
            n1 = float(n - split)
            mu0 = float(csum[split]) / n0
            mu1 = (total_sum - float(csum[split])) / n1
            # 调和平均有效样本量 m = 1 / (1/n0 + 1/n1) 与 Bernstein/Hoeffding 自适应界
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            log_term = math.log(2.0 / max(delta_prime, 1e-12))
            eps_cut = math.sqrt((2.0 / m) * total_var * log_term) + (2.0 / (3.0 * m)) * log_term
            gap = abs(mu1 - mu0)
            if gap >= eps_cut and gap > best_gap:
                best_gap = gap
                best_cut = split

        if best_cut > 0:
            # ADWIN 核心操作：丢弃过期历史子窗 W0，保留最新分布子窗 W1
            for _ in range(best_cut):
                self._window.popleft()
            self.drift_detected = True
            self.total_drifts += 1
            self.last_cut_gap = best_gap
            return True

        self.last_cut_gap = 0.0
        return False


class OnlineDriftMonitor:
    """面向实时流检测的 PSI 分布漂移 + 真实自适应窗口 ADWIN 拒识突变监测器。"""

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
        self._abstain_adwin = AdwinDetector(delta=0.01, max_window=self.window_size, min_subwindow=24)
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
        abs_vals = np.asarray(abstain_flags, dtype=np.float64).reshape(-1)
        for i in range(n):
            self._feat_window.append(arr[i])
            self._sigma_window.append(float(proto_sigmas[i]))
        self._abstain_adwin.update(abs_vals)
        self.total_observed += n

    def status(self) -> dict[str, Any]:
        """计算当前实时窗口的 PSI 特征漂移与真实 ADWIN 自适应窗口突变报告。"""
        cur_n = len(self._feat_window)
        if cur_n < 20 or not self.bin_edges:
            return {
                "status": "warming_up",
                "observed_flows": self.total_observed,
                "window_size": cur_n,
                "adwin_window_width": self._abstain_adwin.width,
                "adwin_total_drifts": self._abstain_adwin.total_drifts,
                "mean_psi": 0.0,
                "max_psi": 0.0,
                "adwin_abstain_drift": False,
                "recent_abstain_rate": round(self._abstain_adwin.mean, 4),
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
            # Jeffreys/Laplace 平滑 (+0.5) 防止有限滑动窗偶然空箱导致 log(p/q) 虚高误报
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
        adwin_drift = bool(
            self._abstain_adwin.drift_detected
            or self._abstain_adwin.total_drifts > 0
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
            "adwin_window_width": self._abstain_adwin.width,
            "adwin_total_drifts": self._abstain_adwin.total_drifts,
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
