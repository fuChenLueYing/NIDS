"""Stage I: GPU 加速 AFCM++ 核自适应模糊 C 均值聚类模块（含 C++20 引擎互通与可导出 ONNX 层）。

数学原理（基于 Wu & Yang 核替代模糊 C 均值并彻底修复旧版 `afcm.c` 的数值缺陷）：
  - 高斯核距离: D_K(x, v) = 1 - exp(-beta * ||x - v||^2) = -expm1(-beta * ||x - v||^2)
  - 隶属度更新: u_ij = [D_K(x_i, v_j)^(-1/(m-1))] / sum_k [D_K(x_i, v_k)^(-1/(m-1))]
  - 中心点更新: v_j = [sum_i u_ij^m * K(x_i, v_j) * x_i] / [sum_i u_ij^m * K(x_i, v_j)]
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from nids.features.zeek_extractor import find_cpp_core_binary


@dataclass
class AfcmQualityMetrics:
    """AFCM++ 聚类质量评估指标。"""

    iterations: int
    converged: bool
    final_max_diff: float
    objective_value: float
    partition_coefficient: float
    partition_entropy: float
    xie_beni_index: float


class AfcmLayer(nn.Module):
    """可追踪导出至 ONNX 的纯张量 AFCM++ 模糊隶属度与核距离推理层。"""

    centers: torch.Tensor
    beta: torch.Tensor
    inv_m_minus_1: torch.Tensor

    def __init__(
        self,
        centers: torch.Tensor,
        beta: float,
        fuzziness: float,
    ) -> None:
        super().__init__()
        self.register_buffer("centers", centers.detach().clone().to(torch.float32))
        self.register_buffer("beta", torch.tensor(float(beta), dtype=torch.float32))
        self.register_buffer(
            "inv_m_minus_1",
            torch.tensor(1.0 / (float(fuzziness) - 1.0), dtype=torch.float32),
        )
        self.fuzziness = float(fuzziness)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """输入标准化特征张量 (B, D)，返回 (隶属度矩阵 U (B, C), 核距离矩阵 D_K (B, C))。"""
        # 使用 ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b 的稳定非负展开（全 ONNX 算子兼容）
        x_sq = torch.sum(x * x, dim=1, keepdim=True)  # (B, 1)
        c_sq = torch.sum(self.centers * self.centers, dim=1).unsqueeze(0)  # (1, C)
        dist_sq = torch.clamp(x_sq + c_sq - 2.0 * torch.matmul(x, self.centers.t()), min=0.0)

        # D_K = 1 - exp(-beta * d^2)，使用 clamp 防下溢/除零
        z = torch.clamp(self.beta * dist_sq, min=0.0, max=60.0)
        kernel_dist = 1.0 - torch.exp(-z)

        # 防奇异点归一化：min_dk / dk 恒位于 (0, 1]，杜绝幂运算溢出且无需动态分支（完美适配 ONNX）
        safe_dk = torch.clamp(kernel_dist, min=1e-7)
        min_dk = torch.min(safe_dk, dim=1, keepdim=True).values
        ratios = torch.clamp(min_dk / safe_dk, min=1e-7, max=1.0)
        weights = torch.pow(ratios, self.inv_m_minus_1)
        memberships = weights / torch.clamp(torch.sum(weights, dim=1, keepdim=True), min=1e-9)
        return memberships, kernel_dist


class AfcmClusterer:
    """支持 RTX GPU 加速与 C++20 `nids-core` 双后端的 AFCM++ 聚类器。"""

    def __init__(
        self,
        num_clusters: int = 8,
        fuzziness: float = 1.8,
        max_iter: int = 150,
        epsilon: float = 1e-5,
        beta_strategy: Literal["median", "variance"] = "median",
        init_method: Literal["kmeans++", "random"] = "kmeans++",
        seed: int = 42,
        device: str | torch.device = "auto",
    ) -> None:
        if num_clusters < 2:
            raise ValueError("num_clusters 必须 >= 2")
        if fuzziness <= 1.0:
            raise ValueError("fuzziness 必须 > 1.0")
        self.num_clusters = num_clusters
        self.fuzziness = fuzziness
        self.max_iter = max_iter
        self.epsilon = epsilon
        self.beta_strategy = beta_strategy
        self.init_method = init_method
        self.seed = seed

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.centers_: np.ndarray | None = None
        self.beta_: float = 1.0
        self.metrics_: AfcmQualityMetrics | None = None
        self.fitted_: bool = False

    def _compute_beta(self, x_t: torch.Tensor) -> float:
        mean = torch.mean(x_t, dim=0, keepdim=True)
        sq_dists = torch.sum((x_t - mean) ** 2, dim=1)
        if self.beta_strategy == "variance":
            avg_var = float(torch.mean(sq_dists).item())
            return 1.0 / avg_var if avg_var > 1e-12 else 1.0
        median_sq = float(torch.median(sq_dists).item())
        if median_sq <= 1e-12:
            avg_var = float(torch.mean(sq_dists).item())
            median_sq = avg_var if avg_var > 1e-12 else 1.0
        return 1.0 / median_sq

    def _init_centers(self, x_t: torch.Tensor) -> torch.Tensor:
        n, d = x_t.shape
        gen = torch.Generator(device=x_t.device)
        gen.manual_seed(self.seed)

        if self.init_method == "random":
            perm = torch.randperm(n, generator=gen, device=x_t.device)[: self.num_clusters]
            return x_t[perm].clone()

        # K-Means++ 向量化启发式初始化
        centers = torch.empty((self.num_clusters, d), dtype=x_t.dtype, device=x_t.device)
        first_idx = int(torch.randint(0, n, (1,), generator=gen, device=x_t.device).item())
        centers[0] = x_t[first_idx]

        min_dist_sq = torch.full((n,), float("inf"), dtype=x_t.dtype, device=x_t.device)
        for c_idx in range(1, self.num_clusters):
            diff = x_t - centers[c_idx - 1].unsqueeze(0)
            d2 = torch.sum(diff * diff, dim=1)
            min_dist_sq = torch.minimum(min_dist_sq, d2)
            probs = min_dist_sq / torch.clamp(torch.sum(min_dist_sq), min=1e-12)
            chosen = int(torch.multinomial(probs, 1, generator=gen).item())
            centers[c_idx] = x_t[chosen]
        return centers

    @staticmethod
    def _squared_distances(x_t: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        x_sq = torch.sum(x_t * x_t, dim=1, keepdim=True)
        c_sq = torch.sum(centers * centers, dim=1).unsqueeze(0)
        return torch.clamp(x_sq + c_sq - 2.0 * torch.matmul(x_t, centers.t()), min=0.0)

    def _compute_membership_tensor(
        self,
        x_t: torch.Tensor,
        centers: torch.Tensor,
        beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist_sq = self._squared_distances(x_t, centers)
        z = torch.clamp(beta * dist_sq, min=0.0, max=700.0)
        dk = -torch.expm1(-z)

        p = 1.0 / (self.fuzziness - 1.0)
        zero_mask = dk <= 1e-15
        has_zero = torch.any(zero_mask, dim=1, keepdim=True)

        safe_dk = torch.clamp(dk, min=1e-15)
        min_dk = torch.min(safe_dk, dim=1, keepdim=True).values
        weights = torch.pow(torch.clamp(min_dk / safe_dk, min=1e-15, max=1.0), p)
        u_regular = weights / torch.clamp(torch.sum(weights, dim=1, keepdim=True), min=1e-15)

        zero_float = zero_mask.to(x_t.dtype)
        u_zero = zero_float / torch.clamp(torch.sum(zero_float, dim=1, keepdim=True), min=1.0)
        u = torch.where(has_zero, u_zero, u_regular)
        return u, dk

    @torch.no_grad()
    def fit(
        self,
        x: np.ndarray,
        sample_size: int | None = None,
        use_cpp: bool = False,
        cpp_binary: str | Path | None = None,
    ) -> AfcmClusterer:
        """拟合 AFCM++ 聚类中心；可选择 PyTorch GPU 加速或 C++20 OpenMP 引擎。"""
        arr = np.asarray(x, dtype=np.float64)
        if sample_size is not None and len(arr) > sample_size:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(arr), size=sample_size, replace=False)
            arr = arr[idx]

        # 若明确要求使用 C++20 加速器且二进制文件存在，则调用 nids-core afcm-fit 并加载结果
        if use_cpp:
            bin_path = Path(cpp_binary) if cpp_binary is not None else find_cpp_core_binary()
            if bin_path is not None and bin_path.exists():
                return self._fit_via_cpp(arr, bin_path)

        x_t = torch.from_numpy(arr).to(device=self.device, dtype=torch.float64)
        beta = self._compute_beta(x_t)
        centers = self._init_centers(x_t)
        u, dk = self._compute_membership_tensor(x_t, centers, beta)

        converged = False
        max_diff = float("inf")
        iters = 0

        for it in range(1, self.max_iter + 1):
            iters = it
            dist_sq = self._squared_distances(x_t, centers)
            k_sim = torch.exp(-torch.clamp(beta * dist_sq, min=0.0, max=700.0))
            weights = torch.pow(u, self.fuzziness) * k_sim  # (N, C)

            denom = torch.sum(weights, dim=0, keepdim=True).t()  # (C, 1)
            numer = torch.matmul(weights.t(), x_t)  # (C, D)
            valid = denom > 1e-12
            next_centers = torch.where(valid, numer / torch.clamp(denom, min=1e-12), centers)

            next_u, dk = self._compute_membership_tensor(x_t, next_centers, beta)
            max_diff = float(torch.max(torch.abs(next_u - u)).item())
            centers = next_centers
            u = next_u

            if max_diff <= self.epsilon:
                converged = True
                break

        # 计算聚类有效性指标
        n = x_t.shape[0]
        obj = float(torch.sum(torch.pow(u, self.fuzziness) * dk).item())
        pc = float(torch.sum(u * u).item() / n)
        pe = float(-torch.sum(u * torch.log(torch.clamp(u, min=1e-15))).item() / n)

        c_dist_sq = self._squared_distances(centers, centers)
        c_dk = -torch.expm1(-torch.clamp(beta * c_dist_sq, min=0.0, max=700.0))
        eye_mask = torch.eye(self.num_clusters, dtype=torch.bool, device=self.device)
        c_dk = c_dk.masked_fill(eye_mask, float("inf"))
        min_center_dk = float(torch.min(c_dk).item())
        xb = obj / (n * max(min_center_dk, 1e-12))

        self.centers_ = centers.cpu().numpy().astype(np.float64)
        self.beta_ = float(beta)
        self.metrics_ = AfcmQualityMetrics(
            iterations=iters,
            converged=converged,
            final_max_diff=max_diff,
            objective_value=obj,
            partition_coefficient=pc,
            partition_entropy=pe,
            xie_beni_index=xb,
        )
        self.fitted_ = True
        return self

    def _fit_via_cpp(self, arr: np.ndarray, binary: Path) -> AfcmClusterer:
        """通过临时文件桥接调用编译后的 C++20 `nids-core afcm-fit` 高速 OpenMP 引擎。"""
        with tempfile.TemporaryDirectory(prefix="nids_afcm_") as tmpdir:
            csv_path = Path(tmpdir) / "train.csv"
            json_path = Path(tmpdir) / "afcm.json"
            np.savetxt(csv_path, arr, delimiter=",", fmt="%.10g")
            subprocess.run(
                [
                    str(binary),
                    "afcm-fit",
                    "--input",
                    str(csv_path),
                    "--output",
                    str(json_path),
                    "--clusters",
                    str(self.num_clusters),
                    "--fuzziness",
                    str(self.fuzziness),
                    "--max-iter",
                    str(self.max_iter),
                    "--epsilon",
                    str(self.epsilon),
                    "--beta-strategy",
                    self.beta_strategy,
                    "--seed",
                    str(self.seed),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            loaded = AfcmClusterer.load_json(json_path, device=self.device)
            self.centers_ = loaded.centers_
            self.beta_ = loaded.beta_
            self.metrics_ = loaded.metrics_
            self.fitted_ = True
            return self

    @torch.no_grad()
    def predict_membership(
        self,
        x: np.ndarray,
        batch_size: int = 32768,
    ) -> tuple[np.ndarray, np.ndarray]:
        """分批预测样本的隶属度矩阵 U (N, C) 与高斯核距离矩阵 D_K (N, C)。"""
        if not self.fitted_ or self.centers_ is None:
            raise RuntimeError("AfcmClusterer 尚未拟合，请先调用 fit()")

        arr = np.asarray(x, dtype=np.float64)
        centers_t = torch.from_numpy(self.centers_).to(device=self.device, dtype=torch.float64)
        u_chunks: list[np.ndarray] = []
        dk_chunks: list[np.ndarray] = []

        for start in range(0, len(arr), batch_size):
            batch = torch.from_numpy(arr[start : start + batch_size]).to(
                device=self.device, dtype=torch.float64
            )
            u_b, dk_b = self._compute_membership_tensor(batch, centers_t, self.beta_)
            u_chunks.append(u_b.cpu().numpy())
            dk_chunks.append(dk_b.cpu().numpy())

        return (
            np.vstack(u_chunks).astype(np.float32),
            np.vstack(dk_chunks).astype(np.float32),
        )

    def to_torch_layer(self) -> AfcmLayer:
        """导出为可嵌入 PyTorch / ONNX 图的 `AfcmLayer` 模块。"""
        if not self.fitted_ or self.centers_ is None:
            raise RuntimeError("AfcmClusterer 尚未拟合")
        return AfcmLayer(
            centers=torch.from_numpy(self.centers_.astype(np.float32)),
            beta=self.beta_,
            fuzziness=self.fuzziness,
        )

    def save_json(self, path: str | Path) -> Path:
        """导出为与 C++20 `AfcmEngine::load_json` 100% 互通的 JSON 模型文件。"""
        if not self.fitted_ or self.centers_ is None:
            raise RuntimeError("AfcmClusterer 尚未拟合，无法保存")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_dict = (
            {
                "iterations": self.metrics_.iterations,
                "converged": self.metrics_.converged,
                "final_max_diff": self.metrics_.final_max_diff,
                "objective_value": self.metrics_.objective_value,
                "partition_coefficient": self.metrics_.partition_coefficient,
                "partition_entropy": self.metrics_.partition_entropy,
                "xie_beni_index": self.metrics_.xie_beni_index,
            }
            if self.metrics_ is not None
            else {}
        )
        payload = {
            "format_version": "2.0",
            "num_clusters": int(self.num_clusters),
            "num_features": int(self.centers_.shape[1]),
            "fuzziness": float(self.fuzziness),
            "epsilon": float(self.epsilon),
            "beta": float(self.beta_),
            "beta_strategy": self.beta_strategy,
            "metrics": metrics_dict,
            "centers": self.centers_.tolist(),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(
        cls,
        path: str | Path,
        device: str | torch.device = "auto",
    ) -> AfcmClusterer:
        """从 C++20 或 Python 导出的 JSON 模型文件恢复 AFCM++ 聚类器。"""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        clusterer = cls(
            num_clusters=int(payload["num_clusters"]),
            fuzziness=float(payload["fuzziness"]),
            epsilon=float(payload.get("epsilon", 1e-5)),
            beta_strategy=payload.get("beta_strategy", "median"),
            device=device,
        )
        clusterer.beta_ = float(payload["beta"])
        clusterer.centers_ = np.asarray(payload["centers"], dtype=np.float64)
        m = payload.get("metrics") or {}
        if m:
            clusterer.metrics_ = AfcmQualityMetrics(
                iterations=int(m.get("iterations", 0)),
                converged=bool(m.get("converged", True)),
                final_max_diff=float(m.get("final_max_diff", 0.0)),
                objective_value=float(m.get("objective_value", 0.0)),
                partition_coefficient=float(m.get("partition_coefficient", 0.0)),
                partition_entropy=float(m.get("partition_entropy", 0.0)),
                xie_beni_index=float(m.get("xie_beni_index", 0.0)),
            )
        clusterer.fitted_ = True
        return clusterer
