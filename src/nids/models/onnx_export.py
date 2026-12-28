"""ONNX 单文件导出、完整性校验与 ONNX Runtime 推理封装。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto

from nids.models.afcm_moe import AfcmMoeModel


def is_valid_onnx_artifact(onnx_path: str | Path) -> bool:
    """检查 ONNX 文件是否存在、结构可解析，且所有引用的外部权重 sidecar 文件完整存在。"""
    p = Path(onnx_path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        model = onnx.load_model(str(p), load_external_data=False)
    except Exception:  # noqa: BLE001
        return False

    base_dir = p.parent.resolve()

    def _check_graph(graph: Any) -> bool:
        for tensor in graph.initializer:
            if tensor.data_location == TensorProto.EXTERNAL:
                loc = ""
                for entry in tensor.external_data:
                    if entry.key == "location":
                        loc = entry.value
                        break
                if not loc:
                    return False
                ext_path = (base_dir / loc).resolve()
                try:
                    ext_path.relative_to(base_dir)
                except ValueError:
                    return False
                if not ext_path.is_file() or ext_path.stat().st_size == 0:
                    return False
        for node in graph.node:
            for attr in node.attribute:
                if attr.HasField("g") and not _check_graph(attr.g):
                    return False
                for sub_g in attr.graphs:
                    if not _check_graph(sub_g):
                        return False
        return True

    return _check_graph(model.graph)


def export_model_to_onnx(
    model: AfcmMoeModel,
    onnx_path: str | Path,
    opset_version: int = 18,
    verify: bool = True,
) -> tuple[Path, float]:
    """将完整的三阶段 AFCM-MoE 模型（含 Stage I AFCM 核聚类层）导出为真正单文件 ONNX。

    Returns:
        (onnx 文件路径, PyTorch 与 ONNX Runtime 概率输出最大绝对误差)
    """
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stale_sidecar = out_path.with_name(out_path.name + ".data")
    if stale_sidecar.exists():
        stale_sidecar.unlink()

    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(4, model_cpu.in_features, dtype=torch.float32)

    batch_dim = torch.export.Dim("batch_size", min=1, max=65536)
    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(out_path),
        opset_version=opset_version,
        input_names=["features"],
        output_names=["logits", "probs", "memberships", "min_kernel_dist"],
        dynamic_shapes=({0: batch_dim},),
        dynamo=True,
        external_data=False,
    )

    max_diff = 0.0
    if verify:
        with torch.no_grad():
            _, pt_probs, pt_u, pt_dk = model_cpu(dummy)
        session = OnnxNidsSession(out_path)
        _, ort_probs, ort_u, ort_dk = session.predict(dummy.numpy())
        max_diff = float(
            max(
                np.max(np.abs(pt_probs.numpy() - ort_probs)),
                np.max(np.abs(pt_u.numpy() - ort_u)),
                np.max(np.abs(pt_dk.numpy() - ort_dk)),
            )
        )
        if max_diff > 1e-3:
            raise RuntimeError(f"ONNX 导出数值偏差过大: max_diff={max_diff:.6f}")

    return out_path, max_diff


class OnnxNidsSession:
    """高性能 ONNX Runtime 推理会话（生产部署零 PyTorch 运行时依赖）。"""

    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None) -> None:
        self.onnx_path = Path(onnx_path)
        if providers is None:
            avail = ort.get_available_providers()
            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def predict(
        self,
        features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """批量推理，返回 (logits, probs, memberships, min_kernel_dist)。"""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        logits, probs, memberships, min_dk = self.session.run(None, {self.input_name: arr})
        return logits, probs, memberships, min_dk
