"""AFCM++ 核模糊聚类单元测试（涵盖数学不变量、奇异点安全与 C++20/Python 跨语言一致性）。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from nids.features.zeek_extractor import find_cpp_core_binary
from nids.models.afcm import AfcmClusterer


def _make_clustered_data(n: int = 450, d: int = 12, k: int = 3, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chunks = []
    for i in range(k):
        center = np.full(d, i * 4.5, dtype=np.float64)
        chunks.append(rng.normal(loc=center, scale=0.35, size=(n // k, d)))
    return np.vstack(chunks)


def test_afcm_partition_and_non_two_fuzziness() -> None:
    """验证修复旧版 afcm.c 漏洞：m != 2 时每行隶属度之和仍严格等于 1，且无 NaN。"""
    x = _make_clustered_data()
    for m in (1.5, 1.8, 2.5):
        afcm = AfcmClusterer(num_clusters=3, fuzziness=m, max_iter=100, epsilon=1e-6, device="cpu")
        afcm.fit(x)
        u, dk = afcm.predict_membership(x)

        assert afcm.fitted_
        assert afcm.metrics_ is not None and afcm.metrics_.converged
        assert np.all(np.isfinite(u)) and np.all(u >= 0.0) and np.all(u <= 1.0)
        assert np.allclose(np.sum(u, axis=1), 1.0, atol=1e-5)
        assert np.all(dk >= 0.0) and np.all(dk <= 1.0)
        assert afcm.metrics_.partition_coefficient > 0.70


def test_afcm_zero_distance_singularity_safety() -> None:
    """当输入样本精确重合于聚类中心时不得发生除零 NaN，隶属度应精确为 1.0。"""
    x = _make_clustered_data()
    afcm = AfcmClusterer(num_clusters=3, fuzziness=1.8, device="cpu").fit(x)
    assert afcm.centers_ is not None

    u_centers, dk_centers = afcm.predict_membership(afcm.centers_)
    assert np.all(np.isfinite(u_centers))
    assert np.allclose(np.diag(u_centers), 1.0, atol=1e-5)
    assert np.allclose(np.diag(dk_centers), 0.0, atol=1e-6)


def test_afcm_cpp_python_numerical_parity(tmp_path: Path) -> None:
    """验证 C++20 `nids-core.exe` 导出的 AFCM++ JSON 模型与 PyTorch 端推理结果完全一致。"""
    cpp_bin = find_cpp_core_binary()
    if cpp_bin is None:
        pytest.skip("未检测到已编译的 nids-core 可执行文件")

    x = _make_clustered_data(n=300, d=10, k=3, seed=99)
    csv_in = tmp_path / "x.csv"
    model_json = tmp_path / "afcm_cpp.json"
    u_cpp_csv = tmp_path / "u_cpp.csv"
    np.savetxt(csv_in, x, delimiter=",", fmt="%.10g")

    subprocess.run(
        [
            str(cpp_bin),
            "afcm-fit",
            "--input",
            str(csv_in),
            "--output",
            str(model_json),
            "--membership-out",
            str(u_cpp_csv),
            "--clusters",
            "3",
            "--fuzziness",
            "1.8",
            "--seed",
            "42",
        ],
        check=True,
    )

    u_cpp = np.loadtxt(u_cpp_csv, delimiter=",")
    loaded_py = AfcmClusterer.load_json(model_json, device="cpu")
    u_py, _ = loaded_py.predict_membership(x)

    max_diff = float(np.max(np.abs(u_cpp - u_py)))
    assert max_diff < 1e-5, f"C++20 与 Python AFCM++ 隶属度存在偏差: {max_diff}"
