"""多数据集适配器抽象基类与跨数据集联合融合工具。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from nids.features.schema import CANONICAL_CLASSES, CANONICAL_FEATURE_DIM, CANONICAL_FEATURES


@dataclass
class DatasetBundle:
    """标准化训练/测试数据集容器（支持原生 NaN 缺失值语义）。"""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    class_names: list[str] = field(default_factory=lambda: list(CANONICAL_CLASSES))
    dataset_name: str = "custom"
    raw_label_counts: dict[str, int] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def num_features(self) -> int:
        return int(self.x_train.shape[1])

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


class BaseDatasetAdapter(ABC):
    """统一入侵检测数据集适配器接口。"""

    name: str = "base"

    @abstractmethod
    def load(
        self,
        data_dir: str | Path,
        mode: Literal["canonical", "native"] = "canonical",
        max_samples_per_split: int | None = None,
        seed: int = 42,
    ) -> DatasetBundle:
        """加载并转换数据集为统一的训练/测试矩阵。"""


def combine_canonical_bundles(
    bundles: list[DatasetBundle],
    seed: int = 42,
) -> DatasetBundle:
    """将多个映射至 76 维零碰撞规范特征空间的异构数据集融合为统一联合训练集与测试集。"""
    if not bundles:
        raise ValueError("combine_canonical_bundles 至少需要一个 DatasetBundle")

    ref_features = list(CANONICAL_FEATURES)
    for b in bundles:
        if b.feature_names != ref_features:
            raise ValueError(
                f"数据集 {b.dataset_name} 未使用 {CANONICAL_FEATURE_DIM} 维 canonical 特征空间，无法直接联合"
            )

    rng = np.random.default_rng(seed)
    x_train = np.vstack([b.x_train for b in bundles]).astype(np.float32, copy=False)
    y_train = np.concatenate([b.y_train for b in bundles]).astype(np.int64, copy=False)
    x_test = np.vstack([b.x_test for b in bundles]).astype(np.float32, copy=False)
    y_test = np.concatenate([b.y_test for b in bundles]).astype(np.int64, copy=False)

    train_perm = rng.permutation(len(y_train))
    test_perm = rng.permutation(len(y_test))

    merged_counts: dict[str, int] = {}
    for b in bundles:
        for k, v in b.raw_label_counts.items():
            merged_counts[f"{b.dataset_name}:{k}"] = v

    return DatasetBundle(
        x_train=x_train[train_perm],
        y_train=y_train[train_perm],
        x_test=x_test[test_perm],
        y_test=y_test[test_perm],
        feature_names=ref_features,
        class_names=list(CANONICAL_CLASSES),
        dataset_name="+".join(b.dataset_name for b in bundles),
        raw_label_counts=merged_counts,
    )
