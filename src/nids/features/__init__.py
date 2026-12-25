"""特征工程子模块导出。"""

from nids.features.preprocessor import FlowFeaturePreprocessor
from nids.features.schema import (
    CANONICAL_CLASSES,
    CANONICAL_FEATURE_DIM,
    CANONICAL_FEATURES,
    CLASS_SEVERITY,
    CLASS_TO_ID,
    FEATURE_GROUPS,
    ID_TO_CLASS,
    LEGACY_11_FEATURE_INDICES,
)
from nids.features.zeek_extractor import (
    ZeekStreamExtractor,
    extract_zeek_via_cpp,
    find_cpp_core_binary,
)

__all__ = [
    "CANONICAL_CLASSES",
    "CANONICAL_FEATURE_DIM",
    "CANONICAL_FEATURES",
    "CLASS_SEVERITY",
    "CLASS_TO_ID",
    "FEATURE_GROUPS",
    "ID_TO_CLASS",
    "LEGACY_11_FEATURE_INDICES",
    "FlowFeaturePreprocessor",
    "ZeekStreamExtractor",
    "extract_zeek_via_cpp",
    "find_cpp_core_binary",
]
