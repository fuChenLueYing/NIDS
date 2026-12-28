"""特征工程与 76 维零碰撞规范特征体系包导出接口。"""

from nids.features.preprocessor import FlowFeaturePreprocessor
from nids.features.schema import (
    CANONICAL_CLASSES,
    CANONICAL_FEATURE_DIM,
    CANONICAL_FEATURES,
    CLASS_MITRE_ATTCK,
    CLASS_SEVERITY,
    CLASS_TO_ID,
    FEATURE_GROUP_SLICES,
    FEATURE_GROUPS,
    ID_TO_CLASS,
    LEGACY_11_FEATURE_INDICES,
    encode_conn_state,
    encode_protocol,
    encode_service,
    fnv1a_hash_bucket,
)
from nids.features.zeek_extractor import (
    FlowMetadata,
    ZeekStreamExtractor,
    extract_zeek_via_cpp,
    find_cpp_core_binary,
)

__all__ = [
    "CANONICAL_CLASSES",
    "CANONICAL_FEATURE_DIM",
    "CANONICAL_FEATURES",
    "CLASS_MITRE_ATTCK",
    "CLASS_SEVERITY",
    "CLASS_TO_ID",
    "FEATURE_GROUPS",
    "FEATURE_GROUP_SLICES",
    "ID_TO_CLASS",
    "LEGACY_11_FEATURE_INDICES",
    "FlowFeaturePreprocessor",
    "FlowMetadata",
    "ZeekStreamExtractor",
    "encode_conn_state",
    "encode_protocol",
    "encode_service",
    "extract_zeek_via_cpp",
    "find_cpp_core_binary",
    "fnv1a_hash_bucket",
]
