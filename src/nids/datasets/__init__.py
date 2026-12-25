"""多数据集适配模块导出（UNSW-NB15 / CIC-DDoS2019 / CIC-IDS-2018 / CIC-IDS2017）。"""

from nids.datasets.base import BaseDatasetAdapter, DatasetBundle, combine_canonical_bundles
from nids.datasets.cicddos2019 import (
    CicDdos2019Adapter,
    load_processed_bundle_npz,
    save_processed_bundle_npz,
    stream_sample_cic_zip_to_canonical,
)
from nids.datasets.cicids2017 import CicIds2017Adapter
from nids.datasets.cicids2018 import CicIds2018Adapter
from nids.datasets.downloader import download_dataset
from nids.datasets.synthetic import (
    build_synthetic_bundle,
    generate_zeek_records,
    write_sample_zeek_jsonl,
)
from nids.datasets.unsw_nb15 import UnswNb15Adapter

__all__ = [
    "BaseDatasetAdapter",
    "DatasetBundle",
    "combine_canonical_bundles",
    "UnswNb15Adapter",
    "CicDdos2019Adapter",
    "CicIds2018Adapter",
    "CicIds2017Adapter",
    "load_processed_bundle_npz",
    "save_processed_bundle_npz",
    "stream_sample_cic_zip_to_canonical",
    "download_dataset",
    "build_synthetic_bundle",
    "generate_zeek_records",
    "write_sample_zeek_jsonl",
]
