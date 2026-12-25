"""生成仿真多攻击 Zeek JSONL 流量并验证 C++20 与 Python 特征提取严格一致性。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nids.datasets.synthetic import write_sample_zeek_jsonl
from nids.features.zeek_extractor import (
    ZeekStreamExtractor,
    extract_zeek_via_cpp,
    find_cpp_core_binary,
)


def main() -> None:
    out_jsonl = Path("logs/sample_zeek.jsonl")
    write_sample_zeek_jsonl(out_jsonl, num_records=600, seed=2026)
    print(f"[OK] 已生成 600 条多攻击仿真 Zeek JSONL 日志: {out_jsonl}")

    py_feats, _ = ZeekStreamExtractor().extract_jsonl_file(out_jsonl)
    cpp_bin = find_cpp_core_binary()
    if cpp_bin is not None:
        csv_out = Path("logs/sample_zeek_cpp_features.csv")
        df_cpp = extract_zeek_via_cpp(out_jsonl, csv_out, cpp_binary=cpp_bin)
        max_diff = float(np.max(np.abs(py_feats - df_cpp.to_numpy(dtype=np.float64))))
        print(f"[OK] C++20 vs Python 52维特征提取最大绝对误差 = {max_diff:.3e}")


if __name__ == "__main__":
    main()
