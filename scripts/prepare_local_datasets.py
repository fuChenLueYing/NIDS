"""零落盘流式数据预处理脚本：直接从本地原始归档提取三大数据集为极简压缩 float32 NPZ 缓存。

设计原则（极致节省磁盘空间）：
  - UNSW-NB15 (45MB CSV)        -> 直接解析生成 `data/processed/unsw_nb15_canonical.npz` (~12 MB)
  - CIC-DDoS2019 (31GB 原始CSV) -> 直接流式读取 `CSV-01-12.zip`(训练日) 与 `CSV-03-11.zip`(测试日)，
                                   0 字节原始 CSV 解压落盘，输出紧凑 `cicddos2019_canonical.npz` (~18 MB)
  - CIC-IDS-2018 (6.9GB 原始CSV)-> 直接流式读取 `archive.zip` 全部 10 天流量，按子攻击分层抽样，
                                   0 字节原始 CSV 解压落盘，输出紧凑 `cicids2018_canonical.npz` (~20 MB)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from rich.console import Console

from nids.datasets import (
    CicDdos2019Adapter,
    CicIds2018Adapter,
    UnswNb15Adapter,
    save_processed_bundle_npz,
)

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="零解压流式构建三数据集紧凑 NPZ 缓存")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(r"C:\Users\LLJ\Desktop\sjj"),
        help="包含 UNSW_NB15 / CIC-DDoS2019 / CIC-IDS-2018 的源目录",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="紧凑 NPZ 缓存输出目录",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src_root: Path = args.source_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. UNSW-NB15 (完整 175,341 训练 / 82,332 测试)
    t0 = time.perf_counter()
    console.rule("[bold cyan][1/3] 处理 UNSW-NB15 (官方全量训练/测试集)")
    unsw_dir = src_root / "UNSW_NB15"
    unsw_bundle = UnswNb15Adapter().load(data_dir=unsw_dir, mode="canonical", seed=args.seed)
    p_unsw = save_processed_bundle_npz(unsw_bundle, out_dir / "unsw_nb15_canonical.npz")
    console.print(
        f"[green]✓ UNSW-NB15 完成[/green]: train={len(unsw_bundle.y_train):,}, "
        f"test={len(unsw_bundle.y_test):,}, size={p_unsw.stat().st_size / 1e6:.2f} MB, "
        f"time={time.perf_counter() - t0:.1f}s\n  原始类别计数: {unsw_bundle.raw_label_counts}"
    )

    # 2. CIC-DDoS2019 (零落盘流式读取 01-12 训练日 & 03-11 测试日 Zip)
    t1 = time.perf_counter()
    console.rule("[bold cyan][2/3] 流式处理 CIC-DDoS2019 (01-12 训练日 / 03-11 测试日，零解压落盘)")
    ddos_dir = src_root / "CIC-DDoS2019"
    ddos_bundle = CicDdos2019Adapter().load(
        data_dir=ddos_dir,
        mode="canonical",
        max_samples_per_split=160000,
        seed=args.seed,
    )
    p_ddos = save_processed_bundle_npz(ddos_bundle, out_dir / "cicddos2019_canonical.npz")
    console.print(
        f"[green]✓ CIC-DDoS2019 完成[/green]: train={len(ddos_bundle.y_train):,}, "
        f"test={len(ddos_bundle.y_test):,}, size={p_ddos.stat().st_size / 1e6:.2f} MB, "
        f"time={time.perf_counter() - t1:.1f}s\n  原始类别计数: {ddos_bundle.raw_label_counts}"
    )

    # 3. CIC-IDS-2018 (零落盘流式读取 archive.zip 全部 10 天流量)
    t2 = time.perf_counter()
    console.rule("[bold cyan][3/3] 流式处理 CIC-IDS-2018 (10 天多攻击全谱系，零解压落盘)")
    ids18_dir = src_root / "CIC-IDS-2018"
    ids18_bundle = CicIds2018Adapter().load(
        data_dir=ids18_dir,
        mode="canonical",
        max_samples_per_split=200000,
        seed=args.seed,
    )
    p_ids18 = save_processed_bundle_npz(ids18_bundle, out_dir / "cicids2018_canonical.npz")
    console.print(
        f"[green]✓ CIC-IDS-2018 完成[/green]: train={len(ids18_bundle.y_train):,}, "
        f"test={len(ids18_bundle.y_test):,}, size={p_ids18.stat().st_size / 1e6:.2f} MB, "
        f"time={time.perf_counter() - t2:.1f}s\n  原始类别计数: {ids18_bundle.raw_label_counts}"
    )

    total_mb = sum(p.stat().st_size for p in (p_unsw, p_ddos, p_ids18)) / 1e6
    console.print(
        f"\n[bold green]全部 3 大数据集处理完毕！共占用项目空间仅 {total_mb:.2f} MB（相比 38 GB 原始解压节省 99.8%+ 磁盘空间）[/bold green]"
    )


if __name__ == "__main__":
    main()
