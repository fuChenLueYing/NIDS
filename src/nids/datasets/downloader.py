"""公开基准数据集自动下载与缓存管理器（UNSW-NB15 / CICDDoS2019 / CIC-IDS2017）。"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import httpx
from rich.console import Console

from nids import __version__
from nids.config import load_datasets_config

console = Console()


def _download_file(urls: Iterable[str], dest: Path, timeout_sec: float = 120.0) -> Path:
    """支持多镜像容灾的流式文件下载（断点/已有缓存自动跳过）。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        console.print(f"[green]✓ 已缓存[/green] {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    last_err: Exception | None = None
    for url in urls:
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        try:
            console.print(f"[cyan]↓ 下载中[/cyan] {dest.name} <- {url}")
            with httpx.stream(
                "GET",
                url,
                follow_redirects=True,
                timeout=httpx.Timeout(timeout_sec, connect=20.0),
                headers={"User-Agent": f"NIDS/{__version__}"},
            ) as resp:
                resp.raise_for_status()
                total = 0
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1 << 16):
                        fh.write(chunk)
                        total += len(chunk)
            if total < 512:
                raise RuntimeError(f"下载文件异常过小 ({total} bytes)")
            tmp_path.replace(dest)
            console.print(f"[green]✓ 下载完成[/green] {dest.name} ({total / 1e6:.2f} MB)")
            return dest
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            console.print(f"[yellow]! 镜像失败[/yellow] {url}: {exc}")

    raise RuntimeError(f"全部镜像下载失败 ({dest.name}): {last_err}")


def download_dataset(
    dataset_name: str,
    config_path: str | Path = "configs/datasets.yaml",
    max_files: int | None = None,
) -> Path:
    """根据 `configs/datasets.yaml` 下载指定数据集至本地缓存目录。"""
    cfg = load_datasets_config(config_path)
    ds_cfg = cfg.get("datasets", {}).get(dataset_name)
    if ds_cfg is None:
        raise ValueError(f"未知数据集名称: {dataset_name}，可选: unsw_nb15, cicddos2019, cicids2017")

    local_dir = Path(ds_cfg["local_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)
    mirrors = ds_cfg.get("mirrors", {})

    if dataset_name == "unsw_nb15":
        _download_file(mirrors["train_csv"], local_dir / "UNSW_NB15_training-set.csv")
        _download_file(mirrors["test_csv"], local_dir / "UNSW_NB15_testing-set.csv")
        return local_dir

    parquet_items = mirrors.get("parquet_files", [])
    if max_files is not None:
        parquet_items = parquet_items[:max_files]

    downloaded = 0
    for item in parquet_items:
        try:
            _download_file([item["url"]], local_dir / item["name"])
            downloaded += 1
        except RuntimeError as exc:
            console.print(f"[yellow]! 跳过不可用分片[/yellow] {item['name']}: {exc}")

    if downloaded == 0:
        raise RuntimeError(f"数据集 {dataset_name} 未能成功下载任何分片，请检查网络连接或镜像配置。")
    return local_dir
