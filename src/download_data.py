"""Download CodeSearchNet Python parquet files from the Hugging Face mirror."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

from src.config import DATASET_ID, HF_ENDPOINT, RAW_DIR, SPLIT_FILES


def download_split(split: str, force: bool = False) -> Path:
    filename = SPLIT_FILES[split]
    target = RAW_DIR / filename.replace("-00000-of-00001", "")
    if target.exists() and target.stat().st_size > 1_000_000 and not force:
        print(f"{split}: already present ({target.stat().st_size / 1e6:.1f} MB)")
        return target

    url = f"{HF_ENDPOINT}/datasets/{DATASET_ID}/resolve/main/python/{filename}"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"{split}: downloading {url}")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    handle.write(chunk)
    if partial.stat().st_size < 1_000_000:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{split}: downloaded file is unexpectedly small")
    partial.replace(target)
    print(f"{split}: saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", default=["test", "validation"], choices=list(SPLIT_FILES))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        for split in args.split:
            download_split(split, args.force)
    except requests.RequestException as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
