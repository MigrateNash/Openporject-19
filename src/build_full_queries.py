"""Build full-docstring query files without touching the existing processed data.

Existing processed records contain the first-line ``query``, ``url`` and
``code``.  Full docstrings are mapped from the raw parquet by ``func_code_url``.
Outputs are separate files:

  data/processed/{split}_full.jsonl   query = full docstring
  data/processed/{split}_first.jsonl  query = first line, same records
  data/processed/{split}_full_stats.json

The original {split}.jsonl is only read, never overwritten.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR
from src.preprocess import is_leaked


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def raw_docstrings(split: str) -> dict[str, str]:
    frame = pd.read_parquet(
        RAW_DIR / f"{split}.parquet",
        columns=["func_code_url", "func_documentation_string"],
    )
    mapping: dict[str, str] = {}
    for url, doc in zip(frame["func_code_url"], frame["func_documentation_string"]):
        if url not in mapping:
            mapping[url] = doc or ""
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", default=["test", "validation"])
    parser.add_argument("--min-words", type=int, default=3)
    args = parser.parse_args()

    for split in args.split:
        source = PROCESSED_DIR / f"{split}.jsonl"
        records = load_jsonl(source)
        docstrings = raw_docstrings(split)
        stats = Counter(total=len(records))
        full_records = []
        first_records = []
        for record in records:
            full = (record.get("docstring_full") or docstrings.get(record.get("url", ""), "")).strip()
            if not full:
                stats["drop_empty_docstring"] += 1
                continue
            if len(full.split()) < args.min_words:
                stats["drop_short_docstring"] += 1
                continue
            if is_leaked(full, record["code"]):
                stats["drop_leak"] += 1
                continue
            full_records.append({**record, "query": full})
            first_records.append(record)
            stats["kept"] += 1

        full_path = PROCESSED_DIR / f"{split}_full.jsonl"
        first_path = PROCESSED_DIR / f"{split}_first.jsonl"
        with full_path.open("w", encoding="utf-8") as handle:
            for record in full_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        with first_path.open("w", encoding="utf-8") as handle:
            for record in first_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        stats_path = PROCESSED_DIR / f"{split}_full_stats.json"
        stats_path.write_text(json.dumps(dict(stats), indent=2), encoding="utf-8")
        print(f"{split}: {stats['kept']}/{stats['total']} kept -> {full_path}")
        print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
