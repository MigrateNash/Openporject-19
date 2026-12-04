"""Build a small train sample for local smoke tests.

Full training should use ``python -m src.preprocess --split train``.  This
script only samples the first N raw parquet rows so CPU smoke tests are fast.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.config import PROCESSED_DIR, RAW_DIR
from src.preprocess import first_sentence, is_leaked, strip_docstring


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "train_sample.jsonl")
    args = parser.parse_args()

    frame = pq.read_table(RAW_DIR / "train.parquet").slice(0, args.n).to_pandas()
    stats = Counter(raw=len(frame))
    records = []
    for row in frame.itertuples(index=False):
        query = first_sentence(row.func_documentation_string or "")
        code, removed, _ = strip_docstring(row.whole_func_string or "")
        if len(query.split()) < 3:
            stats["drop_short_query"] += 1
            continue
        if not (50 <= len(code) <= 4000):
            stats["drop_code_length"] += 1
            continue
        if is_leaked(query, code):
            stats["drop_leak"] += 1
            continue
        record_id = hashlib.sha1(
            f"{row.repository_name}|{row.func_path_in_repository}|{row.func_name}|{code}".encode("utf-8")
        ).hexdigest()[:16]
        records.append(
            {
                "id": record_id,
                "query": query,
                "code": code,
                "repository": row.repository_name,
                "func_name": row.func_name,
                "url": row.func_code_url,
                "docstring_removed": removed,
            }
        )
    stats["kept"] = len(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(dict(stats), indent=2))
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
