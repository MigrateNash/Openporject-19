"""Instrument one row to find which preprocessing step hangs."""
from __future__ import annotations

import argparse

import pyarrow.parquet as pq

from src.config import RAW_DIR
from src.preprocess import first_sentence, is_leaked, strip_docstring


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, required=True)
    args = parser.parse_args()
    row = (
        pq.read_table(
            RAW_DIR / "train.parquet",
            columns=["whole_func_string", "func_documentation_string"],
        )
        .slice(args.row, 1)
        .to_pandas()
        .iloc[0]
    )
    code = row["whole_func_string"] or ""
    doc = row["func_documentation_string"] or ""
    print("start first_sentence", flush=True)
    query = first_sentence(doc)
    print("done first_sentence", repr(query), flush=True)
    print("start strip_docstring", flush=True)
    cleaned, removed, mode = strip_docstring(code)
    print("done strip_docstring", removed, mode, len(cleaned), flush=True)
    print("start is_leaked", flush=True)
    leaked = is_leaked(query, cleaned)
    print("done is_leaked", leaked, flush=True)


if __name__ == "__main__":
    main()
