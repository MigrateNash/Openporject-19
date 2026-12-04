"""Isolate which part of strip_docstring hangs on one raw row."""
from __future__ import annotations

import argparse
import ast
import textwrap
import warnings

import pyarrow.parquet as pq

from src.config import RAW_DIR
from src.preprocess import DOCSTRING_RE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, required=True)
    args = parser.parse_args()
    code = (
        pq.read_table(RAW_DIR / "train.parquet", columns=["whole_func_string"])
        .slice(args.row, 1)
        .to_pandas()
        .iloc[0, 0]
        or ""
    )
    print("start dedent", flush=True)
    source = textwrap.dedent(code).strip("\n")
    print(f"dedent done chars={len(source)}", flush=True)
    print("start ast", flush=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(source)
        print("ast ok", flush=True)
    except SyntaxError as exc:
        print(f"ast syntax error: {exc}", flush=True)
    print("start regex", flush=True)
    cleaned = DOCSTRING_RE.sub("", source, count=1)
    print(f"regex done chars={len(cleaned)}", flush=True)


if __name__ == "__main__":
    main()
