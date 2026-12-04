"""Print metadata for one raw train row without parsing it."""
from __future__ import annotations

import argparse

import pyarrow.parquet as pq

from src.config import RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, required=True)
    parser.add_argument("--context", type=int, default=120)
    args = parser.parse_args()

    table = pq.read_table(
        RAW_DIR / "train.parquet",
        columns=["whole_func_string", "func_documentation_string", "repository_name", "func_name", "func_code_url"],
    ).slice(args.row, 1)
    row = table.to_pandas().iloc[0]
    code = row["whole_func_string"] or ""
    doc = row["func_documentation_string"] or ""
    lines = code.splitlines()
    lengths = [len(line) for line in lines]
    print(f"row={args.row} repo={row['repository_name']} func={row['func_name']}")
    print(f"code_chars={len(code)} lines={len(lines)} max_line={max(lengths) if lengths else 0}")
    print(f"doc_chars={len(doc)} url={row['func_code_url']}")
    print(f"line_count_gt_1000={sum(1 for n in lengths if n > 1000)}")
    print(f"line_count_gt_5000={sum(1 for n in lengths if n > 5000)}")
    print("--- code head ---")
    print(code[: args.context * 4])
    print("--- code tail ---")
    print(code[-args.context * 4 :])


if __name__ == "__main__":
    main()
