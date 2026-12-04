"""Print structural complexity for one raw train row."""
from __future__ import annotations

import argparse

import pyarrow.parquet as pq

from src.config import RAW_DIR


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
    depth = 0
    maximum = 0
    max_line = ""
    current_line = ""
    for char in code:
        if char == "\n":
            current_line = ""
        else:
            current_line += char
        if char in "([{":
            depth += 1
            if depth > maximum:
                maximum = depth
                max_line = current_line
        elif char in ")]}":
            depth = max(0, depth - 1)
    lines = code.splitlines()
    print(f"row={args.row} chars={len(code)} lines={len(lines)} max_bracket_depth={maximum}")
    print(f"max_line_len={max((len(line) for line in lines), default=0)}")
    print(f"max_depth_line={max_line[:200]!r}")
    print(
        "tokens",
        {
            "lambda": code.count("lambda"),
            "if": code.count("if "),
            "for": code.count("for "),
            "triple_double": code.count('\"\"\"'),
            "triple_single": code.count("'''"),
        },
    )


if __name__ == "__main__":
    main()
