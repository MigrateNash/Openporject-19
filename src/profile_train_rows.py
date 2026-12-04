"""Time preprocessing operations around a row range to find pathological rows."""
from __future__ import annotations

import argparse
import time

import pyarrow.parquet as pq

from src.config import RAW_DIR
from src.preprocess import first_sentence, is_leaked, strip_docstring


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=29000)
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--progress", type=int, default=100)
    args = parser.parse_args()

    table = pq.read_table(
        RAW_DIR / "train.parquet",
        columns=["whole_func_string", "func_documentation_string", "repository_name", "func_name"],
    ).slice(args.start, args.limit)
    frame = table.to_pandas()
    slow = []
    for offset, row in enumerate(frame.itertuples(index=False)):
        index = args.start + offset
        if args.progress and offset % args.progress == 0:
            print(f"row={index}", flush=True)
        code = row.whole_func_string or ""
        doc = row.func_documentation_string or ""
        max_line = max((len(line) for line in code.splitlines()), default=0)
        started = time.perf_counter()
        query = first_sentence(doc)
        cleaned, removed, mode = strip_docstring(code)
        leaked = is_leaked(query, cleaned)
        elapsed = time.perf_counter() - started
        if elapsed >= args.threshold:
            slow.append(
                {
                    "row": index,
                    "seconds": round(elapsed, 3),
                    "code_chars": len(code),
                    "doc_chars": len(doc),
                    "max_line": max_line,
                    "removed": removed,
                    "mode": mode,
                    "leaked": leaked,
                    "repo": row.repository_name,
                    "func": row.func_name,
                }
            )
            print(slow[-1], flush=True)
    print(f"scanned={len(frame)} slow={len(slow)}")


if __name__ == "__main__":
    main()
