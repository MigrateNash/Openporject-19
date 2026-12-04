"""Inspect raw train parquet for pathological function lengths."""
from __future__ import annotations

import argparse
import json

import pyarrow.parquet as pq

from src.config import RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50000)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    table = pq.read_table(
        RAW_DIR / "train.parquet",
        columns=[
            "whole_func_string",
            "func_documentation_string",
            "repository_name",
            "func_name",
            "func_code_url",
        ],
    ).slice(0, args.n)
    frame = table.to_pandas()
    code_lengths = frame["whole_func_string"].str.len()
    doc_lengths = frame["func_documentation_string"].str.len()

    print(
        json.dumps(
            {
                "rows": len(frame),
                "code_chars": {
                    "p50": int(code_lengths.quantile(0.50)),
                    "p90": int(code_lengths.quantile(0.90)),
                    "p99": int(code_lengths.quantile(0.99)),
                    "p999": int(code_lengths.quantile(0.999)),
                    "max": int(code_lengths.max()),
                },
                "doc_chars": {
                    "p99": int(doc_lengths.quantile(0.99)),
                    "max": int(doc_lengths.max()),
                },
                "count_gt_20k": int((code_lengths > 20000).sum()),
                "count_gt_50k": int((code_lengths > 50000).sum()),
                "count_gt_100k": int((code_lengths > 100000).sum()),
            },
            indent=2,
        )
    )

    top_indices = code_lengths.sort_values(ascending=False).head(args.top).index
    print("\nTop code lengths:")
    for index in top_indices:
        print(
            f"row={index} chars={int(code_lengths.loc[index])} "
            f"doc_chars={int(doc_lengths.loc[index])} "
            f"repo={frame.loc[index, 'repository_name']} "
            f"func={frame.loc[index, 'func_name']}"
        )


if __name__ == "__main__":
    main()
