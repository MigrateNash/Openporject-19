"""Inspect the CodeSearchNet Python parquet files before building the pipeline."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "python"


def main() -> None:
    for split in ("test", "validation"):
        path = RAW / f"{split}.parquet"
        df = pd.read_parquet(path)
        print(f"=== {split}: {df.shape[0]:,} rows x {df.shape[1]} cols")
        print("columns:", df.columns.tolist())
        print("dtypes:", {c: str(t) for c, t in df.dtypes.items()})
        print("null counts:", df.isna().sum().to_dict())

        if "func_documentation_string" in df.columns:
            doc = df["func_documentation_string"].fillna("")
            words = doc.str.split().str.len()
            print(
                "doc words:",
                {
                    "empty": int((words == 0).sum()),
                    "p50": int(words.quantile(0.50)),
                    "p90": int(words.quantile(0.90)),
                    "p99": int(words.quantile(0.99)),
                    "max": int(words.max()),
                },
            )
        if "whole_func_string" in df.columns:
            chars = df["whole_func_string"].fillna("").str.len()
            print(
                "code chars:",
                {
                    "p50": int(chars.quantile(0.50)),
                    "p90": int(chars.quantile(0.90)),
                    "p99": int(chars.quantile(0.99)),
                    "max": int(chars.max()),
                },
            )

        row = df.iloc[0]
        for col in (
            "repository_name",
            "func_path_in_repository",
            "func_name",
            "language",
            "func_documentation_string",
            "func_code_string",
            "whole_func_string",
        ):
            if col in df.columns:
                value = str(row[col])
                print(f"--- {col} ({len(value)} chars)\n{value[:600]}")
        print()


if __name__ == "__main__":
    main()
