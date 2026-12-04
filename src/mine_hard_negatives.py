"""Mine BM25 hard negatives from a processed train file.

For each query, score a candidate subset, exclude the gold code, and keep the
top-ranked non-gold functions as hard negatives.  Output one row per
(query, positive_code, negative_code) pair for cross-encoder training.

A full 400k x 400k BM25 scan is expensive; on the server use a capped
``--max-queries`` / ``--candidates`` subset first, then scale up.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import PROCESSED_DIR
from src.text_utils import tokenize_code, tokenize_query


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=PROCESSED_DIR / "train_sample.jsonl")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "train_pairs.jsonl")
    parser.add_argument("--max-queries", type=int, default=5000)
    parser.add_argument("--candidates", type=int, default=20000)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-negatives", type=int, default=4)
    parser.add_argument("--max-query-tokens", type=int, default=128)
    args = parser.parse_args()

    records = load_jsonl(args.data_file)
    candidates = records[: args.candidates]
    candidate_ids = {record["id"] for record in candidates}
    queries = [record for record in records if record["id"] in candidate_ids][: args.max_queries]
    print(f"records={len(records):,} candidates={len(candidates):,} queries={len(queries):,}")

    corpus = [tokenize_code(record["code"]) for record in candidates]
    bm25 = BM25Okapi(corpus)
    pairs = []
    for query in queries:
        scores = bm25.get_scores(tokenize_query(query["query"])[: args.max_query_tokens])
        indices = np.argsort(scores)[::-1][: args.top_k]
        negatives = []
        for index in indices:
            candidate = candidates[int(index)]
            if candidate["id"] == query["id"]:
                continue
            negatives.append(candidate["code"])
            if len(negatives) >= args.max_negatives:
                break
        for negative in negatives:
            pairs.append(
                {
                    "id": query["id"],
                    "query": query["query"],
                    "positive_code": query["code"],
                    "negative_code": negative,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"pairs={len(pairs):,} -> {args.output}")


if __name__ == "__main__":
    main()
