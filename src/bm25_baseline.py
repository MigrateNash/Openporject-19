"""BM25 baseline for Python function retrieval.

Run from the code_search directory:
    python -m src.bm25_baseline --split test --limit-candidates 5000 --limit-queries 1000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import PROCESSED_DIR, RESULTS_DIR
from src.eval_protocol import evaluate_rankings, rank_of
from src.text_utils import tokenize_code, tokenize_query


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument("--limit-candidates", type=int, default=5000)
    parser.add_argument("--limit-queries", type=int, default=1000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--max-query-tokens", type=int, default=128)
    parser.add_argument("--rankings-output", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    records = load_jsonl(args.data_file or PROCESSED_DIR / f"{args.split}.jsonl")
    candidates = records[: args.limit_candidates] if args.limit_candidates else records
    candidate_ids = {record["id"] for record in candidates}
    eval_records = [record for record in records if record["id"] in candidate_ids]
    if args.limit_queries:
        eval_records = eval_records[: args.limit_queries]

    print(f"candidates={len(candidates):,} queries={len(eval_records):,}")
    started = time.perf_counter()
    corpus = [tokenize_code(record["code"]) for record in candidates]
    bm25 = BM25Okapi(corpus)
    build_seconds = time.perf_counter() - started

    top_n = min(args.top_n, len(candidates))
    rankings: list[list[str]] = []
    rankings_full: list[dict] = []
    latencies: list[float] = []
    examples: list[dict] = []
    for record in eval_records:
        query_tokens = tokenize_query(record["query"])[: args.max_query_tokens]
        step = time.perf_counter()
        scores = bm25.get_scores(query_tokens)
        top_indices = np.argpartition(scores, -top_n)[-top_n:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        ranked_ids = [candidates[index]["id"] for index in top_indices]
        latencies.append(time.perf_counter() - step)
        rankings.append(ranked_ids[: args.k])
        rankings_full.append({"query_id": record["id"], "ranked": ranked_ids})
        if len(examples) < 10:
            examples.append(
                {
                    "query": record["query"],
                    "gold_func": record["func_name"],
                    "gold_repo": record["repository"],
                    "rank": rank_of(ranked_ids, record["id"], args.k),
                    "top5": [
                        {
                            "func_name": candidates[index]["func_name"],
                            "repository": candidates[index]["repository"],
                            "score": round(float(scores[index]), 4),
                        }
                        for index in top_indices[:5]
                    ],
                }
            )

    metrics = evaluate_rankings(rankings, [record["id"] for record in eval_records], args.k)
    metrics.update(
        {
            "method": "bm25",
            "split": args.split,
            "candidates": len(candidates),
            "queries": len(eval_records),
            "top_n": top_n,
            "build_seconds": round(build_seconds, 3),
            "mean_query_ms": round(1000 * float(np.mean(latencies)), 2),
            "p95_query_ms": round(1000 * float(np.percentile(latencies, 95)), 2),
        }
    )
    output = args.output or RESULTS_DIR / f"bm25_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"metrics": metrics, "examples": examples}, indent=2, ensure_ascii=False), encoding="utf-8")
    rankings_output = args.rankings_output or RESULTS_DIR / f"bm25_{args.split}_rankings.jsonl"
    with rankings_output.open("w", encoding="utf-8") as handle:
        for row in rankings_full:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"saved -> {output} and {rankings_output}")


if __name__ == "__main__":
    main()
