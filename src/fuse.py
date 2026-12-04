"""Fuse two ranked lists with reciprocal rank fusion and evaluate MRR@10.

Both inputs are JSONL files with {"query_id": ..., "ranked": [...]}.  The
fusion is evaluated on the queries present in both files.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.config import PROCESSED_DIR, RESULTS_DIR
from src.eval_protocol import evaluate_rankings


def load_rankings(path: Path) -> dict[str, list[str]]:
    rankings: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rankings[row["query_id"]] = row["ranked"]
    return rankings


def load_correct_ids(split: str) -> dict[str, str]:
    path = PROCESSED_DIR / f"{split}.jsonl"
    with path.open("r", encoding="utf-8") as handle:
        return {row["id"]: row["id"] for row in (json.loads(line) for line in handle if line.strip())}


def rrf(ranked_lists: list[list[str]], weights: list[float], k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranked, weight in zip(ranked_lists, weights):
        for position, item_id in enumerate(ranked, start=1):
            scores[item_id] += weight / (k + position)
    return [item_id for item_id, _ in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--bm25", type=Path, default=None)
    parser.add_argument("--semantic", type=Path, default=None)
    parser.add_argument("--lexical-weight", type=float, default=0.5)
    parser.add_argument("--semantic-weight", type=float, default=0.5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    bm25_path = args.bm25 or RESULTS_DIR / f"bm25_{args.split}_rankings.jsonl"
    semantic_path = args.semantic or RESULTS_DIR / f"semantic_{args.split}_rankings.jsonl"
    lexical = load_rankings(bm25_path)
    semantic = load_rankings(semantic_path)
    correct = load_correct_ids(args.split)
    query_ids = sorted(set(lexical) & set(semantic))

    rankings = []
    examples = []
    for query_id in query_ids:
        fused = rrf(
            [lexical[query_id], semantic[query_id]],
            [args.lexical_weight, args.semantic_weight],
            args.rrf_k,
        )
        rankings.append(fused[: args.k])
        if len(examples) < 10:
            examples.append({"query_id": query_id, "top5": fused[:5], "gold": correct[query_id]})
    metrics = evaluate_rankings(rankings, [correct[query_id] for query_id in query_ids], args.k)
    metrics.update(
        {
            "method": "rrf(bm25,semantic)",
            "split": args.split,
            "queries": len(query_ids),
            "lexical_weight": args.lexical_weight,
            "semantic_weight": args.semantic_weight,
            "rrf_k": args.rrf_k,
        }
    )
    output = args.output or RESULTS_DIR / f"hybrid_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"metrics": metrics, "examples": examples}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"saved -> {output}")


if __name__ == "__main__":
    main()
