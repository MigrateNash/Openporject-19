"""API-aware re-ranking on top of BM25 + semantic RRF.

Only queries with explicit API mentions are re-ranked; all other queries keep
the fused order.  This makes the ablation honest: the feature cannot hurt
queries for which it has no evidence.

    python -m src.api_rerank --split test --beta 0.2
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.api_features import api_match_score, extract_query_api_mentions
from src.config import PROCESSED_DIR, RESULTS_DIR
from src.eval_protocol import evaluate_rankings
from src.fuse import load_rankings


def load_records(split: str, path: Path | None = None) -> dict[str, dict]:
    path = path or PROCESSED_DIR / f"{split}.jsonl"
    records: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                records[row["id"]] = row
    return records


def rrf_scores(ranked_lists: list[list[str]], weights: list[float], k: int) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for ranked, weight in zip(ranked_lists, weights):
        for position, item_id in enumerate(ranked, start=1):
            scores[item_id] += weight / (k + position)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--bm25", type=Path, default=None)
    parser.add_argument("--semantic", type=Path, default=None)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--lexical-weight", type=float, default=0.5)
    parser.add_argument("--semantic-weight", type=float, default=0.5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    lexical = load_rankings(args.bm25 or RESULTS_DIR / f"bm25_{args.split}_rankings.jsonl")
    semantic = load_rankings(args.semantic or RESULTS_DIR / f"semantic_{args.split}_rankings.jsonl")
    records = load_records(args.split)
    query_ids = sorted(set(lexical) & set(semantic))

    rankings: list[list[str]] = []
    api_rankings: list[list[str]] = []
    base_api_rankings: list[list[str]] = []
    api_query_ids: list[str] = []
    examples: list[dict] = []
    for query_id in query_ids:
        fused = rrf_scores(
            [lexical[query_id], semantic[query_id]],
            [args.lexical_weight, args.semantic_weight],
            args.rrf_k,
        )
        ranked = sorted(fused, key=lambda item_id: (-fused[item_id], item_id))[: args.top_n]
        base_top = ranked[: args.k]
        query = records[query_id]["query"]
        mentions = extract_query_api_mentions(query)
        if mentions and args.beta > 0:
            best = fused[ranked[0]] or 1.0
            reranked = []
            detail = []
            for item_id in ranked:
                api_score, _ = api_match_score(query, records[item_id]["code"])
                score = (1 - args.beta) * (fused[item_id] / best) + args.beta * api_score
                reranked.append((item_id, score, api_score))
                detail.append({"id": item_id, "api_score": round(api_score, 3)})
            reranked.sort(key=lambda item: (-item[1], item[0]))
            ranked = [item[0] for item in reranked]
            api_rankings.append(ranked[: args.k])
            base_api_rankings.append(base_top)
            api_query_ids.append(query_id)
            if len(examples) < 10:
                examples.append({"query": query, "mentions": mentions, "top5": detail[:5]})
        rankings.append(ranked[: args.k])

    metrics = evaluate_rankings(rankings, [query_id for query_id in query_ids], args.k)
    metrics.update(
        {
            "method": "rrf+api_rerank",
            "split": args.split,
            "queries": len(query_ids),
            "beta": args.beta,
            "api_queries": len(api_query_ids),
            "lexical_weight": args.lexical_weight,
            "semantic_weight": args.semantic_weight,
            "rrf_k": args.rrf_k,
        }
    )
    if api_rankings:
        subset = evaluate_rankings(api_rankings, api_query_ids, args.k)
        base_subset = evaluate_rankings(base_api_rankings, api_query_ids, args.k)
        metrics["api_subset_mrr_at_k"] = subset["mrr_at_k"]
        metrics["api_subset_recall_at_k"] = subset["recall_at_k"]
        metrics["base_api_subset_mrr_at_k"] = base_subset["mrr_at_k"]
        metrics["base_api_subset_recall_at_k"] = base_subset["recall_at_k"]
        metrics["api_subset_mrr_delta"] = round(subset["mrr_at_k"] - base_subset["mrr_at_k"], 4)
        metrics["api_subset_recall_delta"] = round(subset["recall_at_k"] - base_subset["recall_at_k"], 4)
    else:
        metrics["api_subset_mrr_at_k"] = None
        metrics["api_subset_recall_at_k"] = None
        metrics["base_api_subset_mrr_at_k"] = None
        metrics["base_api_subset_recall_at_k"] = None
        metrics["api_subset_mrr_delta"] = None
        metrics["api_subset_recall_delta"] = None

    output = args.output or RESULTS_DIR / f"api_rerank_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"metrics": metrics, "examples": examples}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"saved -> {output}")


if __name__ == "__main__":
    main()
