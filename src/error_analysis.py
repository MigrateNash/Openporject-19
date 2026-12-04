"""Summarise where RRF fails and whether one branch would have succeeded."""
from __future__ import annotations

import argparse
import json

from src.api_features import extract_query_api_mentions
from src.api_rerank import load_records, rrf_scores
from src.config import RESULTS_DIR
from src.eval_protocol import rank_of
from src.fuse import load_rankings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--lexical-weight", type=float, default=0.4)
    parser.add_argument("--semantic-weight", type=float, default=0.6)
    parser.add_argument("--rrf-k", type=int, default=10)
    args = parser.parse_args()

    split = args.split
    records = load_records(split)
    bm25 = load_rankings(RESULTS_DIR / f"bm25_{split}_rankings.jsonl")
    semantic = load_rankings(RESULTS_DIR / f"semantic_{split}_rankings.jsonl")
    query_ids = sorted(set(bm25) & set(semantic))

    counts = {
        "rrf_success": 0,
        "rrf_fail_bm25_only": 0,
        "rrf_fail_semantic_only": 0,
        "all_fail": 0,
    }
    cases: list[dict] = []
    for query_id in query_ids:
        fused = rrf_scores(
            [bm25[query_id], semantic[query_id]],
            [args.lexical_weight, args.semantic_weight],
            args.rrf_k,
        )
        ranked = sorted(fused, key=lambda item_id: (-fused[item_id], item_id))[:10]
        rrf_rank = rank_of(ranked, query_id, 10)
        bm25_rank = rank_of(bm25[query_id], query_id, 10)
        semantic_rank = rank_of(semantic[query_id], query_id, 10)
        if rrf_rank:
            counts["rrf_success"] += 1
            continue
        if bm25_rank:
            category = "rrf_fail_bm25_only"
        elif semantic_rank:
            category = "rrf_fail_semantic_only"
        else:
            category = "all_fail"
        counts[category] += 1
        record = records[query_id]
        cases.append(
            {
                "category": category,
                "query": record["query"],
                "gold_func": record["func_name"],
                "gold_repo": record["repository"],
                "code_chars": len(record["code"]),
                "api_mentions": extract_query_api_mentions(record["query"]),
                "bm25_rank": bm25_rank,
                "semantic_rank": semantic_rank,
                "top5": [
                    {
                        "func": records[item_id]["func_name"],
                        "repo": records[item_id]["repository"],
                    }
                    for item_id in ranked[:5]
                ],
            }
        )

    output = RESULTS_DIR / "error_cases.json"
    output.write_text(
        json.dumps(
            {
                "config": {
                    "lexical_weight": args.lexical_weight,
                    "semantic_weight": args.semantic_weight,
                    "rrf_k": args.rrf_k,
                },
                "counts": counts,
                "cases": cases[:40],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"counts": counts, "total_cases": len(cases)}, indent=2))
    for case in cases[:5]:
        print(f"\n[{case['category']}] {case['query']}")
        print(f"  gold: {case['gold_func']} @ {case['gold_repo']}")
        print(f"  bm25_rank={case['bm25_rank']} semantic_rank={case['semantic_rank']}")
    print(f"\nsaved -> {output}")


if __name__ == "__main__":
    main()
