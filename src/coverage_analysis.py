"""Analyze why gold is outside the stage1 top-20 candidate set.

The stage1 reranker can only recover a gold function that is inside the RRF
top-100.  This script separates:
  * not_in_base100       : retrieval failure, stage1 cannot help
  * ranked_21_100        : retrieved but outside base top-20
  * pushed_out_of_top20  : inside base top-20 but stage1 feature rerank moved it out
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.api_rerank import load_records
from src.eval_protocol import rank_of
from src.feature_rerank import base_rank, feature_value, load_features
from src.fuse import load_rankings
from src.query_conditions import condition_score, extract_conditions
from src.signature_features import signature_score

ALPHA = 0.7
TOP_N = 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_full"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    records = load_records(args.split)
    lexical = load_rankings(args.results_dir / f"bm25_{args.split}_rankings.jsonl")
    semantic = load_rankings(args.results_dir / f"semantic_{args.split}_rankings.jsonl")
    query_ids = sorted(set(lexical) & set(semantic) & set(records))
    cache: dict = {}

    counts: Counter[str] = Counter(total=len(query_ids))
    examples: dict[str, list[dict]] = {
        "not_in_base100": [],
        "ranked_21_100": [],
        "pushed_out_of_top20": [],
        "recovered_into_top20": [],
    }

    for qid in query_ids:
        ranked, _ = base_rank(lexical[qid], semantic[qid], top_n=100)
        base_ids = [item_id for item_id, _ in ranked]
        base_position = rank_of(base_ids, qid, 100)
        if base_position:
            counts["base_top100"] += 1
            if base_position <= 10:
                counts["base_top10"] += 1
            if base_position <= TOP_N:
                counts["base_top20"] += 1

        load_features(records, set(base_ids), cache)
        conditions = extract_conditions(records[qid]["query"])
        best_rrf = ranked[0][1] or 1.0
        features = []
        for item_id, rrf_score in ranked:
            tokens, lower, signature = cache[item_id]
            score = (1 - ALPHA) * (rrf_score / best_rrf) + ALPHA * feature_value(
                "both",
                condition_score(conditions, tokens, lower),
                signature_score(records[qid]["query"], signature),
            )
            features.append((item_id, score))
        features.sort(key=lambda pair: (-pair[1], pair[0]))
        stage1_ids = [item_id for item_id, _ in features[:TOP_N]]

        if qid in stage1_ids:
            counts["stage1_top20"] += 1
            if base_position == 0 or base_position > TOP_N:
                counts["recovered_into_top20"] += 1
                if len(examples["recovered_into_top20"]) < 5:
                    examples["recovered_into_top20"].append(
                        {"query": records[qid]["query"], "base_rank": base_position, "gold": records[qid]["func_name"]}
                    )
            continue

        if base_position == 0:
            category = "not_in_base100"
        elif base_position <= TOP_N:
            category = "pushed_out_of_top20"
        else:
            category = "ranked_21_100"
        counts[f"miss_{category}"] += 1
        if len(examples[category]) < 5:
            examples[category].append(
                {
                    "query": records[qid]["query"],
                    "base_rank": base_position,
                    "gold": records[qid]["func_name"],
                    "repo": records[qid]["repository"],
                }
            )

    summary = {
        "total": counts["total"],
        "base_top10": counts["base_top10"],
        "base_top20": counts["base_top20"],
        "base_top100": counts["base_top100"],
        "stage1_top20": counts["stage1_top20"],
        "stage1_top20_rate": counts["stage1_top20"] / counts["total"] if counts["total"] else 0.0,
        "miss_not_in_base100": counts["miss_not_in_base100"],
        "miss_ranked_21_100": counts["miss_ranked_21_100"],
        "miss_pushed_out_of_top20": counts["miss_pushed_out_of_top20"],
        "recovered_into_top20": counts["recovered_into_top20"],
        "miss_total": counts["miss_not_in_base100"] + counts["miss_ranked_21_100"] + counts["miss_pushed_out_of_top20"],
        "examples": examples,
    }
    output = args.output or args.results_dir / "coverage_analysis.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "examples"}, indent=2))
    print(f"saved -> {output}")


if __name__ == "__main__":
    main()
