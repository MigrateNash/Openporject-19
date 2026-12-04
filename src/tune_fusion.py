"""Grid-search RRF weights/k and API beta on validation, then evaluate once on test.

This is the script to run after the server has produced validation and test
top-100 rankings.  It never tunes on test: the best configuration is chosen on
validation and then applied once to test.

    python -m src.tune_fusion --validation-split validation --test-split test
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.api_features import api_match_score, extract_query_api_mentions
from src.api_rerank import load_records
from src.config import RESULTS_DIR
from src.eval_protocol import evaluate_rankings
from src.fuse import load_rankings


def build_api_context(query_ids, lexical, semantic, records, top_n):
    """Pre-compute query mentions and API match scores for candidate unions."""
    mentions_by_query = {}
    api_cache = {}
    for query_id in query_ids:
        mentions = extract_query_api_mentions(records[query_id]["query"])
        mentions_by_query[query_id] = mentions
        if not mentions:
            continue
        candidate_ids = set(lexical[query_id][:top_n]) | set(semantic[query_id][:top_n])
        for item_id in candidate_ids:
            score, _ = api_match_score(records[query_id]["query"], records[item_id]["code"])
            api_cache[(query_id, item_id)] = score
    return mentions_by_query, api_cache


def evaluate_config(
    query_ids,
    lexical,
    semantic,
    records,
    lexical_weight,
    semantic_weight,
    rrf_k,
    beta,
    mentions_by_query,
    api_cache,
    top_n=100,
    eval_k=10,
):
    rankings = []
    api_rankings = []
    base_api_rankings = []
    api_query_ids = []
    for query_id in query_ids:
        fused = defaultdict(float)
        for ranked, weight in ((lexical[query_id], lexical_weight), (semantic[query_id], semantic_weight)):
            for position, item_id in enumerate(ranked[:top_n], start=1):
                fused[item_id] += weight / (rrf_k + position)
        ranked = sorted(fused, key=lambda item_id: (-fused[item_id], item_id))[:top_n]
        base_top = ranked[:eval_k]
        if beta > 0 and mentions_by_query.get(query_id):
            best = fused[ranked[0]] or 1.0
            scored = []
            for item_id in ranked:
                api_score = api_cache.get((query_id, item_id), 0.0)
                scored.append((item_id, (1 - beta) * (fused[item_id] / best) + beta * api_score))
            scored.sort(key=lambda pair: (-pair[1], pair[0]))
            ranked = [item_id for item_id, _ in scored]
            api_rankings.append(ranked[:eval_k])
            base_api_rankings.append(base_top)
            api_query_ids.append(query_id)
        rankings.append(ranked[:eval_k])

    metrics = evaluate_rankings(rankings, query_ids, eval_k)
    metrics.update(
        {
            "lexical_weight": lexical_weight,
            "semantic_weight": semantic_weight,
            "rrf_k": rrf_k,
            "api_beta": beta,
            "candidates_queries": len(query_ids),
        }
    )
    if api_rankings:
        subset = evaluate_rankings(api_rankings, api_query_ids, eval_k)
        base_subset = evaluate_rankings(base_api_rankings, api_query_ids, eval_k)
        metrics["api_queries"] = len(api_query_ids)
        metrics["api_subset_mrr_at_k"] = subset["mrr_at_k"]
        metrics["api_subset_recall_at_k"] = subset["recall_at_k"]
        metrics["base_api_subset_mrr_at_k"] = base_subset["mrr_at_k"]
        metrics["base_api_subset_recall_at_k"] = base_subset["recall_at_k"]
        metrics["api_subset_mrr_delta"] = round(subset["mrr_at_k"] - base_subset["mrr_at_k"], 4)
    else:
        metrics["api_queries"] = 0
        metrics["api_subset_mrr_at_k"] = None
        metrics["api_subset_recall_at_k"] = None
        metrics["base_api_subset_mrr_at_k"] = None
        metrics["base_api_subset_recall_at_k"] = None
        metrics["api_subset_mrr_delta"] = None
    return metrics


def evaluate_split(split, lexical_path, semantic_path, config, top_n, eval_k):
    lexical = load_rankings(lexical_path)
    semantic = load_rankings(semantic_path)
    records = load_records(split)
    query_ids = sorted(set(lexical) & set(semantic) & set(records))
    mentions_by_query, api_cache = build_api_context(query_ids, lexical, semantic, records, top_n)
    metrics = evaluate_config(
        query_ids,
        lexical,
        semantic,
        records,
        config["lexical_weight"],
        config["semantic_weight"],
        config["rrf_k"],
        config["api_beta"],
        mentions_by_query,
        api_cache,
        top_n,
        eval_k,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-split", default="validation")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--weights", default="0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--rrf-ks", default="10,30,60")
    parser.add_argument("--betas", default="0.0,0.1,0.2")
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--test-output", type=Path, default=None)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    weights = [float(value) for value in args.weights.split(",")]
    rrf_ks = [int(value) for value in args.rrf_ks.split(",")]
    betas = [float(value) for value in args.betas.split(",")]

    validation_lexical = RESULTS_DIR / f"bm25_{args.validation_split}_rankings.jsonl"
    validation_semantic = RESULTS_DIR / f"semantic_{args.validation_split}_rankings.jsonl"
    for path in (validation_lexical, validation_semantic):
        if not path.exists():
            raise SystemExit(f"missing ranking file: {path}")

    validation_lexical_ranks = load_rankings(validation_lexical)
    validation_semantic_ranks = load_rankings(validation_semantic)
    validation_records = load_records(args.validation_split)
    query_ids = sorted(set(validation_lexical_ranks) & set(validation_semantic_ranks) & set(validation_records))
    print(f"validation queries={len(query_ids):,}")
    mentions_by_query, api_cache = build_api_context(
        query_ids, validation_lexical_ranks, validation_semantic_ranks, validation_records, args.top_n
    )

    configs = []
    for lexical_weight in weights:
        for rrf_k in rrf_ks:
            for beta in betas:
                metrics = evaluate_config(
                    query_ids,
                    validation_lexical_ranks,
                    validation_semantic_ranks,
                    validation_records,
                    lexical_weight,
                    round(1 - lexical_weight, 4),
                    rrf_k,
                    beta,
                    mentions_by_query,
                    api_cache,
                    args.top_n,
                    args.eval_k,
                )
                configs.append(metrics)
                print(
                    f"w={lexical_weight:.1f} k={rrf_k:>3} beta={beta:.1f} "
                    f"MRR={metrics['mrr_at_k']:.4f} Recall={metrics['recall_at_k']:.4f}"
                )

    configs.sort(
        key=lambda metrics: (
            -metrics["mrr_at_k"],
            -metrics["recall_at_k"],
            abs(metrics["lexical_weight"] - 0.5),
            metrics["api_beta"],
        )
    )
    best = configs[0]
    best_config = {
        "lexical_weight": best["lexical_weight"],
        "semantic_weight": best["semantic_weight"],
        "rrf_k": best["rrf_k"],
        "api_beta": best["api_beta"],
    }
    print("\nbest validation config:")
    print(json.dumps(best_config, indent=2))
    print(json.dumps({key: best[key] for key in ("mrr_at_k", "recall_at_k", "api_queries", "api_subset_mrr_delta")}, indent=2))

    output = args.output or RESULTS_DIR / "tuning_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "best_config": best_config,
                "best_validation": best,
                "top10": configs[:10],
                "configs_evaluated": len(configs),
                "api_queries_with_mentions": sum(1 for mentions in mentions_by_query.values() if mentions),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"saved -> {output}")

    if args.skip_test:
        return
    test_lexical = RESULTS_DIR / f"bm25_{args.test_split}_rankings.jsonl"
    test_semantic = RESULTS_DIR / f"semantic_{args.test_split}_rankings.jsonl"
    if not (test_lexical.exists() and test_semantic.exists()):
        print(f"skip test: missing {test_lexical} or {test_semantic}")
        return
    test_metrics = evaluate_split(
        args.test_split, test_lexical, test_semantic, best_config, args.top_n, args.eval_k
    )
    baselines = {}
    for name, stems in (
        ("bm25", (f"bm25_{args.test_split}.json", f"bm25_{args.test_split}_2k.json")),
        ("semantic", (f"semantic_{args.test_split}.json", f"semantic_{args.test_split}_2k.json")),
        ("rrf_0.5", (f"hybrid_{args.test_split}.json", f"hybrid_{args.test_split}_2k.json")),
    ):
        for filename in stems:
            path = RESULTS_DIR / filename
            if path.exists():
                baselines[name] = json.loads(path.read_text(encoding="utf-8"))["metrics"]
                break
    test_output = args.test_output or RESULTS_DIR / f"final_{args.test_split}_2k.json"
    test_output.write_text(
        json.dumps(
            {
                "best_config": best_config,
                "validation": best,
                "test": test_metrics,
                "baselines": baselines,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps(test_metrics, indent=2))
    print(f"saved -> {test_output}")


if __name__ == "__main__":
    main()
