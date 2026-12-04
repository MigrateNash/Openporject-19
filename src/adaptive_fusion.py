"""Tune RRF weights/k per query category on validation and evaluate test once.

Categories are mutually exclusive:
  * api    : query contains a high-confidence explicit API mention
  * short  : <= 8 whitespace tokens, no API
  * medium : 9..20 tokens, no API
  * long   : > 20 tokens, no API
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.api_features import extract_query_api_mentions
from src.api_rerank import load_records
from src.eval_protocol import evaluate_rankings
from src.fuse import load_rankings

CATEGORIES = ("api", "short", "medium", "long")
WEIGHTS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
RRF_KS = (5, 10, 20, 30, 60)


def categorize(query: str) -> str:
    if extract_query_api_mentions(query):
        return "api"
    length = len(query.split())
    if length <= 8:
        return "short"
    if length <= 20:
        return "medium"
    return "long"


def rank_ids(lexical: list[str], semantic: list[str], lexical_weight: float, rrf_k: int, top_n: int, eval_k: int) -> list[str]:
    fused: dict[str, float] = defaultdict(float)
    for ranked, weight in ((lexical, lexical_weight), (semantic, 1 - lexical_weight)):
        for position, item_id in enumerate(ranked[:top_n], start=1):
            fused[item_id] += weight / (rrf_k + position)
    return sorted(fused, key=lambda item_id: (-fused[item_id], item_id))[:eval_k]


def evaluate_config(query_ids, lexical, semantic, lexical_weight, rrf_k, top_n, eval_k):
    rankings = [
        rank_ids(lexical[qid], semantic[qid], lexical_weight, rrf_k, top_n, eval_k)
        for qid in query_ids
    ]
    return evaluate_rankings(rankings, query_ids, eval_k)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()

    root = args.results_dir
    validation_lexical = load_rankings(root / "bm25_validation_rankings.jsonl")
    validation_semantic = load_rankings(root / "semantic_validation_rankings.jsonl")
    test_lexical = load_rankings(root / "bm25_test_rankings.jsonl")
    test_semantic = load_rankings(root / "semantic_test_rankings.jsonl")
    validation_records = load_records("validation")
    test_records = load_records("test")

    validation_ids = sorted(set(validation_lexical) & set(validation_semantic) & set(validation_records))
    test_ids = sorted(set(test_lexical) & set(test_semantic) & set(test_records))
    validation_categories = {qid: categorize(validation_records[qid]["query"]) for qid in validation_ids}
    test_categories = {qid: categorize(test_records[qid]["query"]) for qid in test_ids}

    best_by_category: dict[str, dict] = {}
    category_results: dict[str, dict] = {}
    for category in CATEGORIES:
        category_ids = [qid for qid in validation_ids if validation_categories[qid] == category]
        best = None
        for lexical_weight in WEIGHTS:
            for rrf_k in RRF_KS:
                metrics = evaluate_config(
                    category_ids,
                    validation_lexical,
                    validation_semantic,
                    lexical_weight,
                    rrf_k,
                    args.top_n,
                    args.eval_k,
                )
                candidate = {"lexical_weight": lexical_weight, "rrf_k": rrf_k, **metrics}
                if best is None or (candidate["mrr_at_k"], candidate["recall_at_k"]) > (
                    best["mrr_at_k"],
                    best["recall_at_k"],
                ):
                    best = candidate
        if best is None:
            best = {"lexical_weight": 0.5, "rrf_k": 10, "queries": 0, "mrr_at_k": 0.0, "recall_at_k": 0.0}
        best_by_category[category] = best
        category_results[category] = {
            "validation_queries": len(category_ids),
            "best": best,
        }
        print(
            f"{category}: n={len(category_ids):,} "
            f"w={best['lexical_weight']:.1f} k={best['rrf_k']} "
            f"val MRR={best['mrr_at_k']:.4f} Recall={best['recall_at_k']:.4f}"
        )

    # Evaluate the selected configuration on test, once.
    rankings = []
    for qid in test_ids:
        category = test_categories[qid]
        config = best_by_category.get(category, {"lexical_weight": 0.5, "rrf_k": 10})
        rankings.append(
            rank_ids(
                test_lexical[qid],
                test_semantic[qid],
                config["lexical_weight"],
                config["rrf_k"],
                args.top_n,
                args.eval_k,
            )
        )
    overall_test = evaluate_rankings(rankings, test_ids, args.eval_k)

    per_category_test = {}
    for category in CATEGORIES:
        indices = [index for index, qid in enumerate(test_ids) if test_categories[qid] == category]
        if indices:
            per_category_test[category] = evaluate_rankings(
                [rankings[index] for index in indices],
                [test_ids[index] for index in indices],
                args.eval_k,
            )
            per_category_test[category]["config"] = best_by_category[category]
            per_category_test[category]["queries"] = len(indices)

    fixed_test = evaluate_config(test_ids, test_lexical, test_semantic, 0.5, 10, args.top_n, args.eval_k)

    summary = {
        "categories": category_results,
        "test_overall": overall_test,
        "test_per_category": per_category_test,
        "fixed_0.5_k10": fixed_test,
        "test_queries": len(test_ids),
        "validation_queries": len(validation_ids),
    }
    output = args.output or root / "adaptive_fusion.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"test_overall": overall_test, "fixed_0.5_k10": fixed_test}, indent=2))
    print(f"saved -> {output}")

    lines = [
        "# Adaptive RRF by query category",
        "",
        "| Category | Validation n | Best w_lex | Best k | Validation MRR | Test n | Test MRR | Test Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for category in CATEGORIES:
        validation_info = category_results[category]
        best = validation_info["best"]
        test_info = per_category_test.get(category)
        lines.append(
            f"| {category} | {validation_info['validation_queries']} | {best['lexical_weight']:.1f} | {best['rrf_k']} | "
            f"{best['mrr_at_k']:.4f} | {test_info['queries'] if test_info else 0} | "
            f"{test_info['mrr_at_k']:.4f} | {test_info['recall_at_k']:.4f} |"
            if test_info
            else f"| {category} | {validation_info['validation_queries']} | {best['lexical_weight']:.1f} | {best['rrf_k']} | {best['mrr_at_k']:.4f} | 0 | — | — |"
        )
    lines += [
        "",
        f"Overall test: MRR {overall_test['mrr_at_k']:.4f}, Recall {overall_test['recall_at_k']:.4f}",
        f"Fixed 0.5/0.5 k=10: MRR {fixed_test['mrr_at_k']:.4f}, Recall {fixed_test['recall_at_k']:.4f}",
    ]
    markdown = args.markdown or root / "adaptive_fusion.md"
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved -> {markdown}")


if __name__ == "__main__":
    main()
