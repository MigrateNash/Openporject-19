"""Re-rank RRF top-100 candidates with query-condition and signature features.

The two features are deliberately cheap and interpretable:
  * condition: compact keywords/identifiers extracted from a long docstring
  * signature: function name, parameter names and decorators

Alpha is tuned on validation; test is evaluated once.  No re-encoding is
needed, so this runs on the saved top-100 rankings.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.api_rerank import load_records
from src.eval_protocol import rank_of
from src.fuse import load_rankings
from src.query_conditions import candidate_terms, condition_score, extract_conditions
from src.signature_features import extract_signature, signature_score

FEATURE_TYPES = ("condition", "signature", "both")
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
LONG_THRESHOLD = 20


def base_rank(lexical: list[str], semantic: list[str], top_n: int = 100):
    fused: dict[str, float] = defaultdict(float)
    for ranked, weight in ((lexical, 0.5), (semantic, 0.5)):
        for position, item_id in enumerate(ranked[:top_n], start=1):
            fused[item_id] += weight / (10 + position)
    ranked = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:top_n]
    return ranked, fused


def feature_value(feature_type: str, condition: float, signature: float) -> float:
    if feature_type == "condition":
        return condition
    if feature_type == "signature":
        return signature
    return 0.6 * condition + 0.4 * signature


def load_features(records: dict[str, dict], item_ids: set[str], cache: dict) -> None:
    for item_id in item_ids:
        if item_id in cache:
            continue
        code = records[item_id]["code"]
        tokens, lower = candidate_terms(code)
        cache[item_id] = (tokens, lower, extract_signature(code))


def tune(root: Path, top_n: int, eval_k: int) -> dict:
    records = load_records("validation")
    lexical = load_rankings(root / "bm25_validation_rankings.jsonl")
    semantic = load_rankings(root / "semantic_validation_rankings.jsonl")
    query_ids = sorted(set(lexical) & set(semantic) & set(records))
    cache: dict = {}
    stats = {
        (feature_type, alpha): {"mrr": 0.0, "recall": 0.0, "n": 0, "long_mrr": 0.0, "long_recall": 0.0, "long_n": 0}
        for feature_type in FEATURE_TYPES
        for alpha in ALPHAS
    }
    for qid in query_ids:
        ranked, _ = base_rank(lexical[qid], semantic[qid], top_n)
        load_features(records, {item_id for item_id, _ in ranked}, cache)
        conditions = extract_conditions(records[qid]["query"])
        best_rrf = ranked[0][1] or 1.0
        features = []
        for item_id, rrf_score in ranked:
            tokens, lower, signature = cache[item_id]
            features.append(
                (
                    item_id,
                    rrf_score / best_rrf,
                    condition_score(conditions, tokens, lower),
                    signature_score(records[qid]["query"], signature),
                )
            )
        is_long = len(records[qid]["query"].split()) > LONG_THRESHOLD
        base_order = [item_id for item_id, _, _, _ in features]
        for feature_type in FEATURE_TYPES:
            for alpha in ALPHAS:
                if alpha == 0:
                    ordered = base_order
                else:
                    ordered = [
                        item[0]
                        for item in sorted(
                            features,
                            key=lambda item: (
                                -((1 - alpha) * item[1] + alpha * feature_value(feature_type, item[2], item[3])),
                                item[0],
                            ),
                        )
                    ]
                rank = rank_of(ordered[:eval_k], qid, eval_k)
                key = (feature_type, alpha)
                stats[key]["mrr"] += 1.0 / rank if rank else 0.0
                stats[key]["recall"] += 1.0 if rank else 0.0
                stats[key]["n"] += 1
                if is_long:
                    stats[key]["long_mrr"] += 1.0 / rank if rank else 0.0
                    stats[key]["long_recall"] += 1.0 if rank else 0.0
                    stats[key]["long_n"] += 1

    result = {}
    for feature_type in FEATURE_TYPES:
        candidates = []
        for alpha in ALPHAS:
            item = stats[(feature_type, alpha)]
            candidates.append(
                {
                    "alpha": alpha,
                    "mrr_at_k": item["mrr"] / item["n"] if item["n"] else 0.0,
                    "recall_at_k": item["recall"] / item["n"] if item["n"] else 0.0,
                    "long_mrr_at_k": item["long_mrr"] / item["long_n"] if item["long_n"] else 0.0,
                    "long_recall_at_k": item["long_recall"] / item["long_n"] if item["long_n"] else 0.0,
                    "long_queries": item["long_n"],
                }
            )
        best = max(candidates, key=lambda item: (item["mrr_at_k"], item["recall_at_k"]))
        result[feature_type] = {"best": best, "all_alphas": candidates}
        print(
            f"{feature_type}: alpha={best['alpha']} MRR={best['mrr_at_k']:.4f} "
            f"Recall={best['recall_at_k']:.4f} long MRR={best['long_mrr_at_k']:.4f}"
        )
    return {"queries": len(query_ids), "features": result}


def evaluate_test(root: Path, validation: dict, top_n: int, eval_k: int) -> dict:
    records = load_records("test")
    lexical = load_rankings(root / "bm25_test_rankings.jsonl")
    semantic = load_rankings(root / "semantic_test_rankings.jsonl")
    query_ids = sorted(set(lexical) & set(semantic) & set(records))
    cache: dict = {}
    configs = {
        feature_type: validation["features"][feature_type]["best"]["alpha"]
        for feature_type in FEATURE_TYPES
    }
    stats = {
        key: {"mrr": 0.0, "recall": 0.0, "n": 0, "long_mrr": 0.0, "long_recall": 0.0, "long_n": 0}
        for key in ["base", *FEATURE_TYPES]
    }
    for qid in query_ids:
        ranked, _ = base_rank(lexical[qid], semantic[qid], top_n)
        load_features(records, {item_id for item_id, _ in ranked}, cache)
        conditions = extract_conditions(records[qid]["query"])
        best_rrf = ranked[0][1] or 1.0
        features = []
        for item_id, rrf_score in ranked:
            tokens, lower, signature = cache[item_id]
            features.append(
                (
                    item_id,
                    rrf_score / best_rrf,
                    condition_score(conditions, tokens, lower),
                    signature_score(records[qid]["query"], signature),
                )
            )
        is_long = len(records[qid]["query"].split()) > LONG_THRESHOLD
        base_order = [item_id for item_id, _, _, _ in features]
        for key in ["base", *FEATURE_TYPES]:
            if key == "base":
                ordered = base_order
            else:
                alpha = configs[key]
                ordered = [
                    item[0]
                    for item in sorted(
                        features,
                        key=lambda item: (
                            -((1 - alpha) * item[1] + alpha * feature_value(key, item[2], item[3])),
                            item[0],
                        ),
                    )
                ]
            rank = rank_of(ordered[:eval_k], qid, eval_k)
            stats[key]["mrr"] += 1.0 / rank if rank else 0.0
            stats[key]["recall"] += 1.0 if rank else 0.0
            stats[key]["n"] += 1
            if is_long:
                stats[key]["long_mrr"] += 1.0 / rank if rank else 0.0
                stats[key]["long_recall"] += 1.0 if rank else 0.0
                stats[key]["long_n"] += 1

    result = {}
    for key, item in stats.items():
        result[key] = {
            "queries": item["n"],
            "mrr_at_k": item["mrr"] / item["n"] if item["n"] else 0.0,
            "recall_at_k": item["recall"] / item["n"] if item["n"] else 0.0,
            "long_queries": item["long_n"],
            "long_mrr_at_k": item["long_mrr"] / item["long_n"] if item["long_n"] else 0.0,
            "long_recall_at_k": item["long_recall"] / item["long_n"] if item["long_n"] else 0.0,
            "alpha": configs.get(key),
        }
    return {"queries": len(query_ids), "configs": configs, "results": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()

    validation = tune(args.results_dir, args.top_n, args.eval_k)
    test = evaluate_test(args.results_dir, validation, args.top_n, args.eval_k)
    summary = {"validation": validation, "test": test}
    output = args.output or args.results_dir / "feature_rerank.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(test["results"], indent=2))
    print(f"saved -> {output}")

    lines = [
        "# Query-condition and signature re-ranking",
        "",
        "| Method | Test MRR | Test Recall | Long-query MRR | Long-query Recall |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, item in test["results"].items():
        lines.append(
            f"| {key} | {item['mrr_at_k']:.4f} | {item['recall_at_k']:.4f} | "
            f"{item['long_mrr_at_k']:.4f} | {item['long_recall_at_k']:.4f} |"
        )
    markdown = args.markdown or args.results_dir / "feature_rerank.md"
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved -> {markdown}")


if __name__ == "__main__":
    main()
