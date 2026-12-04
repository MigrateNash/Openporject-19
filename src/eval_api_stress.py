"""Evaluate the human-written API-condition stress set.

Compares BM25, UniXcoder, RRF and RRF+API on queries that explicitly name an
API.  Uses the 2,000-candidate test subset and the cached code embeddings.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.api_features import api_match_score, extract_api_calls, extract_query_api_mentions
from src.config import PROCESSED_DIR, RESULTS_DIR, ROOT
from src.eval_protocol import evaluate_rankings, rank_of
from src.semantic_search import encode
from src.text_utils import tokenize_code, tokenize_query

LIMIT_CANDIDATES = 2000


def load_records(limit: int = LIMIT_CANDIDATES) -> list[dict]:
    records = []
    with (PROCESSED_DIR / "test.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
                if len(records) >= limit:
                    break
    return records


def rrf_scores(lexical_order, semantic_order, lexical_weight=0.5, semantic_weight=0.5, k=60, top_n=100):
    scores: dict[int, float] = defaultdict(float)
    for order, weight in ((lexical_order, lexical_weight), (semantic_order, semantic_weight)):
        for position, index in enumerate(order[:top_n], start=1):
            scores[int(index)] += weight / (k + position)
    return scores


def rerank_api(query, ranked, records, beta):
    mentions = extract_query_api_mentions(query)
    if not mentions or beta <= 0:
        return ranked
    best = ranked[0][1] or 1.0
    scored = []
    for index, score in ranked:
        api_score, _ = api_match_score(query, records[int(index)]["code"])
        scored.append((int(index), (1 - beta) * (score / best) + beta * api_score))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", type=Path, default=ROOT / "data" / "api_stress.json")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "unixcoder-base")
    parser.add_argument("--code-emb", type=Path, default=RESULTS_DIR / "emb_code_test_2000_256.npy")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "api_stress_results.json")
    args = parser.parse_args()

    stress = json.loads(args.stress.read_text(encoding="utf-8"))
    records = load_records()
    by_id = {record["id"]: index for index, record in enumerate(records)}
    missing = [row["id"] for row in stress if row["id"] not in by_id]
    if missing:
        raise SystemExit(f"stress gold ids not in the 2k candidate subset: {missing[:5]}")

    corpus = [tokenize_code(record["code"]) for record in records]
    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi(corpus)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.model_dir).to(device).eval()
    code_emb = np.load(args.code_emb)
    if code_emb.shape[0] != len(records):
        raise SystemExit("code embedding cache does not match the 2,000-candidate subset")

    methods = ["bm25", "semantic", "rrf", "rrf_api_0.1", "rrf_api_0.2", "rrf_api_0.5"]
    rankings = {method: [] for method in methods}
    per_query = []
    for row in stress:
        query = row["query"]
        gold_index = by_id[row["id"]]
        bm25_scores = bm25.get_scores(tokenize_query(query))
        bm25_order = np.argsort(bm25_scores)[::-1][:100]

        query_emb = encode([query], tokenizer, model, device, 1, 64, "stress")
        semantic_scores = (query_emb @ code_emb.T)[0]
        semantic_order = np.argsort(semantic_scores)[::-1][:100]

        fused = rrf_scores(bm25_order, semantic_order)
        rrf_ranked = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:100]

        rankings["bm25"].append([records[int(index)]["id"] for index in bm25_order[: args.k]])
        rankings["semantic"].append([records[int(index)]["id"] for index in semantic_order[: args.k]])
        rankings["rrf"].append([records[int(index)]["id"] for index, _ in rrf_ranked[: args.k]])
        for beta in (0.1, 0.2, 0.5):
            reranked = rerank_api(query, rrf_ranked, records, beta)
            rankings[f"rrf_api_{beta}"].append([records[index]["id"] for index, _ in reranked[: args.k]])

        per_query.append(
            {
                "id": row["id"],
                "query": query,
                "api": row["api"],
                "gold_func": records[gold_index]["func_name"],
                "gold_has_api": row["api"].lower() in {call.lower() for call in extract_api_calls(records[gold_index]["code"])},
                "ranks": {method: rank_of(rankings[method][-1], row["id"], args.k) for method in methods},
            }
        )

    correct_ids = [row["id"] for row in stress]
    metrics = {method: evaluate_rankings(rankings[method], correct_ids, args.k) for method in methods}
    output = {
        "stress_queries": len(stress),
        "k": args.k,
        "metrics": metrics,
        "per_query": per_query,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"stress_queries": len(stress), "metrics": metrics}, indent=2))
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
