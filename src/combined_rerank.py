"""Two-stage re-ranking: condition+signature top-100 -> cross-encoder top-N.

Stage 1 uses the cheap `both` feature (condition + signature) to reorder the
RRF top-100.  Stage 2 sends only the top-N candidates to a cross-encoder.
This avoids paying cross-encoder cost for candidates that stage 1 already
ranks low, while improving the quality of the candidates that enter stage 2.

Local sanity check (CPU, 200 queries):
    python -m src.combined_rerank --split test --limit-queries 200 \
        --top-n 20 --model models/ms-marco-minilm-l6 \
        --results-dir results_full --output results_full/combined_rerank_test_200.json

Full run on the server:
    python -m src.combined_rerank --split test --limit-queries 0 \
        --top-n 20 --batch-size 64 --device cuda \
        --model models/bge-reranker-base \
        --results-dir results --output results/combined_rerank_test.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.api_rerank import load_records
from src.eval_protocol import evaluate_rankings, rank_of
from src.feature_rerank import base_rank, feature_value, load_features
from src.fuse import load_rankings
from src.query_conditions import condition_score, extract_conditions
from src.signature_features import signature_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument("--bm25", type=Path, default=None)
    parser.add_argument("--semantic", type=Path, default=None)
    parser.add_argument("--model", default="models/bge-reranker-base")
    parser.add_argument("--top-n", type=int, default=20, help="candidates entering the cross-encoder")
    parser.add_argument("--feature-alpha", type=float, default=0.7)
    parser.add_argument("--limit-queries", type=int, default=200, help="0 means all queries")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-code-chars", type=int, default=1200)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from sentence_transformers import CrossEncoder
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    records = load_records(args.split, args.data_file)
    lexical = load_rankings(args.bm25 or args.results_dir / f"bm25_{args.split}_rankings.jsonl")
    semantic = load_rankings(args.semantic or args.results_dir / f"semantic_{args.split}_rankings.jsonl")
    query_ids = sorted(set(lexical) & set(semantic) & set(records))
    if args.limit_queries:
        query_ids = query_ids[: args.limit_queries]

    model = CrossEncoder(args.model, device=device)
    if hasattr(model, "max_seq_length"):
        model.max_seq_length = args.max_length
    elif hasattr(model, "max_length"):
        model.max_length = args.max_length

    feature_cache: dict = {}
    base_rankings = []
    stage1_rankings = []
    stage2_rankings = []
    gold_in_stage1_topn = 0
    ce_latencies = []
    started = time.perf_counter()

    for index, query_id in enumerate(query_ids, start=1):
        ranked, _ = base_rank(lexical[query_id], semantic[query_id], top_n=100)
        load_features(records, {item_id for item_id, _ in ranked}, feature_cache)
        conditions = extract_conditions(records[query_id]["query"])
        best_rrf = ranked[0][1] or 1.0

        stage1 = []
        for item_id, rrf_score in ranked:
            tokens, lower, signature = feature_cache[item_id]
            feature = feature_value(
                "both",
                condition_score(conditions, tokens, lower),
                signature_score(records[query_id]["query"], signature),
            )
            score = (1 - args.feature_alpha) * (rrf_score / best_rrf) + args.feature_alpha * feature
            stage1.append((item_id, score))
        stage1.sort(key=lambda pair: (-pair[1], pair[0]))
        stage1_ids = [item_id for item_id, _ in stage1]

        base_rankings.append([item_id for item_id, _ in ranked[: args.k]])
        stage1_rankings.append(stage1_ids[: args.k])
        if query_id in stage1_ids[: args.top_n]:
            gold_in_stage1_topn += 1

        step = time.perf_counter()
        pairs = [
            (records[query_id]["query"], records[item_id]["code"][: args.max_code_chars])
            for item_id in stage1_ids[: args.top_n]
        ]
        scores = model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False)
        reranked = sorted(zip(stage1_ids[: args.top_n], scores), key=lambda pair: (-float(pair[1]), pair[0]))
        stage2_rankings.append([item_id for item_id, _ in reranked[: args.k]])
        ce_latencies.append(time.perf_counter() - step)

        if index % 50 == 0:
            print(f"  {index}/{len(query_ids)} queries", flush=True)

    base_metrics = evaluate_rankings(base_rankings, query_ids, args.k)
    stage1_metrics = evaluate_rankings(stage1_rankings, query_ids, args.k)
    stage2_metrics = evaluate_rankings(stage2_rankings, query_ids, args.k)
    output = {
        "model": args.model,
        "split": args.split,
        "device": device,
        "queries": len(query_ids),
        "top_n": args.top_n,
        "feature_alpha": args.feature_alpha,
        "gold_in_stage1_topn": gold_in_stage1_topn,
        "gold_in_stage1_topn_rate": gold_in_stage1_topn / len(query_ids) if query_ids else 0.0,
        "base": base_metrics,
        "stage1_both": stage1_metrics,
        "stage2_cross_encoder": stage2_metrics,
        "mean_cross_encoder_seconds": float(np.mean(ce_latencies)) if ce_latencies else 0.0,
        "total_seconds": round(time.perf_counter() - started, 1),
    }
    output_path = args.output or args.results_dir / f"combined_rerank_{args.split}.json"
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"saved -> {output_path}")


if __name__ == "__main__":
    main()
