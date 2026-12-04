"""Cross-encoder re-ranking of RRF top-N candidates.

Local sanity check (CPU, 200 queries):
    HF_ENDPOINT=https://hf-mirror.com python -m src.cross_encoder_rerank \
        --split test --limit-queries 200 --top-n 20 \
        --model cross-encoder/ms-marco-MiniLM-L-6-v2

Full run on the server:
    python -m src.cross_encoder_rerank --split test --limit-queries 0 \
        --top-n 20 --batch-size 64 --device cuda \
        --model BAAI/bge-reranker-base
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.api_rerank import load_records
from src.config import RESULTS_DIR
from src.eval_protocol import evaluate_rankings, rank_of
from src.fuse import load_rankings


def base_rank(lexical: list[str], semantic: list[str], top_n: int = 20):
    fused: dict[str, float] = defaultdict(float)
    for ranked, weight in ((lexical, 0.5), (semantic, 0.5)):
        for position, item_id in enumerate(ranked[:100], start=1):
            fused[item_id] += weight / (10 + position)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:top_n]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--top-n", type=int, default=20)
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

    records = load_records(args.split)
    lexical = load_rankings(args.results_dir / f"bm25_{args.split}_rankings.jsonl")
    semantic = load_rankings(args.results_dir / f"semantic_{args.split}_rankings.jsonl")
    query_ids = sorted(set(lexical) & set(semantic) & set(records))
    if args.limit_queries:
        query_ids = query_ids[: args.limit_queries]

    model = CrossEncoder(args.model, device=device)
    if hasattr(model, "max_seq_length"):
        model.max_seq_length = args.max_length
    elif hasattr(model, "max_length"):
        model.max_length = args.max_length

    base_rankings = []
    ce_rankings = []
    gold_in_top_n = 0
    latencies = []
    started = time.perf_counter()
    for index, query_id in enumerate(query_ids, start=1):
        ranked = base_rank(lexical[query_id], semantic[query_id], args.top_n)
        candidate_ids = [item_id for item_id, _ in ranked]
        if query_id in candidate_ids:
            gold_in_top_n += 1
        base_rankings.append(candidate_ids[: args.k])

        step = time.perf_counter()
        pairs = [(records[query_id]["query"], records[item_id]["code"][: args.max_code_chars]) for item_id in candidate_ids]
        scores = model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False)
        reranked = sorted(zip(candidate_ids, scores), key=lambda pair: (-float(pair[1]), pair[0]))
        ce_rankings.append([item_id for item_id, _ in reranked[: args.k]])
        latencies.append(time.perf_counter() - step)
        if index % 50 == 0:
            print(f"  {index}/{len(query_ids)} queries", flush=True)

    base_metrics = evaluate_rankings(base_rankings, query_ids, args.k)
    ce_metrics = evaluate_rankings(ce_rankings, query_ids, args.k)
    output = {
        "model": args.model,
        "split": args.split,
        "device": device,
        "queries": len(query_ids),
        "top_n": args.top_n,
        "gold_in_top_n": gold_in_top_n,
        "gold_in_top_n_rate": gold_in_top_n / len(query_ids) if query_ids else 0.0,
        "base": base_metrics,
        "cross_encoder": ce_metrics,
        "mean_query_seconds": float(np.mean(latencies)) if latencies else 0.0,
        "total_seconds": round(time.perf_counter() - started, 1),
    }
    output_path = args.output or args.results_dir / f"cross_encoder_{args.split}.json"
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"saved -> {output_path}")


if __name__ == "__main__":
    main()
