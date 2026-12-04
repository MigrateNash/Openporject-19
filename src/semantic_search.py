"""Dense retrieval over Python functions with a code encoder.

The encoder is used as a frozen bi-encoder: mean-pooled token states, L2
normalised, cosine similarity.  Candidate embeddings are cached so the
expensive part is paid once per split/limit.

Example (CPU smoke test):
    python -m src.semantic_search --split test --limit-candidates 2000 \
        --limit-queries 500 --batch-size 16 --top-n 100
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.config import PROCESSED_DIR, RESULTS_DIR, ROOT
from src.eval_protocol import evaluate_rankings, rank_of


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=1)


@torch.no_grad()
def encode(
    texts: list[str],
    tokenizer,
    model,
    device: str,
    batch_size: int,
    max_length: int,
    label: str,
) -> np.ndarray:
    vectors: list[np.ndarray] = []
    started = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        hidden = model(**encoded).last_hidden_state
        vectors.append(mean_pool(hidden, encoded["attention_mask"]).cpu().numpy().astype(np.float32))
        if (start // batch_size) % 20 == 0:
            done = min(start + batch_size, len(texts))
            print(f"  {label}: {done}/{len(texts)} ({time.perf_counter() - started:.1f}s)", flush=True)
    return np.vstack(vectors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--data-file", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "unixcoder-base")
    parser.add_argument("--limit-candidates", type=int, default=2000)
    parser.add_argument("--limit-queries", type=int, default=500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-code-length", type=int, default=256)
    parser.add_argument("--max-query-length", type=int, default=64)
    parser.add_argument("--cache-suffix", default="", help="suffix for code embedding cache, e.g. _unixcoder_ft")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--rankings-output", type=Path, default=None)
    args = parser.parse_args()

    if not (args.model_dir / "config.json").exists():
        raise SystemExit(f"model not found in {args.model_dir}; run the download step first")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} model={args.model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir).to(device).eval()

    records = load_jsonl(args.data_file or PROCESSED_DIR / f"{args.split}.jsonl")
    candidates = records[: args.limit_candidates] if args.limit_candidates else records
    candidate_ids = {record["id"] for record in candidates}
    eval_records = [record for record in records if record["id"] in candidate_ids]
    if args.limit_queries:
        eval_records = eval_records[: args.limit_queries]
    print(f"candidates={len(candidates):,} queries={len(eval_records):,}")

    cache_path = RESULTS_DIR / f"emb_code_{args.split}_{len(candidates)}_{args.max_code_length}{args.cache_suffix}.npy"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not args.no_cache:
        code_emb = np.load(cache_path)
        print(f"loaded code embeddings from {cache_path} {code_emb.shape}")
        encode_seconds = 0.0
    else:
        started = time.perf_counter()
        code_emb = encode(
            [record["code"] for record in candidates],
            tokenizer,
            model,
            device,
            args.batch_size,
            args.max_code_length,
            "code",
        )
        encode_seconds = time.perf_counter() - started
        np.save(cache_path, code_emb)
        print(f"saved code embeddings to {cache_path} {code_emb.shape}")

    query_emb = encode(
        [record["query"] for record in eval_records],
        tokenizer,
        model,
        device,
        args.batch_size,
        args.max_query_length,
        "query",
    )

    scores = query_emb @ code_emb.T
    top_n = min(args.top_n, len(candidates))
    rankings: list[list[str]] = []
    rankings_full: list[dict] = []
    latencies: list[float] = []
    examples: list[dict] = []
    for index, record in enumerate(eval_records):
        step = time.perf_counter()
        row = scores[index]
        top_indices = np.argpartition(row, -top_n)[-top_n:]
        top_indices = top_indices[np.argsort(row[top_indices])[::-1]]
        ranked_ids = [candidates[position]["id"] for position in top_indices]
        latencies.append(time.perf_counter() - step)
        rankings.append(ranked_ids[: args.k])
        rankings_full.append({"query_id": record["id"], "ranked": ranked_ids})
        if len(examples) < 10:
            examples.append(
                {
                    "query": record["query"],
                    "gold_func": record["func_name"],
                    "gold_repo": record["repository"],
                    "rank": rank_of(ranked_ids, record["id"], args.k),
                    "top5": [
                        {
                            "func_name": candidates[position]["func_name"],
                            "repository": candidates[position]["repository"],
                            "score": round(float(row[position]), 4),
                        }
                        for position in top_indices[:5]
                    ],
                }
            )

    metrics = evaluate_rankings(rankings, [record["id"] for record in eval_records], args.k)
    metrics.update(
        {
            "method": "unixcoder_mean_pool_cosine",
            "model": str(args.model_dir),
            "device": device,
            "split": args.split,
            "candidates": len(candidates),
            "queries": len(eval_records),
            "encode_seconds": round(encode_seconds, 1),
            "mean_query_ms": round(1000 * float(np.mean(latencies)), 2),
            "p95_query_ms": round(1000 * float(np.percentile(latencies, 95)), 2),
        }
    )
    output = args.output or RESULTS_DIR / f"semantic_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"metrics": metrics, "examples": examples}, indent=2, ensure_ascii=False), encoding="utf-8")
    rankings_output = args.rankings_output or RESULTS_DIR / f"semantic_{args.split}_rankings.jsonl"
    with rankings_output.open("w", encoding="utf-8") as handle:
        for row in rankings_full:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"saved -> {output} and {rankings_output}")


if __name__ == "__main__":
    main()
