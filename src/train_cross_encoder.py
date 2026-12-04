"""Fine-tune a cross-encoder / BGE reranker with hard negatives.

Input JSONL rows: {"query", "positive_code", "negative_code"}.
Each row produces (query, positive) label 1 and (query, negative) label 0.
The saved model can be passed to cross_encoder_rerank.py or combined_rerank.py
via ``--model``.

Examples:
  # smoke test on CPU
  python -m src.train_cross_encoder --pairs-file data/processed/train_pairs_sample.jsonl \
    --model models/ms-marco-minilm-l6 --max-steps 2 --batch-size 2 --device cpu \
    --output models/minilm-sanity

  # server BGE reranker
  python -m src.train_cross_encoder --pairs-file data/processed/train_pairs.jsonl \
    --model models/bge-reranker-base --epochs 1 --batch-size 8 --device cuda \
    --output models/bge-reranker-finetuned
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-file", type=Path, default=Path("data/processed/train_pairs_sample.jsonl"))
    parser.add_argument("--model", default="models/bge-reranker-base")
    parser.add_argument("--output", type=Path, default=Path("models/reranker-finetuned"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    pairs = load_jsonl(args.pairs_file)
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"pairs={len(pairs):,} device={device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    steps_per_epoch = max(1, math.ceil(len(pairs) / args.batch_size))
    total_steps = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
    print(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps}")
    step = 0
    epoch = 0
    model.train()
    while step < total_steps:
        random.shuffle(pairs)
        for start in range(0, len(pairs), args.batch_size):
            batch = pairs[start : start + args.batch_size]
            if not batch:
                continue
            texts = []
            labels = []
            for pair in batch:
                texts.append((pair["query"], pair["positive_code"]))
                labels.append(1.0)
                texts.append((pair["query"], pair["negative_code"]))
                labels.append(0.0)
            encoded = tokenizer(
                [item[0] for item in texts],
                [item[1] for item in texts],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            labels_tensor = torch.tensor(labels, dtype=torch.float, device=device)
            logits = model(**encoded).logits.squeeze(-1)
            loss = loss_fn(logits, labels_tensor)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"epoch={epoch} step={step}/{total_steps} loss={loss.item():.4f}")
            if step >= total_steps:
                break
        epoch += 1

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
