"""Contrastive fine-tuning for UniXcoder.

In-batch negatives are used as a first-stage objective; hard negatives can be
added later by mixing more code examples into the batch.  The saved model can
be passed to semantic_search.py via ``--model-dir``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    return F.normalize(pooled, p=2, dim=1)


def encode(texts, tokenizer, model, device, max_length, batch_size):
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        hidden = model(**encoded).last_hidden_state
        vectors.append(mean_pool(hidden, encoded["attention_mask"]))
    return torch.cat(vectors, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train_sample.jsonl"))
    parser.add_argument("--model-dir", default="models/unixcoder-base")
    parser.add_argument("--output", type=Path, default=Path("models/unixcoder-finetuned"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--max-query-length", type=int, default=128)
    parser.add_argument("--max-code-length", type=int, default=256)
    parser.add_argument("--encode-batch-size", type=int, default=8)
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

    records = load_jsonl(args.train_file)
    if args.limit:
        records = records[: args.limit]
    print(f"train records={len(records):,} device={device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    steps_per_epoch = max(1, math.ceil(len(records) / args.batch_size))
    total_steps = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
    print(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps}")
    step = 0
    epoch = 0
    model.train()
    while step < total_steps:
        random.shuffle(records)
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            if len(batch) < 2:
                continue
            queries = [record["query"] for record in batch]
            codes = [record["code"] for record in batch]
            q = encode(queries, tokenizer, model, device, args.max_query_length, args.encode_batch_size)
            c = encode(codes, tokenizer, model, device, args.max_code_length, args.encode_batch_size)
            logits = q @ c.T / args.temperature
            labels = torch.arange(len(batch), device=device)
            loss = F.cross_entropy(logits, labels)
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
