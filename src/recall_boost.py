"""Improve top-100 recall with field-weighted BM25 and exact identifier/API boosts.

Baseline is the saved BM25 + semantic RRF top-100.  We rebuild a BM25 index
with field weights (function name x3, args x2, API calls x2, code x1), then
add an exact-match bonus for candidates whose function name/args/API contain a
query identifier.  Evaluate Recall@100 / Recall@20 on the same gold labels.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.api_features import extract_api_calls
from src.api_rerank import load_records
from src.query_conditions import extract_conditions
from src.signature_features import extract_signature
from src.text_utils import split_identifier, tokenize_code, tokenize_query


def field_corpus(records: list[dict]):
    corpus = []
    exact_index: dict[str, set[int]] = defaultdict(set)
    exact_df: Counter[str] = Counter()
    for index, record in enumerate(records):
        code_tokens = tokenize_code(record["code"])
        signature = extract_signature(record["code"])
        name_tokens = split_identifier(signature["name"])
        arg_tokens = []
        for arg in signature["args"]:
            arg_tokens.extend(split_identifier(arg))
        api_calls = extract_api_calls(record["code"])
        api_tokens = []
        for call in api_calls:
            api_tokens.extend(tokenize_code(call))
        decorator_tokens = []
        for decorator in signature["decorators"]:
            decorator_tokens.extend(tokenize_code(decorator))

        corpus.append(
            code_tokens
            + name_tokens * 3
            + arg_tokens * 2
            + api_tokens * 2
            + decorator_tokens * 2
        )

        exact_tokens = set(name_tokens) | set(arg_tokens) | {call.lower() for call in api_calls}
        for token in exact_tokens:
            if len(token) >= 3:
                exact_index[token].add(index)
                exact_df[token] += 1
    # Keep only reasonably rare exact tokens; common names would flood the bonus.
    exact_index = {token: docs for token, docs in exact_index.items() if 1 < exact_df[token] <= 300}
    return corpus, exact_index


def query_tokens(query: str) -> list[str]:
    tokens = tokenize_query(query)
    conditions = extract_conditions(query)
    for item in conditions["identifiers"] + conditions["api"]:
        tokens.extend(tokenize_code(item) * 2)
    return tokens


def rrf_top(lexical: list[str], semantic: list[str], top_n: int = 100) -> list[str]:
    fused: dict[str, float] = defaultdict(float)
    for ranked, weight in ((lexical, 0.5), (semantic, 0.5)):
        for position, item_id in enumerate(ranked[:100], start=1):
            fused[item_id] += weight / (10 + position)
    return sorted(fused, key=lambda item_id: (-fused[item_id], item_id))[:top_n]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_full"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit-queries", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    records = load_records(args.split)
    records = [records[item_id] for item_id in sorted(records)]
    records = records[: args.limit_queries] if args.limit_queries else records
    ids = [record["id"] for record in records]
    id_to_index = {item_id: index for index, item_id in enumerate(ids)}
    gold_set = set(ids)

    lexical = {}
    semantic = {}
    for filename, target in (
        (f"bm25_{args.split}_rankings.jsonl", lexical),
        (f"semantic_{args.split}_rankings.jsonl", semantic),
    ):
        with (args.results_dir / filename).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    target[row["query_id"]] = row["ranked"]

    query_ids = [query_id for query_id in ids if query_id in lexical and query_id in semantic]
    corpus, exact_index = field_corpus(records)
    bm25 = BM25Okapi(corpus)

    stats = {
        "baseline_bm25_top100": 0,
        "baseline_bm25_top20": 0,
        "semantic_top100": 0,
        "semantic_top20": 0,
        "rrf_top100": 0,
        "rrf_top20": 0,
        "field_top100": 0,
        "field_top20": 0,
        "field_bonus_top100": Counter(),
        "field_bonus_top20": Counter(),
        "pool_recall": 0,
        "pool_sizes": [],
        "recovered_examples": [],
    }

    for query_id in query_ids:
        record = records[id_to_index[query_id]]
        query = record["query"]
        conditions = extract_conditions(query)
        exact_tokens = set()
        for item in conditions["identifiers"] + conditions["api"]:
            exact_tokens.update(tokenize_code(item))
        exact_docs = set()
        for token in exact_tokens:
            exact_docs.update(exact_index.get(token, set()))

        base_bm25 = lexical[query_id]
        base_semantic = semantic[query_id]
        rrf_ids = rrf_top(base_bm25, base_semantic, 100)
        if query_id in base_bm25[:100]:
            stats["baseline_bm25_top100"] += 1
        if query_id in base_bm25[:20]:
            stats["baseline_bm25_top20"] += 1
        if query_id in base_semantic[:100]:
            stats["semantic_top100"] += 1
        if query_id in base_semantic[:20]:
            stats["semantic_top20"] += 1
        if query_id in rrf_ids:
            stats["rrf_top100"] += 1
        if query_id in rrf_ids[:20]:
            stats["rrf_top20"] += 1

        scores = bm25.get_scores(query_tokens(query))
        top_indices = np.argpartition(scores, -100)[-100:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        field_top = [ids[int(index)] for index in top_indices]
        if query_id in field_top[:100]:
            stats["field_top100"] += 1
        if query_id in field_top[:20]:
            stats["field_top20"] += 1

        gold_index = id_to_index[query_id]
        for bonus in (1, 2, 5, 10):
            adjusted = scores.copy()
            for index in exact_docs:
                adjusted[index] += bonus
            indices = np.argpartition(adjusted, -100)[-100:]
            indices = indices[np.argsort(adjusted[indices])[::-1]]
            bonus_top = [ids[int(index)] for index in indices]
            if query_id in bonus_top[:100]:
                stats["field_bonus_top100"][bonus] += 1
            if query_id in bonus_top[:20]:
                stats["field_bonus_top20"][bonus] += 1

        pool = set(rrf_ids) | set(field_top) | {ids[index] for index in exact_docs}
        stats["pool_sizes"].append(len(pool))
        if query_id in pool:
            stats["pool_recall"] += 1
            if query_id not in rrf_ids and len(stats["recovered_examples"]) < 5:
                stats["recovered_examples"].append(
                    {"query": query, "gold": record["func_name"], "repo": record["repository"]}
                )

    total = len(query_ids)
    output = {
        "split": args.split,
        "queries": total,
        "baseline": {
            "bm25_top100": stats["baseline_bm25_top100"],
            "bm25_top20": stats["baseline_bm25_top20"],
            "semantic_top100": stats["semantic_top100"],
            "semantic_top20": stats["semantic_top20"],
            "rrf_top100": stats["rrf_top100"],
            "rrf_top20": stats["rrf_top20"],
        },
        "field_bm25": {
            "top100": stats["field_top100"],
            "top20": stats["field_top20"],
        },
        "field_bonus": {
            str(bonus): {
                "top100": stats["field_bonus_top100"][bonus],
                "top20": stats["field_bonus_top20"][bonus],
            }
            for bonus in (1, 2, 5, 10)
        },
        "pool": {
            "recall": stats["pool_recall"],
            "mean_size": sum(stats["pool_sizes"]) / len(stats["pool_sizes"]),
        },
        "recovered_examples": stats["recovered_examples"],
    }
    output_path = args.output or args.results_dir / f"recall_boost_{args.split}.json"
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"saved -> {output_path}")


if __name__ == "__main__":
    main()
