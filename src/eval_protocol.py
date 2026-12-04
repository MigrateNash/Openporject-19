"""Ranking metrics for the code-search evaluation protocol."""
from __future__ import annotations

from statistics import mean


def rank_of(ranked_ids: list[str], correct_id: str, k: int = 10) -> int:
    """1-based rank if the correct item is in the top-k, else 0."""
    for position, item_id in enumerate(ranked_ids[:k], start=1):
        if item_id == correct_id:
            return position
    return 0


def mrr_at_k(ranked_ids: list[str], correct_id: str, k: int = 10) -> float:
    rank = rank_of(ranked_ids, correct_id, k)
    return 1.0 / rank if rank else 0.0


def recall_at_k(ranked_ids: list[str], correct_id: str, k: int = 10) -> float:
    return 1.0 if rank_of(ranked_ids, correct_id, k) else 0.0


def evaluate_rankings(rankings: list[list[str]], correct_ids: list[str], k: int = 10) -> dict:
    if len(rankings) != len(correct_ids):
        raise ValueError("rankings and correct_ids must have the same length")
    hits = [rank_of(ranking, correct_id, k) for ranking, correct_id in zip(rankings, correct_ids)]
    return {
        "queries": len(hits),
        "mrr_at_k": mean(1.0 / rank if rank else 0.0 for rank in hits) if hits else 0.0,
        "recall_at_k": mean(1.0 if rank else 0.0 for rank in hits) if hits else 0.0,
        "k": k,
    }
