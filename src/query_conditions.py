"""Extract compact conditions from long docstring queries.

A long CodeSearchNet query often contains a useful first sentence followed by
parameter descriptions.  We keep API mentions, code-like identifiers and
content keywords, and use them for a lightweight re-ranking feature.
"""
from __future__ import annotations

import re

from src.api_features import extract_query_api_mentions
from src.text_utils import tokenize_code, tokenize_query

IDENTIFIER_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b"
    r"|\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b"
)


def extract_conditions(query: str) -> dict:
    api = extract_query_api_mentions(query)
    seen = {item.lower() for item in api}

    identifiers: list[str] = []
    for match in IDENTIFIER_RE.finditer(query):
        value = match.group(0)
        if value.lower() not in seen:
            seen.add(value.lower())
            identifiers.append(value)

    keywords: list[str] = []
    keyword_seen: set[str] = set()
    for token in tokenize_query(query):
        if len(token) > 2 and token not in keyword_seen:
            keyword_seen.add(token)
            keywords.append(token)

    compact: list[str] = []
    compact_seen: set[str] = set()
    for item in api + identifiers + keywords:
        key = item.lower()
        if key not in compact_seen:
            compact_seen.add(key)
            compact.append(item)

    return {
        "api": api,
        "identifiers": identifiers[:10],
        "keywords": keywords[:15],
        "compact": compact[:20],
    }


def candidate_terms(code: str) -> tuple[set[str], str]:
    return set(tokenize_code(code)), code.lower()


def condition_score(conditions: dict, code_tokens: set[str], code_lower: str) -> float:
    keywords = {item.lower() for item in conditions["keywords"]}
    identifiers = {item.lower() for item in conditions["identifiers"]}
    keyword_hit = len(keywords & code_tokens) / len(keywords) if keywords else 0.0
    identifier_hit = (
        sum(1 for item in identifiers if item in code_tokens or item in code_lower) / len(identifiers)
        if identifiers
        else 0.0
    )
    return 0.6 * keyword_hit + 0.4 * identifier_hit
