"""Tokenisation helpers shared by lexical and semantic pipelines."""
from __future__ import annotations

import re

CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
QUERY_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*|\d+")

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "be", "this", "that", "it", "as", "by", "from", "at", "if",
}


def split_identifier(token: str) -> list[str]:
    """Split snake_case and camelCase identifiers into lowercase parts."""
    parts: list[str] = []
    for chunk in token.split("_"):
        for part in CAMEL_RE.sub(" ", chunk).split():
            part = part.lower()
            if part:
                parts.append(part)
    return parts


def tokenize_code(code: str) -> list[str]:
    tokens: list[str] = []
    for match in CODE_TOKEN_RE.finditer(code):
        token = match.group(0)
        if token[0].isalpha() or token[0] == "_":
            tokens.extend(split_identifier(token))
        else:
            tokens.append(token)
    return tokens


def tokenize_query(query: str) -> list[str]:
    tokens: list[str] = []
    for match in QUERY_TOKEN_RE.finditer(query.lower()):
        token = match.group(0)
        if len(token) > 1 and token not in STOPWORDS:
            tokens.append(token)
    return tokens or [query.lower()]


def normalize_for_match(text: str) -> str:
    """Lowercase and collapse all non-alphanumeric characters to spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()
