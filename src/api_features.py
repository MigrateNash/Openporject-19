"""Extract API-call features from Python code and API mentions from queries.

The feature is deliberately conservative: it only becomes active when the
query explicitly names an API (dotted call such as ``os.path.join`` or a
snake_case identifier such as ``read_csv``).  Otherwise it returns zero and
the base ranking is left untouched.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import textwrap
import warnings
from collections import Counter
from pathlib import Path

from src.config import PROCESSED_DIR

DOTTED_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
SNAKE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")
IGNORED_CALLS = {"self", "cls", "super", "print", "len", "str", "int", "float", "list", "dict", "set", "tuple"}


def call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return call_name(node.func)
    return ""


def extract_api_calls(code: str) -> list[str]:
    """Return de-duplicated dotted call names in source order."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return []
    calls: list[str] = []
    seen: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = call_name(node.func)
        if not name or name in IGNORED_CALLS or name.startswith(("self.", "cls.")):
            continue
        if name not in seen:
            seen.add(name)
            calls.append(name)
    return calls


COMMON_ABBREVIATIONS = {"i.e", "e.g", "etc", "vs", "cf", "al", "eg", "ie", "fig", "eq", "approx"}
DOMAIN_SUFFIXES = (
    ".com", ".org", ".net", ".io", ".edu", ".gov", ".html", ".htm", ".php",
    ".py", ".js", ".json", ".csv", ".txt", ".md", ".xml", ".yaml", ".yml",
)
VARIABLE_SUFFIXES = (
    "_id", "_ids", "_name", "_path", "_key", "_url", "_file", "_dir", "_type",
    "_size", "_count", "_list", "_index", "_flag", "_value", "_time", "_date",
)
API_CONTEXT_WORDS = {
    "method", "function", "call", "calls", "api", "using", "use", "uses",
    "invoke", "invokes", "wrapper", "wraps",
}
API_LIBRARY_HEADS = {
    "os", "sys", "json", "re", "pd", "np", "requests", "pandas", "numpy",
    "torch", "tf", "django", "flask", "sqlalchemy", "matplotlib", "sklearn",
}


def _is_noise(value: str) -> bool:
    if value in COMMON_ABBREVIATIONS or value.startswith("www."):
        return True
    return any(value.endswith(suffix) for suffix in DOMAIN_SUFFIXES)


def _looks_like_api(value: str, query: str) -> bool:
    lower = query.lower()
    if f"{value}(" in lower or f"{value} (" in lower:
        return True
    if any(word in lower.split() for word in API_CONTEXT_WORDS):
        return True
    return value.split(".")[0] in API_LIBRARY_HEADS


def extract_query_api_mentions(query: str) -> list[str]:
    """Return high-confidence API mentions from the query.

    Dotted names are kept unless they look like abbreviations, domains or file
    names.  Snake_case tokens are kept only when the query uses API language
    (``call``/``method``/``using``...), a call form, or a known library head.
    This avoids treating parameter names such as ``user_id`` as API
    constraints.
    """
    mentions: list[str] = []
    seen: set[str] = set()
    dotted = [
        match.group(0).lower()
        for match in DOTTED_RE.finditer(query)
        if not _is_noise(match.group(0).lower())
    ]
    for value in dotted:
        if value not in seen:
            seen.add(value)
            mentions.append(value)
    for match in SNAKE_RE.finditer(query):
        value = match.group(0).lower()
        if value in seen or _is_noise(value):
            continue
        # ``pandas.read_csv`` already covers the ``read_csv`` token.
        if any(dotted_name == value or dotted_name.endswith("." + value) for dotted_name in dotted):
            continue
        lower = query.lower()
        call_form = f"{value}(" in lower or f"{value} (" in lower
        library_head = value.split(".")[0] in API_LIBRARY_HEADS
        if value.endswith(VARIABLE_SUFFIXES) and not (call_form or library_head):
            continue
        if not _looks_like_api(value, query):
            continue
        seen.add(value)
        mentions.append(value)
    return mentions


def api_match_score(query: str, code: str) -> tuple[float, int]:
    """Fraction of explicit query API mentions present in the code.

    Returns (score in [0,1], number of query mentions).  A zero mention count
    means the feature is not applicable and callers should keep the base rank.
    """
    mentions = extract_query_api_mentions(query)
    if not mentions:
        return 0.0, 0
    calls = extract_api_calls(code)
    full_names = {call.lower() for call in calls}
    last_names = {call.lower().split(".")[-1] for call in calls}
    matches = 0
    for mention in mentions:
        if "." in mention:
            if any(
                call == mention or call.endswith("." + mention) or mention.endswith("." + call)
                for call in full_names
            ):
                matches += 1
        elif mention in last_names:
            matches += 1
    return matches / len(mentions), len(mentions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    records = []
    with (PROCESSED_DIR / f"{args.split}.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if args.limit:
        records = records[: args.limit]

    mention_counter: Counter[str] = Counter()
    api_queries = 0
    parseable = 0
    total_calls = 0
    examples: list[dict] = []
    for record in records:
        mentions = extract_query_api_mentions(record["query"])
        calls = extract_api_calls(record["code"])
        if calls:
            parseable += 1
            total_calls += len(calls)
        if mentions:
            api_queries += 1
            mention_counter.update(mentions)
            if len(examples) < 10:
                examples.append({"query": record["query"], "mentions": mentions, "func": record["func_name"]})
    print(
        json.dumps(
            {
                "split": args.split,
                "records": len(records),
                "queries_with_explicit_api": api_queries,
                "api_query_ratio": round(api_queries / len(records), 4) if records else 0,
                "parseable_code": parseable,
                "parse_rate": round(parseable / len(records), 4) if records else 0,
                "mean_api_calls": round(total_calls / parseable, 2) if parseable else 0,
                "top_mentions": mention_counter.most_common(10),
                "examples": examples,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
