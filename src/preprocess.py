"""Build the query-code evaluation files from CodeSearchNet parquet.

Protocol (fixed before any model is tuned):
  * query  = first meaningful line of the docstring
  * code   = function source with its docstring removed (AST-aware)
  * filter = query >= 3 words, code 50..max_code_chars chars, no query text
             leaked verbatim inside the code, unique code and unique query
  * The processed split itself is the candidate library; every query has
    exactly one correct code item (its own function).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import textwrap
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR
from src.text_utils import normalize_for_match

DOCSTRING_RE = re.compile(r'^[ \t]*[rRuUbBfF]{0,2}("""|\'\'\')[\s\S]*?\1', re.M)
SECTION_HEADS = {"parameters", "args", "arguments", "returns", "return", "yields", "raises", "examples", "example"}


def first_sentence(doc: str) -> str:
    """Return the first meaningful docstring line, falling back to its first paragraph."""
    text = doc.strip()
    text = re.sub(r"^[#>*\-\s]+", "", text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return ""
    lines = [line.strip() for line in paragraphs[0].splitlines() if line.strip()]
    line = lines[0] if lines else ""
    if line.lower().rstrip(":") in SECTION_HEADS:
        if len(paragraphs) > 1:
            line = paragraphs[1].splitlines()[0].strip()
        return line
    return line


def strip_docstring(code: str) -> tuple[str, bool, str]:
    """Remove the function docstring while keeping the rest of the source.

    Returns (clean_code, removed, mode).  AST line numbers are used when the
    source parses; a regex fallback handles Python 2-era snippets.
    """
    source = textwrap.dedent(code).strip("\n")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        cleaned = DOCSTRING_RE.sub("", source, count=1)
        return cleaned, cleaned != source, "regex"

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        body = getattr(node, "body", [])
        if not body:
            return source, False, "none"
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            lines = source.splitlines()
            start = first.lineno - 1
            end = first.end_lineno
            return "\n".join(lines[:start] + lines[end:]).strip("\n"), True, "ast"
        return source, False, "none"
    return source, False, "none"


def is_leaked(query: str, code: str, min_chars: int = 12) -> bool:
    normalized_query = normalize_for_match(query)
    if len(normalized_query) < min_chars:
        return False
    return normalized_query in normalize_for_match(code)


def build_split(split: str, max_code_chars: int, min_query_words: int) -> dict:
    path = RAW_DIR / f"{split}.parquet"
    df = pd.read_parquet(path)
    stats: Counter[str] = Counter(raw=len(df))
    seen_code: dict[str, str] = {}
    seen_query: dict[str, str] = {}
    records: list[dict] = []

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        if idx % 10000 == 0:
            print(f"{split}: {idx}/{len(df)}", flush=True)
        doc = row.func_documentation_string or ""
        query = first_sentence(doc)
        code_raw = row.whole_func_string or row.func_code_string or ""
        code, removed, mode = strip_docstring(code_raw)
        stats["docstring_removed"] += int(removed)
        stats[f"docstring_mode_{mode}"] += 1

        if len(query.split()) < min_query_words:
            stats["drop_short_query"] += 1
            continue
        if not (50 <= len(code) <= max_code_chars):
            stats["drop_code_length"] += 1
            continue
        if is_leaked(query, code):
            stats["drop_leak"] += 1
            continue

        code_hash = hashlib.sha1(code.encode("utf-8")).hexdigest()
        if code_hash in seen_code:
            stats["drop_duplicate_code"] += 1
            continue
        query_key = normalize_for_match(query)
        if query_key in seen_query:
            stats["drop_duplicate_query"] += 1
            continue
        seen_code[code_hash] = row.func_code_url
        seen_query[query_key] = row.func_code_url

        record_id = hashlib.sha1(
            f"{row.repository_name}|{row.func_path_in_repository}|{row.func_name}|{code}".encode("utf-8")
        ).hexdigest()[:16]
        records.append(
            {
                "id": record_id,
                "repository": row.repository_name,
                "path": row.func_path_in_repository,
                "func_name": row.func_name,
                "query": query,
                "docstring_full": doc.strip(),
                "code": code,
                "url": row.func_code_url,
                "query_words": len(query.split()),
                "code_chars": len(code),
                "docstring_mode": mode,
            }
        )

    stats["kept"] = len(records)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DIR / f"{split}.jsonl"
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    stats_path = PROCESSED_DIR / f"{split}_stats.json"
    stats_path.write_text(json.dumps(dict(stats), indent=2), encoding="utf-8")
    print(f"{split}: {len(records):,} records -> {output}")
    print(json.dumps(dict(stats), indent=2))
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", default=["test"], choices=["test", "validation", "train"])
    parser.add_argument("--max-code-chars", type=int, default=4000)
    parser.add_argument("--min-query-words", type=int, default=3)
    args = parser.parse_args()
    for split in args.split:
        build_split(split, args.max_code_chars, args.min_query_words)


if __name__ == "__main__":
    main()
