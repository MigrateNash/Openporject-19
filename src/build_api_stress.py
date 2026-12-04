"""Find candidates for the human-written API-condition stress set.

We keep functions whose original docstring does NOT explicitly mention an API,
but whose code calls at least two APIs.  A human then rewrites the query to
name one API explicitly, keeping the same gold function.  This isolates the
value of the API feature without reusing the docstring as a label.
"""
from __future__ import annotations

import json

from src.api_features import extract_api_calls, extract_query_api_mentions
from src.config import PROCESSED_DIR, RESULTS_DIR

LIMIT_CANDIDATES = 2000
MAX_CANDIDATES = 80


def main() -> None:
    records = []
    with (PROCESSED_DIR / "test.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    records = records[:LIMIT_CANDIDATES]

    candidates = []
    for record in records:
        query = record["query"]
        if extract_query_api_mentions(query):
            continue
        if not (5 <= len(query.split()) <= 20):
            continue
        apis = extract_api_calls(record["code"])
        if len(apis) < 2:
            continue
        # Prefer a dotted call; it is the least ambiguous API condition.
        api = next((name for name in apis if "." in name), apis[0])
        candidates.append(
            {
                "id": record["id"],
                "query": query,
                "func_name": record["func_name"],
                "repository": record["repository"],
                "path": record["path"],
                "api": api,
                "apis": apis[:12],
                "code": record["code"],
            }
        )
        if len(candidates) >= MAX_CANDIDATES:
            break

    output = RESULTS_DIR / "api_stress_candidates.json"
    output.write_text(json.dumps(candidates, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"candidates": len(candidates), "output": str(output)}, indent=2))
    for candidate in candidates[:20]:
        print(f"\n[{candidate['id']}] {candidate['func_name']} @ {candidate['repository']}")
        print(f"  query: {candidate['query']}")
        print(f"  api:   {candidate['api']}")


if __name__ == "__main__":
    main()
