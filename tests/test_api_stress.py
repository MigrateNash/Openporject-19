"""Validate the hand-written API-condition stress set."""
import json

from src.api_features import extract_api_calls
from src.config import PROCESSED_DIR, ROOT


def test_api_stress_set() -> None:
    rows = json.loads((ROOT / "data" / "api_stress.json").read_text(encoding="utf-8"))
    assert 20 <= len(rows) <= 30

    records: dict[str, dict] = {}
    with (PROCESSED_DIR / "test.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[record["id"]] = record

    for row in rows:
        assert row["id"] in records, row["id"]
        assert row["api"].lower() in row["query"].lower(), row["api"]
        calls = {call.lower() for call in extract_api_calls(records[row["id"]]["code"])}
        assert row["api"].lower() in calls, (row["id"], row["api"], calls)
