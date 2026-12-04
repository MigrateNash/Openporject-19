"""Unit tests for API-call extraction and query API matching."""
from src.api_features import api_match_score, extract_api_calls, extract_query_api_mentions


def test_extract_api_calls() -> None:
    code = "import os\n\ndef f(a, b):\n    return os.path.join(a, b)\n"
    calls = extract_api_calls(code)
    assert "os.path.join" in calls
    assert "join" in [call.split(".")[-1] for call in calls]


def test_extract_api_calls_ignores_self() -> None:
    code = "def f(self):\n    self.run()\n    return len(self.items)\n"
    calls = extract_api_calls(code)
    assert all(not call.startswith("self.") for call in calls)
    assert "len" not in calls


def test_query_api_mentions() -> None:
    mentions = extract_query_api_mentions("Use os.path.join together with read_csv")
    assert "os.path.join" in mentions
    assert "read_csv" in mentions


def test_api_match_score() -> None:
    code = "def f(a, b):\n    return os.path.join(a, b)\n"
    score, count = api_match_score("Use os.path.join to combine paths", code)
    assert count == 1
    assert score == 1.0

    score, count = api_match_score("Combine two paths", code)
    assert count == 0
    assert score == 0.0

    score, count = api_match_score("Use pandas.read_csv to load data", code)
    assert count == 1
    assert score == 0.0
