"""Unit tests for query-condition and function-signature features."""
from src.query_conditions import candidate_terms, condition_score, extract_conditions
from src.signature_features import extract_signature, signature_score


def test_extract_conditions() -> None:
    conditions = extract_conditions("Use os.path.join to build file_path for the output directory.")
    assert "os.path.join" in conditions["api"]
    assert "file_path" in conditions["identifiers"]
    assert "build" in conditions["keywords"]


def test_condition_score_prefers_matching_code() -> None:
    conditions = extract_conditions("Use os.path.join to build file_path.")
    tokens, lower = candidate_terms("def build_file_path(base, name):\n    return os.path.join(base, name)\n")
    score = condition_score(conditions, tokens, lower)
    assert score > 0

    other_tokens, other_lower = candidate_terms("def download_video(url):\n    return url\n")
    assert condition_score(conditions, other_tokens, other_lower) < score


def test_extract_signature() -> None:
    signature = extract_signature(
        "def get_file_path(user_id, base_dir='.'):\n    return base_dir + str(user_id)\n"
    )
    assert signature["name"] == "get_file_path"
    assert "user_id" in signature["args"]
    assert "base_dir" in signature["args"]


def test_signature_score() -> None:
    signature = extract_signature("def get_file_path(user_id, base_dir='.'):\n    return user_id\n")
    matching = signature_score("Get the file path for a user id and base dir", signature)
    unrelated = signature_score("Download a video from a URL", signature)
    assert matching > unrelated
