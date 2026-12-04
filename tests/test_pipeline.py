"""Unit tests for preprocessing, tokenisation and ranking metrics."""
from src.eval_protocol import evaluate_rankings, mrr_at_k, rank_of, recall_at_k
from src.preprocess import first_sentence, is_leaked, strip_docstring
from src.text_utils import split_identifier, tokenize_code, tokenize_query


def test_strip_docstring_ast() -> None:
    code = '''def add(a, b):
    """Add two numbers.

    Extra explanation.
    """
    return a + b
'''
    cleaned, removed, mode = strip_docstring(code)
    assert removed is True
    assert mode == "ast"
    assert "Add two numbers" not in cleaned
    assert "return a + b" in cleaned
    assert cleaned.startswith("def add")


def test_strip_docstring_without_docstring() -> None:
    code = "def add(a, b):\n    return a + b\n"
    cleaned, removed, mode = strip_docstring(code)
    assert removed is False
    assert mode == "none"
    assert cleaned == code.strip("\n")


def test_strip_docstring_python2_fallback() -> None:
    code = 'def f(x):\n    """Old style."""\n    print x\n'
    cleaned, removed, _ = strip_docstring(code)
    assert removed is True
    assert "Old style" not in cleaned
    assert "print x" in cleaned


def test_first_sentence() -> None:
    assert first_sentence("Extracts video ID from URL.\n\n    More detail.") == "Extracts video ID from URL."
    assert first_sentence("Parameters\n----------\nvalue: int") == "Parameters"
    assert first_sentence("Read file.\nReturn its content.") == "Read file."


def test_leak_detection() -> None:
    query = "Extracts video ID from URL."
    leaked_code = "def f(url):\n    # Extracts video ID from URL\n    return url"
    clean_code = "def f(url):\n    return url"
    assert is_leaked(query, leaked_code) is True
    assert is_leaked(query, clean_code) is False


def test_tokenization() -> None:
    assert split_identifier("get_vid_from_url") == ["get", "vid", "from", "url"]
    assert split_identifier("HTTPServer") == ["http", "server"]
    tokens = tokenize_code("def get_vid_from_url(url): return url")
    assert "get" in tokens and "vid" in tokens and "url" in tokens
    assert tokenize_query("Extract the video ID from a URL") == ["extract", "video", "id", "url"]


def test_metrics() -> None:
    assert rank_of(["a", "b", "c"], "a", 10) == 1
    assert rank_of(["a", "b", "c"], "c", 10) == 3
    assert rank_of(["a", "b", "c"], "z", 10) == 0
    assert mrr_at_k(["a", "b", "c"], "a", 10) == 1.0
    assert abs(mrr_at_k(["a", "b", "c"], "c", 10) - 1 / 3) < 1e-9
    assert mrr_at_k(["a", "b", "c"], "z", 10) == 0.0
    assert recall_at_k(["a", "b", "c"], "b", 10) == 1.0
    assert recall_at_k(["a", "b", "c"], "z", 10) == 0.0

    result = evaluate_rankings([["a", "b"], ["b", "a"]], ["a", "b"], k=10)
    assert result["queries"] == 2
    assert result["mrr_at_k"] == 1.0
    assert result["recall_at_k"] == 1.0
