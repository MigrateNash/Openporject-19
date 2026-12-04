"""Function-signature features for re-ranking top candidates."""
from __future__ import annotations

import ast
import re
import textwrap
import warnings

from src.text_utils import split_identifier, tokenize_code, tokenize_query

FALLBACK_DEF_RE = re.compile(r"def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)")


def _empty_signature() -> dict:
    return {"name": "", "args": [], "decorators": [], "tokens": set()}


def extract_signature(code: str) -> dict:
    source = textwrap.dedent(code)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except SyntaxError:
        match = FALLBACK_DEF_RE.search(source)
        if not match:
            return _empty_signature()
        name = match.group(1)
        args = [part.strip().split("=")[0].strip() for part in match.group(2).split(",") if part.strip()]
        tokens = set(tokenize_code(name + " " + " ".join(args)))
        return {"name": name, "args": args, "decorators": [], "tokens": tokens}

    node = next(
        (item for item in tree.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if node is None:
        return _empty_signature()
    args = [arg.arg for arg in node.args.args + node.args.kwonlyargs]
    decorators = []
    if hasattr(ast, "unparse"):
        decorators = [ast.unparse(item) for item in node.decorator_list]
    tokens: set[str] = set()
    for text in [node.name, *args, *decorators]:
        tokens.update(tokenize_code(text))
    return {"name": node.name, "args": args, "decorators": decorators, "tokens": tokens}


def signature_score(query: str, signature: dict) -> float:
    query_tokens = set(tokenize_query(query))
    if not query_tokens or not signature["tokens"]:
        return 0.0
    name_tokens = set(split_identifier(signature["name"]))
    arg_tokens: set[str] = set()
    for arg in signature["args"]:
        arg_tokens.update(split_identifier(arg))
    decorator_tokens: set[str] = set()
    for decorator in signature["decorators"]:
        decorator_tokens.update(tokenize_code(decorator))

    name_hit = len(query_tokens & name_tokens) / len(name_tokens) if name_tokens else 0.0
    arg_hit = len(query_tokens & arg_tokens) / len(arg_tokens) if arg_tokens else 0.0
    decorator_hit = (
        len(query_tokens & decorator_tokens) / len(decorator_tokens) if decorator_tokens else 0.0
    )
    return 0.6 * name_hit + 0.3 * arg_hit + 0.1 * decorator_hit
