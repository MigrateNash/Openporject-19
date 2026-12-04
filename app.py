"""Streamlit demo for Python function retrieval.

Run from code_search/:
    python -m streamlit run app.py --server.headless true
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import streamlit as st

from src.api_features import api_match_score, extract_api_calls, extract_query_api_mentions
from src.config import PROCESSED_DIR, RESULTS_DIR, ROOT
from src.text_utils import tokenize_code, tokenize_query

st.set_page_config(page_title="Python Function Search", page_icon="🔎", layout="wide")


@st.cache_data(show_spinner=False)
def load_records(limit: int) -> list[dict]:
    records: list[dict] = []
    with (PROCESSED_DIR / "test.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
                if len(records) >= limit:
                    break
    return records


@st.cache_resource(show_spinner=False)
def build_bm25(codes: tuple[str, ...]):
    from rank_bm25 import BM25Okapi

    return BM25Okapi([tokenize_code(code) for code in codes])


@st.cache_resource(show_spinner=False)
def load_encoder(model_dir: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(model_dir).to(device).eval()
    return tokenizer, model, device


@st.cache_resource(show_spinner=False)
def load_code_embeddings(variant: str, limit: int):
    if variant == "finetuned":
        small = RESULTS_DIR / "emb_code_test_2000_256_unixcoder_ft.npy"
        if small.exists():
            return np.load(small)[:limit]
        full = RESULTS_DIR / "emb_code_test_19785_256_unixcoder_ft.npy"
        if full.exists():
            return np.load(full)[:limit]
        return None
    path = RESULTS_DIR / "emb_code_test_2000_256.npy"
    return np.load(path)[:limit] if path.exists() else None


def lexical_search(query: str, bm25, top_n: int = 100):
    scores = bm25.get_scores(tokenize_query(query))
    order = np.argsort(scores)[::-1][:top_n]
    return order, scores


def dense_search(
    query: str,
    tokenizer,
    model,
    device: str,
    code_emb: np.ndarray,
    top_n: int = 100,
    max_length: int = 128,
):
    from src.semantic_search import encode

    query_emb = encode([query], tokenizer, model, device, 1, max_length, "query")
    scores = (query_emb @ code_emb.T)[0]
    order = np.argsort(scores)[::-1][:top_n]
    return order, scores


def rrf_fuse(orders: list[np.ndarray], weights: list[float], k: int = 60, top_n: int = 100):
    fused: dict[int, float] = defaultdict(float)
    for order, weight in zip(orders, weights):
        for rank, index in enumerate(order[:top_n], start=1):
            fused[int(index)] += weight / (k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:top_n]


def api_rerank(query: str, ranked: list[tuple[int, float]], records: list[dict], beta: float):
    mentions = extract_query_api_mentions(query)
    if not mentions or beta <= 0:
        return ranked, mentions
    best = ranked[0][1] or 1.0
    reranked = []
    for index, score in ranked:
        api_score, _ = api_match_score(query, records[int(index)]["code"])
        reranked.append((int(index), (1 - beta) * (score / best) + beta * api_score))
    reranked.sort(key=lambda pair: (-pair[1], pair[0]))
    return reranked, mentions


def metric_panel() -> None:
    st.sidebar.divider()
    st.sidebar.caption("D0 冒烟结果 · 2,000 候选 / 500 query")
    files = {
        "BM25": "bm25_test_2k.json",
        "UniXcoder": "semantic_test_2k.json",
        "RRF": "hybrid_test_2k.json",
        "RRF+API": "api_rerank_test_beta_0.1.json",
    }
    for name, filename in files.items():
        path = RESULTS_DIR / filename
        if path.exists():
            metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
            st.sidebar.metric(
                name,
                f"MRR {metrics['mrr_at_k']:.3f}",
                f"Recall {metrics['recall_at_k']:.3f}",
            )
    fine_path = RESULTS_DIR / "semantic_test_unixcoder_ft.json"
    if fine_path.exists():
        metrics = json.loads(fine_path.read_text(encoding="utf-8"))["metrics"]
        st.sidebar.metric(
            "UniXcoder 微调（全量 test）",
            f"MRR {metrics['mrr_at_k']:.3f}",
            f"Recall {metrics['recall_at_k']:.3f}",
        )


def main() -> None:
    st.title("Python 函数检索 Demo")
    st.caption(
        "CodeSearchNet Python · 基座/微调 UniXcoder · BM25 / RRF / API 重排。"
        "最终模型为 UniXcoder 微调（全量 test MRR 0.7245 / Recall 0.9013）。"
    )

    with st.sidebar:
        st.header("检索设置")
        limit = st.selectbox("候选库规模", [500, 1000, 2000], index=2)
        encoder = st.radio(
            "语义编码器",
            ["UniXcoder 微调（最终）", "UniXcoder 基座"],
            index=0,
        )
        method = st.radio(
            "检索方法",
            ["BM25", "语义 (UniXcoder)", "RRF 融合", "RRF + API 弱重排"],
            index=1,
        )
        k = st.slider("返回数量", 5, 20, 10)
        beta = st.slider("API 重排强度 β", 0.0, 0.3, 0.1, 0.05)
        st.divider()
        st.caption(
            "协议：query = docstring 首个有效行；code 已用 AST 去除 docstring；"
            "query≥3 词、代码 50–4,000 字符、去重、去泄漏；MRR@10 / Recall@10。"
        )
        metric_panel()

    variant = "finetuned" if encoder.startswith("UniXcoder 微调") else "base"
    records = load_records(limit)
    bm25 = build_bm25(tuple(record["code"] for record in records))
    code_emb = load_code_embeddings(variant, limit)

    examples = [record["query"] for record in records[:300] if 5 <= len(record["query"].split()) <= 18][:8]
    with st.sidebar:
        st.divider()
        example = st.selectbox("示例查询", ["自定义"] + examples)
        if example != "自定义" and st.button("填入示例", use_container_width=True):
            st.session_state["query"] = example
    if "query" not in st.session_state:
        st.session_state["query"] = ""

    query = st.text_input(
        "输入自然语言查询",
        key="query",
        placeholder="e.g. Extracts video ID from URL.",
    )
    needs_semantic = method != "BM25"
    model_dir = ROOT / "models" / ("unixcoder-finetuned" if variant == "finetuned" else "unixcoder-base")
    if needs_semantic and code_emb is None:
        st.error(
            "缺少语义 embedding 缓存。基座模型请运行 `python -m src.semantic_search --split test`；"
            "微调模型请加 `--cache-suffix _unixcoder_ft` 重新生成。"
        )
        st.stop()
    if needs_semantic and not (model_dir / "config.json").exists():
        st.error(f"缺少模型目录：{model_dir}。请先从服务器拷回模型。")
        st.stop()

    if not query.strip():
        st.info("输入一个功能描述，或从左侧选择示例查询。")
        st.stop()

    with st.spinner("检索中…"):
        bm25_order, bm25_scores = lexical_search(query, bm25)
        semantic_order = None
        semantic_scores = None
        if needs_semantic:
            tokenizer, model, device = load_encoder(str(model_dir))
            semantic_order, semantic_scores = dense_search(
                query,
                tokenizer,
                model,
                device,
                code_emb,
                max_length=128 if variant == "finetuned" else 64,
            )

        if method == "BM25":
            ranked = [(int(index), float(bm25_scores[index])) for index in bm25_order]
            mentions: list[str] = []
        elif method == "语义 (UniXcoder)":
            ranked = [(int(index), float(semantic_scores[index])) for index in semantic_order]
            mentions = []
        else:
            ranked = rrf_fuse([bm25_order, semantic_order], [0.5, 0.5])
            mentions = []
            if method == "RRF + API 弱重排":
                ranked, mentions = api_rerank(query, ranked, records, beta)

    st.subheader(f"Top {k} · {method}" + (f" · {encoder}" if needs_semantic else ""))
    if mentions:
        st.caption("检测到 API 条件：" + ", ".join(f"`{mention}`" for mention in mentions))

    for rank, (index, score) in enumerate(ranked[:k], start=1):
        record = records[int(index)]
        apis = extract_api_calls(record["code"])[:6]
        with st.container(border=True):
            left, right = st.columns([5, 1])
            with left:
                st.markdown(f"**{rank}. `{record['func_name']}`**")
                st.caption(f"{record['repository']} · `{record['path']}`")
            with right:
                st.metric("score", f"{score:.3f}")
            if apis:
                st.markdown("API: " + " ".join(f"`{api}`" for api in apis))
            with st.expander("查看代码"):
                st.code(record["code"][:4000], language="python")

    with st.expander("本次查询的分数明细"):
        rows = []
        for rank, (index, score) in enumerate(ranked[:k], start=1):
            rows.append(
                {
                    "rank": rank,
                    "func": records[int(index)]["func_name"],
                    "score": round(float(score), 4),
                    "bm25": round(float(bm25_scores[int(index)]), 4),
                    "semantic": round(float(semantic_scores[int(index)]), 4)
                    if semantic_scores is not None
                    else None,
                }
            )
        st.dataframe(rows, use_container_width=True)


if __name__ == "__main__":
    main()
