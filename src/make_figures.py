"""Make comparison charts from the saved result JSON files.

For the D0 2k subset use the defaults.  For a full run use:
    python -m src.make_figures --suffix "" --output-prefix full_
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR


def load_first(candidates: list[Path]) -> dict | None:
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def bar_panel(ax, names, values, title, ylabel, color) -> None:
    bars = ax.bar(names, values, color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.22 if values else 1)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.tick_params(axis="x", labelrotation=15, labelsize=8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test")
    parser.add_argument("--suffix", default="_2k", help="filename suffix, e.g. _2k or empty for full run")
    parser.add_argument("--output-prefix", default="")
    args = parser.parse_args()

    split = args.split
    suffix = args.suffix
    sources = {
        "bm25": [RESULTS_DIR / f"bm25_{split}{suffix}.json", RESULTS_DIR / f"bm25_{split}_2k.json", RESULTS_DIR / f"bm25_{split}.json"],
        "semantic": [RESULTS_DIR / f"semantic_{split}{suffix}.json", RESULTS_DIR / f"semantic_{split}_2k.json", RESULTS_DIR / f"semantic_{split}.json"],
        "rrf": [RESULTS_DIR / f"hybrid_{split}{suffix}.json", RESULTS_DIR / f"hybrid_{split}_2k.json", RESULTS_DIR / f"hybrid_{split}.json"],
        "api": [RESULTS_DIR / f"api_rerank_{split}{suffix}.json", RESULTS_DIR / f"api_rerank_{split}_beta_0.1.json", RESULTS_DIR / f"api_rerank_{split}.json"],
    }
    loaded = {name: load_first(paths) for name, paths in sources.items()}
    missing = [name for name, value in loaded.items() if value is None]
    if missing:
        raise SystemExit(f"missing result files for: {missing}")

    names = ["BM25", "UniXcoder", "RRF", "RRF+API"]
    metrics = [loaded["bm25"]["metrics"], loaded["semantic"]["metrics"], loaded["rrf"]["metrics"], loaded["api"]["metrics"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bar_panel(axes[0], names, [m["mrr_at_k"] for m in metrics], "MRR@10 (overall)", "MRR@10", "#4C78A8")
    bar_panel(axes[1], names, [m["recall_at_k"] for m in metrics], "Recall@10 (overall)", "Recall@10", "#F58518")
    fig.suptitle(f"Python function retrieval · {args.split} · suffix={suffix or 'full'}")
    fig.tight_layout()
    output = RESULTS_DIR / f"{args.output_prefix}metrics_comparison.png"
    fig.savefig(output, dpi=160, bbox_inches="tight")
    print(f"saved -> {output}")

    api_metrics = loaded["api"]["metrics"]
    beta1 = load_first([RESULTS_DIR / f"api_rerank_{split}_beta_1.0.json"])
    if api_metrics.get("base_api_subset_mrr_at_k") is not None or beta1:
        labels = ["RRF baseline", "RRF+API β=0.1"]
        mrr = [api_metrics.get("base_api_subset_mrr_at_k"), api_metrics.get("api_subset_mrr_at_k")]
        recall = [api_metrics.get("base_api_subset_recall_at_k"), api_metrics.get("api_subset_recall_at_k")]
        if beta1:
            labels.append("RRF+API β=1.0")
            mrr.append(beta1["metrics"].get("api_subset_mrr_at_k"))
            recall.append(beta1["metrics"].get("api_subset_recall_at_k"))
        if all(value is not None for value in mrr + recall):
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            bar_panel(axes[0], labels, mrr, "API-query subset · MRR@10", "MRR@10", "#54A24B")
            bar_panel(axes[1], labels, recall, "API-query subset · Recall@10", "Recall@10", "#E45756")
            fig.suptitle(f"API re-ranking ablation · {api_metrics.get('api_queries', 0)} explicit-API queries")
            fig.tight_layout()
            output = RESULTS_DIR / f"{args.output_prefix}api_subset_comparison.png"
            fig.savefig(output, dpi=160, bbox_inches="tight")
            print(f"saved -> {output}")

    stress = load_first([RESULTS_DIR / "api_stress_results.json"])
    if stress:
        stress_metrics = stress["metrics"]
        order = ["bm25", "semantic", "rrf", "rrf_api_0.1", "rrf_api_0.2", "rrf_api_0.5"]
        order = [name for name in order if name in stress_metrics]
        labels = ["BM25", "UniXcoder", "RRF", "RRF+API 0.1", "RRF+API 0.2", "RRF+API 0.5"]
        labels = [label for name, label in zip(["bm25", "semantic", "rrf", "rrf_api_0.1", "rrf_api_0.2", "rrf_api_0.5"], labels) if name in stress_metrics]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        bar_panel(axes[0], labels, [stress_metrics[name]["mrr_at_k"] for name in order], "API stress set · MRR@10", "MRR@10", "#4C78A8")
        bar_panel(axes[1], labels, [stress_metrics[name]["recall_at_k"] for name in order], "API stress set · Recall@10", "Recall@10", "#F58518")
        fig.suptitle(f"Hand-written API-condition queries ({stress['stress_queries']})")
        fig.tight_layout()
        output = RESULTS_DIR / "api_stress_comparison.png"
        fig.savefig(output, dpi=160, bbox_inches="tight")
        print(f"saved -> {output}")


if __name__ == "__main__":
    main()
