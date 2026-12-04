"""Assemble a clean full-scale result table from the saved result JSON files.

The tuning script can leave stale `_2k` baselines in `final_test_full.json` if
both 2k and full result files exist.  This script always prefers the full
`bm25_{split}.json`, `semantic_{split}.json` and `hybrid_{split}.json` files.

    python -m src.finalize_results --results-dir results_full \
        --output results_full/final_summary.json \
        --markdown results_full/FINAL_TABLE.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(path: Path) -> dict | None:
    payload = load(path)
    return payload.get("metrics") if payload else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()

    root = args.results_dir
    split = args.split
    tuning = load(root / "tuning_validation.json") or {}
    final = load(root / "final_test_full.json") or {}
    best_config = tuning.get("best_config") or final.get("best_config") or {}

    baseline_bm25 = metrics(root / f"bm25_{split}.json")
    baseline_semantic = metrics(root / f"semantic_{split}.json")
    baseline_rrf = metrics(root / f"hybrid_{split}.json")
    rrf_k10 = metrics(root / f"hybrid_{split}_k10.json")
    api_01 = metrics(root / f"api_rerank_{split}.json")
    api_best = final.get("test")
    api_05 = metrics(root / f"api_rerank_{split}_beta_0.5.json")
    api_10 = metrics(root / f"api_rerank_{split}_beta_1.0.json")
    stress_payload = load(root / "api_stress_results.json")
    stress_metrics = stress_payload.get("metrics") if stress_payload else None
    error_payload = load(root / "error_cases.json")
    error_counts = error_payload.get("counts") if error_payload else None

    summary = {
        "best_config": best_config,
        "validation": tuning.get("best_validation"),
        "test_final": api_best,
        "test_rrf_k10_no_api": rrf_k10,
        "baselines": {
            "bm25": baseline_bm25,
            "semantic": baseline_semantic,
            "rrf_0.5_k60": baseline_rrf,
        },
        "api_ablation": {
            "beta_0.1": api_01,
            "beta_0.5": api_05,
            "beta_1.0": api_10,
        },
        "api_stress": stress_metrics,
        "errors": error_counts,
    }
    output = args.output or root / "final_summary.json"
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"saved": str(output), "best_config": best_config}, indent=2))

    lines = [
        "# Full-scale result table",
        "",
        f"Best config (validation): `{json.dumps(best_config, ensure_ascii=False)}`",
        "",
        "## Main test results",
        "",
        "| Method | MRR@10 | Recall@10 | Queries |",
        "| --- | ---: | ---: | ---: |",
    ]
    rows = [
        ("BM25", baseline_bm25),
        ("UniXcoder", baseline_semantic),
        ("RRF 0.5/0.5, k=60", baseline_rrf),
        ("RRF tuned, k=10 (no API)", rrf_k10),
        (f"RRF tuned + API β={best_config.get('api_beta', 'best')}", api_best),
    ]
    for name, item in rows:
        if item:
            lines.append(f"| {name} | {item['mrr_at_k']:.4f} | {item['recall_at_k']:.4f} | {item.get('queries', '')} |")

    if api_best:
        lines += [
            "",
            "## API subset (natural queries)",
            "",
            f"`{api_best.get('api_queries', '')}` queries with explicit API mentions.",
            "",
            "| Method | MRR@10 | Recall@10 |",
            "| --- | ---: | ---: |",
            f"| Base RRF | {api_best['base_api_subset_mrr_at_k']:.4f} | {api_best['base_api_subset_recall_at_k']:.4f} |",
            f"| + API β=0.1 | {api_01['api_subset_mrr_at_k']:.4f} | {api_01['api_subset_recall_at_k']:.4f} |" if api_01 else "",
            f"| + API β={best_config.get('api_beta')} | {api_best['api_subset_mrr_at_k']:.4f} | {api_best['api_subset_recall_at_k']:.4f} |",
            f"| + API β=0.5 | {api_05['api_subset_mrr_at_k']:.4f} | {api_05['api_subset_recall_at_k']:.4f} |" if api_05 else "",
            f"| + API β=1.0 | {api_10['api_subset_mrr_at_k']:.4f} | {api_10['api_subset_recall_at_k']:.4f} |" if api_10 else "",
        ]
    if stress_metrics:
        lines += [
            "",
            "## Hand-written API stress set",
            "",
            "| Method | MRR@10 | Recall@10 |",
            "| --- | ---: | ---: |",
        ]
        for name in ("bm25", "semantic", "rrf", "rrf_api_0.1", "rrf_api_0.2", "rrf_api_0.5"):
            if name in stress_metrics:
                item = stress_metrics[name]
                lines.append(f"| {name} | {item['mrr_at_k']:.4f} | {item['recall_at_k']:.4f} |")
    if error_counts:
        lines += [
            "",
            "## Error analysis",
            "",
            f"- RRF success: {error_counts.get('rrf_success')}",
            f"- RRF fail, BM25 only: {error_counts.get('rrf_fail_bm25_only')}",
            f"- RRF fail, semantic only: {error_counts.get('rrf_fail_semantic_only')}",
            f"- both fail: {error_counts.get('all_fail')}",
        ]
    markdown = args.markdown or root / "FINAL_TABLE.md"
    markdown.write_text("\n".join(line for line in lines if line is not None) + "\n", encoding="utf-8")
    print(f"saved -> {markdown}")


if __name__ == "__main__":
    main()
