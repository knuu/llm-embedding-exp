from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from embedding_ft.config import load_json, repo_path, save_json


def compare_results(comparison: str, output_root: str = "outputs") -> dict[str, Any]:
    base_dir = repo_path(output_root) / "eval" / comparison
    if not base_dir.exists():
        raise FileNotFoundError(f"No evaluation directory found: {base_dir}")
    rows = []
    for metrics_file in sorted(base_dir.glob("*/**/metrics.json")):
        result = load_json(metrics_file)
        row = {
            "model": result["model_slug"],
            "stage": result["stage"],
            "method": result["finetune_method"],
            "queries": result["counts"]["queries"],
            "corpus_docs": result["counts"]["corpus_docs"],
        }
        row.update(result["metrics"])
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under: {base_dir}")

    out_dir = repo_path(output_root) / "comparisons" / comparison
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({"comparison": comparison, "rows": rows}, out_dir / "metrics.json")
    _write_csv(rows, out_dir / "baseline_vs_finetuned.csv")
    return {"comparison": comparison, "rows": rows, "output_dir": str(out_dir)}


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    preferred = [
        "model",
        "stage",
        "method",
        "recall@1",
        "recall@5",
        "recall@10",
        "mrr@10",
        "ndcg@10",
        "queries",
        "corpus_docs",
    ]
    fieldnames = [key for key in preferred if key in fieldnames] + [
        key for key in fieldnames if key not in preferred
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
