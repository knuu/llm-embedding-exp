from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from embedding_ft.config import load_json, repo_path, save_json


@dataclass(frozen=True)
class ComparisonReport:
    comparison: str
    rows: list[dict[str, Any]]
    output_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison": self.comparison,
            "rows": self.rows,
            "output_dir": self.output_dir,
        }


def compare_results(comparison: str, output_root: str = "outputs") -> ComparisonReport:
    base_dir = repo_path(output_root) / "eval" / comparison
    if not base_dir.exists():
        raise FileNotFoundError(f"No evaluation directory found: {base_dir}")
    rows: list[dict[str, Any]] = []
    for metrics_file in sorted(base_dir.glob("*/**/metrics.json")):
        result = _as_object(load_json(metrics_file), str(metrics_file))
        counts = _as_object(result.get("counts"), f"{metrics_file}: counts")
        metrics = _as_object(result.get("metrics"), f"{metrics_file}: metrics")
        row: dict[str, Any] = {
            "model": _as_str(result.get("model_slug"), "model_slug"),
            "stage": _as_str(result.get("stage"), "stage"),
            "method": _as_str(result.get("finetune_method"), "finetune_method"),
            "queries": _as_int(counts.get("queries"), "counts.queries"),
            "corpus_docs": _as_int(counts.get("corpus_docs"), "counts.corpus_docs"),
        }
        row.update(metrics)
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under: {base_dir}")

    out_dir = repo_path(output_root) / "comparisons" / comparison
    out_dir.mkdir(parents=True, exist_ok=True)
    report = ComparisonReport(comparison=comparison, rows=rows, output_dir=str(out_dir))
    save_json(report.to_dict(), out_dir / "metrics.json")
    _write_csv(rows, out_dir / "baseline_vs_finetuned.csv")
    return report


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


def _as_object(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {context}")
    return dict(value)


def _as_str(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected string: {context}")
    return value


def _as_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer: {context}")
    return value
