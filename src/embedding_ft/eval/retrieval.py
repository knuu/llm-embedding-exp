from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from embedding_ft.config import ExperimentConfig, repo_path, save_json
from embedding_ft.data.jaqket import read_corpus, read_eval_queries
from embedding_ft.env.probe import RuntimeProbeResult
from embedding_ft.eval.metrics import retrieval_metrics
from embedding_ft.models.loader import latest_finetuned_artifact, load_sentence_transformer
from embedding_ft.models.prompts import apply_document_prefix, apply_query_prefix


@dataclass(frozen=True)
class RetrievalCounts:
    queries: int
    corpus_docs: int


@dataclass(frozen=True)
class RetrievalArtifact:
    adapter_path: str | None
    model_path: str | None


@dataclass(frozen=True)
class RetrievalEvalResult:
    experiment: str
    comparison: str
    model_slug: str
    model_name_or_path: str
    stage: str
    finetune_method: str
    metrics: dict[str, float]
    counts: RetrievalCounts
    runtime: RuntimeProbeResult
    artifact: RetrievalArtifact

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "comparison": self.comparison,
            "model_slug": self.model_slug,
            "model_name_or_path": self.model_name_or_path,
            "stage": self.stage,
            "finetune_method": self.finetune_method,
            "metrics": self.metrics,
            "counts": {
                "queries": self.counts.queries,
                "corpus_docs": self.counts.corpus_docs,
            },
            "runtime": self.runtime.to_dict(),
            "artifact": {
                "adapter_path": self.artifact.adapter_path,
                "model_path": self.artifact.model_path,
            },
        }


def evaluate_experiment(config: ExperimentConfig, *, stage: str) -> RetrievalEvalResult:
    adapter_path = None
    full_model_path = None
    finetune_method = config.model.finetune_method
    if stage != "baseline":
        method, artifact = latest_finetuned_artifact(config)
        if method == "lora":
            adapter_path = artifact
        else:
            full_model_path = artifact

    model, runtime_info = load_sentence_transformer(
        config,
        adapter_path=adapter_path,
        full_model_path=full_model_path,
    )

    data_dir = repo_path(config.data.output_dir)
    queries = read_eval_queries(data_dir / "eval_queries.jsonl")
    corpus = read_corpus(data_dir / "corpus.jsonl")
    if not queries or not corpus:
        raise ValueError("Prepared eval data is missing. Run scripts/01_prepare_data.py first.")

    model_config = config.model
    eval_config = config.eval
    top_k = eval_config.top_k
    max_k = max(top_k)
    batch_size = eval_config.batch_size
    query_batch_size = eval_config.query_batch_size
    doc_chunk_size = eval_config.doc_chunk_size

    query_texts = [apply_query_prefix(row.query, model_config) for row in queries]
    doc_texts = [apply_document_prefix(row.document, model_config) for row in corpus]
    docids = [row.docid for row in corpus]

    query_embeddings = model.encode(
        query_texts,
        batch_size=query_batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    doc_embeddings = model.encode(
        doc_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    rankings = _rank_documents(
        query_embeddings,
        doc_embeddings,
        docids,
        max_k=max_k,
        doc_chunk_size=doc_chunk_size,
    )
    relevant = [set(row.relevant_docs) for row in queries]
    metrics = retrieval_metrics(rankings, relevant, top_k=top_k)

    result = RetrievalEvalResult(
        experiment=config.experiment.name,
        comparison=config.experiment.comparison,
        model_slug=model_config.slug,
        model_name_or_path=model_config.name_or_path,
        stage=stage,
        finetune_method="base" if stage == "baseline" else finetune_method,
        metrics=metrics,
        counts=RetrievalCounts(queries=len(queries), corpus_docs=len(corpus)),
        runtime=runtime_info,
        artifact=RetrievalArtifact(adapter_path=adapter_path, model_path=full_model_path),
    )
    out_dir = _eval_output_dir(config, stage)
    save_json(result.to_dict(), out_dir / "metrics.json")
    return result


def _rank_documents(
    query_embeddings: np.ndarray,
    doc_embeddings: np.ndarray,
    docids: list[str],
    *,
    max_k: int,
    doc_chunk_size: int,
) -> list[list[str]]:
    rankings: list[list[str]] = []
    for query_embedding in query_embeddings:
        best_scores = np.array([], dtype=np.float32)
        best_indexes = np.array([], dtype=np.int64)
        for start in range(0, len(doc_embeddings), doc_chunk_size):
            stop = min(start + doc_chunk_size, len(doc_embeddings))
            scores = doc_embeddings[start:stop] @ query_embedding
            indexes = np.arange(start, stop, dtype=np.int64)
            if len(best_scores):
                scores = np.concatenate([best_scores, scores])
                indexes = np.concatenate([best_indexes, indexes])
            if len(scores) > max_k:
                top = np.argpartition(-scores, max_k - 1)[:max_k]
                best_scores = scores[top]
                best_indexes = indexes[top]
            else:
                best_scores = scores
                best_indexes = indexes
        order = np.argsort(-best_scores)
        rankings.append([docids[int(index)] for index in best_indexes[order][:max_k]])
    return rankings


def _eval_output_dir(config: ExperimentConfig, stage: str) -> Path:
    output_root = repo_path(config.experiment.output_root)
    return output_root / "eval" / config.experiment.comparison / config.model.slug / stage
