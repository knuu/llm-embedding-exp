from __future__ import annotations

import math
from collections.abc import Iterable


def retrieval_metrics(
    rankings: list[list[str]],
    relevant_docs: list[set[str]],
    top_k: Iterable[int] = (1, 5, 10),
) -> dict[str, float]:
    if len(rankings) != len(relevant_docs):
        raise ValueError("rankings and relevant_docs must have the same length")
    if not rankings:
        raise ValueError("No rankings provided")

    metrics: dict[str, float] = {}
    top_k = sorted({int(k) for k in top_k})
    for k in top_k:
        metrics[f"recall@{k}"] = _mean(
            1.0 if set(ranking[:k]) & relevant else 0.0
            for ranking, relevant in zip(rankings, relevant_docs, strict=True)
        )
        metrics[f"ndcg@{k}"] = _mean(
            _ndcg_at_k(ranking, relevant, k)
            for ranking, relevant in zip(rankings, relevant_docs, strict=True)
        )
    metrics["mrr@10"] = _mean(
        _reciprocal_rank(ranking, relevant, 10)
        for ranking, relevant in zip(rankings, relevant_docs, strict=True)
    )
    return metrics


def _reciprocal_rank(ranking: list[str], relevant: set[str], k: int) -> float:
    for index, docid in enumerate(ranking[:k], start=1):
        if docid in relevant:
            return 1.0 / index
    return 0.0


def _ndcg_at_k(ranking: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for index, docid in enumerate(ranking[:k], start=1):
        if docid in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / idcg


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)
