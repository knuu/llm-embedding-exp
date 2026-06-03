from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

from embedding_ft.config import repo_path, save_json


def prepare_jaqket(data_config: dict[str, Any]) -> dict[str, Any]:
    from datasets import load_dataset

    output_dir = repo_path(data_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_queries = list(
        load_dataset(
            data_config["dataset_name"],
            name=data_config["query_config"],
            split=data_config.get("train_split", "train"),
        )
    )
    eval_queries = list(
        load_dataset(
            data_config["dataset_name"],
            name=data_config["query_config"],
            split=data_config.get("eval_split", "validation"),
        )
    )
    corpus = list(
        load_dataset(
            data_config["dataset_name"],
            name=data_config["corpus_config"],
            split=data_config.get("corpus_split", "corpus"),
        )
    )

    seed = int(data_config.get("seed", 42))
    sampled_train = _sample_rows(train_queries, data_config.get("max_train_queries"), seed)
    sampled_eval = _sample_rows(eval_queries, data_config.get("max_eval_queries"), seed + 1)

    normalized_corpus = [_normalize_doc(row, data_config) for row in corpus]
    corpus_by_id = {doc["docid"]: doc for doc in normalized_corpus}
    selected_corpus, missing_docids = _select_corpus(
        normalized_corpus,
        sampled_train,
        sampled_eval,
        data_config.get("max_corpus_docs"),
        seed + 2,
    )
    selected_by_id = {doc["docid"]: doc for doc in selected_corpus}

    train_pairs = _make_train_pairs(sampled_train, selected_by_id)
    eval_rows = [_normalize_query(row) for row in sampled_eval]

    write_jsonl(output_dir / "train_pairs.jsonl", train_pairs)
    write_jsonl(output_dir / "eval_queries.jsonl", eval_rows)
    write_jsonl(output_dir / "corpus.jsonl", selected_corpus)

    metadata = {
        "dataset_name": data_config["dataset_name"],
        "query_config": data_config["query_config"],
        "corpus_config": data_config["corpus_config"],
        "seed": seed,
        "counts": {
            "source_train_queries": len(train_queries),
            "source_eval_queries": len(eval_queries),
            "source_corpus_docs": len(corpus),
            "train_queries": len(sampled_train),
            "eval_queries": len(eval_rows),
            "corpus_docs": len(selected_corpus),
            "train_pairs": len(train_pairs),
            "missing_positive_docids": len(missing_docids),
        },
        "missing_positive_docids": sorted(missing_docids)[:50],
        "files": {
            "train_pairs": str(output_dir / "train_pairs.jsonl"),
            "eval_queries": str(output_dir / "eval_queries.jsonl"),
            "corpus": str(output_dir / "corpus.jsonl"),
        },
    }
    save_json(metadata, output_dir / "metadata.json")
    return metadata


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    resolved = repo_path(path)
    with resolved.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    resolved = repo_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            f.write("\n")


def _sample_rows(rows: list[dict[str, Any]], max_rows: int | None, seed: int) -> list[dict[str, Any]]:
    if max_rows is None or max_rows >= len(rows):
        return [_normalize_query(row) for row in rows]
    rng = random.Random(seed)
    indexes = sorted(rng.sample(range(len(rows)), int(max_rows)))
    return [_normalize_query(rows[index]) for index in indexes]


def _normalize_query(row: dict[str, Any]) -> dict[str, Any]:
    qid = row.get("qid", row.get("query-id", row.get("query_id")))
    query = row.get("query", row.get("text", row.get("question")))
    relevant_docs = row.get("relevant_docs", row.get("corpus-id", row.get("docid")))
    return {
        "qid": str(qid),
        "query": str(query),
        "relevant_docs": _normalize_relevant_docs(relevant_docs),
    }


def _normalize_relevant_docs(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _normalize_doc(row: dict[str, Any], data_config: dict[str, Any]) -> dict[str, str]:
    docid = row.get("docid", row.get("id", row.get("corpus-id")))
    title = str(row.get("title", ""))
    text = str(row.get("text", row.get("contents", "")))
    template = data_config.get("document_template", "{title}\n{text}")
    rendered = template.format(title=title, text=text).strip()
    return {
        "docid": str(docid),
        "title": title,
        "text": text,
        "document": rendered,
    }


def _select_corpus(
    corpus: list[dict[str, str]],
    train_queries: list[dict[str, Any]],
    eval_queries: list[dict[str, Any]],
    max_docs: int | None,
    seed: int,
) -> tuple[list[dict[str, str]], set[str]]:
    required_docids = {
        docid
        for query in [*train_queries, *eval_queries]
        for docid in query["relevant_docs"]
    }
    corpus_ids = {doc["docid"] for doc in corpus}
    missing_docids = required_docids - corpus_ids

    if max_docs is None or max_docs >= len(corpus):
        return corpus, missing_docids

    selected_ids = set(required_docids & corpus_ids)
    remaining_slots = max(0, int(max_docs) - len(selected_ids))
    rng = random.Random(seed)
    candidates = [doc["docid"] for doc in corpus if doc["docid"] not in selected_ids]
    selected_ids.update(rng.sample(candidates, min(remaining_slots, len(candidates))))
    selected = [doc for doc in corpus if doc["docid"] in selected_ids]
    return selected, missing_docids


def _make_train_pairs(
    train_queries: list[dict[str, Any]],
    corpus_by_id: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    pairs = []
    for query in train_queries:
        for docid in query["relevant_docs"]:
            doc = corpus_by_id.get(docid)
            if not doc:
                continue
            pairs.append(
                {
                    "qid": query["qid"],
                    "query": query["query"],
                    "docid": docid,
                    "positive": doc["document"],
                }
            )
    return pairs
