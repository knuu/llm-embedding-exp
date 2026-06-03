from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from datasets import load_dataset

from embedding_ft.config import DataConfig, repo_path, save_json


RawRow = Mapping[str, object]
Record = dict[str, Any]


@dataclass(frozen=True)
class QueryRow:
    qid: str
    query: str
    relevant_docs: list[str]

    def to_record(self) -> Record:
        return {
            "qid": self.qid,
            "query": self.query,
            "relevant_docs": list(self.relevant_docs),
        }


@dataclass(frozen=True)
class CorpusDoc:
    docid: str
    title: str
    text: str
    document: str

    def to_record(self) -> Record:
        return {
            "docid": self.docid,
            "title": self.title,
            "text": self.text,
            "document": self.document,
        }


@dataclass(frozen=True)
class TrainPair:
    qid: str
    query: str
    docid: str
    positive: str

    def to_record(self) -> Record:
        return {
            "qid": self.qid,
            "query": self.query,
            "docid": self.docid,
            "positive": self.positive,
        }


@dataclass(frozen=True)
class PreparedDataCounts:
    source_train_queries: int
    source_eval_queries: int
    source_corpus_docs: int
    train_queries: int
    eval_queries: int
    corpus_docs: int
    train_pairs: int
    missing_positive_docids: int


@dataclass(frozen=True)
class PreparedDataFiles:
    train_pairs: str
    eval_queries: str
    corpus: str


@dataclass(frozen=True)
class PreparedDataMetadata:
    dataset_name: str
    query_config: str
    corpus_config: str
    seed: int
    counts: PreparedDataCounts
    missing_positive_docids: list[str]
    files: PreparedDataFiles

    def to_dict(self) -> Record:
        return {
            "dataset_name": self.dataset_name,
            "query_config": self.query_config,
            "corpus_config": self.corpus_config,
            "seed": self.seed,
            "counts": {
                "source_train_queries": self.counts.source_train_queries,
                "source_eval_queries": self.counts.source_eval_queries,
                "source_corpus_docs": self.counts.source_corpus_docs,
                "train_queries": self.counts.train_queries,
                "eval_queries": self.counts.eval_queries,
                "corpus_docs": self.counts.corpus_docs,
                "train_pairs": self.counts.train_pairs,
                "missing_positive_docids": self.counts.missing_positive_docids,
            },
            "missing_positive_docids": self.missing_positive_docids,
            "files": {
                "train_pairs": self.files.train_pairs,
                "eval_queries": self.files.eval_queries,
                "corpus": self.files.corpus,
            },
        }


class JaqketRepository:
    def load_rows(self, dataset_name: str, config_name: str, split: str) -> list[RawRow]:
        dataset = load_dataset(dataset_name, name=config_name, split=split)
        return [cast(RawRow, row) for row in dataset]

    def write_train_pairs(self, path: str | Path, pairs: list[TrainPair]) -> None:
        write_jsonl(path, [pair.to_record() for pair in pairs])

    def write_queries(self, path: str | Path, queries: list[QueryRow]) -> None:
        write_jsonl(path, [query.to_record() for query in queries])

    def write_corpus(self, path: str | Path, corpus: list[CorpusDoc]) -> None:
        write_jsonl(path, [doc.to_record() for doc in corpus])

    def read_train_pairs(self, path: str | Path) -> list[TrainPair]:
        return [_train_pair_from_record(row) for row in read_jsonl(path)]

    def read_eval_queries(self, path: str | Path) -> list[QueryRow]:
        return [_query_row_from_record(row) for row in read_jsonl(path)]

    def read_corpus(self, path: str | Path) -> list[CorpusDoc]:
        return [_corpus_doc_from_record(row) for row in read_jsonl(path)]


def prepare_jaqket(data_config: DataConfig) -> PreparedDataMetadata:
    repository = JaqketRepository()
    output_dir = repo_path(data_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_queries = repository.load_rows(
        data_config.dataset_name,
        data_config.query_config,
        data_config.train_split,
    )
    eval_queries = repository.load_rows(
        data_config.dataset_name,
        data_config.query_config,
        data_config.eval_split,
    )
    corpus = repository.load_rows(
        data_config.dataset_name,
        data_config.corpus_config,
        data_config.corpus_split,
    )

    seed = data_config.seed
    sampled_train = _sample_rows(train_queries, data_config.max_train_queries, seed)
    sampled_eval = _sample_rows(eval_queries, data_config.max_eval_queries, seed + 1)

    normalized_corpus = [_normalize_doc(row, data_config) for row in corpus]
    selected_corpus, missing_docids = _select_corpus(
        normalized_corpus,
        sampled_train,
        sampled_eval,
        data_config.max_corpus_docs,
        seed + 2,
    )
    selected_by_id = {doc.docid: doc for doc in selected_corpus}

    train_pairs = _make_train_pairs(sampled_train, selected_by_id)

    train_pairs_path = output_dir / "train_pairs.jsonl"
    eval_queries_path = output_dir / "eval_queries.jsonl"
    corpus_path = output_dir / "corpus.jsonl"
    repository.write_train_pairs(train_pairs_path, train_pairs)
    repository.write_queries(eval_queries_path, sampled_eval)
    repository.write_corpus(corpus_path, selected_corpus)

    metadata = PreparedDataMetadata(
        dataset_name=data_config.dataset_name,
        query_config=data_config.query_config,
        corpus_config=data_config.corpus_config,
        seed=seed,
        counts=PreparedDataCounts(
            source_train_queries=len(train_queries),
            source_eval_queries=len(eval_queries),
            source_corpus_docs=len(corpus),
            train_queries=len(sampled_train),
            eval_queries=len(sampled_eval),
            corpus_docs=len(selected_corpus),
            train_pairs=len(train_pairs),
            missing_positive_docids=len(missing_docids),
        ),
        missing_positive_docids=sorted(missing_docids)[:50],
        files=PreparedDataFiles(
            train_pairs=str(train_pairs_path),
            eval_queries=str(eval_queries_path),
            corpus=str(corpus_path),
        ),
    )
    save_json(metadata.to_dict(), output_dir / "metadata.json")
    return metadata


def read_train_pairs(path: str | Path) -> list[TrainPair]:
    return JaqketRepository().read_train_pairs(path)


def read_eval_queries(path: str | Path) -> list[QueryRow]:
    return JaqketRepository().read_eval_queries(path)


def read_corpus(path: str | Path) -> list[CorpusDoc]:
    return JaqketRepository().read_corpus(path)


def read_jsonl(path: str | Path) -> list[Record]:
    resolved = repo_path(path)
    with resolved.open("r", encoding="utf-8") as f:
        return [_record_from_line(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[Record]) -> None:
    resolved = repo_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            f.write("\n")


def _sample_rows(rows: list[RawRow], max_rows: int | None, seed: int) -> list[QueryRow]:
    if max_rows is None or max_rows >= len(rows):
        return [_normalize_query(row) for row in rows]
    rng = random.Random(seed)
    indexes = sorted(rng.sample(range(len(rows)), int(max_rows)))
    return [_normalize_query(rows[index]) for index in indexes]


def _normalize_query(row: RawRow) -> QueryRow:
    qid = _first_present_value(row, ("qid", "query-id", "query_id"))
    query = _first_present_value(row, ("query", "text", "question"))
    relevant_docs = _first_present_value(row, ("relevant_docs", "corpus-id", "docid"))
    return QueryRow(
        qid=str(qid),
        query=str(query),
        relevant_docs=_normalize_relevant_docs(relevant_docs),
    )


def _normalize_relevant_docs(value: object | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _normalize_doc(row: RawRow, data_config: DataConfig) -> CorpusDoc:
    docid = _first_present_value(row, ("docid", "id", "corpus-id"))
    title = str(row.get("title", ""))
    text = str(_first_present_value(row, ("text", "contents")) or "")
    template = data_config.document_template
    rendered = template.format(title=title, text=text).strip()
    return CorpusDoc(docid=str(docid), title=title, text=text, document=rendered)


def _select_corpus(
    corpus: list[CorpusDoc],
    train_queries: list[QueryRow],
    eval_queries: list[QueryRow],
    max_docs: int | None,
    seed: int,
) -> tuple[list[CorpusDoc], set[str]]:
    required_docids = {
        docid for query in [*train_queries, *eval_queries] for docid in query.relevant_docs
    }
    corpus_ids = {doc.docid for doc in corpus}
    missing_docids = required_docids - corpus_ids

    if max_docs is None or max_docs >= len(corpus):
        return corpus, missing_docids

    selected_ids = set(required_docids & corpus_ids)
    remaining_slots = max(0, int(max_docs) - len(selected_ids))
    rng = random.Random(seed)
    candidates = [doc.docid for doc in corpus if doc.docid not in selected_ids]
    selected_ids.update(rng.sample(candidates, min(remaining_slots, len(candidates))))
    selected = [doc for doc in corpus if doc.docid in selected_ids]
    return selected, missing_docids


def _make_train_pairs(
    train_queries: list[QueryRow],
    corpus_by_id: dict[str, CorpusDoc],
) -> list[TrainPair]:
    pairs = []
    for query in train_queries:
        for docid in query.relevant_docs:
            doc = corpus_by_id.get(docid)
            if not doc:
                continue
            pairs.append(TrainPair(query.qid, query.query, docid, doc.document))
    return pairs


def _first_present_value(row: RawRow, keys: tuple[str, ...]) -> object | None:
    for key in keys:
        value = row.get(key)
        if value is not None:
            return value
    return None


def _record_from_line(line: str) -> Record:
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("JSONL row must be an object")
    return dict(value)


def _query_row_from_record(row: Record) -> QueryRow:
    relevant = row.get("relevant_docs")
    if not isinstance(relevant, list):
        raise ValueError("Query row relevant_docs must be a list")
    return QueryRow(
        qid=str(row.get("qid", "")),
        query=str(row.get("query", "")),
        relevant_docs=[str(docid) for docid in relevant],
    )


def _corpus_doc_from_record(row: Record) -> CorpusDoc:
    return CorpusDoc(
        docid=str(row.get("docid", "")),
        title=str(row.get("title", "")),
        text=str(row.get("text", "")),
        document=str(row.get("document", "")),
    )


def _train_pair_from_record(row: Record) -> TrainPair:
    return TrainPair(
        qid=str(row.get("qid", "")),
        query=str(row.get("query", "")),
        docid=str(row.get("docid", "")),
        positive=str(row.get("positive", "")),
    )
