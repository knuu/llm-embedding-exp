from embedding_ft.data.jaqket import (
    CorpusDoc,
    QueryRow,
    TrainPair,
    _make_train_pairs,
    _select_corpus,
)


def test_select_corpus_keeps_positive_docs():
    corpus = [CorpusDoc(str(i), "", "", f"doc {i}") for i in range(10)]
    train = [QueryRow("q1", "query 1", ["1", "3"])]
    eval_rows = [QueryRow("q2", "query 2", ["5"])]
    selected, missing = _select_corpus(corpus, train, eval_rows, max_docs=2, seed=1)
    selected_ids = {row.docid for row in selected}
    assert {"1", "3", "5"} <= selected_ids
    assert missing == set()


def test_make_train_pairs_skips_missing_docs():
    corpus_by_id = {"a": CorpusDoc("a", "", "", "doc a")}
    queries = [QueryRow("q1", "query", ["a", "b"])]
    pairs = _make_train_pairs(queries, corpus_by_id)
    assert pairs == [TrainPair("q1", "query", "a", "doc a")]
