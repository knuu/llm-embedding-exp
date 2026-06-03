from embedding_ft.data.jaqket import _make_train_pairs, _select_corpus


def test_select_corpus_keeps_positive_docs():
    corpus = [{"docid": str(i), "document": f"doc {i}"} for i in range(10)]
    train = [{"relevant_docs": ["1", "3"]}]
    eval_rows = [{"relevant_docs": ["5"]}]
    selected, missing = _select_corpus(corpus, train, eval_rows, max_docs=2, seed=1)
    selected_ids = {row["docid"] for row in selected}
    assert {"1", "3", "5"} <= selected_ids
    assert missing == set()


def test_make_train_pairs_skips_missing_docs():
    corpus_by_id = {"a": {"docid": "a", "document": "doc a"}}
    queries = [{"qid": "q1", "query": "query", "relevant_docs": ["a", "b"]}]
    pairs = _make_train_pairs(queries, corpus_by_id)
    assert pairs == [{"qid": "q1", "query": "query", "docid": "a", "positive": "doc a"}]
