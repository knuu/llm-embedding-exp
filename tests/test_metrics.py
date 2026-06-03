from embedding_ft.eval.metrics import retrieval_metrics


def test_retrieval_metrics_single_relevant():
    rankings = [["a", "b", "c"], ["x", "y", "z"]]
    relevant = [{"b"}, {"x"}]
    metrics = retrieval_metrics(rankings, relevant, top_k=[1, 2])
    assert metrics["recall@1"] == 0.5
    assert metrics["recall@2"] == 1.0
    assert metrics["mrr@10"] == 0.75
    assert 0.0 < metrics["ndcg@2"] <= 1.0
