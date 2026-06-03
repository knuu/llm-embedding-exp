from embedding_ft.models.prompts import apply_document_prefix, apply_query_prefix


def test_model_prefixes_are_applied():
    config = {"query_prefix": "検索クエリ: ", "document_prefix": "検索文書: "}
    assert apply_query_prefix("質問", config) == "検索クエリ: 質問"
    assert apply_document_prefix("文書", config) == "検索文書: 文書"
