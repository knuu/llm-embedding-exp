from embedding_ft.config import ModelConfig
from embedding_ft.models.prompts import apply_document_prefix, apply_query_prefix


def test_model_prefixes_are_applied():
    config = ModelConfig(
        slug="test",
        name_or_path="test-model",
        family="test",
        finetune_method="full",
        max_seq_length=512,
        query_prefix="検索クエリ: ",
        document_prefix="検索文書: ",
        similarity="cosine",
        trust_remote_code=False,
    )
    assert apply_query_prefix("質問", config) == "検索クエリ: 質問"
    assert apply_document_prefix("文書", config) == "検索文書: 文書"
