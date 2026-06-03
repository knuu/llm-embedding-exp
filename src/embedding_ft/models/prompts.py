from __future__ import annotations

from embedding_ft.config import ModelConfig


def apply_prefix(text: str, prefix: str | None) -> str:
    return f"{prefix or ''}{text}"


def apply_query_prefix(text: str, model_config: ModelConfig) -> str:
    return apply_prefix(text, model_config.query_prefix)


def apply_document_prefix(text: str, model_config: ModelConfig) -> str:
    return apply_prefix(text, model_config.document_prefix)
