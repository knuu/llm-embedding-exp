from __future__ import annotations


def apply_prefix(text: str, prefix: str | None) -> str:
    return f"{prefix or ''}{text}"


def apply_query_prefix(text: str, model_config: dict) -> str:
    return apply_prefix(text, model_config.get("query_prefix", ""))


def apply_document_prefix(text: str, model_config: dict) -> str:
    return apply_prefix(text, model_config.get("document_prefix", ""))
