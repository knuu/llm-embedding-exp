from __future__ import annotations

from typing import Protocol, runtime_checkable

from peft import LoraConfig, PeftModel, get_peft_model
from sentence_transformers import SentenceTransformer

from embedding_ft.config import LoraConfig as ExperimentLoraConfig


@runtime_checkable
class SavePretrainedModel(Protocol):
    def save_pretrained(self, output_dir: str) -> None: ...


@runtime_checkable
class HasTransformerModel(Protocol):
    model: SavePretrainedModel


def apply_lora(
    model: SentenceTransformer, lora_config: ExperimentLoraConfig
) -> SentenceTransformer:
    transformer = _first_transformer_module(model)
    peft_config = LoraConfig(
        r=lora_config.r,
        lora_alpha=lora_config.alpha,
        lora_dropout=lora_config.dropout,
        target_modules=lora_config.target_modules,
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )
    transformer.model = get_peft_model(transformer.model, peft_config)
    return model


def load_lora_adapter(model: SentenceTransformer, adapter_path: str) -> SentenceTransformer:
    transformer = _first_transformer_module(model)
    transformer.model = PeftModel.from_pretrained(transformer.model, adapter_path)
    return model


def save_lora_adapter(model: SentenceTransformer, output_dir: str) -> None:
    transformer = _first_transformer_module(model)
    transformer.model.save_pretrained(output_dir)


def _first_transformer_module(model: SentenceTransformer) -> HasTransformerModel:
    try:
        module: object = model[0]
    except Exception:
        module = model._first_module()
    if not isinstance(module, HasTransformerModel):
        raise TypeError("The first SentenceTransformer module does not expose model")
    return module
