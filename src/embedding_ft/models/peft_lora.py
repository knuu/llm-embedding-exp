from __future__ import annotations

from typing import Any


def apply_lora(model: Any, lora_config: dict[str, Any]) -> Any:
    from peft import LoraConfig, get_peft_model

    transformer = _first_transformer_module(model)
    peft_config = LoraConfig(
        r=int(lora_config.get("r", 16)),
        lora_alpha=int(lora_config.get("alpha", 32)),
        lora_dropout=float(lora_config.get("dropout", 0.05)),
        target_modules=lora_config.get("target_modules"),
        bias="none",
        task_type="FEATURE_EXTRACTION",
    )
    transformer.auto_model = get_peft_model(transformer.auto_model, peft_config)
    return model


def load_lora_adapter(model: Any, adapter_path: str) -> Any:
    from peft import PeftModel

    transformer = _first_transformer_module(model)
    transformer.auto_model = PeftModel.from_pretrained(transformer.auto_model, adapter_path)
    return model


def save_lora_adapter(model: Any, output_dir: str) -> None:
    transformer = _first_transformer_module(model)
    transformer.auto_model.save_pretrained(output_dir)


def _first_transformer_module(model: Any) -> Any:
    try:
        module = model[0]
    except Exception:
        module = model._first_module()
    if not hasattr(module, "auto_model"):
        raise TypeError("The first SentenceTransformer module does not expose auto_model")
    return module
