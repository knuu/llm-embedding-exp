from __future__ import annotations

from pathlib import Path
from typing import Any

from embedding_ft.env.probe import probe_runtime
from embedding_ft.models.peft_lora import apply_lora, load_lora_adapter


def load_sentence_transformer(
    config: dict[str, Any],
    *,
    for_training: bool = False,
    adapter_path: str | None = None,
    full_model_path: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    import torch
    from sentence_transformers import SentenceTransformer

    model_config = config["model"]
    runtime_info = probe_runtime(config.get("runtime", {}))
    model_path = full_model_path or model_config["name_or_path"]
    model_kwargs: dict[str, Any] = {}
    dtype = _torch_dtype(runtime_info["precision"], torch)
    if dtype is not None and runtime_info["device"] == "cuda":
        model_kwargs["torch_dtype"] = dtype
    if runtime_info.get("use_flash_attention_2"):
        model_kwargs["attn_implementation"] = "flash_attention_2"

    kwargs: dict[str, Any] = {
        "device": runtime_info["device"],
    }
    if model_kwargs:
        kwargs["model_kwargs"] = model_kwargs
    if model_config.get("trust_remote_code", False):
        kwargs["trust_remote_code"] = True

    try:
        model = SentenceTransformer(model_path, **kwargs)
    except TypeError:
        kwargs.pop("trust_remote_code", None)
        model = SentenceTransformer(model_path, **kwargs)

    max_seq_length = model_config.get("max_seq_length")
    if max_seq_length:
        model.max_seq_length = int(max_seq_length)
        try:
            model[0].max_seq_length = int(max_seq_length)
        except Exception:
            pass

    if adapter_path:
        model = load_lora_adapter(model, adapter_path)
    elif for_training and model_config["finetune_method"] == "lora":
        model = apply_lora(model, config["lora"])

    if for_training and model_config["finetune_method"] == "full":
        set_all_trainable(model)

    return model, runtime_info


def set_all_trainable(model: Any) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def count_parameters(model: Any) -> dict[str, int]:
    total = 0
    trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"total": total, "trainable": trainable}


def _torch_dtype(precision: str, torch: Any) -> Any | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def latest_finetuned_artifact(config: dict[str, Any]) -> tuple[str, str]:
    from embedding_ft.config import latest_run_path, load_json

    latest = load_json(latest_run_path(config))
    method = config["model"]["finetune_method"]
    key = "adapter_path" if method == "lora" else "model_path"
    artifact = latest.get(key)
    if not artifact:
        raise ValueError(f"Latest run metadata does not contain {key}")
    return method, str(Path(artifact))
