from __future__ import annotations

from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from embedding_ft.config import ExperimentConfig, latest_run_path, load_json
from embedding_ft.env.probe import RuntimeProbeResult, probe_runtime
from embedding_ft.models.peft_lora import apply_lora, load_lora_adapter


def load_sentence_transformer(
    config: ExperimentConfig,
    *,
    for_training: bool = False,
    adapter_path: str | None = None,
    full_model_path: str | None = None,
) -> tuple[SentenceTransformer, RuntimeProbeResult]:
    model_config = config.model
    runtime_info = probe_runtime(config.runtime)
    model_path = full_model_path or model_config.name_or_path
    model_kwargs: dict[str, object] = {}
    dtype = _torch_dtype(runtime_info.precision)
    if dtype is not None and runtime_info.device == "cuda":
        model_kwargs["torch_dtype"] = dtype
    if runtime_info.use_flash_attention_2:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    kwargs: dict[str, object] = {
        "device": runtime_info.device,
    }
    if model_kwargs:
        kwargs["model_kwargs"] = model_kwargs
    if model_config.trust_remote_code:
        kwargs["trust_remote_code"] = True

    try:
        model = SentenceTransformer(model_path, **kwargs)
    except TypeError:
        kwargs.pop("trust_remote_code", None)
        model = SentenceTransformer(model_path, **kwargs)

    max_seq_length = model_config.max_seq_length
    if max_seq_length:
        model.max_seq_length = max_seq_length
        try:
            model[0].max_seq_length = max_seq_length
        except Exception:
            pass

    if adapter_path:
        model = load_lora_adapter(model, adapter_path)
    elif for_training and model_config.finetune_method == "lora":
        if config.lora is None:
            raise ValueError("LoRA fine-tuning requires LoRA config")
        model = apply_lora(model, config.lora)

    if for_training and model_config.finetune_method == "full":
        set_all_trainable(model)

    return model, runtime_info


def set_all_trainable(model: SentenceTransformer) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def count_parameters(model: SentenceTransformer) -> dict[str, int]:
    total = 0
    trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"total": total, "trainable": trainable}


def _torch_dtype(precision: str) -> torch.dtype | None:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def latest_finetuned_artifact(config: ExperimentConfig) -> tuple[str, str]:
    latest = load_json(latest_run_path(config))
    if not isinstance(latest, dict):
        raise ValueError("Latest run metadata must be a JSON object")
    method = config.model.finetune_method
    key = "adapter_path" if method == "lora" else "model_path"
    artifact = latest.get(key)
    if not isinstance(artifact, str) or not artifact:
        raise ValueError(f"Latest run metadata does not contain {key}")
    return method, str(Path(artifact))
