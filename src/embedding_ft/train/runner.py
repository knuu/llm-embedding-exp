from __future__ import annotations

import time
from typing import Any

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss

from embedding_ft.config import latest_run_path, repo_path, save_json
from embedding_ft.data.jaqket import read_jsonl
from embedding_ft.models.loader import count_parameters, load_sentence_transformer
from embedding_ft.models.peft_lora import save_lora_adapter
from embedding_ft.models.prompts import apply_document_prefix, apply_query_prefix

try:
    from sentence_transformers.training_args import BatchSamplers
except ImportError:  # pragma: no cover - depends on sentence-transformers version
    BatchSamplers = None


def train_experiment(config: dict[str, Any]) -> dict[str, Any]:
    model, runtime_info = load_sentence_transformer(config, for_training=True)
    params_before = count_parameters(model)
    data_dir = repo_path(config["data"]["output_dir"])
    rows = _training_rows(read_jsonl(data_dir / "train_pairs.jsonl"), config["model"])
    if not rows:
        raise ValueError("No training pairs found. Run scripts/01_prepare_data.py first.")

    train_dataset = Dataset.from_list(rows)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    output_root = repo_path(config["experiment"].get("output_root", "outputs"))
    run_dir = output_root / "runs" / config["experiment"]["name"] / run_id
    trainer_dir = run_dir / "trainer"
    trainer_dir.mkdir(parents=True, exist_ok=True)

    train_config = config.get("train", {})
    args_kwargs = {
        "output_dir": str(trainer_dir),
        "num_train_epochs": float(train_config.get("epochs", 1)),
        "per_device_train_batch_size": int(train_config.get("batch_size", 1)),
        "gradient_accumulation_steps": int(train_config.get("gradient_accumulation_steps", 1)),
        "learning_rate": float(train_config.get("learning_rate", 2e-5)),
        "warmup_ratio": float(train_config.get("warmup_ratio", 0.0)),
        "logging_steps": int(train_config.get("logging_steps", 10)),
        "save_strategy": "no",
        "bf16": runtime_info["precision"] == "bf16" and runtime_info["device"] == "cuda",
        "fp16": runtime_info["precision"] == "fp16" and runtime_info["device"] == "cuda",
    }
    _maybe_add_no_duplicates_sampler(args_kwargs)
    training_args = SentenceTransformerTrainingArguments(**args_kwargs)
    loss = MultipleNegativesRankingLoss(model)
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=loss,
    )
    trainer.train()

    method = config["model"]["finetune_method"]
    slug = config["model"]["slug"]
    metadata = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "experiment": config["experiment"]["name"],
        "model_slug": slug,
        "finetune_method": method,
        "runtime": runtime_info,
        "parameter_counts": params_before,
        "train_rows": len(rows),
    }
    if method == "lora":
        adapter_dir = output_root / "adapters" / slug / run_id
        adapter_dir.mkdir(parents=True, exist_ok=True)
        save_lora_adapter(model, str(adapter_dir))
        metadata["adapter_path"] = str(adapter_dir)
    else:
        model_dir = output_root / "models" / slug / run_id
        model.save(str(model_dir))
        metadata["model_path"] = str(model_dir)

    save_json(metadata, run_dir / "metadata.json")
    save_json(metadata, latest_run_path(config))
    return metadata


def _training_rows(
    pairs: list[dict[str, Any]], model_config: dict[str, Any]
) -> list[dict[str, str]]:
    rows = []
    for pair in pairs:
        rows.append(
            {
                "anchor": apply_query_prefix(pair["query"], model_config),
                "positive": apply_document_prefix(pair["positive"], model_config),
            }
        )
    return rows


def _maybe_add_no_duplicates_sampler(args_kwargs: dict[str, Any]) -> None:
    if BatchSamplers is not None:
        args_kwargs["batch_sampler"] = BatchSamplers.NO_DUPLICATES
