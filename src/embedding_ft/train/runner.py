from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss

from embedding_ft.config import (
    ExperimentConfig,
    ModelConfig,
    latest_run_path,
    repo_path,
    save_json,
)
from embedding_ft.data.jaqket import TrainPair, read_train_pairs
from embedding_ft.env.probe import RuntimeProbeResult
from embedding_ft.models.loader import count_parameters, load_sentence_transformer
from embedding_ft.models.peft_lora import save_lora_adapter
from embedding_ft.models.prompts import apply_document_prefix, apply_query_prefix

try:
    from sentence_transformers.training_args import BatchSamplers
except ImportError:  # pragma: no cover - depends on sentence-transformers version
    BatchSamplers = None


@dataclass(frozen=True)
class TrainRunMetadata:
    run_id: str
    run_dir: str
    experiment: str
    model_slug: str
    finetune_method: str
    runtime: RuntimeProbeResult
    parameter_counts: dict[str, int]
    train_rows: int
    adapter_path: str | None = None
    model_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "experiment": self.experiment,
            "model_slug": self.model_slug,
            "finetune_method": self.finetune_method,
            "runtime": self.runtime.to_dict(),
            "parameter_counts": self.parameter_counts,
            "train_rows": self.train_rows,
        }
        if self.adapter_path is not None:
            data["adapter_path"] = self.adapter_path
        if self.model_path is not None:
            data["model_path"] = self.model_path
        return data


def train_experiment(config: ExperimentConfig) -> TrainRunMetadata:
    model, runtime_info = load_sentence_transformer(config, for_training=True)
    params_before = count_parameters(model)
    data_dir = repo_path(config.data.output_dir)
    rows = _training_rows(read_train_pairs(data_dir / "train_pairs.jsonl"), config.model)
    if not rows:
        raise ValueError("No training pairs found. Run scripts/01_prepare_data.py first.")

    train_dataset = Dataset.from_list(rows)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    output_root = repo_path(config.experiment.output_root)
    run_dir = output_root / "runs" / config.experiment.name / run_id
    trainer_dir = run_dir / "trainer"
    trainer_dir.mkdir(parents=True, exist_ok=True)

    train_config = config.train
    args_kwargs: dict[str, object] = {
        "output_dir": str(trainer_dir),
        "num_train_epochs": train_config.epochs,
        "per_device_train_batch_size": train_config.batch_size,
        "gradient_accumulation_steps": train_config.gradient_accumulation_steps,
        "learning_rate": train_config.learning_rate,
        "warmup_ratio": train_config.warmup_ratio,
        "logging_steps": train_config.logging_steps,
        "save_strategy": "no",
        "bf16": runtime_info.precision == "bf16" and runtime_info.device == "cuda",
        "fp16": runtime_info.precision == "fp16" and runtime_info.device == "cuda",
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

    method = config.model.finetune_method
    slug = config.model.slug
    adapter_path = None
    model_path = None
    if method == "lora":
        adapter_dir = output_root / "adapters" / slug / run_id
        adapter_dir.mkdir(parents=True, exist_ok=True)
        save_lora_adapter(model, str(adapter_dir))
        adapter_path = str(adapter_dir)
    else:
        model_dir = output_root / "models" / slug / run_id
        model.save(str(model_dir))
        model_path = str(model_dir)

    metadata = TrainRunMetadata(
        run_id=run_id,
        run_dir=str(run_dir),
        experiment=config.experiment.name,
        model_slug=slug,
        finetune_method=method,
        runtime=runtime_info,
        parameter_counts=params_before,
        train_rows=len(rows),
        adapter_path=adapter_path,
        model_path=model_path,
    )
    save_json(metadata.to_dict(), run_dir / "metadata.json")
    save_json(metadata.to_dict(), latest_run_path(config))
    return metadata


def _training_rows(pairs: list[TrainPair], model_config: ModelConfig) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for pair in pairs:
        rows.append(
            {
                "anchor": apply_query_prefix(pair.query, model_config),
                "positive": apply_document_prefix(pair.positive, model_config),
            }
        )
    return rows


def _maybe_add_no_duplicates_sampler(args_kwargs: dict[str, object]) -> None:
    if BatchSamplers is not None:
        args_kwargs["batch_sampler"] = BatchSamplers.NO_DUPLICATES
