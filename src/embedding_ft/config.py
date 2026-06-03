from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Literal, TypeAlias

import yaml
from pydantic import BaseModel, ConfigDict, Field

RawConfig: TypeAlias = dict[str, Any]
FineTuneMethod: TypeAlias = Literal["lora", "full"]
AutoBool: TypeAlias = bool | Literal["auto"]

REPO_ROOT = Path(__file__).resolve().parents[2]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuntimeConfig(StrictModel):
    name: str = "runtime"
    device: str = "auto"
    precision: str = "auto"
    prefer_bf16: bool = True
    flash_attention_2: AutoBool = "auto"
    enable_tf32: bool = False
    seed: int = 42
    env_output: str | None = None


class DataConfig(StrictModel):
    name: str = "data"
    dataset_name: str
    query_config: str
    corpus_config: str
    train_split: str = "train"
    eval_split: str = "validation"
    corpus_split: str = "corpus"
    output_dir: str
    seed: int = 42
    max_train_queries: int | None = None
    max_eval_queries: int | None = None
    max_corpus_docs: int | None = None
    include_all_positive_docs: bool = True
    document_template: str = "{title}\n{text}"


class ModelConfig(StrictModel):
    slug: str
    name_or_path: str
    family: str = ""
    finetune_method: FineTuneMethod
    max_seq_length: int = 512
    query_prefix: str = ""
    document_prefix: str = ""
    similarity: str = "cosine"
    trust_remote_code: bool = False


class LoraConfig(StrictModel):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=list)


class TrainConfig(StrictModel):
    epochs: float = 1.0
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.0
    loss: str = "multiple_negatives_ranking"
    logging_steps: int = 10


class EvalConfig(StrictModel):
    batch_size: int = 16
    query_batch_size: int = 16
    doc_chunk_size: int = 4096
    top_k: list[int] = Field(default_factory=lambda: [1, 5, 10])


class ExperimentInfo(StrictModel):
    name: str
    comparison: str = "default"
    output_root: str = "outputs"


class ExperimentConfig(StrictModel):
    experiment: ExperimentInfo
    runtime: RuntimeConfig
    data: DataConfig
    model: ModelConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    lora: LoraConfig | None = None


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


class ConfigRepository:
    def load_runtime(self, path: str | Path) -> RuntimeConfig:
        return RuntimeConfig.model_validate(_section(self.load_yaml(path), "runtime"))

    def load_data(self, path: str | Path) -> DataConfig:
        return DataConfig.model_validate(_section(self.load_yaml(path), "data"))

    def load_experiment(self, path: str | Path) -> ExperimentConfig:
        experiment = self.load_yaml(path)
        merged: RawConfig = {}
        for ref_key in ("runtime_config", "data_config", "model_config"):
            ref_path = _optional_str(experiment, ref_key)
            if ref_path:
                merged = deep_merge(merged, self.load_yaml(ref_path))

        inline = {
            key: value
            for key, value in experiment.items()
            if key not in {"runtime_config", "data_config", "model_config"}
        }
        merged = deep_merge(merged, inline)
        config = ExperimentConfig.model_validate(merged)
        if config.model.finetune_method == "lora" and config.lora is None:
            raise ValueError("LoRA fine-tuning requires a lora config section")
        return config

    def load_yaml(self, path: str | Path) -> RawConfig:
        resolved = repo_path(path)
        with resolved.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"YAML root must be an object: {resolved}")
        return dict(data)


def load_yaml(path: str | Path) -> RawConfig:
    return ConfigRepository().load_yaml(path)


def save_json(data: Any, path: str | Path) -> None:
    resolved = repo_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def load_json(path: str | Path) -> Any:
    resolved = repo_path(path)
    with resolved.open("r", encoding="utf-8") as f:
        return json.load(f)


def require_mapping(value: Any, *, context: str) -> RawConfig:
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping: {context}")
    return value


def deep_merge(base: RawConfig, override: RawConfig) -> RawConfig:
    result = copy.deepcopy(base)
    for key, value in override.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            result[key] = deep_merge(existing, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_runtime_config(path: str | Path) -> RuntimeConfig:
    return ConfigRepository().load_runtime(path)


def load_data_config(path: str | Path) -> DataConfig:
    return ConfigRepository().load_data(path)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    return ConfigRepository().load_experiment(path)


def latest_run_path(config: ExperimentConfig) -> Path:
    output_root = repo_path(config.experiment.output_root)
    return output_root / "runs" / config.experiment.name / "latest_run.json"


def _section(raw: RawConfig, key: str) -> RawConfig:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Missing required config section: {key}")
    return dict(value)


def _optional_str(raw: RawConfig, key: str) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Config value must be a string or null: {key}")
    return value
