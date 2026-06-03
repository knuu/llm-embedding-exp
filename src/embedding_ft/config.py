from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal envs
    yaml = None


REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = repo_path(path)
    with resolved.open("r", encoding="utf-8") as f:
        if yaml is not None:
            data = yaml.safe_load(f) or {}
        else:
            data = _load_simple_yaml(f.read())
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be an object: {resolved}")
    return data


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


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    experiment = load_yaml(path)
    merged: dict[str, Any] = {}
    for ref_key in ("runtime_config", "data_config", "model_config"):
        ref_path = experiment.get(ref_key)
        if ref_path:
            merged = deep_merge(merged, load_yaml(ref_path))
    inline = {
        key: value
        for key, value in experiment.items()
        if key not in {"runtime_config", "data_config", "model_config"}
    }
    merged = deep_merge(merged, inline)
    validate_experiment_config(merged)
    return merged


def validate_experiment_config(config: dict[str, Any]) -> None:
    for section in ("experiment", "runtime", "data", "model"):
        if section not in config or not isinstance(config[section], dict):
            raise ValueError(f"Missing required config section: {section}")

    model = config["model"]
    for key in ("slug", "name_or_path", "finetune_method"):
        if not model.get(key):
            raise ValueError(f"Missing required model config value: model.{key}")
    if model["finetune_method"] not in {"lora", "full"}:
        raise ValueError("model.finetune_method must be one of: lora, full")
    if model["finetune_method"] == "lora" and "lora" not in config:
        raise ValueError("LoRA fine-tuning requires a lora config section")

    data = config["data"]
    for key in ("output_dir", "dataset_name", "query_config", "corpus_config"):
        if not data.get(key):
            raise ValueError(f"Missing required data config value: data.{key}")


def latest_run_path(config: dict[str, Any]) -> Path:
    output_root = repo_path(config["experiment"].get("output_root", "outputs"))
    return output_root / "runs" / config["experiment"]["name"] / "latest_run.json"


def _load_simple_yaml(text: str) -> dict[str, Any]:
    """Parse the small YAML subset used by this repo when PyYAML is absent."""
    lines = text.splitlines()
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    for index, raw_line in enumerate(lines):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        content = raw_line.strip()

        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            if not isinstance(parent, list):
                raise ValueError(f"Unexpected list item on line {index + 1}: {raw_line}")
            parent.append(_parse_scalar(content[2:].strip()))
            continue

        if ":" not in content:
            raise ValueError(f"Expected key/value on line {index + 1}: {raw_line}")
        key, raw_value = content.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not isinstance(parent, dict):
            raise ValueError(f"Unexpected mapping on line {index + 1}: {raw_line}")

        if raw_value:
            parent[key] = _parse_scalar(raw_value)
            continue

        child: Any = [] if _next_content_is_list(lines, index, indent) else {}
        parent[key] = child
        stack.append((indent, child))
    return root


def _next_content_is_list(lines: list[str], index: int, indent: int) -> bool:
    for raw_line in lines[index + 1 :]:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        next_indent = len(raw_line) - len(raw_line.lstrip(" "))
        return next_indent > indent and raw_line.strip().startswith("- ")
    return False


def _parse_scalar(value: str) -> Any:
    if value in {"null", "None", "~"}:
        return None
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value.startswith(("'", '"')) and value.endswith(("'", '"')):
        return ast.literal_eval(value)
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value
