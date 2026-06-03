# Qwen3 LoRA / Ruri Full Fine-Tuning on JAQKET

JMTEB の JAQKET を使って、`Qwen/Qwen3-Embedding-0.6B` の LoRA fine-tuning と `cl-nagoya/ruri-v3-310m` の full fine-tuning を同じデータ処理・評価条件で比較するための実験基盤です。

## Setup

ローカル MPS smoke run:

```bash
uv sync --locked --python 3.11
```

Vertex AI Workbench / A100:

```bash
uv sync --locked --python 3.11 --extra vertex
```

`uv` は project の `.venv` を自動的に使います。以降のコマンドは `uv run ...` 経由で実行してください。

## Flow

```bash
uv run python scripts/00_check_env.py --runtime configs/runtime/local_mps.yaml
uv run python scripts/01_prepare_data.py --data configs/data/jaqket_smoke.yaml

uv run python scripts/02_eval_baseline.py --experiment configs/experiments/qwen3_jaqket_smoke.yaml
uv run python scripts/03_train.py --experiment configs/experiments/qwen3_jaqket_smoke.yaml
uv run python scripts/04_eval_finetuned.py --experiment configs/experiments/qwen3_jaqket_smoke.yaml

uv run python scripts/02_eval_baseline.py --experiment configs/experiments/ruri_jaqket_smoke.yaml
uv run python scripts/03_train.py --experiment configs/experiments/ruri_jaqket_smoke.yaml
uv run python scripts/04_eval_finetuned.py --experiment configs/experiments/ruri_jaqket_smoke.yaml

uv run python scripts/05_compare.py --comparison jaqket_smoke
```

## Quality Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

## Notes

- Qwen3 は `sentence-transformers` の backbone に `peft` LoRA adapter を差し込んで学習します。
- Ruri は `peft` を使わず、SentenceTransformer 全体を full fine-tuning します。
- ローカル MPS は smoke test 用です。正式な性能比較は single A100 など CUDA 環境で取得してください。
- JAQKET の元データおよび JMTEB の各データセットライセンスを確認したうえで利用してください。
