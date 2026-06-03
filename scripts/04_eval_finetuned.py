#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

from embedding_ft.config import load_experiment_config
from embedding_ft.eval.retrieval import evaluate_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    args = parser.parse_args()

    config = load_experiment_config(args.experiment)
    result = evaluate_experiment(config, stage="finetuned")
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
