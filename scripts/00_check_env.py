#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

from embedding_ft.config import load_yaml, save_json
from embedding_ft.env.probe import probe_runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", required=True)
    args = parser.parse_args()

    config = load_yaml(args.runtime)
    result = probe_runtime(config["runtime"])
    output = config["runtime"].get("env_output")
    if output:
        save_json(result, output)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
