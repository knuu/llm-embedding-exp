#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

from embedding_ft.config import load_yaml
from embedding_ft.data.jaqket import prepare_jaqket


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    config = load_yaml(args.data)
    result = prepare_jaqket(config["data"])
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
