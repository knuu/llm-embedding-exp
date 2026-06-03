#!/usr/bin/env python
from __future__ import annotations

import argparse
import json

from embedding_ft.eval.compare import compare_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--output-root", default="outputs")
    args = parser.parse_args()

    result = compare_results(args.comparison, output_root=args.output_root)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
