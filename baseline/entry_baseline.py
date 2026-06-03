#!/usr/bin/env python3
"""Entry-point baseline for issue localization.

This baseline predicts only the supplied entry function. It validates that the
evaluation pipeline is non-trivial: the entry point is related to the issue but
is usually not the function modified by the gold patch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in manifest["samples"]:
            prediction = f"{sample['entry_file']}::{sample['entry_function']}"
            handle.write(
                json.dumps(
                    {
                        "id": sample["id"],
                        "predictions": [prediction],
                        "tool_calls": 0,
                        "tool_success_rate": 0.0,
                        "tool_count": 1,
                    },
                    sort_keys=True,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
