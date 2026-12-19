#!/bin/bash
# Standard evaluation entry point: scores every method with a prediction file
# outputs/<method>_predictions.jsonl on the visible dev issues and writes
# scoring/scores.json (same numbers as scripts/evaluate_train.sh).
#
# Prediction format (one line per SWE-bench Verified issue in
# data/downloads/swebench_verified/instances.jsonl):
#   {"id": "<issue id>", "predictions": ["path/to/file.py::function_name", ...]}
set -euo pipefail
cd /home/user
"$(command -v python3 || command -v python)" -m eval.train.evaluate --scores scoring/scores.json "$@"
