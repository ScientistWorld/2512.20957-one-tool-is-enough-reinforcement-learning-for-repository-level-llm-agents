#!/bin/bash
# Visible dev-slice scoring. Takes no arguments: scores every method that has a
# prediction file outputs/<method>_predictions.jsonl, plus the methods listed
# in eval/train/methods.json, on the visible dev issues
# (eval/train/split.json). Rewrites scoring/scores_train.json from scratch.
set -euo pipefail
cd /home/user
"$(command -v python3 || command -v python)" -m eval.train.evaluate "$@"
