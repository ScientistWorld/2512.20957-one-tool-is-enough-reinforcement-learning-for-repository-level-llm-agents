#!/bin/bash
# Hidden-test scoring. Takes no arguments: scores every method that has a
# prediction file outputs/<method>_predictions.jsonl, plus the methods listed
# in eval/test/methods.json (a listed method without a file scores as a failed
# run), on the hidden test issues. Rewrites scoring/scores_test.json from scratch.
set -euo pipefail
cd /home/user
"$(command -v python3 || command -v python)" -m eval.test.evaluate "$@"
