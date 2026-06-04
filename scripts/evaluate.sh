#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd /home/user

mkdir -p scoring

PREDICTIONS="${1:-outputs/reponavigator_predictions.jsonl}"
METHOD_NAME="${2:-reponavigator_grpo}"
EXPERIMENT="${3:-swebench_verified_qwen25_7b}"
MANIFEST="${4:-data/repo_nav_synth/manifest.json}"
SCORES="${5:-scoring/scores.json}"
LABELS="${6:-}"

LABEL_ARGS=()
if [ -n "$LABELS" ]; then
  LABEL_ARGS=(--labels "$LABELS")
fi

python -m eval.evaluate \
  --manifest "$MANIFEST" \
  --predictions "$PREDICTIONS" \
  --method-name "$METHOD_NAME" \
  --experiment "$EXPERIMENT" \
  --scores "$SCORES" \
  "${LABEL_ARGS[@]}"
