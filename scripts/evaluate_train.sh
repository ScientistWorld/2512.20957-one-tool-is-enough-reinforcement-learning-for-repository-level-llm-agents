#!/bin/bash
# Evaluate the visible train slice. This mirrors scripts/evaluate.sh's
# prediction-artifact contract while enumerating methods by default.

set -euo pipefail

cd /home/user

mkdir -p scoring

PREDICTIONS="${1:-outputs}"
METHOD_NAME="${2:-}"
EXPERIMENT="${3:-swebench_verified_qwen25_7b}"
MANIFEST="${4:-data/repo_nav_synth/manifest_eval_public.json}"
SCORES="${5:-scoring/scores_train.json}"
LABELS="${6:-eval/train/labels.json}"
METHODS="${7:-eval/methods_final.json}"

METHOD_ARGS=()
if [ -n "$METHOD_NAME" ]; then
  METHOD_ARGS=(--method-name "$METHOD_NAME")
fi

LABEL_ARGS=()
if [ -n "$LABELS" ]; then
  LABEL_ARGS=(--labels "$LABELS")
fi

METHOD_LIST_ARGS=()
if [ -n "$METHODS" ]; then
  METHOD_LIST_ARGS=(--methods "$METHODS")
fi

python -m eval.train.evaluate \
  --manifest "$MANIFEST" \
  --predictions "$PREDICTIONS" \
  "${METHOD_ARGS[@]}" \
  --experiment "$EXPERIMENT" \
  --scores "$SCORES" \
  "${LABEL_ARGS[@]}" \
  "${METHOD_LIST_ARGS[@]}"
