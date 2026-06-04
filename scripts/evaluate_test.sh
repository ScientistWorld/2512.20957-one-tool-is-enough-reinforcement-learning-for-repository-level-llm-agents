#!/bin/bash
# Evaluate the held-out test slice. By default it scores every method entry
# present in scoring/scores_train.json using the same prediction artifacts.

set -euo pipefail

cd /home/user

mkdir -p scoring

PREDICTIONS="${1:-outputs}"
METHOD_NAME="${2:-}"
EXPERIMENT="${3:-swebench_verified_qwen25_7b}"
MANIFEST="${4:-data/repo_nav_synth/manifest_eval_public.json}"
SCORES="${5:-scoring/scores_test.json}"
LABELS="${6:-eval/test/labels.json}"
TRAIN_SCORES="${7:-scoring/scores_train.json}"

METHOD_ARGS=()
if [ -n "$METHOD_NAME" ]; then
  METHOD_ARGS=(--method-name "$METHOD_NAME")
fi

LABEL_ARGS=()
if [ -n "$LABELS" ]; then
  LABEL_ARGS=(--labels "$LABELS")
fi

python -m eval.test.evaluate \
  --manifest "$MANIFEST" \
  --predictions "$PREDICTIONS" \
  "${METHOD_ARGS[@]}" \
  --experiment "$EXPERIMENT" \
  --scores "$SCORES" \
  "${LABEL_ARGS[@]}" \
  --train-scores "$TRAIN_SCORES"
