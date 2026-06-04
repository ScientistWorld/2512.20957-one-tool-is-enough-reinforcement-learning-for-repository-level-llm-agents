#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

python data/synthetic_repos.py
mkdir -p outputs checkpoints

python -m method.reponavigator \
  --train-manifest data/repo_nav_synth/manifest_train.json \
  --manifest data/repo_nav_synth/manifest_eval_public.json \
  --output outputs/reponavigator_predictions.jsonl \
  --checkpoint checkpoints/reponavigator_policy.json \
  --train-steps "${REPO_NAV_TRAIN_STEPS:-12}" \
  --rollouts "${REPO_NAV_ROLLOUTS:-6}" \
  --max-turns "${REPO_NAV_MAX_TURNS:-6}" \
  --seed 7

bash scripts/evaluate.sh \
  outputs/reponavigator_predictions.jsonl \
  reponavigator_grpo \
  swebench_verified_qwen25_7b \
  data/repo_nav_synth/manifest_eval_public.json \
  scoring/scores.json \
  data/repo_nav_synth/labels_eval.json
