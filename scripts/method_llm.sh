#!/bin/bash
# Run the paper's training-free RepoNavigator with a local Qwen policy.

set -euo pipefail

cd /home/user

MODEL_PATH="${QWEN_MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
if [ ! -e "$MODEL_PATH/config.json" ]; then
  echo "Missing Qwen model at $MODEL_PATH. Run bash scripts/download.sh before submitting." >&2
  exit 1
fi

python data/synthetic_repos.py
mkdir -p outputs

python -m method.qwen_reponavigator \
  --manifest data/repo_nav_synth/manifest_eval_public.json \
  --model-path "$MODEL_PATH" \
  --output outputs/qwen_reponavigator_predictions.jsonl \
  --max-turns "${REPO_NAV_LLM_MAX_TURNS:-4}"

python -m method.qwen_reponavigator \
  --manifest data/repo_nav_synth/manifest_pro_public.json \
  --model-path "$MODEL_PATH" \
  --output outputs/qwen_reponavigator_predictions_pro.jsonl \
  --max-turns "${REPO_NAV_LLM_MAX_TURNS:-4}"

bash scripts/evaluate.sh \
  outputs/qwen_reponavigator_predictions.jsonl \
  reponavigator_training_free \
  swebench_verified_qwen25_7b \
  data/repo_nav_synth/manifest_eval_public.json \
  scoring/scores.json \
  data/repo_nav_synth/labels_eval.json

bash scripts/evaluate.sh \
  outputs/qwen_reponavigator_predictions_pro.jsonl \
  reponavigator_training_free \
  swebench_pro_qwen25_7b \
  data/repo_nav_synth/manifest_pro_public.json \
  scoring/scores.json \
  data/repo_nav_synth/labels_pro.json
