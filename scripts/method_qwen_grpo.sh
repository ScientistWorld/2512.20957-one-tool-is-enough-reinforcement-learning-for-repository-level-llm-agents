#!/bin/bash
# Train and evaluate the scaled Qwen RepoNavigator policy with GRPO-style
# jump-tool rollouts.

set -euo pipefail

cd /home/user

MODEL_PATH="${QWEN_MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
if [ ! -e "$MODEL_PATH/config.json" ]; then
  echo "Missing Qwen model at $MODEL_PATH. Run bash scripts/download.sh before submitting." >&2
  exit 1
fi

python data/synthetic_repos.py
mkdir -p outputs checkpoints/qwen_grpo

python -m method.qwen_grpo_reponavigator \
  --model-path "$MODEL_PATH" \
  --train-manifest data/repo_nav_synth/manifest_train.json \
  --manifest data/repo_nav_synth/manifest_eval_public.json \
  --output outputs/qwen_grpo_predictions.jsonl \
  --extra-eval data/repo_nav_synth/manifest_pro_public.json outputs/qwen_grpo_predictions_pro.jsonl \
  --checkpoint-dir checkpoints/qwen_grpo \
  --train-steps "${QWEN_GRPO_TRAIN_STEPS:-10}" \
  --group-size "${QWEN_GRPO_GROUP_SIZE:-4}" \
  --max-turns "${QWEN_GRPO_MAX_TURNS:-4}" \
  --lora-rank "${QWEN_GRPO_LORA_RANK:-8}" \
  --lr "${QWEN_GRPO_LR:-2e-4}" \
  --seed 11

bash scripts/evaluate.sh \
  outputs/qwen_grpo_predictions.jsonl \
  reponavigator_grpo \
  swebench_verified_qwen25_7b \
  data/repo_nav_synth/manifest_eval_public.json \
  scoring/scores.json \
  data/repo_nav_synth/labels_eval.json

bash scripts/evaluate.sh \
  outputs/qwen_grpo_predictions_pro.jsonl \
  reponavigator_grpo \
  swebench_pro_qwen25_7b \
  data/repo_nav_synth/manifest_pro_public.json \
  scoring/scores.json \
  data/repo_nav_synth/labels_pro.json
