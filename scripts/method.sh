#!/bin/bash
# The paper's method: RepoNavigator with Qwen2.5-7B-Instruct.
#   1. training-free agent (no RL)            -> outputs/reponavigator_training_free_predictions.jsonl
#   2. GRPO training on SWE-smith problems    -> checkpoints/grpo_qwen7b/final (LoRA adapter)
#   3. RL-trained agent                       -> outputs/reponavigator_grpo_predictions.jsonl
# Needs 1-2 GPUs (A100 80GB); with 2 GPUs, rollouts and updates use separate GPUs.
set -euo pipefail
cd /home/user
MODEL="${QWEN_MODEL_PATH:-data/downloads/Qwen2.5-7B-Instruct}"
CKPT="${GRPO_DIR:-checkpoints/grpo_qwen7b}"
STEPS="${GRPO_STEPS:-40}"   # the reference: 40 fixed steps (seed 0)
mkdir -p outputs/traces
if [ ! -s outputs/reponavigator_training_free_predictions.jsonl ]; then
  python -m method.infer --model "$MODEL" \
    --output outputs/reponavigator_training_free_predictions.jsonl \
    --traces outputs/traces/reponavigator_training_free.jsonl
fi
python -m method.train_grpo --model "$MODEL" --output-dir "$CKPT" --steps "$STEPS" --save-every $(( STEPS / 4 )) ${GRPO_EXTRA_ARGS:-}
python -m method.infer --model "$MODEL" --adapter "$CKPT/final" \
  --output outputs/reponavigator_grpo_predictions.jsonl \
  --traces outputs/traces/reponavigator_grpo.jsonl
