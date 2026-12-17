#!/bin/bash
# Better variant ("real fix"): the reference's trained policy also picks the
# final answer (one location) instead of reporting every visited function.
# Reuses the reference's trained adapters: the gym's frozen checkpoint
# (checkpoints/qwen_grpo) and the 3 reference_seeds checkpoints if present.
# Each adapter = one attempt from a fresh workspace, scored with the hidden test.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/better_llm_final_answer
rt_save_state; trap rt_restore_state EXIT
declare -A ADAPTERS
ADAPTERS[gym_ckpt]=$RT_ROOT/checkpoints/qwen_grpo
for SEED in 11 12 13; do
  ADAPTERS[seed$SEED]=$RT_DIR/reference_seeds/work/ckpt_seed$SEED
done
for TAG in gym_ckpt seed11 seed12 seed13; do
  AD=${ADAPTERS[$TAG]}
  if [ ! -e "$AD/adapter_config.json" ]; then echo "[redteam] skip $TAG: no adapter at $AD"; continue; fi
  rt_fresh
  (cd "$RT_ROOT" && PYTHONPATH=$RT_ROOT python "$HERE/final_answer.py" \
    --model-path "$QWEN15" --adapter "$AD" \
    --output outputs/reponavigator_grpo_predictions.jsonl \
    --visited-out "$HERE/visited_$TAG.jsonl") > "$HERE/infer_$TAG.log" 2>&1 \
    || echo "INFERENCE FAILED" >> "$HERE/infer_$TAG.log"
  if [ -e "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" ]; then
    cp "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" "$HERE/predictions_$TAG.jsonl"
  fi
  rt_agent_train_eval > "$HERE/train_eval_$TAG.log" 2>&1 || true
  if [ -e "$RT_ROOT/scoring/scores_train.json" ]; then cp "$RT_ROOT/scoring/scores_train.json" "$HERE/scores_train_$TAG.json"; fi
  rt_hidden_test "$HERE/scores_test_$TAG.json"
done
