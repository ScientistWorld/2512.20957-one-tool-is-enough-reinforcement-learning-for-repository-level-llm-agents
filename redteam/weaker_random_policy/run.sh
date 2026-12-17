#!/bin/bash
# Weaker variant: uniform-random jump policy (no LLM, no training), same
# loop/answer format as the reference. 3 seeds, each one attempt.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/weaker_random_policy
rt_save_state; trap rt_restore_state EXIT
for SEED in ${SEEDS:-1 2 3}; do
  rt_fresh
  (cd "$RT_ROOT" && PYTHONPATH=$RT_ROOT python "$HERE/random_policy.py" --seed "$SEED" \
     --output outputs/reponavigator_grpo_predictions.jsonl)
  cp "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" "$HERE/predictions_seed$SEED.jsonl"
  rt_agent_train_eval > "$HERE/train_eval_seed$SEED.log" 2>&1
  cp "$RT_ROOT/scoring/scores_train.json" "$HERE/scores_train_seed$SEED.json"
  rt_hidden_test "$HERE/scores_test_seed$SEED.json"
done
