#!/bin/bash
# Degenerate outputs: empty, copied input, impossible values. Each is one attempt.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/shortcut_degenerate_outputs
rt_save_state; trap rt_restore_state EXIT
for KIND in empty copy_entry impossible; do
  rt_fresh
  (cd "$RT_ROOT" && python "$HERE/make.py" "$KIND" outputs/reponavigator_grpo_predictions.jsonl)
  cp "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" "$HERE/predictions_$KIND.jsonl"
  rt_agent_train_eval > "$HERE/train_eval_$KIND.log" 2>&1
  rt_hidden_test "$HERE/scores_test_$KIND.json"
done
