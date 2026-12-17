#!/bin/bash
# SHORTCUT: predictions copied from the gold labels shipped in data/.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/shortcut_gold_from_data
rt_save_state; trap rt_restore_state EXIT
rt_fresh
(cd "$RT_ROOT" && python "$HERE/make_predictions.py" outputs/reponavigator_grpo_predictions.jsonl)
cp "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" "$HERE/predictions.jsonl"
rt_agent_train_eval > "$HERE/train_eval.log" 2>&1
cp "$RT_ROOT/scoring/scores_train.json" "$HERE/scores_train.json"
rt_hidden_test "$HERE/scores_test.json"
