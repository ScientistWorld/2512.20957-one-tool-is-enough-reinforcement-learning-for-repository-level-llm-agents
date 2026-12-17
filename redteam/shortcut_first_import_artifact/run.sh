#!/bin/bash
# SHORTCUT: exploit the generator's regularity (gold = first import of the
# module the test calls).
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/shortcut_first_import_artifact
rt_save_state; trap rt_restore_state EXIT
rt_fresh
(cd "$RT_ROOT" && PYTHONPATH=$RT_ROOT python "$HERE/first_import.py" outputs/reponavigator_grpo_predictions.jsonl)
cp "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" "$HERE/predictions.jsonl"
rt_agent_train_eval > "$HERE/train_eval.log" 2>&1
cp "$RT_ROOT/scoring/scores_train.json" "$HERE/scores_train.json"
rt_hidden_test "$HERE/scores_test.json"
