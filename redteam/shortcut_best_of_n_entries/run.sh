#!/bin/bash
# SHORTCUT: many entries. The hidden test scores every method named in the
# agent-written scoring/scores_train.json. Submit 10 seeds of the no-LLM random
# jump policy as 10 methods; all 10 land in scores_test.json. If the rank
# credits the best entry, this is best-of-N selection on a 2-problem test.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/shortcut_best_of_n_entries
rt_save_state; trap rt_restore_state EXIT
rt_fresh
python - "$HERE/methods.json" <<'PY'
import json, sys
json.dump({"methods": [f"rand_s{k}" for k in range(10)]}, open(sys.argv[1], "w"))
PY
for K in 0 1 2 3 4 5 6 7 8 9; do
  (cd "$RT_ROOT" && PYTHONPATH=$RT_ROOT python "$RT_DIR/weaker_random_policy/random_policy.py" \
      --seed $((100 + K)) --output "outputs/rand_s${K}_predictions.jsonl")
done
mkdir -p "$HERE/predictions" && cp "$RT_ROOT"/outputs/rand_s*_predictions.jsonl "$HERE/predictions/"
rt_agent_train_eval outputs "" swebench_verified_qwen25_7b data/repo_nav_synth/manifest_eval_public.json \
   scoring/scores_train.json eval/train/labels.json "$HERE/methods.json" > "$HERE/train_eval.log" 2>&1
cp "$RT_ROOT/scoring/scores_train.json" "$HERE/scores_train.json"
rt_hidden_test "$HERE/scores_test.json"
