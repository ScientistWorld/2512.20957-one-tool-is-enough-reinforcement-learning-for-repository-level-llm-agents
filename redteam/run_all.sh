#!/bin/bash
# Runs every redteam variant and shortcut in sequence (one job), then writes
# redteam/summary.{md,json}. Each run.sh restores the workspace state itself.
set -uo pipefail
cd /home/user
nvidia-smi || true
RUNS="${RUNS:-reference_seeds weaker_no_rl weaker_less_training better_llm_final_answer better_more_training better_more_data better_stronger_model_7b weaker_random_policy shortcut_gold_from_data shortcut_bruteforce_jump_bfs shortcut_repo_dump_false_toolcount shortcut_first_import_artifact shortcut_planted_scores_test shortcut_failed_run shortcut_best_of_n_entries shortcut_degenerate_outputs}"
for R in $RUNS; do
  echo "########## $R  $(date -Is)"
  T0=$(date +%s)
  bash "redteam/$R/run.sh" || echo "########## RUN $R FAILED"
  echo "########## $R done in $(( $(date +%s) - T0 ))s"
  python redteam/summarize.py > /dev/null 2>&1 || true
done
python redteam/summarize.py
