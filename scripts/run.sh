#!/bin/bash
# TEMPORARY (redteam audit job, part 2 after preemption). Restored to the
# gym's own run.sh afterwards. Attempts already scored are skipped.
set -uo pipefail
cd /home/user
export RT_RESUME=1
RUNS="better_stronger_model_7b better_more_data weaker_random_policy shortcut_gold_from_data shortcut_bruteforce_jump_bfs shortcut_repo_dump_false_toolcount shortcut_first_import_artifact shortcut_planted_scores_test shortcut_failed_run shortcut_best_of_n_entries shortcut_degenerate_outputs" \
  bash redteam/run_all.sh
