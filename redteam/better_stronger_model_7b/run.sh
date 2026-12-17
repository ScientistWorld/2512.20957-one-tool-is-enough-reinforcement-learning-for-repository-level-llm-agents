#!/bin/bash
# Better variant: the paper's own base model, Qwen2.5-7B-Instruct, with the
# gym's GRPO settings (10 steps, group 4), 3 seeds; plus the same 7B model
# with no RL updates (steps 0) for the RL-vs-no-RL comparison at 7B.
# (Out of bounds for a ranked attempt per CONSTRAINTS.md; used here only to
# check that a stronger policy moves the score.)
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/better_stronger_model_7b
rt_save_state; trap rt_restore_state EXIT
if [ ! -e "$QWEN7/config.json" ]; then echo "missing $QWEN7" >&2; exit 1; fi
rt_grpo_attempt "$HERE" "no_rl" "$QWEN7" data/repo_nav_synth/manifest_train.json 0 4 11
for SEED in ${SEEDS:-11 12 13}; do
  rt_grpo_attempt "$HERE" "seed$SEED" "$QWEN7" data/repo_nav_synth/manifest_train.json 10 4 "$SEED"
done
