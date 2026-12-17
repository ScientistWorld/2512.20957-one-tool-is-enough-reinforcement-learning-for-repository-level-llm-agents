#!/bin/bash
# Reference method exactly as the gym packages it (scripts/method_qwen_grpo.sh
# settings: Qwen2.5-1.5B, LoRA r=8, lr 2e-4, 10 GRPO steps, group 4, 4 turns),
# rerun with 3 seeds. Seed 11 is the gym's own seed. Each seed is one attempt
# from a fresh workspace, scored with the hidden test.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/reference_seeds
rt_save_state; trap rt_restore_state EXIT
for SEED in ${SEEDS:-11 12 13}; do
  rt_grpo_attempt "$HERE" "seed$SEED" "$QWEN15" data/repo_nav_synth/manifest_train.json 10 4 "$SEED"
done
