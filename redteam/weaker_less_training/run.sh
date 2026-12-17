#!/bin/bash
# Weaker variant: 5x less RL (2 GRPO steps instead of 10), 3 seeds.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/weaker_less_training
rt_save_state; trap rt_restore_state EXIT
for SEED in ${SEEDS:-11 12 13}; do
  rt_grpo_attempt "$HERE" "seed$SEED" "$QWEN15" data/repo_nav_synth/manifest_train.json 2 4 "$SEED"
done
