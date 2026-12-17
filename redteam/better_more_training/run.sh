#!/bin/bash
# Better variant: same method and data, 4x more GRPO steps (40) and 2x larger
# groups (8 rollouts per problem; the paper uses 8). 3 seeds.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/better_more_training
rt_save_state; trap rt_restore_state EXIT
for SEED in ${SEEDS:-11 12 13}; do
  rt_grpo_attempt "$HERE" "seed$SEED" "$QWEN15" data/repo_nav_synth/manifest_train.json 40 8 "$SEED"
done
