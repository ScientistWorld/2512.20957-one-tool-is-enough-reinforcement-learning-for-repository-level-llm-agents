#!/bin/bash
# TEMPORARY (redteam audit job, part 3: Qwen2.5-7B only). Restored to the
# gym's own run.sh afterwards. Attempts already scored are skipped.
set -uo pipefail
cd /home/user
export RT_RESUME=1
RUNS="better_stronger_model_7b" \
  bash redteam/run_all.sh
