#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

python data/synthetic_repos.py
bash scripts/reproduce.sh
if [ "${RUN_QWEN_LLM:-1}" = "1" ]; then
  bash scripts/method_llm.sh
fi
if [ "${RUN_QWEN_GRPO:-1}" = "1" ]; then
  bash scripts/method_qwen_grpo.sh
fi
python validate.py --compare
