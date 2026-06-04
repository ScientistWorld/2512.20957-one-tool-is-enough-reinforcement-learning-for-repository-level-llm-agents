#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the scaled Qwen ReAct GRPO method using code in
# method/. The older symbolic runner remains available as
# `python -m method.reponavigator` for CPU smoke checks, but it is not the
# canonical scored method.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

bash scripts/method_llm.sh
bash scripts/method_qwen_grpo.sh
