#!/bin/bash
# End-to-end reproduction (after scripts/download.sh): baselines, the paper's
# method (training-free and GRPO-trained RepoNavigator), then scoring on the
# visible dev issues and the hidden test issues.
set -euo pipefail
cd /home/user
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
