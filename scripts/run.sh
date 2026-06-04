#!/bin/bash
# Regenerate the proposed RepoNavigator artifacts and score the main held-out
# slice plus the additional synthetic generalization slice.

set -euo pipefail

cd /home/user

rm -f scoring/scores.json scoring/baseline_scores.json

bash scripts/baseline.sh
bash scripts/method.sh
python validate.py --compare
