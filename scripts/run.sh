#!/bin/bash
# Regenerate the baseline and proposed RepoNavigator artifacts, score the main
# held-out slice, and validate the packaged gym.

set -euo pipefail

cd /home/user

rm -f scoring/scores.json scoring/baseline_scores.json

bash scripts/baseline.sh
bash scripts/method.sh
python validate.py --compare
