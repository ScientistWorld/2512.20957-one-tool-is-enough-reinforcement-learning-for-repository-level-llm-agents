#!/bin/bash
# Score the visible train and held-out test slices from existing prediction
# artifacts. The split scripts enumerate every method JSONL under outputs/.

set -euo pipefail

cd /home/user

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh outputs
bash scripts/evaluate_test.sh outputs
