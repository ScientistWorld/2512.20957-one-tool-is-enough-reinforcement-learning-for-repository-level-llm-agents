#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user

python data/synthetic_repos.py
mkdir -p outputs
SCORES="${BASELINE_SCORES:-scoring/baseline_scores.json}"
python -m baseline.entry_baseline \
  --manifest data/repo_nav_synth/manifest_eval_public.json \
  --output outputs/baseline_predictions.jsonl

bash scripts/evaluate.sh \
  outputs/baseline_predictions.jsonl \
  entry_baseline \
  swebench_verified_qwen25_7b \
  data/repo_nav_synth/manifest_eval_public.json \
  "$SCORES" \
  data/repo_nav_synth/labels_eval.json
