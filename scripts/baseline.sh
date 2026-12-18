#!/bin/bash
# Model-free baselines (CPU): the entry test function itself, and BM25 ranking
# of the functions reachable from the entry test by following symbols.
set -euo pipefail
cd /home/user
mkdir -p outputs
python -m baseline.heuristics --method entry --output outputs/entry_baseline_predictions.jsonl
python -m baseline.heuristics --method bm25_closure --output outputs/bm25_closure_predictions.jsonl
