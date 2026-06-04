#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: about 3 GB.
# Estimated disk usage after extraction: about 3 GB.
#
# This script writes only to workspace-local paths so a future user with just
# this repository can reproduce the environment.

set -euo pipefail

cd /home/user

mkdir -p data/downloads

python data/synthetic_repos.py

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi
