#!/bin/bash
# Download and build everything the environment needs. Run on a node with
# internet access before building the container or submitting jobs.
# Idempotent: every step is skipped when its output already exists.
#
# Estimated download: ~15 GB (Qwen2.5-7B-Instruct) + ~1.6 GB (git clones of the
# 12 SWE-bench Verified repositories, deleted after use) + ~0.3 GB (SWE-smith
# rows and repository archives).
# Disk after build: ~15 GB model + ~0.6 GB snapshot store.
#
# Outputs (all under data/downloads/, gitignored):
#   Qwen2.5-7B-Instruct/              base model (Hugging Face)
#   repo_store.sqlite                 Python-file snapshots of every problem's repository
#                                     (Verified snapshots carry no later fix; see eval/test/sanitize_store.py)
#   swebench_verified/instances.jsonl SWE-bench Verified issues with entry tests (inputs only)
#   swesmith/instances.jsonl          SWE-smith training problems with gold locations
set -euo pipefail
cd /home/user
mkdir -p data/downloads

MODEL_DIR=data/downloads/Qwen2.5-7B-Instruct
mkdir -p "$MODEL_DIR"
for f in config.json generation_config.json model.safetensors.index.json tokenizer.json \
         tokenizer_config.json vocab.json merges.txt LICENSE \
         model-00001-of-00004.safetensors model-00002-of-00004.safetensors \
         model-00003-of-00004.safetensors model-00004-of-00004.safetensors; do
  if [ ! -s "$MODEL_DIR/$f" ]; then
    curl -sSL --retry 5 -o "$MODEL_DIR/$f.part" \
      "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/$f"
    mv "$MODEL_DIR/$f.part" "$MODEL_DIR/$f"
  fi
done

# The two problem sets share one snapshot store; rebuild both if it is missing.
if [ ! -s data/downloads/repo_store.sqlite ]; then
  rm -f data/downloads/swebench_verified/instances.jsonl data/downloads/swesmith/instances.jsonl
fi
# SWE-bench Verified: issue text + entry test + base-commit snapshot (no gold patch is stored)
python3 data/build_swebench_verified.py
# SWE-smith training problems (paper's training source), repositories disjoint from SWE-bench Verified
python3 data/build_swesmith.py --per-repo 45
# Revert, in every Verified snapshot, the fixes of earlier issues of the same repository, so that no
# snapshot reveals another issue's answer (fetches the gold patches into memory; idempotent)
python3 -m eval.test.sanitize_store
