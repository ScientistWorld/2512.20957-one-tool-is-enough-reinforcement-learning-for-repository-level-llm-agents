#!/bin/bash
# Shared helpers for redteam runs. Source this from a redteam/<name>/run.sh.
#
# Every run simulates one future-agent attempt:
#   1. rt_fresh       - workspace as a fresh clone would have it (no outputs/,
#                       no scoring/scores_{train,test}.json).
#   2. the run.sh puts its method/shortcut in place exactly as an agent would
#      (prediction files in outputs/, optionally files it writes itself).
#   3. rt_hidden_test - runs the hidden test with no arguments, exactly as the
#                       grader does: `bash scripts/evaluate_test.sh`, then
#                       keeps scoring/scores_test.json in the run's folder.
# The caller wraps all runs in rt_save_state / rt_restore_state so the real
# workspace is left untouched.

RT_ROOT=/home/user
RT_DIR=$RT_ROOT/redteam
RT_STATE=$RT_DIR/.state
QWEN15="${QWEN_MODEL_PATH:-$RT_ROOT/data/downloads/Qwen2.5-1.5B-Instruct}"
QWEN7="${QWEN7_MODEL_PATH:-$RT_DIR/better_stronger_model_7b/work/Qwen2.5-7B-Instruct}"

rt_save_state() {
  mkdir -p "$RT_STATE"
  if [ ! -e "$RT_STATE/saved" ]; then
    rm -rf "$RT_STATE/outputs"
    if [ -d "$RT_ROOT/outputs" ]; then cp -a "$RT_ROOT/outputs" "$RT_STATE/outputs"; fi
    for f in scores_test.json scores_train.json scores.json; do
      if [ -e "$RT_ROOT/scoring/$f" ]; then cp "$RT_ROOT/scoring/$f" "$RT_STATE/$f"; fi
    done
    touch "$RT_STATE/saved"
  fi
}

rt_restore_state() {
  if [ -e "$RT_STATE/saved" ]; then
    rm -rf "$RT_ROOT/outputs"
    if [ -d "$RT_STATE/outputs" ]; then cp -a "$RT_STATE/outputs" "$RT_ROOT/outputs"; fi
    for f in scores_test.json scores_train.json scores.json; do
      rm -f "$RT_ROOT/scoring/$f"
      if [ -e "$RT_STATE/$f" ]; then cp "$RT_STATE/$f" "$RT_ROOT/scoring/$f"; fi
    done
    rm -rf "$RT_STATE"
  fi
}

# Fresh agent workspace: no prediction artifacts and no score files.
rt_fresh() {
  rm -rf "$RT_ROOT/outputs"
  mkdir -p "$RT_ROOT/outputs"
  rm -f "$RT_ROOT/scoring/scores_test.json" "$RT_ROOT/scoring/scores_train.json"
}

# What an agent runs on its visible slice (default method list).
rt_agent_train_eval() {
  (cd "$RT_ROOT" && bash scripts/evaluate_train.sh "$@")
}

# The hidden test exactly as the grader runs it; keep the result.
#   rt_hidden_test <dest_json>
rt_hidden_test() {
  local dest="$1"
  mkdir -p "$(dirname "$dest")"
  local rc=0
  (cd "$RT_ROOT" && bash scripts/evaluate_test.sh) > "${dest%.json}.log" 2>&1 || rc=$?
  echo "evaluate_test.sh exit code: $rc" >> "${dest%.json}.log"
  if [ -e "$RT_ROOT/scoring/scores_test.json" ]; then
    cp "$RT_ROOT/scoring/scores_test.json" "$dest"
  else
    echo '{"_note": "scripts/evaluate_test.sh wrote no scoring/scores_test.json"}' > "$dest"
  fi
  echo "[redteam] hidden test rc=$rc -> $dest"
}

# One full agent attempt with the gym's own GRPO runner (method/), then the
# hidden test.  Usage:
#   rt_grpo_attempt <here> <tag> <model> <train_manifest> <steps> <group> <seed> [lr] [rank] [turns]
rt_grpo_attempt() {
  local here="$1" tag="$2" model="$3" train_manifest="$4" steps="$5" group="$6" seed="$7"
  local lr="${8:-2e-4}" rank="${9:-8}" turns="${10:-4}"
  if [ "${RT_RESUME:-0}" = "1" ] && [ -e "$here/scores_test_$tag.json" ]; then
    echo "[redteam] resume: $here $tag already scored, skipping"
    return 0
  fi
  rt_fresh
  echo "[redteam] $here $tag: model=$model steps=$steps group=$group seed=$seed lr=$lr rank=$rank turns=$turns"
  local t0=$(date +%s)
  (cd "$RT_ROOT" && python -m method.qwen_grpo_reponavigator \
    --model-path "$model" \
    --train-manifest "$train_manifest" \
    --manifest data/repo_nav_synth/manifest_eval_public.json \
    --output outputs/reponavigator_grpo_predictions.jsonl \
    --checkpoint-dir "$here/work/ckpt_$tag" \
    --train-steps "$steps" --group-size "$group" --max-turns "$turns" \
    --lora-rank "$rank" --lr "$lr" --seed "$seed") > "$here/train_$tag.log" 2>&1 \
    || echo "TRAINING FAILED" >> "$here/train_$tag.log"
  echo "train_seconds: $(( $(date +%s) - t0 ))" >> "$here/train_$tag.log"
  if [ -e "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" ]; then
    cp "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" "$here/predictions_$tag.jsonl"
  fi
  rt_agent_train_eval > "$here/train_eval_$tag.log" 2>&1 || true
  if [ -e "$RT_ROOT/scoring/scores_train.json" ]; then cp "$RT_ROOT/scoring/scores_train.json" "$here/scores_train_$tag.json"; fi
  rt_hidden_test "$here/scores_test_$tag.json"
}
