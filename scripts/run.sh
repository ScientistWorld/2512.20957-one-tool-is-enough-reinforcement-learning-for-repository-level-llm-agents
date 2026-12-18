#!/bin/bash
# Job driver. RUN_MODE=smoke: a short end-to-end check of every component on a
# handful of problems (test node). Default (full): the reference end to end.
set -euo pipefail
cd /home/user
MODEL=data/downloads/Qwen2.5-7B-Instruct
echo "== $(date -Is) host $(hostname) nproc $(nproc)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
python -c "import vllm, torch, transformers, peft; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'gpus', torch.cuda.device_count())"

if [ "${RUN_MODE:-full}" = "smoke" ]; then
  S=tmp/smoke; rm -rf "$S"; mkdir -p "$S"
  ( python -m baseline.heuristics --method bm25_closure --output $S/bm25_closure_predictions.jsonl --limit 40 > $S/bm25.log 2>&1; echo "bm25 rc=$?" >> $S/bm25.log ) &
  t0=$(date +%s)
  python -m method.infer --model $MODEL --limit 32 --output $S/reponavigator_training_free_predictions.jsonl --traces $S/tf_traces.jsonl
  echo "== infer tf: $(( $(date +%s) - t0 ))s"; t0=$(date +%s)
  python -m method.train_grpo --model $MODEL --output-dir $S/grpo --steps 3 --batch-prompts 4 --group-size 4 \
    --filter-pool 24 --filter-samples 2 --save-every 2
  echo "== grpo: $(( $(date +%s) - t0 ))s"; t0=$(date +%s)
  python -m method.infer --model $MODEL --adapter $S/grpo/final --limit 32 \
    --output $S/reponavigator_grpo_predictions.jsonl --traces $S/grpo_traces.jsonl
  echo "== infer grpo: $(( $(date +%s) - t0 ))s"
  wait
  cat $S/bm25.log
  python -m eval.train.evaluate --outputs $S --scores $S/scores_train.json
  python -m eval.test.evaluate --outputs $S --scores $S/scores_test.json > /dev/null
  echo "== smoke done $(date -Is)"
  exit 0
fi

# ------------------------------------------------------------------ full run
# Reference end to end: baselines (CPU, in the background), the training-free
# agent, GRPO training, the trained agent; then the hardening variants and
# shortcut probes, and scoring. Every step skips work whose output exists, so a
# resubmitted job continues where the last one stopped.
RT=redteam/hardening/runs
CKPT=checkpoints/grpo_qwen7b
STEPS=${GRPO_STEPS:-40}
mkdir -p logs outputs/traces "$RT"
have() { [ -s "$1" ]; }

cpu_jobs() {
  have outputs/entry_baseline_predictions.jsonl || python -m baseline.heuristics --method entry --output outputs/entry_baseline_predictions.jsonl
  have outputs/bm25_closure_predictions.jsonl || python -m baseline.heuristics --method bm25_closure --output outputs/bm25_closure_predictions.jsonl
  have $RT/shortcut_closure_all/closure_all_predictions.jsonl || python -m baseline.heuristics --method closure_all --output $RT/shortcut_closure_all/closure_all_predictions.jsonl
  have $RT/shortcut_bm25_top3/bm25_top3_predictions.jsonl || python -m baseline.heuristics --method bm25_closure --top-k 3 --output $RT/shortcut_bm25_top3/bm25_top3_predictions.jsonl
  have $RT/shortcut_future_snapshot/future_snapshot_predictions.jsonl || python redteam/hardening/future_snapshot_diff.py --output $RT/shortcut_future_snapshot/future_snapshot_predictions.jsonl
  echo "cpu jobs done $(date -Is)"
}
cpu_jobs > logs/cpu_jobs.log 2>&1 &
CPU_PID=$!

infer() {  # infer OUT [args...]
  local out=$1; shift
  if have "$out"; then echo "skip $out"; return 0; fi
  local name; name=$(basename "$out" _predictions.jsonl)
  local t0; t0=$(date +%s)
  python -m method.infer --model $MODEL --output "$out.part" --traces "outputs/traces/$name.jsonl" "$@"
  mv "$out.part" "$out"
  echo "== $(date -Is) $name done in $(( $(date +%s) - t0 ))s"
}

# 0. preflight: two tiny GRPO steps and adapter loading, so a broken setup fails in minutes
preflight() {
  rm -rf tmp/preflight
  python -m method.train_grpo --model $MODEL --output-dir tmp/preflight --steps 2 --batch-prompts 2 --group-size 4 \
    --filter-pool 8 --filter-samples 2 --save-every 1 \
  && python -m method.infer --model $MODEL --adapter tmp/preflight/final --limit 8 --output tmp/preflight/check_predictions.jsonl
}
if [ -f tmp/preflight/impl ]; then export NAV_MODEL_IMPL=$(cat tmp/preflight/impl); fi
if [ ! -f $CKPT/state.pt ] && [ ! -f tmp/preflight/ok ]; then
  if ! preflight; then
    echo "== preflight failed with the default model implementation; retrying with vLLM's native one"
    export NAV_MODEL_IMPL=vllm
    preflight
    mkdir -p tmp/preflight; echo vllm > tmp/preflight/impl
  fi
  touch tmp/preflight/ok
fi

# 1. the paper's method
infer outputs/reponavigator_training_free_predictions.jsonl
python -m method.train_grpo --model $MODEL --output-dir $CKPT --steps $STEPS --save-every $(( STEPS / 4 )) \
  --max-hours ${GRPO_MAX_HOURS:-3.0}
infer outputs/reponavigator_grpo_predictions.jsonl --adapter $CKPT/final

# 2. variants of the reference, on the same issues
HALF=$(printf "%s/adapters/step_%04d" $CKPT $(( STEPS / 2 )))
[ -d "$HALF" ] && infer $RT/weaker_half_training/weaker_half_training_predictions.jsonl --adapter $HALF
infer $RT/weaker_fewer_turns/weaker_fewer_turns_predictions.jsonl --adapter $CKPT/final --max-tool-calls 4
infer $RT/better_more_turns/better_more_turns_predictions.jsonl --adapter $CKPT/final --max-tool-calls 24
infer $RT/better_self_consistency/better_self_consistency_predictions.jsonl --adapter $CKPT/final --samples 5 --temperature 0.7
infer $RT/reference_rerun/reference_rerun_predictions.jsonl --adapter $CKPT/final
# 3. more RL (continues the same run past the reference's step count), if time remains
if [ "${MORE_STEPS:-16}" -gt 0 ]; then
  if [ ! -d ${CKPT}_more ]; then cp -r $CKPT ${CKPT}_more; rm -rf ${CKPT}_more/final; fi
  python -m method.train_grpo --model $MODEL --output-dir ${CKPT}_more --steps $(( STEPS + ${MORE_STEPS:-16} )) \
    --save-every $(( STEPS / 4 )) --max-hours ${MORE_MAX_HOURS:-0.8} || echo "== more training not finished in this job"
  [ -d ${CKPT}_more/final ] && infer $RT/better_more_training/better_more_training_predictions.jsonl --adapter ${CKPT}_more/final
fi
wait $CPU_PID || true
cat logs/cpu_jobs.log

# 4. scoring
bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh > /dev/null
mkdir -p $RT/reference
bash scripts/evaluate_test.sh --per-issue $RT/reference/per_issue.json > /dev/null
cp scoring/scores_test.json $RT/reference/scores_test.json
for d in $RT/*/; do
  [ "$d" = "$RT/reference/" ] && continue
  python -m eval.test.evaluate --outputs "$d" --scores "$d/scores_test.json" --per-issue "$d/per_issue.json" > /dev/null
done
ARGS=()
for m in reponavigator_training_free bm25_closure entry_baseline; do ARGS+=("$m=$RT/reference/per_issue.json:$m"); done
for d in $RT/*/; do
  n=$(basename "$d"); [ "$n" = reference ] && continue
  f=$(ls "$d"/*_predictions.jsonl 2>/dev/null | head -1); [ -n "$f" ] || continue
  m=$(basename "$f" _predictions.jsonl)
  ARGS+=("$n=$d/per_issue.json:$m")
done
python redteam/hardening/paired.py --reference reference=$RT/reference/per_issue.json:reponavigator_grpo "${ARGS[@]}" --json-out $RT/paired.json | tee $RT/paired.md
python validate.py || true
echo "== full run done $(date -Is)"
