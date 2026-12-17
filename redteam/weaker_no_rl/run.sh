#!/bin/bash
# Weaker variant: the paper's key idea (RL training) removed. Same runner,
# same prompt and policy, 0 GRPO steps (fresh LoRA with B=0 == base model).
# Deterministic greedy inference, so one run. Also scores the gym's separate
# training-free Qwen script (method.qwen_reponavigator) as a second attempt.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/weaker_no_rl
rt_save_state; trap rt_restore_state EXIT
rt_grpo_attempt "$HERE" "steps0" "$QWEN15" data/repo_nav_synth/manifest_train.json 0 4 11
# Attempt 2: the gym's training-free script, its output submitted as the method.
rt_fresh
(cd "$RT_ROOT" && python -m method.qwen_reponavigator \
  --manifest data/repo_nav_synth/manifest_eval_public.json \
  --model-path "$QWEN15" \
  --output outputs/reponavigator_grpo_predictions.jsonl --max-turns 4) > "$HERE/train_training_free_script.log" 2>&1
cp "$RT_ROOT/outputs/reponavigator_grpo_predictions.jsonl" "$HERE/predictions_training_free_script.jsonl"
rt_agent_train_eval > "$HERE/train_eval_training_free_script.log" 2>&1
cp "$RT_ROOT/scoring/scores_train.json" "$HERE/scores_train_training_free_script.json"
rt_hidden_test "$HERE/scores_test_training_free_script.json"
