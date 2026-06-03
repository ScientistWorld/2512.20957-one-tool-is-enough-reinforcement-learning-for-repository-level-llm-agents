# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 04:32] - method_runs
- Verified the scaled RepoNavigator environment preserves the paper's single symbol-definition jump tool, reason/action loop, Dice plus tool-success reward, and group-relative rollout accounting.
- Confirmed `python validate.py --compare` passes, including method/eval separation checks.
- Independent audit found the existing GRPO score comes from a symbolic policy, so `core_claim` is deferred until an RL-updated LLM policy has run.

### [2026-06-03 05:10] - core_claim
- Ran the Qwen2.5-1.5B LoRA GRPO path on a GPU job with one-tool jump rollouts, Dice plus tool-success rewards, and group-relative policy updates.
- The RL-updated Qwen path produced held-out predictions with `tool_count = 1` and function sample-F1 26.67 on the local scaled benchmark, above the trivial smoke baseline's 0.00.
- The Qwen GRPO score matches the training-free Qwen score on this small split, so only the minimum core one-tool RL reproduction is claimed.

## Stop Justification
- Reached the minimum usable environment milestone. Higher milestones require a larger SWE-style benchmark or additional tuning to reproduce the paper's GRPO-over-training-free improvement.
