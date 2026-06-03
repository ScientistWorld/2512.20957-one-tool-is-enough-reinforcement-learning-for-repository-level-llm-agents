# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-03 04:32] - method_runs
- Verified the scaled RepoNavigator environment preserves the paper's single symbol-definition jump tool, reason/action loop, Dice plus tool-success reward, and group-relative rollout accounting.
- Confirmed `python validate.py --compare` passes, including method/eval separation checks.
- Independent audit found the existing GRPO score comes from a symbolic policy, so `core_claim` is deferred until an RL-updated LLM policy has run.

## Stop Justification
- In progress toward `core_claim`; next job trains and evaluates a Qwen LoRA policy with GRPO-style jump-tool rollouts.
