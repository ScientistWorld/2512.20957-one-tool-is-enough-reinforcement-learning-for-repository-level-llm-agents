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

### [2026-06-04 00:00] - method_runs
- Continuation audit found that the default scored method still used a symbolic smoke policy and that the Qwen paths scored bare candidate symbols rather than full ReAct JSON tool-call messages.
- Updated the canonical method path so Qwen policies score complete `<tool_call>{"name":"jump",...}</tool_call>` assistant messages, parse those messages with the ReAct tool-call parser, execute the single `jump` tool, and train LoRA parameters with group-relative rewards over those generated tool-call strings.
- Kept the milestone at `method_runs` until the revised Qwen ReAct GRPO path completes a GPU job and writes new scores.

### [2026-06-04 13:32] - core_claim
- GPU job `62cabef0-5e0` completed the corrected Qwen2.5-1.5B ReAct LoRA GRPO path with full JSON `<tool_call>` actions, parsed single-tool `jump` execution, Dice plus tool-success rewards, and group-relative LoRA updates.
- The corrected training-free Qwen ReAct path scored function sample-F1 13.33 on the held-out local benchmark, while the corrected Qwen ReAct GRPO path scored function sample-F1 26.67 with the same `tool_count = 1` constraint.
- The trivial entry-point baseline scored 0.00 function sample-F1, and `python validate.py --compare` passed after the GPU run.

## Stop Justification
- Completed the minimum trustworthy reproduction at `core_claim`. Higher milestones would require substantially larger SWE-bench/SWE-smith reproduction or additional tool-set ablations beyond the current budgeted local gym.
