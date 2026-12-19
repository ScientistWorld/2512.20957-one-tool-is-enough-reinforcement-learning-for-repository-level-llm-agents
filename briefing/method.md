# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

RepoNavigator is a repository-level issue-localization agent that uses one execution-aware tool, `jump`, to retrieve the definition of a symbol referenced from a specific file. The paper combines this one-tool ReAct-style navigation loop with reinforcement learning from verifiable localization rewards.

## Approach

The agent receives an issue description and an entry point. At each turn it either reasons in natural language, emits a JSON tool call wrapped in `<tool_call>...</tool_call>`, or returns a final boxed list of locations. The only available tool is `jump(symbol, file_path)`, implemented with a Python language server in the paper, which returns the definition code and defining file for the referenced symbol.

Training uses GRPO directly from the pretrained policy. For each problem, multiple trajectories are sampled, each final prediction is scored, group-relative advantages are computed, and the policy is updated with a clipped objective plus a KL penalty. The reward is the Dice/F1 overlap between predicted and gold locations plus the successful tool-call rate along the trajectory.

## Main Claims

Primary claim: a single structurally grounded jump tool plus RL training improves repository-level issue localization over same-size multi-tool or retrieval-heavy baselines on balanced function/file metrics.

Secondary claims: the one-tool design is easier to control than multi-tool agents, additional repository-search tools do not improve performance when jump is available, more allowed tool-calling turns improve localization, and better localization improves downstream issue resolution.

## Implementation in this gym

- `method/agent.py`, `method/prompts.py`: the ReAct environment (paper prompt, Qwen
  chat template with the `jump` tool schema, 12-call limit with the paper's stop
  message, `\boxed{}` parsing, Dice and tool-success accounting).
- `data/repo_env/jump.py`: the `jump(symbol, file_path)` tool as a static Python
  resolver over the issue's snapshot (stands in for the paper's language server).
- `method/train_grpo.py`: GRPO with vLLM rollouts and LoRA updates (Alg. 1 / Eq. 4).
- `method/infer.py`: greedy inference, optional sampling + voting.
