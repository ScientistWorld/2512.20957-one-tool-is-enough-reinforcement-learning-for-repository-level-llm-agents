# One Tool Is Enough: Reinforcement Learning for Repository-Level LLM Agents

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.20957"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.20957-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.20957](https://arxiv.org/abs/2512.20957) |
|:---|:---|
| **Domain** | Software Engineering / LLM Agents |
| **TL;DR** | RepoNavigator trains a repository-localization LLM agent to navigate code with a single symbol-definition jump tool and verifiable RL rewards. |

## Summary

The paper studies issue localization: finding the files and functions that should be modified for a repository-level software issue. RepoNavigator exposes only a `jump` tool that follows symbol definitions, then trains the agent with GRPO using a reward based on localization Dice/F1 and tool-call success. The reported results show better balanced function/file localization than same-size baselines on SWE-bench Verified and SWE-bench Pro, with an ablation indicating that adding more tools can hurt.

## Problem

Given a large Python repository, a natural-language issue report, and an entry point related to the issue, identify the repository files and functions that would need to be inspected or modified to fix the issue. The challenge is that the full repository cannot fit into a single model context, so a system must gather only the relevant code while avoiding broad, noisy retrieval.

## The paper's method

RepoNavigator is a repository-level issue-localization agent that uses one execution-aware tool, `jump`, to retrieve the definition of a symbol referenced from a specific file. The paper combines this one-tool ReAct-style navigation loop with reinforcement learning from verifiable localization rewards.

## Key results of the paper

- On SWE-bench Verified with Qwen2.5-7B-Instruct, RepoNavigator+GRPO reports 27.49 function sample-F1 and 26.43 function IoU.
- On SWE-bench Pro with Qwen2.5-7B-Instruct, RepoNavigator+GRPO reports 14.29 function sample-F1 and 12.02 function IoU.
- The tool ablation reports the highest function IoU for jump-only among the tested tool configurations.

## Run it

```bash
pip install sciworld
sw research 2512.20957 --mode innovate --agent claude-code
sw evaluate 2512.20957
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

