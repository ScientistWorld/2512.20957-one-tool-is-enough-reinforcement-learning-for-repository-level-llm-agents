# Overview

- **Paper ID:** 2512.20957
- **Title:** One Tool Is Enough: Reinforcement Learning of LLM Agents for Repository-Level Code Navigation
- **Domain:** Software Engineering / LLM Agents
- **TL;DR:** RepoNavigator trains a repository-localization LLM agent to navigate code with a single symbol-definition jump tool and verifiable RL rewards.

## Short Summary

The paper studies issue localization: finding the files and functions that should be modified for a repository-level software issue. RepoNavigator exposes only a `jump` tool that follows symbol definitions, then trains the agent with GRPO using a reward based on localization Dice/F1 and tool-call success. The reported results show better balanced function/file localization than same-size baselines on SWE-bench Verified and SWE-bench Pro, with an ablation indicating that adding more tools can hurt.

## Key Results

- On SWE-bench Verified with Qwen2.5-7B-Instruct, RepoNavigator+GRPO reports 27.49 function sample-F1 and 26.43 function IoU.
- On SWE-bench Pro with Qwen2.5-7B-Instruct, RepoNavigator+GRPO reports 14.29 function sample-F1 and 12.02 function IoU.
- The tool ablation reports the highest function IoU for jump-only among the tested tool configurations.

## Reproduction Status

This workspace reaches `core_claim` on a scaled benchmark. The implemented method includes a one-tool jump navigation loop with Dice/tool-success rewards, a training-free Qwen policy, and a Qwen LoRA GRPO runner that updates the LLM policy with group-relative advantages on a tracked Python issue-localization benchmark. The active score key mirrors the paper's Qwen2.5-7B SWE-bench Verified table for comparison, but the packaged run uses Qwen2.5-1.5B-Instruct to fit the available compute. The Qwen GRPO run preserves `tool_count = 1` and reaches function sample-F1 26.67 on the held-out split, above both the training-free Qwen score of 13.33 and the trivial entry-point smoke baseline.
