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

This workspace packages a scaled reproduction of the core claim. The implemented method runs a one-tool jump navigation loop with Dice/tool-success rewards and group-relative policy updates on a tracked Python issue-localization benchmark. The harder held-out split reaches function sample-F1 40.00 with `tool_count` 1; a trivial entry-point baseline scores 0.00 on the same held-out samples.
