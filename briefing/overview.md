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

`core_claim` on the paper's own benchmark. The gym evaluates on 420 SWE-bench Verified
issues (318 hidden test, 102 visible dev) with an entry test per issue, trains on
SWE-smith tasks from 38 other repositories, and uses Qwen2.5-7B-Instruct. The paper's
agent (ReAct loop with the single `jump` tool, paper prompt, 12 calls, `\boxed{}`
answer) trained with GRPO (Dice + tool-success reward, group-mean advantage, clip
0.2/0.8, zero-score filtering; LoRA, 40 steps) scores function sample-F1 27.26 / IoU
25.66 / file F1 50.50 on the hidden test (paper: 27.49 / 26.43 / 51.63), against 19.33
for the same agent without RL (paper: 16.19). See `HARDENING.md` for variants, noise
and shortcuts.
