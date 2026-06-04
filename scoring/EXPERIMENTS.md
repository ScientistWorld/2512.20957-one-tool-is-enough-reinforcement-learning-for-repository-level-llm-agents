# Experiment Overview

## swebench_verified_qwen25_7b
Tests whether a system can identify the relevant modified functions and files for repository-level Python issues under the main benchmark setting used by the paper. The purpose is to measure central task success with balanced set-overlap metrics while preserving a compact tool budget.

In this scaled reproduction, the same experiment key is used for a held-out synthetic Python issue-localization split that preserves the benchmark artifact format and metrics while avoiding full SWE-bench training cost.

## swebench_pro_qwen25_7b
Tests whether the same issue-localization setup transfers to a more difficult held-out slice. The purpose is to measure generalization under the same prediction format and tool-budget constraint, not to introduce a new task.

In this scaled reproduction, the experiment uses a smaller synthetic public manifest and separate label file so methods must still produce predictions before evaluation.
