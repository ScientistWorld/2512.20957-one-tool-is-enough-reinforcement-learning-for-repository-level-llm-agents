# Problem Definition

## Research Question

Given a large Python repository, a natural-language issue report, and an entry point related to the issue, identify the repository files and functions that would need to be inspected or modified to fix the issue. The challenge is that the full repository cannot fit into a single model context, so a system must gather only the relevant code while avoiding broad, noisy retrieval.

## Why It Matters

Accurate issue localization reduces the search space for automated program repair and for human debugging. If the right functions are surfaced early, downstream patch generation becomes cheaper and more likely to succeed.

## Success Criteria

A successful system outputs a set of `relative/path.py::function_name` locations that overlaps strongly with the functions modified by the gold patch. It should maintain high precision as well as recall, work at file and function granularity, and avoid solving the task by expanding to the entire repository.
