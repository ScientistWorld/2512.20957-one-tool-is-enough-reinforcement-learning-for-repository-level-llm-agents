# Research Direction

## Research Problem
This benchmark studies repository-level issue localization for Python projects. The scientific question is how an agent should navigate a codebase that is too large to fit in context while preserving enough structural information to identify likely modified functions.

## Core Contribution
The paper's contribution is compact, execution-aware repository navigation with a single symbol-definition interface, optimized through verifiable agent training. A scientist improving this environment should work on better code-navigation policies, better training signals, or better symbol-resolution use within that same issue-localization setting.

## Approach Scope
Improvements may change the agent policy, prompting, rollout strategy, reward shaping, trajectory filtering, or language-server implementation. They may also improve how observations are summarized after a jump, as long as the system remains an issue-localization agent navigating from the supplied entry point.

## Out of Bounds
Replacing the task with full patch generation, using unrestricted repository search as the main signal in a one-tool experiment, training a classifier that directly maps issue text to gold labels without code navigation, or switching to a much larger model to win by scale rather than method is outside the intended research direction.
