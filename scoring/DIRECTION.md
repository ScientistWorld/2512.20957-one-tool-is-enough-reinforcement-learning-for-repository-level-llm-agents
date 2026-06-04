# Research Direction

## Research Problem
This benchmark studies repository-level issue localization for Python projects. The scientific question is how an agent should navigate a codebase that is too large to fit in context while preserving enough structural information to identify likely modified functions.

## Core Direction
A scientist improving this environment should work on better repository-navigation policies, better training or selection signals, and better use of structural code context within the same issue-localization setting.

## Approach Scope
Improvements may change the policy, prompting, rollout strategy, trajectory filtering, code-indexing implementation, or observation summarization, as long as the system remains an issue-localization method that starts from the supplied entry point and respects the declared repository-access budget.

## Out of Bounds
Replacing the task with full patch generation, using unrestricted repository search in a constrained-access experiment, training a classifier that directly maps issue text to gold labels without inspecting code, or switching to a much larger model to win by scale rather than method is outside the intended research direction.
