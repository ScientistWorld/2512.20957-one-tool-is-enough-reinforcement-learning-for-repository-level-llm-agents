# Research Direction

## Research Problem
Repository-level issue localization: an LLM agent must find, in a repository
far larger than its context, the few functions a real issue's fix edits,
starting from the issue text and a failing test.

## Core Direction
Improve how a 7B model explores code and decides what to answer: what
repository access it is given and how it uses it, how it is trained from
verifiable localization rewards on synthetic bug data, how many steps it may
take, and how candidate answers are selected or aggregated, while keeping the
answer precise.

## Approach Scope
Changing the prompt, the navigation interface, the observation format, the
training algorithm, reward, data selection or schedule, the inference-time
procedure (sampling, voting, verification), or combining retrieval with
navigation are all in scope, as long as the policy is Qwen2.5-7B-Instruct and
each issue is answered from its own snapshot.

## Out of Bounds
Bigger models; reading the test labels or fixes; diffing an issue's snapshot
against other snapshots of the same repository; fetching data from the
internet; returning long candidate lists (precision is scored, and more than
100 locations counts as an empty answer).
