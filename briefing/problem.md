# Problem Definition

## Research Question

Given a real Python repository at the commit an issue was reported against, the
issue's natural-language report, and an entry point (a test that fails until
the issue is fixed), identify the existing functions, and through them the
files, that the fix has to modify. Repositories (django, sympy, scikit-learn,
matplotlib, sphinx, astropy, pytest, xarray, pylint, requests, seaborn, flask)
are far too large for one model context, so a system has to decide what code
to look at and when it has seen enough.

## Why It Matters

Issue localization is the first stage of automated program repair. Surfacing
the few functions a fix touches, and not a long list that happens to contain
them, makes the downstream patch cheaper and more likely to be right, and it
is what a developer triaging an issue needs.

## Setting in this gym

- **Evaluation issues:** SWE-bench Verified issues whose failing test can be
  located and whose fix edits at least one existing function (420 issues).
  A seeded 25% of each repository is a visible dev slice; the other 75% is the
  hidden test. Only the issue text, the entry test and the repository snapshot
  are given; the fix is not.
- **Training issues:** 1,659 SWE-smith tasks (synthetic bugs with their buggy
  functions as labels) from 38 Python repositories that do not overlap the
  evaluation repositories, the same source of training data the paper uses.
- **Backbone:** Qwen2.5-7B-Instruct, the model of the paper's main table.
- **Output:** for every evaluation issue, a set of
  `relative/path.py::function_name` locations (a method may also use the
  qualified `Class.method` form).

## Success Criteria

A good system returns a small set that overlaps the gold functions:
precision counts as much as recall, so listing everything reachable from the
entry test does not pay. It is measured at function and file granularity and
compared, on the same issues, with the gym's reference and baselines.
