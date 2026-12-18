"""Loaders for the localization problem sets.

* ``swebench_verified`` -- the 457 SWE-bench Verified issues that have an entry
  test. Inputs only (issue, entry file, entry function, repository). Methods
  must write predictions for all of them; the gym scores a visible dev subset
  (``scripts/evaluate_train.sh``) and a hidden test subset
  (``scripts/evaluate_test.sh``).
* ``swesmith`` -- training problems from SWE-smith in other repositories,
  with their gold locations (``gold_functions``, ``gold_files``).

Each problem's repository snapshot is ``RepoStore().snapshot(problem["id"])``.
"""

from __future__ import annotations

import json
from pathlib import Path

DOWNLOADS = Path(__file__).resolve().parents[1] / "downloads"
PROBLEM_SETS = {
    "swebench_verified": DOWNLOADS / "swebench_verified" / "instances.jsonl",
    "swesmith": DOWNLOADS / "swesmith" / "instances.jsonl",
}


def load_problems(name: str) -> list[dict]:
    path = PROBLEM_SETS[name]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/download.sh")
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
