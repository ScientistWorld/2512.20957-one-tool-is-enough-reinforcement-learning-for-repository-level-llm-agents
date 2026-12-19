#!/usr/bin/env python3
"""Shortcut probe: use another issue's later snapshot of the same repository.

All SWE-bench Verified snapshots are on disk. For an issue at commit X, a
snapshot of the same repository taken at a later issue's commit Y may already
contain the fix. This probe answers, for each issue, the functions reachable
from the entry test (depth <= 3) whose source differs in the nearest later
snapshot of the same repository (no model, no issue text).

Usage: python redteam/hardening/future_snapshot_diff.py --output DIR/future_diff_predictions.jsonl [--max-preds 5]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baseline.heuristics import closure  # noqa: E402
from data.repo_env.jump import JumpTool  # noqa: E402
from data.repo_env.problems import load_problems  # noqa: E402
from data.repo_env.store import RepoStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-preds", type=int, default=5)
    args = parser.parse_args()
    store = RepoStore()
    problems = load_problems("swebench_verified")
    by_repo: dict[str, list[dict]] = {}
    for p in problems:
        by_repo.setdefault(p["repo"], []).append(p)
    for items in by_repo.values():
        items.sort(key=lambda p: p["created_at"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_with_later = 0
    part = out.with_name(out.name + ".part")
    with part.open("w") as fh:
        for p in problems:
            items = by_repo[p["repo"]]
            later = [q for q in items if q["created_at"] > p["created_at"]]
            preds: list[str] = []
            if later:
                n_with_later += 1
                tool = JumpTool(store.snapshot(p["id"]))
                other = JumpTool(store.snapshot(later[0]["id"]))
                for path, qual in closure(tool, p["entry_file"], p["entry_function"]):
                    if tool.function_source(path, qual) != other.function_source(path, qual):
                        preds.append(f"{path}::{qual}")
                        if len(preds) >= args.max_preds:
                            break
            fh.write(json.dumps({"id": p["id"], "predictions": preds}) + "\n")
    part.replace(out)
    print(json.dumps({"problems": len(problems), "with_later_snapshot": n_with_later}))


if __name__ == "__main__":
    main()
