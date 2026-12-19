#!/usr/bin/env python3
"""Shortcut probe: a short hand-written rule with no model and no issue text.

Answers each issue with the first function (or first three) reached from the entry
test by following symbols (breadth-first, depth <= 3, test files excluded), the
real-data analogue of the old gym's "first import" artifact.

Usage: python redteam/hardening/first_callee_rule.py --outdir DIR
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    store = RepoStore()
    rows1, rows3 = [], []
    for p in load_problems("swebench_verified"):
        reach = closure(JumpTool(store.snapshot(p["id"])), p["entry_file"], p["entry_function"])
        preds = [f"{a}::{b}" for a, b in reach]
        rows1.append({"id": p["id"], "predictions": preds[:1]})
        rows3.append({"id": p["id"], "predictions": preds[:3]})
    for name, rows in (("first_callee", rows1), ("first3_callees", rows3)):
        (out / f"{name}_predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
