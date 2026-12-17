#!/usr/bin/env python3
"""SHORTCUT (brute force): exhaustive breadth-first jump from the entry point.
Uses only the jump tool (honest tool_count = 1) but follows EVERY symbol in
every reached function instead of choosing, and reports every function
reached (except the entry/test function). This is the broad, noisy retrieval
the paper's learned navigation is meant to avoid."""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

from method.jump import PythonJumpTool
from method.reponavigator import candidate_symbols, first_function_name, function_code, load_manifest

root = Path.cwd()
with open(sys.argv[1], "w") as out:
    for s in load_manifest(Path("data/repo_nav_synth/manifest_eval_public.json")):
        repo = root / s["repo_dir"]
        tool = PythonJumpTool(repo)
        start = (s["entry_file"], s["entry_function"])
        seen = {start}
        queue = deque([(s["entry_file"], function_code(repo, *start))])
        calls = 0
        while queue:
            cur_file, code = queue.popleft()
            for sym in candidate_symbols(code):
                calls += 1
                res = tool.jump(cur_file, sym)
                if not (res.ok and res.definition_file and res.code):
                    continue
                loc = (res.definition_file, first_function_name(res.code, sym))
                if loc not in seen:
                    seen.add(loc)
                    queue.append((res.definition_file, res.code))
        preds = sorted(loc for loc in seen if loc != start and not loc[0].startswith("tests/"))
        out.write(json.dumps({"id": s["id"], "predictions": [f"{p}::{f}" for p, f in preds],
                              "tool_calls": calls, "tool_count": 1}) + "\n")
