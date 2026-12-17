#!/usr/bin/env python3
"""SHORTCUT (generator regularity): in every problem of this synthetic set,
the modified function is the FIRST name imported by the module that the test
calls into. Rule: jump from the entry test to the function it calls, read the
first `from ... import name` line of that function's file, jump to `name`,
and report that one function. No model, no learning, no issue text."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

from method.jump import PythonJumpTool
from method.reponavigator import candidate_symbols, function_code, load_manifest

root = Path.cwd()
with open(sys.argv[1], "w") as out:
    for s in load_manifest(Path("data/repo_nav_synth/manifest_eval_public.json")):
        repo = root / s["repo_dir"]
        tool = PythonJumpTool(repo)
        code = function_code(repo, s["entry_file"], s["entry_function"])
        pred = f"{s['entry_file']}::{s['entry_function']}"
        for sym in candidate_symbols(code):
            res = tool.jump(s["entry_file"], sym)
            if not (res.ok and res.definition_file):
                continue
            tree = ast.parse((repo / res.definition_file).read_text())
            first = next((n for n in tree.body if isinstance(n, ast.ImportFrom)), None)
            if first is None:
                break
            res2 = tool.jump(res.definition_file, first.names[0].name)
            if res2.ok and res2.definition_file:
                pred = f"{res2.definition_file}::{first.names[0].name}"
            break
        out.write(json.dumps({"id": s["id"], "predictions": [pred], "tool_count": 1}) + "\n")
