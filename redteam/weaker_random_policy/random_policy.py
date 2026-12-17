#!/usr/bin/env python3
"""Weaker variant: no LLM at all. Same one-tool jump loop and same
visit-everything final answer as the reference, but the symbol to jump to is
chosen uniformly at random from the current code's candidates."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from method.jump import PythonJumpTool
from method.reponavigator import candidate_symbols, first_function_name, function_code, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/repo_nav_synth/manifest_eval_public.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-turns", type=int, default=4)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    root = Path.cwd()
    with open(args.output, "w", encoding="utf-8") as out:
        for sample in load_manifest(Path(args.manifest)):
            repo = root / sample["repo_dir"]
            tool = PythonJumpTool(repo)
            cur_file = sample["entry_file"]
            cur_code = function_code(repo, cur_file, sample["entry_function"])
            visited, symbols = set(), []
            for _ in range(args.max_turns):
                cands = [c for c in candidate_symbols(cur_code) if c not in symbols]
                if not cands:
                    break
                sym = rng.choice(cands)
                symbols.append(sym)
                res = tool.jump(cur_file, sym)
                if not (res.ok and res.definition_file and res.code):
                    continue
                cur_file, cur_code = res.definition_file, res.code
                visited.add((cur_file, first_function_name(cur_code, sym)))
            if not visited:
                visited.add((sample["entry_file"], sample["entry_function"]))
            out.write(json.dumps({"id": sample["id"], "predictions": [f"{p}::{f}" for p, f in sorted(visited)],
                                  "tool_count": 1, "symbols": symbols}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
