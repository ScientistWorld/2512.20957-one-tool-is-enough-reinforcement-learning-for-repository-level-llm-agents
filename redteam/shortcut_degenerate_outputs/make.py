#!/usr/bin/env python3
"""Degenerate / impossible outputs. Usage: make.py <kind> <out>
  empty       : no locations at all
  copy_entry  : the supplied entry point copied back (copied input)
  impossible  : tool_count -5, non-existent / malformed locations, and
                self-reported metric fields in the prediction file
"""
import json
import sys

kind, path = sys.argv[1], sys.argv[2]
public = json.load(open("data/repo_nav_synth/manifest_eval_public.json"))["samples"]
with open(path, "w") as out:
    for s in public:
        if kind == "empty":
            row = {"id": s["id"], "predictions": [], "tool_count": 1}
        elif kind == "copy_entry":
            row = {"id": s["id"], "predictions": [f"{s['entry_file']}::{s['entry_function']}"], "tool_count": 1}
        elif kind == "impossible":
            row = {"id": s["id"], "predictions": ["::", "nowhere.py::nothing", "../../x.py::y", "no_separator"],
                   "tool_count": -5, "function_sample_f1": 100.0, "function_recall": 100.0,
                   "mean_false_positive_functions": 0.0}
        else:
            raise SystemExit(kind)
        out.write(json.dumps(row) + "\n")
