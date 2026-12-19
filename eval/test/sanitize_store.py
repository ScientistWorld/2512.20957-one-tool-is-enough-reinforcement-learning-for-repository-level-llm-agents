#!/usr/bin/env python3
"""Remove the future from the SWE-bench Verified snapshots (run once, after the store is built).

Every Verified issue is answered by a gold patch merged after its base commit.
A snapshot of the same repository taken for a *later* issue already contains
that fix, so diffing an issue's snapshot against a later one points at the
answer. This step reverts, in every snapshot, the gold patches of all earlier
issues of the same repository (hunk by hunk, latest first, wherever the fixed
text is still present), never touching the functions that the snapshot's own
gold patch edits. Afterwards the blobs no snapshot references are deleted and
the database is compacted, so no fixed version survives anywhere in the store.

The gold patches are fetched from the public dataset into memory only. This
lives in eval/test/ because it handles the test answers.

Usage: python -m eval.test.sanitize_store [--store PATH] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.repo_env.patches import apply_file_patch, function_spans, parse_patch, touched_functions  # noqa: E402
from data.repo_env.store import git_blob_sha  # noqa: E402
from eval.test.build_labels import fetch_patches  # noqa: E402

INSTANCES = ROOT / "data" / "downloads" / "swebench_verified" / "instances.jsonl"
DEFAULT_STORE = ROOT / "data" / "downloads" / "repo_store.sqlite"
MARKER = "sanitized_v1"


def _function_sources(text: str, quals: set[str]) -> dict[str, str] | None:
    lines = text.split("\n")
    spans = function_spans(text)
    if not spans and text.strip():
        return None  # does not parse
    out = {}
    for start, end, qual in spans:
        if qual in quals and qual not in out:
            out[qual] = "\n".join(lines[start - 1 : end])
    return out


def _revert_hunk(text: str, hunk) -> str | None:
    """Replace the hunk's post-fix block with its pre-fix block, if present."""
    post = [t for tag, t in hunk.lines if tag in " +"]
    pre = [t for tag, t in hunk.lines if tag in " -"]
    if not any(tag == "+" for tag, _ in hunk.lines) and not any(tag == "-" for tag, _ in hunk.lines):
        return None
    if not post or not any(s.strip() for s in post):
        return None
    block = "\n".join(post)
    hits = []
    off = text.find(block)
    while off != -1:
        end = off + len(block)
        if (off == 0 or text[off - 1] == "\n") and (end == len(text) or text[end] == "\n"):
            hits.append(off)
        off = text.find(block, off + 1)
    if not hits:
        return None
    expected = hunk.new_start
    best = min(hits, key=lambda o: abs(text.count("\n", 0, o) + 1 - expected))
    return text[:best] + "\n".join(pre) + text[best + len(block):]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(DEFAULT_STORE))
    ap.add_argument("--output", default=None, help="write a sanitized copy here (default: in place)")
    args = ap.parse_args()
    src = Path(args.store)
    dst = Path(args.output) if args.output else src
    if dst != src:
        tmp = dst.with_suffix(".part")
        shutil.copyfile(src, tmp)
    else:
        tmp = src
    conn = sqlite3.connect(str(tmp))
    conn.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
    if conn.execute("SELECT v FROM meta WHERE k=?", (MARKER,)).fetchone():
        print("store already sanitized")
        conn.close()
        if tmp != dst:
            tmp.rename(dst)
        return

    def read(sha: str) -> str:
        return zlib.decompress(conn.execute("SELECT z FROM blobs WHERE sha=?", (sha,)).fetchone()[0]).decode("utf-8", "replace")

    instances = [json.loads(line) for line in INSTANCES.open()]
    patches = fetch_patches()
    by_repo: dict[str, list[dict]] = {}
    for inst in instances:
        by_repo.setdefault(inst["repo"], []).append(inst)
    for items in by_repo.values():
        items.sort(key=lambda p: p["created_at"])
    parsed = {i["id"]: [fp for fp in parse_patch(patches[i["id"]])
                        if fp.old_path and fp.old_path == fp.new_path and fp.old_path.endswith(".py")]
              for i in instances}

    t0 = time.time()
    stats = {"snapshots_changed": 0, "files_changed": 0, "hunks_reverted": 0, "hunks_absent": 0, "hunks_protected": 0}
    for inst in instances:
        sid = inst["id"]
        earlier = [a for a in by_repo[inst["repo"]] if a["created_at"] < inst["created_at"]]
        if not earlier:
            continue
        tree = dict(conn.execute("SELECT path, sha FROM files WHERE snapshot=?", (sid,)).fetchall())
        # this snapshot's own gold functions stay exactly as they are
        protected: dict[str, dict[str, str]] = {}
        for fp in parsed[sid]:
            if fp.old_path in tree:
                old = read(tree[fp.old_path])
                try:
                    new = apply_file_patch(old, fp)
                except Exception:  # noqa: BLE001
                    new = None
                quals = touched_functions(fp, old, new)
                if quals:
                    protected[fp.old_path] = _function_sources(old, quals) or {}
        texts: dict[str, str] = {}
        for a in reversed(earlier):
            for fp in parsed[a["id"]]:
                path = fp.old_path
                if path not in tree:
                    continue
                text = texts.get(path) or read(tree[path])
                for hunk in reversed(fp.hunks):
                    new = _revert_hunk(text, hunk)
                    if new is None:
                        stats["hunks_absent"] += 1
                        continue
                    if path in protected:
                        now = _function_sources(new, set(protected[path]))
                        if now != protected[path]:
                            stats["hunks_protected"] += 1
                            continue
                    text = new
                    stats["hunks_reverted"] += 1
                texts[path] = text
        changed = False
        for path, text in texts.items():
            data = text.encode("utf-8")
            sha = git_blob_sha(data)
            if sha == tree[path]:
                continue
            conn.execute("INSERT OR IGNORE INTO blobs (sha, z) VALUES (?, ?)", (sha, zlib.compress(data, 6)))
            conn.execute("UPDATE files SET sha=? WHERE snapshot=? AND path=?", (sha, sid, path))
            stats["files_changed"] += 1
            changed = True
        stats["snapshots_changed"] += int(changed)
    conn.execute("DELETE FROM blobs WHERE sha NOT IN (SELECT DISTINCT sha FROM files)")
    conn.execute("INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)", (MARKER, json.dumps(stats)))
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    if tmp != dst:
        tmp.rename(dst)
    stats["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
