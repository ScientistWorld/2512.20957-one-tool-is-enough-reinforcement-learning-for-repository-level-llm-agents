"""Unified-diff parsing and application, plus line -> enclosing-function mapping.

Used by the data build scripts to (a) add the issue's test changes to a
snapshot so its entry test exists, (b) apply SWE-smith bug patches, and
(c) derive training-set gold locations for SWE-smith problems.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: list[tuple[str, str]] = field(default_factory=list)  # (tag, text) tag in ' -+'


@dataclass
class FilePatch:
    old_path: str | None
    new_path: str | None
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""


def _strip_prefix(path: str) -> str | None:
    path = path.strip().split("\t")[0]
    if path == "/dev/null":
        return None
    if path.startswith("a/") or path.startswith("b/"):
        return path[2:]
    return path


def parse_patch(text: str) -> list[FilePatch]:
    patches: list[FilePatch] = []
    current: FilePatch | None = None
    hunk: Hunk | None = None
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            current = None
            hunk = None
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            current = FilePatch(_strip_prefix(line[4:]), _strip_prefix(lines[i + 1][4:]))
            patches.append(current)
            hunk = None
            i += 2
            continue
        m = HUNK_RE.match(line)
        if m and current is not None:
            hunk = Hunk(
                int(m.group(1)),
                int(m.group(2)) if m.group(2) is not None else 1,
                int(m.group(3)),
                int(m.group(4)) if m.group(4) is not None else 1,
            )
            current.hunks.append(hunk)
            i += 1
            continue
        if hunk is not None and line[:1] in (" ", "-", "+"):
            hunk.lines.append((line[0], line[1:]))
        elif hunk is not None and line.startswith("\\"):
            pass  # "\ No newline at end of file"
        elif hunk is not None and line == "":
            # blank context line whose leading space was stripped
            old_seen = sum(1 for t, _ in hunk.lines if t in " -")
            new_seen = sum(1 for t, _ in hunk.lines if t in " +")
            if old_seen < hunk.old_len or new_seen < hunk.new_len:
                hunk.lines.append((" ", ""))
        i += 1
    return patches


class PatchError(Exception):
    pass


def apply_file_patch(original: str | None, fp: FilePatch) -> str | None:
    """Apply one file's hunks. Returns new content, or None if the file is deleted."""
    if fp.new_path is None:
        return None
    src = [] if original is None else original.split("\n")
    out: list[str] = []
    pos = 0  # index into src
    for hunk in fp.hunks:
        old_block = [t for tag, t in hunk.lines if tag in " -"]
        new_block = [t for tag, t in hunk.lines if tag in " +"]
        start = max(hunk.old_start - 1, 0) if hunk.old_len else hunk.old_start
        found = None
        if src[start : start + len(old_block)] == old_block:
            found = start
        else:
            for delta in range(1, 400):
                for cand in (start - delta, start + delta):
                    if cand >= pos and src[cand : cand + len(old_block)] == old_block:
                        found = cand
                        break
                if found is not None:
                    break
        if found is None:
            raise PatchError(f"hunk @@ -{hunk.old_start} does not apply to {fp.path}")
        out.extend(src[pos:found])
        out.extend(new_block)
        pos = found + len(old_block)
    out.extend(src[pos:])
    return "\n".join(out)


def changed_lines(fp: FilePatch) -> tuple[set[int], set[int]]:
    """Return (old-side changed line numbers, new-side changed line numbers), 1-based.

    Pure insertions are attributed to the old-side line just before the
    insertion point (and the new-side added lines themselves).
    """
    old_lines: set[int] = set()
    new_lines: set[int] = set()
    for hunk in fp.hunks:
        o = hunk.old_start
        n = hunk.new_start
        prev_old = o - 1
        for tag, _ in hunk.lines:
            if tag == " ":
                prev_old = o
                o += 1
                n += 1
            elif tag == "-":
                old_lines.add(o)
                prev_old = o
                o += 1
            else:
                new_lines.add(n)
                if prev_old >= 1:
                    old_lines.add(-prev_old)  # negative = insertion anchor
                n += 1
    return old_lines, new_lines


def function_spans(source: str) -> list[tuple[int, int, str]]:
    """(start, end, qualname) for every function/method, decorators included."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    spans: list[tuple[int, int, str]] = []

    def visit(node: ast.AST, prefix: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                qual = ".".join(prefix + [child.name])
                spans.append((start, child.end_lineno or child.lineno, qual))
                visit(child, prefix + [child.name])
            elif isinstance(child, ast.ClassDef):
                visit(child, prefix + [child.name])
            else:
                visit(child, prefix)

    visit(tree, [])
    return spans


def enclosing_function(spans: list[tuple[int, int, str]], line: int) -> str | None:
    best = None
    for start, end, qual in spans:
        if start <= line <= end:
            if best is None or (end - start) < (best[1] - best[0]):
                best = (start, end, qual)
    return best[2] if best else None


def touched_functions(
    fp: FilePatch, old_source: str | None, new_source: str | None
) -> set[str]:
    """Qualified names of existing functions whose body the patch touches.

    Old-side removals and insertion anchors are mapped on ``old_source``;
    new-side additions on ``new_source`` (only functions that also exist on
    the old side count, so brand-new functions are not locations to find).
    """
    old_lines, new_lines = changed_lines(fp)
    found: set[str] = set()
    old_spans = function_spans(old_source) if old_source else []
    old_names = {q for _, _, q in old_spans}
    for line in old_lines:
        if line > 0:
            q = enclosing_function(old_spans, line)
        else:
            # insertion anchor: the inserted text sits inside the function only
            # if the anchor line is inside it and is not that function's last line
            anchor = -line
            q = None
            for start, end, qual in old_spans:
                if start <= anchor < end:
                    if q is None:
                        q = qual
                    else:
                        cur = next(s for s in old_spans if s[2] == q)
                        if (end - start) < (cur[1] - cur[0]):
                            q = qual
        if q:
            found.add(q)
    if new_source:
        new_spans = function_spans(new_source)
        for line in new_lines:
            q = enclosing_function(new_spans, line)
            if q and q in old_names:
                found.add(q)
    return found
