"""Parsing helpers for file/function localization outputs."""

from __future__ import annotations

import re
from pathlib import Path

BOXED_RE = re.compile(r"\\boxed\{(.*?)\}", re.DOTALL)
Location = tuple[str, str]


def parse_locations(text: str) -> set[Location]:
    """Parse comma/newline separated ``path.py::function`` locations.

    If the response contains boxed answers, only the last boxed span is used,
    matching the repository-localization evaluation protocol.
    """

    matches = BOXED_RE.findall(text)
    payload = matches[-1] if matches else text
    locations: set[Location] = set()
    for item in re.split(r"[,\n]", payload):
        entry = item.strip()
        if "::" not in entry:
            continue
        file_path, function = entry.split("::", 1)
        file_path = _normalize_path(file_path)
        function = function.strip()
        if file_path and function:
            locations.add((file_path, function))
    return locations


def normalize_locations(locations: set[Location] | list[Location]) -> set[Location]:
    return {(_normalize_path(file_path), function.strip()) for file_path, function in locations}


def files_from_locations(locations: set[Location]) -> set[str]:
    return {file_path for file_path, _ in locations}


def _normalize_path(path: str) -> str:
    return Path(path.strip()).as_posix().lstrip("./")
