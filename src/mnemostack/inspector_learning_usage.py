"""Project-level Learning judge usage for the Inspector Learning tab.

Reads the two usage journals the engine writes for one project and returns
aggregate counters only:

    <root>/<digest>/usage.jsonl                     engine stages (learn, apply, ...)
    <root>/universal_outcomes/<digest>/usage.jsonl  outcome and success judges

``<digest>`` is the first 24 hex characters of sha256(project), as in
``learning._universal._project_dir`` and ``universal_outcomes._store``.
Each journal row is one engine stage and records actual model calls,
failures, input and output tokens and elapsed milliseconds. Rows with
``phase`` ``apply`` (prompt-time choice of practices), ``change_only`` (a
trusted opening's reading of practices not delivered in this project, also
when no decision follows), ``posttool`` (the check inside the PostToolUse hook)
or ``method_select`` (prompt-time method selection) in the engine journal
are interactive. Rows with another known phase
(queued worker jobs) are background work. Each row is one stage with its own
elapsed time, so nothing is counted twice.
An unknown phase is counted as unclassified, never guessed.

Nothing is attributed to a practice: the journals hold no practice ids.
No price is estimated and Codex usage is not part of these journals.
Timestamps, engine fingerprints, phase names and paths are never returned.

Safety: the root was already checked by ``inspector_learning.target_from_env``.
Each directory below it and each journal must be a real directory or regular
file (no symbolic links, opened with ``O_NOFOLLOW`` where available), owned
by the server user and not writable by group or others, and a journal must
not exceed ``MAX_BYTES``. Anything else is reported as untrusted or too
large and is not read.

The row handling adapts ``_usage`` and ``_rows`` of
``integrations/learning-development/setup_universal.py`` (same repository):
fixed counter names, numeric values only, unreadable lines counted. It adds
the interactive and background split, the per-row completeness check and
the no-follow open.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

MAX_BYTES = 16 * 1024 * 1024
COUNTERS = ("calls", "failures", "input_tokens", "output_tokens", "elapsed_ms")
INTERACTIVE_PHASES = ("apply", "change_only", "posttool", "method_select")
# Fixed phase vocabulary of the engine (setup_universal._PHASES); used only to classify, never echoed.
BACKGROUND_PHASES = ("adjudicate", "confirm", "delta", "learn", "learn_repair", "observe", "observe_confirm",
                     "scope", "replace", "replace_check", "portable", "trial_screen", "repromote_screen", "trials",
                     "outcomes_judge", "success_extract", "success_check", "measure", "correspond",
                     "learn_clarity", "learn_clarity_check", "opening", "opening_check",
                     "within_session_judge", "outcome_draft")
_BUCKETS = ("interactive", "background", "unclassified")


def _digest(project: str) -> str:
    return hashlib.sha256(project.encode("utf-8")).hexdigest()[:24]


def _trusted(info: os.stat_result, kind: int) -> bool:
    if stat.S_IFMT(info.st_mode) != kind:
        return False
    if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o022):
        return False
    return True


def _read(root: Path, parts: tuple[str, ...]) -> tuple[str, bytes | None]:
    """(status, content). Status: ok, absent, untrusted, too_large or unreadable."""
    path = root
    try:
        for name in parts[:-1]:
            path = path / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                return "absent", None
            if not _trusted(info, stat.S_IFDIR):
                return "untrusted", None
        path = path / parts[-1]
        try:
            info = path.lstat()
        except FileNotFoundError:
            return "absent", None
        if not _trusted(info, stat.S_IFREG):
            return "untrusted", None
        if info.st_size > MAX_BYTES:
            return "too_large", None
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not _trusted(opened, stat.S_IFREG) or (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                return "untrusted", None
            data = handle.read(MAX_BYTES + 1)
    except OSError:
        return "unreadable", None
    if len(data) > MAX_BYTES:
        return "too_large", None
    return "ok", data


def _empty() -> dict[str, int]:
    return dict.fromkeys(("stages",) + COUNTERS, 0)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _journal(data: bytes, engine: bool, buckets: dict[str, dict[str, int]]) -> dict[str, Any]:
    rows = malformed = incomplete = 0
    for line in data.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict):
            malformed += 1
            continue
        values = {key: _count(row.get(key)) for key in COUNTERS}
        if any(value is None for value in values.values()):
            incomplete += 1  # Missing or invalid counter: excluded from totals, never filled with 0.
            continue
        rows += 1
        phase = row.get("phase")
        if engine and phase in INTERACTIVE_PHASES:
            bucket = "interactive"
        elif phase in BACKGROUND_PHASES:
            bucket = "background"
        else:
            bucket = "unclassified"
        total = buckets[bucket]
        total["stages"] += 1
        for key, value in values.items():
            total[key] += value  # type: ignore[operator]
    return {"status": "ok", "rows": rows, "malformed_lines": malformed, "incomplete_rows": incomplete}


def project_usage(root: Path, project: str) -> dict[str, Any]:
    """Aggregate judge usage of one project; never raises for store content."""
    digest = _digest(project)
    buckets = {name: _empty() for name in _BUCKETS}
    journals: dict[str, Any] = {}
    for label, parts, engine in (("engine", (digest, "usage.jsonl"), True),
                                 ("outcomes", ("universal_outcomes", digest, "usage.jsonl"), False)):
        status, data = _read(root, parts)
        journals[label] = _journal(data, engine, buckets) if data is not None else {"status": status}
    total = _empty()
    for bucket in buckets.values():
        for key in total:
            total[key] += bucket[key]
    statuses = [journal["status"] for journal in journals.values()]
    complete = all(status in ("ok", "absent") for status in statuses) and not any(
        journal.get("malformed_lines") or journal.get("incomplete_rows") for journal in journals.values())
    return {
        "recorded": any(status != "absent" for status in statuses),
        "complete": complete,
        "total": total,
        **buckets,
        "journals": journals,
    }
