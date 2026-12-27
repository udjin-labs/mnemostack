"""Project-local, structural proposals over checked edits. No patch or command is rendered.

Each call sees one enrolled project's existing episodes. A proposal is *not* approval:
the caller must rule out instructions (including indirect ones) and non-validating
commands from screened intent and check identities before counting any example.
Keep the resulting scope in the existing project, verification and trial stores.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import universal_outcomes as outcomes

_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
_SLOT = re.compile(r"\{([0-7])\}")
_LIMIT = 8
_TRAIN = 3


@dataclass(frozen=True)
class _Example:
    episode: str
    session: str
    paths: tuple[str, ...]
    checks: tuple[str, ...]
    failed: bool
    task: str
    grouped: bool
    # Per check name: (paths named as exact operands, every run named only changed paths, weakest success).
    bound: tuple[tuple[str, tuple[str, ...], bool, str], ...] = ()

    @property
    def operation(self) -> str:
        return _operation(self.checks, self.grouped)


def _operation(checks: Sequence[str], grouped: bool) -> str:
    names = ("group\0" if grouped else "") + "\n".join(checks)
    return "workflow /" + hashlib.sha256(names.encode()).hexdigest()[:20]


def _anchor(task: str, paths: Sequence[str]) -> str | None:
    named = [path for path in paths if re.search(
        r"(?<![\w./-])(?:\./)?" + re.escape(path) + r"(?![\w/-]|\.[\w.-])", task)]
    return named[0] if len(named) == 1 else None


def _group_paths(record: outcomes.ActionRecord) -> tuple[str, ...]:
    """One complete Codex FileChange. The path cap loses overflow information.
    Reject the boundary itself and require the whole structured summary of each
    change. A move can name a destination absent from paths; refuse it too.
    Return paths in the recorded order without inferring an anchor."""
    if not 2 <= len(record.paths) < 8 or len(record.text) >= outcomes._MAX_TEXT:
        return ()
    parts = record.text.split("; ")
    if len(parts) != len(record.paths):
        return ()
    for path, part in zip(record.paths, parts, strict=True):
        if not _safe(path) or not re.fullmatch(
                re.escape(path) + r" \((?:add|update), \+\d+ -\d+(?:, hunks at new line [0-9,]+)?\)", part):
            return ()
    return record.paths


def _group(record: outcomes.ActionRecord, task: str) -> tuple[str, ...]:
    """Only a unique task operand anchors a learning example. Companion order is for alignment."""
    paths = _group_paths(record)
    anchor = _anchor(task, paths)
    return (anchor, *sorted(p for p in paths if p != anchor)) if anchor else ()


def _safe(path: str) -> bool:
    return (0 < len(path) <= 180 and all(_COMPONENT.fullmatch(p) for p in path.split("/"))
            and not outcomes._secret(path))


def _example(row: dict[str, Any]) -> _Example | None:
    if (row.get("turn_status") != "complete" or not outcomes._task_complete(row)
            or not 0 < len(row["records"]) < outcomes._MAX_RECORDS):
        return None
    records = outcomes._row_records(row)
    edits = [(i, r) for i, r in enumerate(records) if r.kind == "edit"]
    if not edits or any(r.status != "completed" or r.failed for _, r in edits):
        return None
    grouped = any(len(r.paths) != 1 for _, r in edits)
    if grouped:
        if len(edits) != 1:
            return None
        paths = _group(edits[0][1], row["task"])
    else:
        paths = tuple(r.paths[0] for _, r in edits)
    return _checked(row, records, paths, edits[-1][0], grouped)


def _checked(row: dict[str, Any], records: Sequence[outcomes.ActionRecord], paths: tuple[str, ...],
             last_edit: int, grouped: bool) -> _Example | None:
    if not 1 <= len(paths) <= _LIMIT or len(set(paths)) != len(paths) or not all(map(_safe, paths)):
        return None
    # Use existing check evidence, then strengthen relevance: require a distinct command
    # after the final edit, with exact operands covering every edited file. A basename,
    # success of the edit itself, or a check of just one of several changes is insufficient.
    covered: set[str] = set()
    checks: set[str] = set()
    bound: dict[str, tuple[set[str], bool, str]] = {}
    failed = False
    for signal in row["signals"]:
        if signal["kind"] not in {"verified_change", "check_failed_after_edit"}:
            continue
        j = signal["at"][1]
        if j <= last_edit:
            continue
        r = records[j]
        if (r.kind != "command" or r.inspection or r.stdin or r.compound or r.usage or not r.operation
                or len(r.text) >= outcomes._MAX_TEXT):
            continue
        if grouped and "[truncated]" in r.text:
            return None
        args = outcomes._arguments(r)
        if not args:
            continue
        name = args[0].rsplit("/", 1)[-1]
        if not outcomes._WORD.fullmatch(name) or outcomes._secret(name):
            continue
        targets = set(paths).intersection(a.removeprefix("./") for a in args[1:])
        if not targets:
            continue
        if signal["kind"] == "check_failed_after_edit" and r.failed:
            failed = True
        elif signal["kind"] != "verified_change" or not (r.observed_success or r.attested_success):
            return None
        checks.add(name)
        covered.update(targets)
        # Exact: every positional operand and no option is a changed path of this turn. A path
        # mentioned among other operands, or success alone, is kept apart as weaker evidence.
        exact = all(a.removeprefix("./") in paths for a in args[1:])
        result = "failed" if r.failed else "exit_0" if r.observed_success else "attested"
        seen, was_exact, was = bound.get(name, (set(), True, result))
        bound[name] = (seen | targets, was_exact and exact, result if "exit_0" == was else was)
    if (not checks or len(checks) > _LIMIT or covered != set(paths)
            or (not failed and any(r.failed for r in records))):
        return None
    return _Example(row["episode"], row["session_id"], paths, tuple(sorted(checks)), failed, row["task"], grouped,
                    tuple((n, tuple(sorted(s)), e, v) for n, (s, e, v) in sorted(bound.items())))


def _tokens(segment: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", segment)


def _common(values: list[list[str]]) -> int:
    for i, column in enumerate(zip(*values, strict=False)):
        if len(set(column)) > 1:
            return i
    return min(map(len, values))


def _infer(examples: Sequence[_Example]) -> list[str] | None:
    """One varying span per path component, linked across roles by its observed values.
    Split at token boundaries only. All roles must use the same variables; otherwise
    filenames cannot be reconstructed from the first change without guessing."""
    slots: list[tuple[str, ...]] = []
    roles = []
    for column in zip(*(x.paths for x in examples), strict=False):
        parts = [path.split("/") for path in column]
        if len({len(p) for p in parts}) != 1:
            return None
        template = []
        for segments in zip(*parts, strict=True):
            if len(set(segments)) == 1:
                template.append(segments[0])
                continue
            tokens = list(map(_tokens, segments))
            start = _common(tokens)
            end = _common([t[start:][::-1] for t in tokens])
            values = tuple("".join(t[start:len(t) - end]) for t in tokens)
            if len(set(values)) < 2 or not all(_COMPONENT.fullmatch(v) for v in values):
                return None
            if values not in slots:
                if len(slots) >= _LIMIT:
                    return None
                slots.append(values)
            sample = tokens[0]
            template.append("".join(sample[:start]) + f"{{{slots.index(values)}}}"
                            + "".join(sample[len(sample) - end:]))
        role = "/".join(template)
        if len(role) > 180 or outcomes._secret(role):
            return None
        roles.append(role)
    if (not slots or len(set(roles)) != len(roles)
            or any(set(map(int, _SLOT.findall(role))) != set(range(len(slots))) for role in roles)):
        return None
    return roles


def _bind(role: str, path: str) -> dict[str, str] | None:
    parts = role.split("/")
    if len(parts) != len(path.split("/")):
        return None
    found: dict[str, str] = {}
    for part, value in zip(parts, path.split("/"), strict=True):
        tokens = _SLOT.split(part)
        if len(tokens) == 1 and part == value:
            continue
        if len(tokens) != 3:
            return None
        left, key, right = tokens
        middle = value[len(left):len(value) - len(right)]
        if (not _COMPONENT.fullmatch(middle) or value != left + middle + right
                or found.setdefault(key, middle) != middle):
            return None
    return found or None


def _label(roles: Sequence[str], x: _Example, operation: str | None) -> str:
    grouped = x.grouped
    if operation is not None and x.operation != operation:
        # An independently checked change to just the named anchor can contradict
        # a group. It can never support one or imply an order within one.
        if (len(x.paths) != 1 or operation != _operation(x.checks, True)
                or _anchor(x.task, x.paths) != x.paths[0]):
            return "unknown"
        grouped = True
    if not 2 <= len(roles) <= _LIMIT or not all(isinstance(r, str) and 0 < len(r) <= 180 for r in roles):
        return "unknown"
    binding = _bind(roles[0], x.paths[0])
    if not binding or any(set(_SLOT.findall(r)) != binding.keys() for r in roles):
        return "unknown"
    expected = tuple(_SLOT.sub(lambda m: binding[m[1]], r) for r in roles)
    if len(set(expected)) != len(expected) or not all(map(_safe, expected)):
        return "unknown"
    if any(p.casefold() in x.task.casefold() for p in expected[1:]):
        return "unknown"  # Explicit companion request. Indirect prescription needs the caller's intent check.
    if grouped and _anchor(x.task, expected) != expected[0]:
        return "unknown"
    if (set(x.paths) == set(expected) if grouped else x.paths == expected):
        return "failed" if x.failed else "support"
    return "omitted" if not x.failed and set(x.paths) < set(expected) else "unknown"


def observed_group(roles: Sequence[str], checks: Sequence[str], row: dict[str, Any]) -> str:
    """Report-only co-occurrence. Never supply a missing task anchor to the learner."""
    if (row.get("turn_status") != "complete" or not outcomes._task_complete(row)
            or not 0 < len(row["records"]) < outcomes._MAX_RECORDS):
        return "unknown"
    records = outcomes._row_records(row)
    edits = [(i, r) for i, r in enumerate(records) if r.kind == "edit"]
    if len(edits) != 1:
        return "unknown"
    at, edit = edits[0]
    paths = _group_paths(edit)
    if edit.status != "completed" or edit.failed or not paths or len(roles) != len(paths):
        return "unknown"
    # Each role must resolve uniquely to a different file with the same slot values.
    matches = [[(p, b) for p in paths if (b := _bind(role, p))] for role in roles]
    if any(len(group) != 1 for group in matches):
        return "unknown"
    if ({group[0][0] for group in matches} != set(paths)
            or any(group[0][1] != matches[0][0][1] for group in matches)):
        return "unknown"
    x = _checked(row, records, paths, at, True)
    if not x or x.checks != tuple(checks):
        return "unknown"
    return "group_failed" if x.failed else "group_passed"


def _validation(roles: Sequence[str], x: _Example) -> list[dict[str, Any]] | None:
    """Bind each recorded check of one supporting example to the role positions it named exactly.
    No command text or argument value leaves this function. Abstain on any unbound path."""
    binding = _bind(roles[0], x.paths[0])
    if not binding or not x.bound:
        return None
    expected = [_SLOT.sub(lambda m: binding[m[1]], r) for r in roles]
    if set(expected) != set(x.paths) or any(not set(s) <= set(expected) for _, s, _, _ in x.bound):
        return None
    return [dict(check=n, roles=sorted(expected.index(p) for p in s),
                 operands="only_changed" if e else "also_other", result=v) for n, s, e, v in x.bound]


def row_evidence(roles: Sequence[str], row: dict[str, Any], operation: str | None = None) -> str:
    """Structural evidence only; the caller separately gates autonomy and guidance."""
    x = _example(row)
    return _label(roles, x, operation) if x else "unknown"


def _cohorts(x: _Example) -> tuple[tuple[str, ...], ...]:
    """Fixed-cost views, from specific to broad. Project layout can vary too."""
    parents, endings, depths = [], [], []
    for path in x.paths:
        parent, _, name = path.rpartition("/")
        parents.append(parent)
        endings.append(name[name.index("."):] if "." in name else "")
        depths.append(str(path.count("/")))
    return (("layout", *parents, *endings), ("type", *depths, *endings), ("depth", *depths))


def candidates(rows: Sequence[dict[str, Any]], excluded: set[str]) -> list[dict[str, Any]]:
    """Find independent training windows; later examples never determine a template.
    Exclude assisted episodes from support, never from adverse evidence. Never pool projects."""
    examples = [x for row in sorted(rows[-outcomes._MAX_EPISODES:], key=lambda r: r["at"])
                if (x := _example(row)) is not None]
    windows: dict[tuple[str, ...], list[_Example]] = {}
    found: dict[str, dict[str, Any]] = {}
    for i, x in enumerate(examples):
        if len(x.paths) < 2 or x.episode in excluded or x.failed:
            continue
        operation = x.operation
        for shape in _cohorts(x):
            # An unrelated early turn must not permanently poison the first three.
            # Retain only the latest independent prefix in each view, no subset search.
            window = windows.setdefault((operation, *shape), [])
            if any(x.session == y.session or set(x.paths).intersection(y.paths) for y in window):
                continue
            window.append(x)
            if len(window) < _TRAIN:
                continue
            train = window[:]
            window.pop(0)
            roles = _infer(train)
            if not roles:
                continue
            key = outcomes._candidate_key("workflow", operation, tuple(roles))
            if key in found or not all(_label(roles, y, operation) == "support" for y in train):
                continue
            # Recheck *all* contrary evidence, even outside this cohort/window.
            contrary = [y.episode for y in examples if _label(roles, y, operation) in ("failed", "omitted")]
            sessions = {y.session for y in train}
            paths = {p for y in train for p in y.paths}
            later = []
            for y in examples[i + 1:]:
                if (y.episode in excluded or y.session in sessions or paths.intersection(y.paths)
                        or _label(roles, y, operation) != "support"):
                    continue
                sessions.add(y.session)
                paths.update(y.paths)
                later.append(y.episode)
            bound = {y.episode: _validation(roles, y) for y in train}
            found[key] = dict(candidate_id=key, operation=operation, roles=roles, checks=list(x.checks),
                              episodes=[y.episode for y in train], sessions=[y.session for y in train],
                              held_out=later[0] if later else "", later=later, contrary=contrary,
                              **({} if None in bound.values() else dict(validation=bound)))
    return list(found.values())
