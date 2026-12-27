"""Transient project layout evidence for a single checked, user-assisted repair.

The caller supplies its trusted root binding and both ordered edit paths. Only
the edited names can supply literal template text. Neither an execution record
nor permission to edit is inferred from neighbouring directory entries.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from . import universal_outcomes as outcomes
from . import universal_workflow as workflow

_LIMIT = 256  # per distinct parent, including skipped hidden entries
_MIN_TRAIN = 2
_SLOT = "{0}"
_Identity = tuple[int, int]
_Roles = tuple[str, str]
_Meta = tuple[int, int, int]  # device, inode, latest inode/mtime change in ns


@dataclass(frozen=True)
class Precedent:
    roles: _Roles
    count: int  # Includes one reserved structural witness. Never count as sessions.
    digest: str


def _identity(info: os.stat_result) -> _Identity:
    return info.st_dev, info.st_ino


def _scan(root: Path, pin: _Identity, parents: set[Path]) -> tuple[dict[str, _Meta], list[_Identity]]:
    """Open every component relative to a held parent, then recheck the chain before returning."""
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    files: dict[str, _Meta] = {}
    bindings: list[_Identity] = []
    chain: list[tuple[int, str, os.stat_result]] = []
    with ExitStack() as stack:
        def child(fd: int, name: str) -> int:
            opened = os.open(name, flags, dir_fd=fd)
            stack.callback(os.close, opened)
            chain.append((fd, name, os.fstat(opened)))
            return opened

        anchor = os.open("/", flags)
        stack.callback(os.close, anchor)
        for name in root.parts[1:]:
            anchor = child(anchor, name)
        if _identity(os.fstat(anchor)) != pin:
            raise ValueError
        for parent in sorted(parents):
            fd = anchor
            for name in parent.parts:
                fd = child(fd, name)
                if os.fstat(fd).st_dev != pin[0]:
                    raise ValueError
            info = os.fstat(fd)
            bindings.append(_identity(info))
            seen: set[str] = set()
            with os.scandir(fd) as entries:
                for index, entry in enumerate(entries):
                    if index >= _LIMIT:
                        raise ValueError
                    if entry.name.startswith("."):
                        continue
                    path = str(parent / entry.name)
                    if entry.name.casefold() in seen or not workflow._safe(path):
                        raise ValueError
                    seen.add(entry.name.casefold())
                    meta = os.stat(entry.name, dir_fd=fd, follow_symlinks=False)
                    if meta.st_dev != pin[0] or stat.S_ISLNK(meta.st_mode):
                        raise ValueError
                    if stat.S_ISDIR(meta.st_mode):
                        continue
                    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
                        raise ValueError
                    files[path] = (*_identity(meta), max(meta.st_mtime_ns, meta.st_ctime_ns))
            if info.st_ctime_ns != os.fstat(fd).st_ctime_ns:
                raise ValueError
        for fd, name, expected in chain:
            now = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if _identity(now) != _identity(expected) or not stat.S_ISDIR(now.st_mode):
                raise ValueError
    return files, bindings


def _slots(path: str) -> dict[str, str]:
    """Only whole token spans, and only bindings reversible without a lookup."""
    file = Path(path)
    parts = workflow._tokens(file.name)
    if len(parts) > 24:
        return {}
    result = {}
    for i in range(len(parts)):
        for j in range(i + 1, len(parts) + 1):
            value = "".join(parts[i:j])
            if not workflow._COMPONENT.fullmatch(value) or not parts[j - 1].isalnum():
                continue
            role = str(file.with_name("".join(parts[:i]) + _SLOT + "".join(parts[j:])))
            if len(role) <= 180 and value not in result:
                result[value] = role
            else:
                result[value] = ""  # A repeated span is ambiguous.
    return result


def _sides(roles: _Roles, files: dict[str, _Meta]) -> tuple[set[str], set[str]]:
    def slots(role: str) -> set[str]:
        return {binding["0"] for p in files if (binding := workflow._bind(role, p))}

    return slots(roles[0]), slots(roles[1])


def corroborate(project_root: Path, paths: _Roles, *, root_identity: _Identity,
                first_at: float, project: str) -> Precedent | None:
    """Check a local snapshot. No walk, external reads, content inspection or storage.

    Require both original files and a primary whose inode already existed by
    the first observation. Older pairs must predate that file's last change.
    Recompute before use and reject stale digests. This is no guarantee of
    historical creation order or protection against changes after the check.
    """
    if (os.name != "posix" or os.scandir not in os.supports_fd or not hasattr(os, "O_NOFOLLOW")
            or not isinstance(project_root, Path) or project_root.anchor != "/" or ".." in project_root.parts
            or not 2 <= len(project_root.parts) <= 64 or not project.strip() or len(project) > 512
            or not math.isfinite(first_at) or first_at <= 0 or len(paths) != 2 or paths[0] == paths[1]
            or not all(workflow._safe(p) for p in paths)):
        return None
    parents = {Path(p).parent for p in paths}
    try:
        files, bindings = _scan(project_root, root_identity, parents)
        cutoff = files[paths[0]][2]
        if not 0 < cutoff <= first_at * 1e9 or files[paths[1]][2] <= cutoff:
            return None
        older = {p: m for p, m in files.items() if 0 < m[2] < cutoff}
        a, b = map(_slots, paths)
        found = None
        for shared in sorted(a.keys() & b.keys()):
            roles = a[shared], b[shared]
            if not all(roles) or roles[0] == roles[1] or any(outcomes._secret(r) for r in roles):
                continue
            # Identify competing roles using only the first two complete
            # matches. A third witness must never break a tie.
            left, right = _sides(roles, older)
            if len(left & right) < _MIN_TRAIN:
                continue
            if found is not None or left != right:
                return None
            found = roles, left
        if found is None:
            return None
        roles, slots = found
        left, right = _sides(roles, files)
        if (left != right or len(slots) <= _MIN_TRAIN
                or len({r.replace(_SLOT, s) for r in roles for s in left}) != 2 * len(left)):
            return None
        witnesses = sorted((max(older[r.replace(_SLOT, k)][2] for r in roles), k) for k in slots)
        train, reserved = witnesses[:-1], witnesses[-1]
        if len(train) < _MIN_TRAIN or not all(
                workflow._bind(r, r.replace(_SLOT, reserved[1])) == {"0": reserved[1]} for r in roles):
            return None
        evidence = [(p, files[p]) for p in sorted(r.replace(_SLOT, k) for r in roles for k in slots)]
        binding = [project, root_identity, bindings, roles, [files[p] for p in paths], evidence]
        digest = hashlib.sha256(json.dumps(binding).encode()).hexdigest()
        if _scan(project_root, root_identity, parents) != (files, bindings):
            return None
        return Precedent(roles, len(witnesses), digest)
    except (OSError, KeyError, ValueError, OverflowError, NotImplementedError):
        return None
