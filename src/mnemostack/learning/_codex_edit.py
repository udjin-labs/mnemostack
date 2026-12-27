"""Bounded, identity-checked Codex rollout reader for prompt and Stop hooks."""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

_MAX_HEAD = 1024 * 1024  # The first line, which must be the session_meta record.
_MAX_ROLLOUT = 8 * 1024 * 1024  # The trailing window that must hold the complete latest turn.
_BLOCK = 64 * 1024  # Backward read step, aligned to file offsets.
_MAX_PRIOR = 256 * 1024  # the complete history before the latest turn.
_DAY = "[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


def _locate(sessions: Path, session: str, transcript: Any) -> Path | None:
    """The one rollout of ``session`` directly under ``sessions/YYYY/MM/DD``.

    A ``transcript_path`` sent by Codex is used directly when it has exactly that shape; it must then be the
    only rollout of the session in its day directory (one small listing, no scan of the whole history).
    """
    name = f"rollout-*-{session}.jsonl"
    if transcript is None:
        matches = list(sessions.glob(f"{_DAY}/{name}"))
    else:
        if not isinstance(transcript, str) or str(Path(transcript)) != transcript:
            return None
        path = Path(transcript)
        relative = path.relative_to(sessions).as_posix()
        if not re.fullmatch(r"[0-9]{4}/[0-9]{2}/[0-9]{2}/rollout-[^/]*-" + re.escape(session) + r"\.jsonl",
                            relative):
            return None
        matches = list(path.parent.glob(name))
        if matches != [path]:
            return None
    if len(matches) != 1:
        return None
    path = matches[0]
    return path if path == path.resolve() and sessions in path.parents else None


_Event = tuple[Any, dict[str, Any]]


def _event(line: bytes) -> _Event | None:
    """(type, payload) of one complete JSONL record; invalid JSON raises (no evidence)."""
    event = json.loads(line.decode("utf-8"))
    payload = event.get("payload") if isinstance(event, dict) else None
    return (event.get("type"), payload) if isinstance(payload, dict) else None


def _task_started(event: _Event) -> bool:
    return event[0] == "event_msg" and event[1].get("type") == "task_started"


def _latest_turn(source: Any, start: int, size: int, parse: Any = _event, opens: Any = _task_started) -> list[Any] | None:
    """Records from the most recent turn opener (``task_started`` by default) to the end of the file, in file
    order, or None.

    Blocks are read backwards from ``size`` down to at most ``_MAX_ROLLOUT`` bytes before it (never before the
    header end ``start``). Only complete lines are parsed, each once: a line spanning blocks is joined once when
    its start is found, so even a giant line costs linear time. A line cut by the window start is never parsed.
    """
    low = max(start, size - _MAX_ROLLOUT)
    first = start if low == start else low - 1  # One byte more shows whether the window starts on a line boundary.
    found: list[Any] = []
    carry: list[bytes] = []  # Pieces of the line being assembled, latest piece first.

    def take(line: bytes) -> bool | None:
        """Parse one complete line: True at the latest task_started, None on a bad record."""
        if not line.strip():
            return False
        parsed = parse(line)
        if parsed is None:
            return None
        found.append(parsed)
        return bool(opens(parsed))

    end = size
    while end > first:
        begin = max(first, (end - 1) // _BLOCK * _BLOCK)
        source.seek(begin)
        block = source.read(end - begin)
        if len(block) != end - begin or (end == size and not block.endswith(b"\n")):
            return None  # Short read, or a partly written final event.
        end = begin
        cut = block.rfind(b"\n")
        if cut < 0:
            carry.append(block)
            continue
        lines = [b"".join([block[cut + 1:], *reversed(carry)]), *reversed(block[:cut].split(b"\n")[1:])]
        carry = [block[:block.find(b"\n")]]
        for line in lines:
            state = take(line)
            if state is None:
                return None
            if state:
                return found[::-1]
    if first == start and take(b"".join(reversed(carry))):
        return found[::-1]  # The leading piece is a complete line only when it begins right after the header.
    return None  # No task_started inside the window: the latest turn is not provably complete.


def _rollout(sessions: Path, session: str, transcript: Any,
             lines: list[bytes] | None = None, *, first: list[bool] | None = None,
             prior: list[Any] | None = None) -> tuple[dict[str, Any], list[_Event]] | None:
    """(header session_meta payload, latest turn events) of the session's regular rollout, unchanged while read.

    With ``lines``, the header and the latest turn's raw lines (timestamps intact) are collected in file order.
    With ``prior`` as well, one item is appended when the latest turn is not the first: the parsed complete
    history between the header and that turn, or None when it is forked, larger than ``_MAX_PRIOR`` or doubtful.
    """
    path = _locate(sessions, session, transcript)
    if path is None:
        return None
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not (stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022
                and info.st_nlink == 1):
            return None
        head = source.readline(_MAX_HEAD + 1)
        meta = _event(head) if head.endswith(b"\n") else None
        if meta is None or meta[0] != "session_meta":
            return None

        def parse(line: bytes) -> _Event | None:
            if lines is not None:
                lines.append(line)
            return _event(line)

        events = _latest_turn(source, len(head), info.st_size, parse)
        if prior is not None and lines is not None and events is not None:
            start = info.st_size - sum(len(line) + 1 for line in lines)
            if start > len(head):
                prior.append(_prefix(source, len(head), start, meta[1]))
        again = os.fstat(source.fileno())
    after = path.lstat()
    identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    if (events is None or identity != (again.st_dev, again.st_ino, again.st_size, again.st_mtime_ns, again.st_ctime_ns)
            or identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
        return None
    if lines is not None:
        if first is not None:
            # Every byte after session_meta must belong to this turn, including the opener.
            first.append(len(head) + sum(len(line) + 1 for line in lines) == info.st_size
                         and not meta[1].get("forked_from_id"))
        lines.reverse()
        lines.insert(0, head)
    return meta[1], events


def _prefix(source: Any, start: int, end: int, meta: dict[str, Any]) -> list[_Event] | None:
    """Every record between ``start`` and ``end``, parsed in memory only, or None on any doubt."""
    try:
        if meta.get("forked_from_id") or not 0 < end - start <= _MAX_PRIOR:
            return None
        source.seek(start)
        data = source.read(end - start)
        if len(data) != end - start or not data.endswith(b"\n"):
            return None
        events = [_event(line) for line in data[:-1].split(b"\n")]  # A blank or invalid line raises.
        verified = [event for event in events if event is not None]
        return verified if len(verified) == len(events) else None
    except Exception:  # noqa: BLE001 - a doubtful prefix is no history
        return None


def stop_rollout(sessions: Path, session: str, transcript: Any, *,
                 first: list[bool] | None = None,
                 prior: list[Any] | None = None) -> tuple[dict[str, Any], list[_Event], bytes] | None:
    """Read the latest turn once for every Stop consumer: (header, events, raw header and turn lines) or None.

    ``prior`` receives the parsed history before the latest turn."""
    try:
        if not _ID.fullmatch(session):
            return None
        lines: list[bytes] = []
        raw = _rollout(sessions, session, transcript, lines, first=first, prior=prior)
        return None if raw is None else (*raw, b"\n".join(line.rstrip(b"\n") for line in lines) + b"\n")
    except Exception:  # noqa: BLE001 - any doubt is no evidence
        return None
