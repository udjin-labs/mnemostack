"""Conservative context enrichment for one verified native file edit.

The caller supplies a trusted project root, the edited path relative to that root, the bounded outputs of
earlier successful commands in the same turn, the successful edit hunk-only unified diff and a vetted
post-edit time. The prior file is rebuilt only by the strict inverse of the diff applied to the secure local
post-image, and must round trip forward exactly. It counts as read only when the whole nonempty prior file
occurs once, as a line-aligned contiguous block, across all supplied outputs. Only then are the hunks widened
with bounded unchanged lines of that rebuilt file. The result holds hunks only; command text and output are
never copied into it. Untrusted text is data: never executed, parsed as shell, logged or persisted here.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

from ._check_links import _DIR_FLAGS, _MAX_SOURCE, _descend, _regular, _relative

__all__ = ["corroborated", "post_matches"]

_CONTEXT = 8
_MAX_HUNKS = 256
_MAX_OUTPUT = 2 * _MAX_SOURCE
_MAX_OUTPUTS = 16  # Earlier command outputs considered.
_MAX_READ = 4 * _MAX_SOURCE  # UTF-8 bytes of one output (a combined read of several files).
_MAX_READS = 8 * _MAX_SOURCE  # UTF-8 bytes of all outputs together.
_HUNK = re.compile(r"@@ -(\d{1,9})(?:,(\d{1,9}))? \+(\d{1,9})(?:,(\d{1,9}))? @@(?: [^\n]*)?")

# One hunk: zero-based old and new positions plus (tag, line) rows. A line keeps its "\n" unless it is the
# last line of a file without a final newline.
_Hunk = tuple[int, int, list[tuple[str, str]]]
_SWAP = {" ": " ", "-": "+", "+": "-"}


def corroborated(root: Path, relative: str, prior_outputs: tuple[str, ...], diff: str, *,
                 cutoff: float, line_budget: int | None = None) -> str | None:
    """The hunks of ``diff`` widened by up to ``_CONTEXT`` unchanged prior lines on each side, or None.

    None means unverified, not corroborated by exactly one earlier output, or nothing to add. Hunks that
    would touch or overlap after widening are merged. The result never covers every substantive (non-blank)
    line of the prior file.

    ``line_budget``, when given, caps the rendered lines of the result: hunk headers plus " ", "+" and "-"
    rows, as ``str.splitlines`` yields them; "\\ No newline at end of file" markers are not counted. Only the
    added prior context shrinks: every side of every hunk gets the same largest context reach (at most
    ``_CONTEXT``) that fits; the diff's own rows are never cut. None when a reach of one does not fit, adds
    nothing, or when the full ``_CONTEXT`` widening is itself refused.
    """
    if (type(cutoff) not in (float, int) or not math.isfinite(cutoff) or not 0 < cutoff < 1e12
            or not (line_budget is None or (type(line_budget) is int and line_budget > 0))
            or not isinstance(root, Path) or not root.is_absolute() or not isinstance(relative, str)
            or type(prior_outputs) is not tuple or not 0 < len(prior_outputs) <= _MAX_OUTPUTS
            or not all(type(text) is str for text in prior_outputs)
            or not isinstance(diff, str) or not 0 < len(diff) <= _MAX_SOURCE):
        return None
    try:
        sizes = [len(text.encode("utf-8")) for text in prior_outputs]
    except UnicodeError:
        return None
    if max(sizes) > _MAX_READ or sum(sizes) > _MAX_READS:
        return None
    hunks = _parse(diff)
    if hunks is None:
        return None
    post = _post_image(root, relative, cutoff)
    if post is None:
        return None
    try:
        after = post.decode("utf-8")
    except UnicodeError:
        return None
    if "\x00" in after:
        return None
    # Strict inverse: swap sides and tags, then apply exactly to the post-image.
    inverse = [(new, old, [(_SWAP[tag], line) for tag, line in body]) for old, new, body in hunks]
    rebuilt = _apply(_lines(after), inverse)
    if not rebuilt:
        return None
    before = "".join(rebuilt)
    old = _lines(before)
    forward = _apply(old, hunks)
    if old != rebuilt or forward is None or "".join(forward) != after or not _seen(before, prior_outputs):
        return None
    widened = _widen(old, hunks, _CONTEXT)
    if widened is None or line_budget is None or _rendered(widened) <= line_budget:
        return widened
    # Rendered lines never decrease as context grows (a merge saves one header only by covering a gap line).
    for context in range(_CONTEXT - 1, 0, -1):
        widened = _widen(old, hunks, context)
        if widened is None:
            return None
        if _rendered(widened) <= line_budget:
            return widened
    return None


def post_matches(root: Path, relative: str, change: dict, *, cutoff: float) -> bool | None:
    """Whether the secure local post-image of one native ``update`` agrees with its claimed new side.

    ``change`` must be exactly ``{"type": "update", "move_path": None, "unified_diff": <hunk-only diff>}``;
    ``relative`` is the caller's exact edited path below ``root``, and no other file is read.

    True: the strict inverse of the hunks applies exactly to the post-image and the rebuilt prior image
    round trips forward to the same bytes. This is consistency only: it proves neither the actor nor that the
    post-image is the full version the edit produced.
    False: a valid post-image (safe, unchanged since ``cutoff``, UTF-8 without NUL) contradicts the claimed
    new-side lines or coordinates, e.g. after a later operation superseded the edit.
    None: unsupported or invalid input or diff, or a missing, unreadable, unsafe, oversized, non-text or
    since-changed post-image. Nothing is logged, persisted or executed.
    """
    if (type(cutoff) not in (float, int) or not math.isfinite(cutoff) or not 0 < cutoff < 1e12
            or not isinstance(root, Path) or not root.is_absolute() or not isinstance(relative, str)
            or type(change) is not dict or change.keys() != {"type", "move_path", "unified_diff"}
            or change["type"] != "update" or change["move_path"] is not None
            or type(change["unified_diff"]) is not str):
        return None
    diff = change["unified_diff"]
    try:
        if not 0 < len(diff.encode("utf-8")) <= _MAX_SOURCE:
            return None
    except UnicodeError:
        return None
    hunks = _parse(diff)
    if hunks is None or not _coherent(hunks):
        return None
    post = _post_image(root, relative, cutoff)
    if post is None:
        return None
    try:
        after = post.decode("utf-8")
    except UnicodeError:
        return None
    if "\x00" in after:
        return None
    inverse = [(new, old, [(_SWAP[tag], line) for tag, line in body]) for old, new, body in hunks]
    rebuilt = _apply(_lines(after), inverse)
    if rebuilt is None:
        return False
    old = _lines("".join(rebuilt))
    forward = _apply(old, hunks)
    return old == rebuilt and forward is not None and "".join(forward) == after


def _coherent(hunks: list[_Hunk]) -> bool:
    """File-independent validity: ordered, non-overlapping hunks whose two coordinates agree, no empty line
    rows, and on each side only the very last line may lack a terminator."""
    end = delta = 0
    sides: tuple[list[str], list[str]] = ([], [])
    for old_pos, new_pos, body in hunks:
        olds = [line for tag, line in body if tag != "+"]
        news = [line for tag, line in body if tag != "-"]
        if old_pos < end or new_pos != old_pos + delta or any(not line for line in olds + news):
            return False
        sides[0].extend(olds)
        sides[1].extend(news)
        end = old_pos + len(olds)
        delta += len(news) - len(olds)
    return not any(not line.endswith("\n") for side in sides for line in side[:-1])


def _rendered(text: str) -> int:
    """Lines of ``text`` that a hunk reader keeps: headers and " ", "+" or "-" rows."""
    return sum(1 for line in text.splitlines() if line.startswith("@@") or line[:1] in (" ", "+", "-"))


def _seen(before: str, outputs: tuple[str, ...]) -> bool:
    """Whether ``before`` occurs exactly once across ``outputs``, starting and ending at line boundaries.

    Any further occurrence, aligned or not and in any output, makes the read ambiguous.
    """
    if not before.strip():
        return False
    found = None
    for text in outputs:
        start = text.find(before)
        while start >= 0:
            if found is not None:
                return False
            found = (text, start)
            start = text.find(before, start + 1)
    if found is None:
        return False
    text, start = found
    stop = start + len(before)
    return ((start == 0 or text[start - 1] == "\n")
            and (stop == len(text) or before.endswith("\n") or text[stop] == "\n"))


def _lines(text: str) -> list[str]:
    """Lines split on "\\n" only, each keeping its terminator; the last may lack one."""
    parts = text.split("\n")
    lines = [p + "\n" for p in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _unterminate(body: list[tuple[str, str]]) -> bool:
    """Apply a "\\ No newline at end of file" marker to the preceding row."""
    if not body or not body[-1][1].endswith("\n"):
        return False
    body[-1] = (body[-1][0], body[-1][1][:-1])
    return True


def _parse(diff: str) -> list[_Hunk] | None:
    """Strictly parsed hunks with consistent counts, or None. No file headers or other rows are accepted."""
    rows = diff.split("\n")
    if rows[-1] == "":
        rows.pop()
    hunks: list[_Hunk] = []
    index = 0
    while index < len(rows):
        match = _HUNK.fullmatch(rows[index])
        if match is None or len(hunks) >= _MAX_HUNKS:
            return None
        old_start, old_count = int(match[1]), 1 if match[2] is None else int(match[2])
        new_start, new_count = int(match[3]), 1 if match[4] is None else int(match[4])
        if (old_count and not old_start) or (new_count and not new_start):
            return None
        index += 1
        body: list[tuple[str, str]] = []
        olds = news = 0
        while olds < old_count or news < new_count:
            if index >= len(rows):
                return None
            row = rows[index]
            index += 1
            tag, text = (row[:1], row[1:]) if row else (" ", "")
            if tag == "\\":
                if not _unterminate(body):
                    return None
                continue
            if tag not in " -+":
                return None
            olds += tag in " -"
            news += tag in " +"
            if olds > old_count or news > new_count:
                return None
            body.append((tag, text + "\n"))
        if index < len(rows) and rows[index].startswith("\\"):
            if not _unterminate(body):
                return None
            index += 1
        if all(tag == " " for tag, _ in body):
            return None
        hunks.append((old_start - 1 if old_count else old_start, new_start - 1 if new_count else new_start, body))
    return hunks or None


def _apply(old: list[str], hunks: list[_Hunk]) -> list[str] | None:
    """The new image from exact application to the prior read, with ordered, non-overlapping hunks whose
    old and new coordinates agree. Any mismatch is None."""
    result: list[str] = []
    end = delta = 0
    for old_pos, new_pos, body in hunks:
        if old_pos < end or new_pos != old_pos + delta:
            return None
        olds = [line for tag, line in body if tag != "+"]
        news = [line for tag, line in body if tag != "-"]
        if old[old_pos:old_pos + len(olds)] != olds:
            return None
        result.extend(old[end:old_pos])
        result.extend(news)
        end = old_pos + len(olds)
        delta += len(news) - len(olds)
    result.extend(old[end:])
    # A line without a terminator is only valid as the last line of the new image.
    return None if any(not line.endswith("\n") for line in result[:-1]) else result


def _post_image(root: Path, relative: str, cutoff: float) -> bytes | None:
    """Bytes of one ordinary private file below ``root``, opened without links, nested repositories or
    changes after ``cutoff``, and still the same unchanged file at that path after the read."""
    parts = _relative(relative)
    if parts is None:
        return None
    try:
        if root.resolve(strict=True) != root:
            return None
        root_fd = os.open(os.fspath(root), _DIR_FLAGS)
    except (OSError, RuntimeError, ValueError):
        return None
    try:
        dir_fd = _descend(root_fd, parts[:-1])
        if dir_fd is None:
            return None
        try:
            first = os.stat(parts[-1], dir_fd=dir_fd, follow_symlinks=False)
            data = _regular(dir_fd, parts[-1], cutoff, _MAX_SOURCE, read=True)
            last = os.stat(parts[-1], dir_fd=dir_fd, follow_symlinks=False)
        finally:
            os.close(dir_fd)
    except OSError:
        return None
    finally:
        os.close(root_fd)
    if data is None or not os.path.samestat(first, last) or (
            first.st_mtime_ns, first.st_ctime_ns, first.st_size) != (last.st_mtime_ns, last.st_ctime_ns, last.st_size):
        return None
    return data


def _widen(old: list[str], hunks: list[_Hunk], context: int) -> str | None:
    """Rebuilt hunks with up to ``context`` unchanged lines per side taken from the verified prior file."""
    spans: list[list[int]] = []  # [start, stop, first hunk, last hunk] over old positions.
    for number, (old_pos, _, body) in enumerate(hunks):
        size = sum(tag != "+" for tag, _ in body)
        lead = next(i for i, (tag, _) in enumerate(body) if tag != " ")
        trail = next(i for i, (tag, _) in enumerate(reversed(body)) if tag != " ")
        start = max(0, min(old_pos, old_pos + lead - context))
        stop = min(len(old), max(old_pos + size, old_pos + size - trail + context))
        if spans and start <= spans[-1][1]:
            spans[-1][1], spans[-1][3] = max(spans[-1][1], stop), number
        else:
            spans.append([start, stop, number, number])
    inside = {i for start, stop, _, _ in spans for i in range(start, stop)}
    if len(inside) <= sum(sum(tag != "+" for tag, _ in body) for _, _, body in hunks):
        return None  # Nothing to add.
    if not any(line.strip() for i, line in enumerate(old) if i not in inside):
        return None  # Would expose the whole file or all of its substantive lines.
    out: list[str] = []
    delta = 0
    for start, stop, first, last in spans:
        rows: list[tuple[str, str]] = []
        cursor = start
        for old_pos, _, body in hunks[first:last + 1]:
            rows.extend((" ", line) for line in old[cursor:old_pos])
            rows.extend(body)
            cursor = old_pos + sum(tag != "+" for tag, _ in body)
        rows.extend((" ", line) for line in old[cursor:stop])
        olds = sum(tag != "+" for tag, _ in rows)
        news = sum(tag != "-" for tag, _ in rows)
        out.append(f"@@ -{_range(start, olds)} +{_range(start + delta, news)} @@\n")
        for tag, line in rows:
            out.append(tag + line if line.endswith("\n") else f"{tag}{line}\n\\ No newline at end of file\n")
        delta += news - olds
    text = "".join(out)
    return text if len(text.encode("utf-8")) <= _MAX_OUTPUT else None


def _range(position: int, count: int) -> str:
    """Unified diff range: one-based start, or the preceding line for an empty side."""
    start = position + 1 if count else position
    return str(start) if count == 1 else f"{start},{count}"
