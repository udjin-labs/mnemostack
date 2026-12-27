"""Owner CLI: turn explicitly selected Codex CLI rollouts of one enrolled project into a history_bootstrap file.

Local only: no model call, no network, no engine write. ``preview`` (default) prints counts and per-file reason
codes. ``write`` needs an explicit new private output path. Each later user message becomes one candidate row:
the previous user message as ``task``, the previous turn's final assistant text as ``action``, the turn status as
``outcome`` and the message itself as ``correction``. Whether it is a correction at all is decided later by the
engine. Tool output, reasoning and injected context are never read. See ROLLOUT_HISTORY.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from collections import Counter
from collections.abc import Iterator
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import history_bootstrap as HB  # noqa: E402  (input limits and validation)
import universal_hook as U  # noqa: E402  (bridge loader, interactive-origin check, masking)

MAX_FILES = 20
MAX_ROLLOUT = 2 * 1024 ** 3  # per file; streamed, so memory is bounded by MAX_LINE and the turns kept, not by this
MAX_LINE = 32 * 1024 * 1024  # one JSONL record (large tool outputs included); a longer record rejects the file
MAX_TURNS = 50_000  # per file
CORRECTION_CHARS = 4000  # the engine's limit; a longer message is still exported and the engine refuses it
MAX_SCAN = 5000  # rollout headers screened by one discovery; beyond it the scan stops and says so
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_NAME = re.compile(r"rollout-[0-9T:.-]+-(" + _UUID + r")\.jsonl")


class Rejected(Exception):
    def __init__(self, reason: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.details = details or {}


# Native turn origin (``task_started.turn_attribution``). Only a direct root user turn is owner experience.
_TRIGGERS = frozenset({"user", "queue", "exec"})  # known values; any other value is an unknown origin


def _origin(payload: dict[str, Any], tid: str) -> tuple[bool, str]:
    """(attributed, exclusion reason or ""): eligible only for trigger ``user`` on its own root turn, with no
    parent turn or initiating agent. Absent attribution is legacy (decided per session, not per turn)."""
    if "turn_attribution" not in payload:
        return False, ""
    found = payload["turn_attribution"]
    if not isinstance(found, dict):
        return True, "attribution_malformed"
    trigger = found.get("turn_trigger")
    if trigger is None:
        return True, "trigger_missing"
    if not isinstance(trigger, str):
        return True, "attribution_malformed"
    if trigger not in _TRIGGERS:
        return True, "trigger_unknown"
    if trigger != "user":
        return True, f"trigger_{trigger}"
    if found.get("parent_turn_id") is not None or found.get("initiating_agent_path") is not None:
        return True, "delegated_turn"
    roots = (found.get("turn_id"), found.get("root_turn_id"), payload.get("root_turn_id", tid))
    if not all(isinstance(value, str) for value in roots):
        return True, "attribution_malformed"
    if any(value != tid for value in roots):
        return True, "root_mismatch"
    return True, ""


def _segments(found: list[dict[str, Any]]) -> dict[str, Any]:
    """Content-free diagnosis of a blocked mixed session: exclusions by reason and the strictly isolated runs of
    eligible user turns. A run breaks at every excluded or empty turn, both ways; only a run starting at the
    session's first turn could hold its opening."""
    reasons: dict[str, int] = {}
    runs: list[int] = []
    run, first_open = 0, False
    for index, turn in enumerate(found):
        if turn["excluded"]:
            reasons[turn["excluded"]] = reasons.get(turn["excluded"], 0) + 1
        if turn["excluded"] or not turn["messages"]:
            if run:
                runs.append(run)
            run = 0
            continue
        first_open = first_open or index == 0
        run += 1
    if run:
        runs.append(run)
    return dict(excluded_turns=dict(sorted(reasons.items())), eligible_turns=sum(runs), isolated_segments=len(runs),
                longest_segment=max(runs, default=0), pairs_within_segments=sum(r - 1 for r in runs),
                opening_at_session_start=first_open)


def _check(condition: bool, reason: str) -> None:
    if not condition:
        raise Rejected(reason)


def _stream(path: Path, digest: Any) -> Iterator[bytes]:
    """Complete lines of one private file, read once up to its size at open, each added to ``digest`` as read.

    Memory is one line at a time. A record over ``MAX_LINE`` or an unterminated last line (a session still being
    written) rejects the file; nothing past the size seen at open is read, so the digest names exactly what was read.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        _check(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
               "not_private_file")
        _check(info.st_size <= MAX_ROLLOUT, "too_large")
        remaining = info.st_size
        while remaining:
            line = source.readline(min(MAX_LINE + 1, remaining))
            _check(bool(line), "shrank_while_reading")
            remaining -= len(line)
            digest.update(line)
            if not line.endswith(b"\n"):
                _check(len(line) <= MAX_LINE, "line_too_large")
                _check(False, "unterminated_last_line")
            yield line


def _parse(line: bytes) -> tuple[dict[str, Any], Any, dict[str, Any]] | None:
    """(record, type, payload) of one JSONL record, parsed once; None for a record without an object payload."""
    try:
        record = json.loads(line)
    except ValueError:
        raise Rejected("bad_record") from None
    payload = record.get("payload") if isinstance(record, dict) else None
    return (record, record.get("type"), payload) if isinstance(payload, dict) else None


def _when(value: Any) -> datetime:
    _check(isinstance(value, str), "missing_timestamp")
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise Rejected("bad_timestamp") from None
    _check(moment.tzinfo is not None, "bad_timestamp")
    return moment.astimezone(timezone.utc)


def _admit(parsed: tuple[str, list[dict[str, Any]], dict[str, Any]], direct: str | None
           ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """The origin gate, applied to every parse (cached ones too). A mixed session (any excluded turn) is blocked
    whole, unless the owner opted in to direct segments and the session carries native origin metadata for every
    decision; a legacy mixed session has no such proof and stays blocked."""
    origin = parsed[2].get("origin")
    if origin and not direct:
        raise Rejected("mixed_origin", origin)
    if origin and not parsed[2]["attributed"]:
        raise Rejected("mixed_origin_unattributed", origin)
    return parsed


def turns(config: Any, path: Path, direct: str | None = None) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """(session id, turns in order, counts with the file's ``sha256``) of one interactive rollout of this project."""
    return _admit(_parse_file(config, path), direct)


def _parse_file(config: Any, path: Path) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    digest = hashlib.sha256()
    lines = _stream(path, digest)
    try:
        return _turns(config, path, lines, digest)
    finally:
        lines.close()


def _turns(config: Any, path: Path, lines: Iterator[bytes], digest: Any
           ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    head = _parse(next(lines, b"{}"))
    _check(head is not None and head[1] == "session_meta", "no_session_meta")
    assert head is not None
    session = head[2].get("id")
    _check(isinstance(session, str) and bool(U._ID.fullmatch(session)), "bad_session_id")
    event = {"session_id": session, "transcript_path": str(path)}
    _check(U._interactive_cli(config, event), "not_interactive_cli_of_project")  # source, originator, cwd, location
    counts: dict[str, Any] = {"multi_message_turns": 0}
    found: list[dict[str, Any]] = []
    ids: set[str] = set()
    current: dict[str, Any] | None = None
    for line in lines:
        if not line.strip():
            continue
        parsed = _parse(line)
        if parsed is None:
            continue
        record, kind, payload = parsed
        tag = payload.get("type")
        if kind == "session_meta":
            _check(payload.get("id") == session and U._owned(payload.get("cwd"), config.root) is not None, "mixed_scope")
        elif kind == "turn_context":
            _check("cwd" in payload and U._owned(payload.get("cwd"), config.root) is not None, "mixed_scope")
        elif kind == "event_msg" and tag == "task_started":
            tid = payload.get("turn_id")
            _check(isinstance(tid, str) and bool(U._ID.fullmatch(tid)), "bad_turn_id")
            _check(tid not in ids, "repeated_turn_id")
            _check(len(found) < MAX_TURNS, "too_many_turns")
            ids.add(tid)
            moment = _when(record.get("timestamp"))
            _check(not found or moment >= found[-1]["ts"], "out_of_order")
            attributed, excluded = _origin(payload, tid)
            current = dict(id=tid, ts=moment, native=[], legacy=[], answer=None, final="", status="interrupted",
                           attributed=attributed, excluded=excluded)
            found.append(current)
        elif kind == "event_msg" and tag == "item_completed" and isinstance(payload.get("item"), dict) \
                and payload["item"].get("type") in ("UserMessage", "AgentMessage"):
            # Native record: bound to this turn and thread, never inferred from position alone.
            _check(current is not None and payload.get("turn_id") == current["id"]
                   and payload.get("thread_id") == session, "unbound_event")
            assert current is not None
            item, blocks = payload["item"], payload["item"].get("content")
            if item["type"] == "UserMessage":
                _check(isinstance(blocks, list) and bool(blocks) and all(
                    isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
                    and not b.get("text_elements") for b in blocks), "unsupported_user_content")
                text = "".join(b["text"] for b in blocks)
                if U._machine_input({}, text, None):
                    current["excluded"] = current["excluded"] or "machine_input"  # the whole turn, never its text
                else:
                    current["native"].append(text)
            elif item.get("phase") == "final_answer":
                _check(isinstance(blocks, list) and all(isinstance(b, dict) and b.get("type") == "Text"
                                                        and isinstance(b.get("text"), str) for b in blocks),
                       "bad_agent_message")
                current["final"] = "".join(b["text"] for b in blocks)
        elif kind == "event_msg" and tag in ("user_message", "task_complete", "turn_aborted"):
            _check(current is not None and payload.get("turn_id", current["id"]) == current["id"], "unbound_event")
            assert current is not None
            if tag == "user_message":
                text = payload.get("message")
                _check(isinstance(text, str), "bad_user_message")
                if U._machine_input({}, text, None):
                    current["excluded"] = current["excluded"] or "machine_input"
                else:
                    current["legacy"].append(text)
            elif tag == "task_complete":
                root = payload.get("root_turn_id", current["id"])
                if not isinstance(root, str) or root != current["id"]:
                    current["excluded"] = current["excluded"] or "root_mismatch"
                current["status"] = "completed"
                final = payload.get("last_agent_message")
                current["answer"] = final if isinstance(final, str) else None
            else:
                current["status"] = "aborted"
    for turn in found:
        # The same message may be recorded natively and in the legacy event: one copy, and the two must agree.
        _check(not (turn["native"] and turn["legacy"]) or turn["native"] == turn["legacy"], "conflicting_attribution")
        turn["messages"] = turn["native"] or turn["legacy"]
        turn["answer"] = turn["answer"] if turn["answer"] is not None else turn["final"]  # task_complete first
        counts["multi_message_turns"] += len(turn["messages"]) > 1
    if any(turn["attributed"] for turn in found):  # native origin metadata: every turn must carry it
        for turn in found:
            turn["excluded"] = turn["excluded"] or ("" if turn["attributed"] else "attribution_missing")
    counts["attributed"] = any(turn["attributed"] for turn in found)
    if any(turn["excluded"] for turn in found):
        counts["origin"] = _segments(found)  # mixed: gated by ``_admit``, never exported by default
    else:
        _check(not found or any(turn["messages"] for turn in found), "no_user_text")  # unsupported, not silence
    counts["sha256"] = digest.hexdigest()  # the whole file was read: the digest covers every byte parsed
    _PARSED[(str(path), counts["sha256"])] = (session, found, counts)
    return session, found, counts


# Files parsed in this process, by path and content digest: a selection is parsed once, and reuse is exact.
_PARSED: dict[tuple[str, str], tuple[str, list[dict[str, Any]], dict[str, Any]]] = {}


def _text(config: Any, value: str, limit: int, counts: dict[str, int]) -> str:
    text, hidden = U._mask(value, limit, config.hashes)
    counts["masked_messages"] += hidden
    return U._cut(text, limit)


def rows(config: Any, paths: list[str], digests: dict[str, str] | None = None, direct: str | None = None
         ) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Candidate rows sorted by time across all files, and a content-free report. Any rejected file refuses all.
    ``digests`` (from a discovery selection) rejects a file whose content changed since it was selected.

    ``direct`` (owner opt-in, ``tail`` or ``analysis``) also admits attributed mixed sessions, exporting only pairs
    of adjacent direct root user turns: an excluded turn breaks pairing on both sides and a mixed session gives no
    opening. Every row is marked ``segment``. ``tail`` keeps only rows after the last excluded turn of the whole
    selection (nothing excluded can follow them, so no reversal is missed); ``analysis`` keeps every direct pair,
    marked sandbox-only (``history_bootstrap`` refuses to adopt such a run)."""
    HB._require(direct in (None, "tail", "analysis"), "--direct-segments is tail or analysis")
    HB._require(0 < len(paths) <= MAX_FILES, f"select 1 to {MAX_FILES} rollout files")
    HB._require(config.human_attribution and config.interactive_cli_only,
                "bridge: needs human_attribution and interactive_cli_only (attribution is otherwise ambiguous)")
    report: dict[str, Any] = dict(files=[], turns=0, opening_turns=0, empty_turns=0, candidate_rows=0,
                                  multi_message_turns=0, masked_messages=0, oversized_corrections=0,
                                  aborted_or_interrupted_prior=0, opening_rows=0, unpaired_turns=0,
                                  openings_enabled=config.learn_opening)
    out: list[tuple[datetime, int, dict[str, str]]] = []
    sessions: set[str] = set()
    excluded_at: list[tuple[datetime, str]] = []  # (time, reason) of every excluded turn in the selection
    for index, name in enumerate(paths, start=1):
        try:
            path = Path(name)
            _check(path.is_absolute(), "not_absolute")
            cached = _PARSED.get((name, digests[name])) if digests and name in digests else None
            session, found, counts = _admit(cached, direct) if cached else turns(config, path, direct)
            _check(session not in sessions, "duplicate_session")
            _check(digests is None or digests.get(name) == counts["sha256"], "changed_since_selection")
        except Rejected as error:
            report["files"].append(dict(file=index, status="rejected", reason=str(error),
                                        **({"origin": error.details} if error.details else {})))
            continue
        except OSError as error:
            report["files"].append(dict(file=index, status="rejected", reason=type(error).__name__))
            continue
        sessions.add(session)
        report["files"].append(dict(file=index, status="accepted", turns=len(found)))
        report["turns"] += len(found)
        for key in ("multi_message_turns",):
            report[key] += counts[key]
        mixed = bool(counts.get("origin"))
        if mixed:
            report["files"][-1]["origin"] = counts["origin"]
        previous, first = None, not mixed  # a mixed session never gives an opening
        for turn in found:
            if turn["excluded"]:
                excluded_at.append((turn["ts"], turn["excluded"]))
                previous = None  # breaks pairing on both sides; the next direct turn is not an opening
                continue
            if not turn["messages"]:
                report["empty_turns"] += 1  # no user text: nothing to learn, and it breaks the pairing
                previous = None
                continue
            message = "\n\n".join(turn["messages"])
            report["oversized_corrections"] += len(message) > CORRECTION_CHARS  # exported; the engine refuses it
            if previous is None and first and config.learn_opening:
                report["opening_turns"] += 1  # the session's first request, only through learn_opening
                report["opening_rows"] += 1
                out.append((turn["ts"], len(out), dict(
                    kind="opening", project=config.project, ts=turn["ts"].isoformat(), session_id=session,
                    turn_id=turn["id"], task=_text(config, message, CORRECTION_CHARS + 1, report), author="user")))
            elif previous is None:
                report["opening_turns" if first else "unpaired_turns"] += 1  # no prior exchange: no row
            else:
                report["aborted_or_interrupted_prior"] += previous["status"] != "completed"
                out.append((turn["ts"], len(out), dict(
                    project=config.project, ts=turn["ts"].isoformat(), session_id=session, turn_id=turn["id"],
                    task=_text(config, "\n\n".join(previous["messages"]), U._MAX_TASK, report),
                    action=_text(config, previous["answer"], U._MAX_ANSWER, report) or "(no final assistant text)",
                    outcome=f"previous turn {previous['status']}",
                    correction=_text(config, message, CORRECTION_CHARS + 1, report), author="user")))
            previous, first = turn, False
    out.sort(key=lambda item: (item[0], item[1]))
    if direct:
        cutoff = max(excluded_at)[0] if excluded_at else None
        last_reason = max(excluded_at)[1] if excluded_at else None
        tail = [item for item in out if cutoff is None or item[0] > cutoff]
        older = [item for item in out if cutoff is not None and item[0] <= cutoff]
        reasons: dict[str, int] = {}
        for _, reason in excluded_at:
            reasons[reason] = reasons.get(reason, 0) + 1
        first_older = older[0][0] if older else None
        report["direct_segments"] = dict(
            mode=direct, last_excluded_at=cutoff.isoformat() if cutoff else None, last_excluded_reason=last_reason,
            excluded_turns=dict(sorted(reasons.items())), tail_rows=len(tail), older_direct_rows=len(older),
            # Excluded turns after older direct pairs may reverse what those pairs teach; they are never read.
            excluded_after_older_pairs=sum(1 for when, _ in excluded_at if first_older and when > first_older),
            tail_empty_reason=None if tail else (
                "no direct pair after the last excluded turn" if excluded_at else "no direct pair"))
        out = tail if direct == "tail" else out
        for _, _, row in out:
            row["segment"] = direct
    report["candidate_rows"] = len(out)
    report["rejected_files"] = sum(f["status"] == "rejected" for f in report["files"])
    return [row for _, _, row in out], report


def window(found: list[dict[str, str]], report: dict[str, Any], newest: int | None) -> list[dict[str, str]]:
    """Explicit opt-in: keep only the ``newest`` rows (a contiguous, chronological suffix); count what is left out."""
    report.update(rows_total=len(found), rows_omitted_older=0, openings_omitted_older=0, window_from=None)
    if newest is None or len(found) <= newest:
        return found
    HB._require(1 <= newest <= HB.MAX_ROWS, f"--newest-rows must be 1 to {HB.MAX_ROWS}")
    kept, dropped = found[-newest:], found[:-newest]
    report.update(rows_omitted_older=len(dropped), window_from=kept[0]["ts"],
                  openings_omitted_older=sum(row.get("kind") == "opening" for row in dropped))
    return kept


def _encode(found: list[dict[str, str]]) -> bytes:
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in found).encode()
    HB._require(0 < len(found) <= HB.MAX_ROWS, f"{len(found)} candidate rows; at most {HB.MAX_ROWS} per bootstrap: "
                f"select fewer sessions (--since/--limit) or keep only the newest with --newest-rows N")
    HB._require(len(data) <= HB.MAX_BYTES, f"output larger than {HB.MAX_BYTES} bytes; select fewer rollouts")
    return data


def write(config: Any, target: str, data: bytes) -> None:
    path = Path(target)
    HB._require(path.is_absolute() and ".." not in path.parts, "output: must be absolute without '..'")
    parent = path.parent.lstat()
    HB._require(stat.S_ISDIR(parent.st_mode) and parent.st_uid == os.geteuid() and not parent.st_mode & 0o077,
                "output: parent must be a private (0700) directory of yours")
    real = Path(os.path.realpath(path.parent)) / path.name
    for other in (config.root, config.engine_root, config.sessions):
        HB._require(not HB._inside(real, Path(os.path.realpath(other))), "output: overlaps the project or live data")
    fd = os.open(real, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _dirs(path: Path, pattern: str) -> list[os.DirEntry[str]]:
    """Real subdirectories (never symlinks) with a fixed numeric name, newest first."""
    with os.scandir(path) as listing:
        found = [e for e in listing if re.fullmatch(pattern, e.name) and e.is_dir(follow_symlinks=False)]
    return sorted(found, key=lambda e: e.name, reverse=True)


def _days(sessions: Path, cutoff: date | None) -> Iterator[tuple[date, Path]]:
    for year in _dirs(sessions, "[0-9]{4}"):
        for month in _dirs(Path(year.path), "[0-9]{2}"):
            for day in _dirs(Path(month.path), "[0-9]{2}"):
                try:
                    when = date(int(year.name), int(month.name), int(day.name))
                except ValueError:
                    continue
                if cutoff is not None and when < cutoff:
                    return  # newest first: everything after this is older
                yield when, Path(day.path)


def discover(config: Any, since: str | None, limit: int, direct: str | None = None
             ) -> tuple[list[str], dict[str, str], dict[str, Any], str]:
    """Newest eligible rollouts of this project under the bridge's own Codex home, bounded and content-free.

    Each file's first line is screened by the bridge's interactive-origin check (source, originator, cwd inside
    the project, owned single rollout of its session) before any body is read; only eligible files are parsed,
    by the same reader as explicit paths. Returns (paths, their digests, report, selection token)."""
    HB._require(1 <= limit <= MAX_FILES, f"--limit must be 1 to {MAX_FILES}")
    HB._require(config.human_attribution and config.interactive_cli_only,
                "bridge: needs human_attribution and interactive_cli_only (attribution is otherwise ambiguous)")
    cutoff = None
    if since is not None:
        try:
            cutoff = datetime.fromisoformat(since.replace("Z", "+00:00")).date()
        except ValueError:
            raise HB.Refused("--since must be an ISO 8601 date or time") from None
    sessions = config.sessions
    info = os.lstat(sessions)
    HB._require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022,
                "Codex sessions directory is missing, a symlink, not yours or shared")
    report: dict[str, Any] = dict(sessions_days_scanned=0, oldest_day_scanned=None, headers_screened=0,
                                  scan_capped=False, other_entries=0, screened_out=0, eligible=0,
                                  body_rejected={}, eligible_not_selected=0, selected=[], origin_diagnostics=None)
    rejected: Counter[str] = Counter()
    candidates: list[tuple[date, Path]] = []
    for when, folder in _days(sessions, cutoff):
        report["sessions_days_scanned"] += 1
        report["oldest_day_scanned"] = when.isoformat()
        with os.scandir(folder) as listing:
            entries = sorted(listing, key=lambda e: e.name, reverse=True)
        for entry in entries:
            match = _NAME.fullmatch(entry.name)
            if not match or not entry.is_file(follow_symlinks=False):
                report["other_entries"] += 1  # symlinks, other names: never opened
                continue
            if report["headers_screened"] >= MAX_SCAN:
                report["scan_capped"] = True
                break
            report["headers_screened"] += 1
            if U._interactive_cli(config, {"session_id": match.group(1), "transcript_path": entry.path}):
                candidates.append((when, Path(entry.path)))
            else:
                report["screened_out"] += 1  # not interactive Codex CLI of this project: body never read
        if report["scan_capped"]:
            break
    report["eligible"] = len(candidates)
    paths: list[str] = []
    digests: dict[str, str] = {}
    for when, path in candidates:
        if len(paths) >= limit:
            report["eligible_not_selected"] += 1  # older than the selection; raise --limit or use --since
            continue
        def diagnose(details: dict[str, Any]) -> None:  # summed counts only, for the owner's diagnosis
            total = report["origin_diagnostics"] or dict(mixed_sessions=0, excluded_turns={}, eligible_turns=0,
                                                         isolated_segments=0, pairs_within_segments=0)
            total["mixed_sessions"] += 1
            for reason, number in details["excluded_turns"].items():
                total["excluded_turns"][reason] = total["excluded_turns"].get(reason, 0) + number
            for key in ("eligible_turns", "isolated_segments", "pairs_within_segments"):
                total[key] += details[key]
            report["origin_diagnostics"] = total
        try:
            _, found, counts = turns(config, path, direct)
        except Rejected as error:
            rejected[str(error)] += 1
            if error.details:
                diagnose(error.details)
            continue
        except OSError as error:
            rejected[type(error).__name__] += 1
            continue
        if counts.get("origin"):
            diagnose(counts["origin"])  # admitted only for direct segments
        paths.append(str(path))
        digests[str(path)] = counts["sha256"]
        report["selected"].append(dict(day=when.isoformat(), turns=len(found), bytes=path.stat().st_size))
    report["body_rejected"] = dict(sorted(rejected.items()))
    binding = dict(project=config.project, bridge=str(config.path), since=since, limit=limit, direct=direct,
                   files=sorted([os.path.relpath(p, sessions), digests[p]] for p in paths))
    token = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:32]
    return paths, digests, report, token


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=("preview", "write", "discover"), default="preview")
    parser.add_argument("--bridge", required=True, help="the enrolled project's absolute bridge.json")
    parser.add_argument("--rollout", action="append", help="absolute rollout path; repeat per file")
    parser.add_argument("--selection", help="token printed by discover (with the same --since and --limit)")
    parser.add_argument("--since", help="discover: only day folders on or after this ISO 8601 date")
    parser.add_argument("--limit", type=int, default=MAX_FILES, help=f"discover: newest eligible files (<= {MAX_FILES})")
    parser.add_argument("--newest-rows", type=int, help=f"keep only the newest N rows (<= {HB.MAX_ROWS}); counted")
    parser.add_argument("--direct-segments", nargs="?", const="tail", choices=("tail", "analysis"),
                        help="opt-in for attributed mixed sessions: only adjacent direct root user turns; tail = only "
                             "after the last excluded turn (adoptable), analysis = all such pairs (sandbox only)")
    parser.add_argument("--output", help="write only: new private file for history_bootstrap.py --history")
    args = parser.parse_args(argv)
    try:
        HB._require((args.command == "write") == (args.output is not None), "--output is required by, and only by, write")
        config = HB.live(args.bridge)[0]
        digests = None
        if args.command == "discover":
            HB._require(not args.rollout and not args.selection, "discover takes no --rollout or --selection")
            paths, digests, found_report, token = discover(config, args.since, args.limit, args.direct_segments)
            if paths:
                listed, counted = rows(config, paths, digests, args.direct_segments)
                window(listed, counted, args.newest_rows)
                found_report["rows"] = {k: v for k, v in counted.items() if k != "files"}
            found_report.update(mode="discover", selection=token if paths else None)
            print(json.dumps(found_report, indent=1, sort_keys=True))
            if not paths:
                print(json.dumps(dict(refused="no eligible rollout selected; see the counts")), file=sys.stderr)
            return 0 if paths else 2
        HB._require(bool(args.rollout) != bool(args.selection), "give either --rollout paths or --selection")
        if args.selection:
            paths, digests, _, token = discover(config, args.since, args.limit, args.direct_segments)
            HB._require(bool(paths) and token == args.selection,
                        "selection changed (or different --since/--limit/--direct-segments); run discover again")
        else:
            HB._require(args.since is None and args.limit == MAX_FILES, "--since and --limit apply to discovery only")
            paths = args.rollout
        found, report = rows(config, paths, digests, args.direct_segments)
        found = window(found, report, args.newest_rows)
        report["mode"] = args.command
        if not report["rejected_files"] and found:
            data = _encode(found)
            report["bytes"] = len(data)
            if args.command == "write":
                write(config, args.output, data)
                HB.read_history(args.output, config.project, config.learn_opening)  # the bootstrap's own validation of the result
                report["written"] = True
        print(json.dumps(report, indent=1, sort_keys=True))
        if not found and not report["rejected_files"]:
            print(json.dumps(dict(refused="no candidate rows in the selection")), file=sys.stderr)
        return 2 if report["rejected_files"] or not found else 0
    except (HB.Refused, OSError, ValueError) as error:
        message = str(error) if isinstance(error, HB.Refused) else type(error).__name__
        print(json.dumps(dict(refused=message)), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
