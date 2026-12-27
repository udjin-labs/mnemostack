"""Owner CLI: bootstrap learning for one enrolled Codex project from a bounded history file (POSIX).

``preview`` (default) validates the file against the project's ``bridge.json`` and live engine config; it makes no
model call and writes nothing. ``apply`` learns only into a NEW private sandbox seeded with a copy of the live
project (and bound personal) evidence log, through the engine's ordinary ``learn_from_exchange`` path, with the
project's configured OpenAI model under a call budget. The live store is only read. ``verify`` runs the engine's
``before_action`` for one task inside such a sandbox. Output is aggregate counts and ids only. See HISTORY_BOOTSTRAP.md.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import stat
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import universal_hook as U  # noqa: E402  (bridge.json loader and identifier rules)

from mnemostack.learning import _universal as impl  # noqa: E402
from mnemostack.learning import universal as engine  # noqa: E402

SCHEMA = "learning-history-bootstrap/1"
KEYS = frozenset({"project", "ts", "session_id", "turn_id", "task", "action", "outcome", "correction", "author"})
OPENING_KEYS = frozenset({"kind", "project", "ts", "session_id", "turn_id", "task", "author"})  # a session's first request
MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 200
MAX_CALLS = 1000  # hard ceiling for --max-calls
SCREEN_BATCH = 16  # withdrawn-practice pairs per screening call
SCREEN_PAIRS = 160  # pairs beyond this are not screened, so their candidates are withdrawn in the sandbox
MARKER = "bootstrap.json"
_MARKER_KEYS = frozenset({"seq", "ts", "engine", "type", "session_id", "turn_id", "digest"})  # a live opening_seen
# Optional row marker from rollout_history --direct-segments: "tail" rows follow every excluded turn of their mixed
# history and may be adopted after review; "analysis" rows may precede an unread reversal and stay sandbox-only.
SEGMENTS = frozenset({"tail", "analysis"})
RECEIPT = "receipt.json"  # written once, at the end of a finished apply; digests and counts only
ADOPTION = "adoption.json"  # written once, before an approved adoption appends anything to the live logs
# Refusals that mean the engine could not judge a row (not a content decision): such a run is incomplete.
ERROR_REFUSALS = frozenset({"judge_unavailable", "judge_unparseable", "store_busy", "stale", "invalid_input",
                            "turn_conflict"})
Judge = Callable[[str], str]


@dataclass(frozen=True)
class Opening:
    """A session's first user request: no prior action exists, so none is supplied (``learn_from_opening``)."""

    session_id: str
    turn_id: str
    task: str


class Refused(Exception):
    pass


class Retry(Refused):
    """Refused only for now (work in progress, or the live log grew): the sandbox stays usable, nothing is consumed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise Refused(message)


def live(bridge: str) -> tuple[Any, dict[str, Any]]:
    """The enrolled Codex bridge and its enabled engine config, read only."""
    try:
        config = U._load(bridge, make_state=False)
    except (OSError, ValueError):
        config = None
    _require(config is not None, "bridge: not a private, enabled Codex bridge.json")
    settings = impl._config(config.engine_root, config.project)
    _require(settings is not None, "bridge: project is not enabled in its engine store")
    return config, settings


def read_history(path: str, project: str, openings: bool = False) -> tuple[list[engine.Exchange | Opening], int]:
    """Validated rows in file order and the count of repeated (session_id, turn_id) rows skipped.

    Opening rows are accepted only with ``openings`` (the bridge's ``learn_opening``); otherwise refused."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        _require(stat.S_ISREG(os.fstat(source.fileno()).st_mode), "history: not a regular file")
        raw = source.read(MAX_BYTES + 1)
    _require(len(raw) <= MAX_BYTES, f"history: larger than {MAX_BYTES} bytes")
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        raise Refused("history: not UTF-8") from None
    rows = [(number, line) for number, line in enumerate(lines, start=1) if line.strip()]
    _require(0 < len(rows) <= MAX_ROWS, f"history: needs 1 to {MAX_ROWS} rows")
    exchanges: list[engine.Exchange | Opening] = []
    seen: set[tuple[str, str]] = set()
    duplicates, previous = 0, None
    for number, line in rows:
        try:
            data = json.loads(line)
        except ValueError:
            raise Refused(f"row {number}: not JSON") from None
        opening = isinstance(data, dict) and data.get("kind") == "opening"
        _require(isinstance(data, dict) and data.keys() - {"segment"} == (OPENING_KEYS if opening else KEYS),
                 f"row {number}: keys must be exactly {sorted(KEYS)} or {sorted(OPENING_KEYS)} with kind opening "
                 "(plus an optional segment)")
        _require(data.get("segment", "tail") in SEGMENTS, f"row {number}: segment must be one of {sorted(SEGMENTS)}")
        _require(all(isinstance(value, str) for value in data.values()), f"row {number}: every value must be a string")
        _require(data["project"] == project, f"row {number}: foreign project")
        _require(data["author"] == "user", f"row {number}: author is not user")
        _require(not opening or openings, f"row {number}: opening rows need learn_opening enabled in the bridge")
        _require(bool(data["task" if opening else "correction"].strip()), f"row {number}: empty user text")
        for name in ("session_id", "turn_id"):
            _require(bool(U._ID.fullmatch(data[name])), f"row {number}: invalid {name}")
        try:
            moment = datetime.fromisoformat(data["ts"])
        except ValueError:
            raise Refused(f"row {number}: ts is not ISO 8601") from None
        _require(moment.tzinfo is not None, f"row {number}: ts needs a UTC offset")
        _require(previous is None or moment >= previous, f"row {number}: out of chronological order")
        previous = moment
        key = (data["session_id"], data["turn_id"])
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if opening:
            exchanges.append(Opening(data["session_id"], data["turn_id"], data["task"]))
            continue
        exchanges.append(engine.Exchange(data["task"], data["action"], data["outcome"], data["correction"],
                                         data["session_id"], data["turn_id"]))
    return exchanges, duplicates


def segment_counts(path: str) -> dict[str, int]:
    """Rows per ``segment`` marker of an already validated history file (unmarked rows are not counted)."""
    found: Counter[str] = Counter()
    with open(path, encoding="utf-8") as source:
        for line in source:
            if line.strip():
                value = json.loads(line).get("segment")
                if value is not None:
                    found[value] += 1
    return dict(sorted(found.items()))


def _learned_keys(directory: Path) -> set[tuple[str, str]]:
    return {(event.get("session_id"), event.get("turn_id")) for event in impl._events(directory)
            if event.get("type") in (*impl._LEARN_EVENTS, "opening_seen")}


class Budget:
    """Judge wrapper: after ``limit`` calls it answers "" (unavailable), so the engine refuses and changes nothing."""

    def __init__(self, judge: Judge, limit: int) -> None:
        self.judge, self.limit, self.calls, self.exhausted = judge, limit, 0, False

    def __call__(self, prompt: str) -> str:
        if self.calls >= self.limit:
            self.exhausted = True
            return ""
        self.calls += 1
        return self.judge(prompt)


def _inside(path: Path, other: Path) -> bool:
    return path == other or path.is_relative_to(other) or other.is_relative_to(path)


def make_sandbox(text: str, config: Any) -> Path:
    """Create a new private sandbox directory; refuse a reused path or one overlapping the live setup."""
    path = Path(text)
    _require(path.is_absolute() and ".." not in path.parts, "sandbox: must be absolute without '..'")
    _require(not os.path.lexists(path), "sandbox: must not exist (a new sandbox per run)")
    parent = path.parent.lstat()
    _require(stat.S_ISDIR(parent.st_mode) and parent.st_uid == os.geteuid() and not parent.st_mode & 0o022,
             "sandbox: parent must be an existing directory of yours, not writable by others")
    target = Path(os.path.realpath(path.parent)) / path.name
    for other in (config.engine_root, config.root, Path(os.path.realpath(config.path)).parent):
        _require(not _inside(target, Path(os.path.realpath(other))), "sandbox: overlaps the live setup")
    os.mkdir(target, 0o700)
    return target


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return b""


def _logs(root: Path, project: str, scope: Any) -> dict[str, Path]:
    """The append-only evidence logs a bootstrap may extend: the project's and, when bound, the personal one."""
    logs = {"project": impl._project_dir(root, project) / "events.jsonl"}
    if isinstance(scope, str):
        logs["personal"] = impl._personal_dir(root, scope) / "events.jsonl"
    return logs


def _copy_log(source: Path, target: Path) -> dict[str, Any]:
    data = _bytes(source)
    _require(not data or data.endswith(b"\n"), "live log is being written; retry later")
    target.parent.mkdir(mode=0o700, parents=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return dict(size=len(data), sha256=_sha(data))


def _live_files(config: Any) -> dict[str, str | None]:
    """Digests of the live files an adoption must find unchanged besides the logs (absent: None)."""
    files = {"config": impl._project_dir(config.engine_root, config.project) / "config.json",
             "setups": config.engine_root / "setups.json"}
    return {name: _sha(path.read_bytes()) if path.exists() else None for name, path in files.items()}


def seed(config: Any, settings: dict[str, Any], sandbox: Path) -> tuple[Path, dict[str, Any]]:
    """Sandbox engine root holding a copy of the live evidence, enabled with the live model and scope settings,
    and the baseline: digests of exactly the live bytes copied."""
    root, project, scope = sandbox / "engine", config.project, settings.get("user_scope")
    target = _logs(root, project, scope)
    baseline: dict[str, Any] = dict(files=_live_files(config), logs={
        name: _copy_log(path, target[name]) for name, path in _logs(config.engine_root, project, scope).items()})
    engine.enable_project(root, project, model=settings["model"], max_output_tokens=settings["max_output_tokens"],
                          timeout=settings["timeout"], user_scope=scope if isinstance(scope, str) else None,
                          infer_personal=settings.get("infer_personal") is True,
                          adjudicator_model=settings.get("adjudicator_model"))
    marker = dict(schema=SCHEMA, project=project, engine_root=str(root))
    fd = os.open(sandbox / MARKER, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(marker, handle)
    return root, baseline


def _current(entry: dict[str, Any]) -> int:
    return int(entry["versions"][-1]["version"]) if entry["versions"] else 0


def screen_revivals(root: Path, project: str, before: list[dict[str, Any]], judge: Judge) -> int:
    """Withdraw, in the sandbox, every practice version learned here that is not judged distinct from each live
    withdrawal (the engine's own re-admission prompt). Fail closed: unclear, unscreened or no reply withdraws."""
    withdrawn = impl._withdrawals({entry["id"]: entry for entry in before}, {})
    known = {(entry["id"], entry.get("scope", "project")): _current(entry) for entry in before}
    new = [entry for entry in engine.list_practices(root, project) if entry["status"] == "active" and entry["versions"]
           and known.get((entry["id"], entry.get("scope", "project"))) != _current(entry)]
    if not new or not withdrawn:
        return 0
    pairs = [(entry["id"], dict(statement=entry["versions"][-1]["statement"],
                                applies_when=entry["versions"][-1]["applies_when"]), item)
             for entry in new for _, item in withdrawn]
    distinct: Counter[str] = Counter()
    config, directory = impl._config(root, project), impl._project_dir(root, project)
    for start in range(0, min(len(pairs), SCREEN_PAIRS), SCREEN_BATCH):
        batch = {f"p{n}": pair for n, pair in enumerate(pairs[start:start + SCREEN_BATCH], start=1)}
        payload = dict(pairs=[dict(id=key, candidate=c, withdrawn=w) for key, (_, c, w) in batch.items()])
        try:
            rows = impl._ask(directory, config, judge, "bootstrap_screen", impl._READMIT, payload).get("pairs")
        except Exception:  # noqa: BLE001 - unavailable or unusable: nothing in this batch counts as distinct
            continue
        for row in rows if isinstance(rows, list) else ():
            if isinstance(row, dict) and row.get("relation") == "distinct" and row.get("id") in batch:
                distinct[batch.pop(row["id"])[0]] += 1
    blocked = 0
    for entry in new:
        if distinct[entry["id"]] < len(withdrawn):
            blocked += engine.revoke_practice(root, project, practice_id=entry["id"], version=_current(entry),
                                              scope=entry.get("scope", "project"))
    return blocked


def _practice_counts(root: Path, project: str) -> dict[str, int]:
    return dict(Counter(f"{e.get('scope', 'project')}_{e['status']}" for e in engine.list_practices(root, project)))


def apply(bridge: str, history: str, sandbox_path: str, max_calls: int, judge: Judge | None = None) -> dict[str, Any]:
    """Learn the history into a new sandbox. ``judge`` replaces the configured OpenAI model in tests only."""
    _require(1 <= max_calls <= MAX_CALLS, f"--max-calls must be 1 to {MAX_CALLS}")
    config, settings = live(bridge)
    exchanges, duplicates = read_history(history, config.project, config.learn_opening)
    evaluator = None
    if judge is None:
        _require(bool(os.environ.get("OPENAI_API_KEY")), "OPENAI_API_KEY is not set (run through your secret runner)")
        from mnemostack.learning.openai import OpenAIResponsesEvaluator
        evaluator = OpenAIResponsesEvaluator(settings["model"], max_output_tokens=settings["max_output_tokens"],
                                             timeout=settings["timeout"], track_usage=True)
        judge = evaluator
    os.umask(0o077)
    sandbox = make_sandbox(sandbox_path, config)
    root, baseline = seed(config, settings, sandbox)
    project, directory = config.project, impl._project_dir(root, config.project)
    before = engine.list_practices(root, project)
    budget = Budget(judge, max_calls)
    statuses: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for exchange in exchanges:
        if budget.exhausted:
            statuses["not_processed"] += 1
        elif (exchange.session_id, exchange.turn_id) in _learned_keys(directory):
            statuses["already_recorded"] += 1
        elif isinstance(exchange, Opening):
            result = engine.learn_from_opening(root, project, session_id=exchange.session_id,
                                               turn_id=exchange.turn_id, task=exchange.task, judge=budget)
            statuses[f"opening_{result.status}"] += 1
            if result.status == "refused":
                reasons[result.reason] += 1
        else:
            result = engine.learn_from_exchange(root, project, exchange, judge=budget)
            statuses[result.status] += 1
            if result.status == "refused":
                reasons[result.reason] += 1
    blocked = screen_revivals(root, project, before, budget)
    usage = evaluator.usage() if evaluator is not None else None
    complete = (not budget.exhausted and not statuses["not_processed"] and not ERROR_REFUSALS & set(reasons)
                and not statuses["disabled"] and not statuses["opening_disabled"])
    scope = settings.get("user_scope")
    result = {name: dict(size=len(data := _bytes(path)), sha256=_sha(data))
              for name, path in _logs(root, project, scope).items()}
    receipt = dict(schema=SCHEMA + "/receipt", project=project, owner_uid=os.geteuid(),
                   user_scope_sha256=_sha(scope.encode()) if isinstance(scope, str) else None,
                   bridge=os.path.realpath(bridge), engine_root=str(config.engine_root),
                   engine=impl.engine_fingerprint(), baseline=baseline, result=result, complete=complete,
                   counts=dict(rows=len(exchanges), duplicate_rows=duplicates, results=dict(statuses),
                               refusal_reasons=dict(reasons), revival_blocked=blocked, judge_calls=budget.calls,
                               budget_exhausted=budget.exhausted, segments=segment_counts(history)))
    fd = os.open(sandbox / RECEIPT, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=1, sort_keys=True)
    return dict(mode="apply", complete=complete, receipt=str(sandbox / RECEIPT), sandbox=str(sandbox), rows=len(exchanges), duplicate_rows=duplicates,
                results=dict(statuses), refusal_reasons=dict(reasons), revival_blocked=blocked,
                judge_calls=budget.calls, budget_exhausted=budget.exhausted,
                tokens={k: usage[k] for k in ("input_tokens", "output_tokens")} if usage else None,
                practices_before=dict(Counter(f"{e.get('scope', 'project')}_{e['status']}" for e in before)),
                practices_after=_practice_counts(root, project))


def preview(bridge: str, history: str, max_calls: int) -> dict[str, Any]:
    """Validation and counts only: no model call, no write."""
    _require(1 <= max_calls <= MAX_CALLS, f"--max-calls must be 1 to {MAX_CALLS}")
    config, settings = live(bridge)
    exchanges, duplicates = read_history(history, config.project, config.learn_opening)
    known = _learned_keys(impl._project_dir(config.engine_root, config.project))
    recorded = sum((e.session_id, e.turn_id) in known for e in exchanges)
    return dict(mode="preview", rows=len(exchanges), duplicate_rows=duplicates, already_recorded_live=recorded,
                segments=segment_counts(history),
                to_submit=len(exchanges) - recorded, opening_rows=sum(isinstance(e, Opening) for e in exchanges), max_calls=max_calls, personal_scope="user_scope" in settings,
                practices_live=_practice_counts(config.engine_root, config.project))


def verify(sandbox_path: str, task_file: str, arm: str, show: bool, judge: Judge | None = None) -> dict[str, Any]:
    """The engine's ``before_action`` on one task in a bootstrap sandbox (never a live store)."""
    sandbox = Path(os.path.realpath(sandbox_path))
    marker = json.loads((sandbox / MARKER).read_text("utf-8"))
    _require(isinstance(marker, dict) and marker.get("schema") == SCHEMA
             and marker.get("engine_root") == str(sandbox / "engine"), "sandbox: not a bootstrap sandbox")
    task = Path(task_file).read_text("utf-8")
    _require(0 < len(task) <= 4000, "task: needs 1 to 4000 characters")
    result = engine.before_action(sandbox / "engine", marker["project"], task=task, arm=arm,  # type: ignore[arg-type]
                                  session_id=f"bootstrap-verify-{uuid.uuid4().hex}", judge=judge, trials=False)
    output: dict[str, Any] = dict(mode="verify", status=result.status, arm=result.arm,
                                  applicable=list(result.applicable), conditional=list(result.conditional),
                                  delivered=[f"{g.practice_id}@{g.version}" for g in result.guidance])
    if show:
        output["guidance"] = result.render()
    return output


def _markers(data: bytes) -> list[dict[str, Any]]:
    """The rows of a live project log that holds nothing but the engine's content-free ``opening_seen`` markers.

    Such a marker only stops one session's opening from being checked twice; no practice, decision or prompt reads
    it. Any other row, key or value is experience (or unknown) and refuses, so nothing is ever merged into it."""
    if data and not data.endswith(b"\n"):
        raise Retry("live log is being written; retry later")
    rows = []
    for number, line in enumerate(data.splitlines(), start=1):
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        _require(isinstance(row, dict) and row.keys() == _MARKER_KEYS and row["type"] == "opening_seen"
                 and type(row["seq"]) is int and row["seq"] == number and type(row["ts"]) is float
                 and all(isinstance(row[key], str) for key in _MARKER_KEYS - {"seq", "ts"})
                 and all(U._ID.fullmatch(row[key]) for key in ("session_id", "turn_id"))
                 and all(re.fullmatch(r"[0-9a-f]{64}", row[key]) for key in ("engine", "digest")),
                 "live project already has experience (more than opening markers); adoption never merges into it")
        rows.append(row)
    _require(len({row["session_id"] for row in rows}) == len(rows), "live opening markers are inconsistent")
    return rows


def _settled(config: Any, rows: list[dict[str, Any]]) -> None:
    """No learning may be queued, running or possibly unfinished. Read only (expired markers are left in place).

    An opening writes its marker before it is judged, and other clients keep their own queues, so the newest marker
    must also be older than any worker can live (``U._JOB_STALE`` exceeds the workers' alarm)."""
    now, key = time.time(), U._scope_key(config)
    busy = bool(U._queue(config, "json", "run"))
    for path in (U._signal(config), U._signal(config, key=key) if key else None):
        for item in path.iterdir() if path is not None else ():
            with contextlib.suppress(FileNotFoundError):
                busy = busy or bool(U._MARK.fullmatch(item.name)) and now - item.lstat().st_mtime <= U._JOB_STALE
    if busy or any(now - row["ts"] <= U._JOB_STALE for row in rows):
        raise Retry(f"a recent request may still be learning; retry {U._JOB_STALE} seconds after the last new session")


def _fresh(config: Any, settings: dict[str, Any], live_bytes: dict[str, bytes]) -> list[dict[str, Any]]:
    """An owner without experience: a project log empty or holding only settled opening markers (returned), and a
    personal log that only binds this project."""
    rows = _markers(live_bytes["project"])
    _settled(config, rows)
    name = impl._project_dir(config.engine_root, config.project).name
    for line in live_bytes.get("personal", b"").splitlines():
        event = json.loads(line)
        _require(event.get("type") == "member" and event.get("project") == name and event.get("bound") is True,
                 "personal store has experience or other projects (not a fresh owner)")
    setups = config.engine_root / "setups.json"
    if setups.exists():
        record = json.loads(setups.read_text("utf-8"))
        _require(isinstance(record, dict) and isinstance(record.get("projects"), dict)
                 and len(record["projects"]) == 1 and record.get("user_scope") == settings.get("user_scope"),
                 "engine root enrolls other projects or another owner")
    return rows


def _suffix(prefix: bytes, base: dict[str, Any], engine_id: str) -> tuple[bytes, Counter[str]]:
    """The sandbox's own appended events after the live baseline, checked as engine-written and continuous."""
    _require(prefix.endswith(b"\n") or not prefix, "sandbox log is torn")
    suffix, kinds = prefix[base["size"]:], Counter()
    seq = len(prefix[:base["size"]].splitlines())
    for line in suffix.splitlines():
        event = json.loads(line)
        seq += 1
        _require(isinstance(event, dict) and event.get("seq") == seq and event.get("engine") == engine_id,
                 "sandbox evidence is not continuous engine output")
        _require(event.get("type") != "member", "sandbox changed a membership (foreign authority)")
        kinds[str(event.get("type"))] += 1
    return suffix, kinds


def _follow(suffix: bytes, later: list[dict[str, Any]]) -> bytes:
    """The sandbox events as they continue a live log that gained ``later`` markers: only ``seq`` moves."""
    if not later or not suffix:
        return suffix
    events = [json.loads(line) for line in suffix.splitlines()]
    _require(not {row["session_id"] for row in later} & {event.get("session_id") for event in events},
             "a session in this sandbox was also recorded live after the run; a new run is needed (this check "
             "sent nothing)")
    return b"".join(json.dumps({**event, "seq": event["seq"] + len(later)}, ensure_ascii=False,
                               separators=(",", ":")).encode() + b"\n" for event in events)


def adoption_plan(bridge: str, sandbox_path: str) -> tuple[dict[str, Any], str, dict[str, bytes]]:
    """Everything an adoption would append, bound to the receipt and the current live state; its digest; and the
    exact bytes per log. Read only. Opening markers recorded live after the run stay in place, before the append."""
    config, settings = live(bridge)
    sandbox = Path(os.path.realpath(sandbox_path))
    raw = (sandbox / RECEIPT).read_bytes()
    receipt = json.loads(raw)
    _require(isinstance(receipt, dict) and receipt.get("schema") == SCHEMA + "/receipt", "sandbox: no receipt")
    _require(receipt["complete"] is True, "sandbox run is incomplete (budget, errors or unprocessed rows)")
    segments = receipt["counts"].get("segments", {})
    _require(not segments.get("analysis"), "sandbox-only analysis run (direct pairs that may precede an unread "
             "reversal); it is never adopted")
    _require(not (sandbox / ADOPTION).exists(), "sandbox was already adopted or attempted")
    scope = settings.get("user_scope")
    _require(receipt["project"] == config.project and receipt["engine_root"] == str(config.engine_root)
             and receipt["bridge"] == os.path.realpath(bridge), "receipt is for another project or bridge")
    _require(receipt["owner_uid"] == os.geteuid() and receipt["user_scope_sha256"] == (
        _sha(scope.encode()) if isinstance(scope, str) else None), "receipt is for another owner or scope")
    _require(receipt["engine"] == impl.engine_fingerprint(), "engine changed since the sandbox run")
    _require(_live_files(config) == receipt["baseline"]["files"], "live config or enrollment changed")
    live_logs = _logs(config.engine_root, config.project, scope)
    sandbox_logs = _logs(sandbox / "engine", config.project, scope)
    _require(live_logs.keys() == receipt["baseline"]["logs"].keys() == receipt["result"].keys(), "log set changed")
    live_bytes = {name: _bytes(path) for name, path in live_logs.items()}
    markers = _fresh(config, settings, live_bytes)
    logs, kinds, appends = {}, Counter(), {}
    for name, path in live_logs.items():
        base, result = receipt["baseline"]["logs"][name], receipt["result"][name]
        seeded, later = live_bytes[name][:base["size"]], live_bytes[name][base["size"]:]
        _require(_sha(seeded) == base["sha256"] and len(seeded) == base["size"] and (name == "project" or not later),
                 f"live {name} log changed since the sandbox was seeded")
        prefix = _bytes(sandbox_logs[name])[:result["size"]]
        _require(_sha(prefix) == result["sha256"], f"sandbox {name} log differs from its receipt")
        _require(prefix[:base["size"]] == seeded, f"sandbox {name} log does not extend the live log")
        suffix, found = _suffix(prefix, base, receipt["engine"])
        kinds.update(found)
        suffix = appends[name] = _follow(suffix, markers[len(seeded.splitlines()):] if later else [])
        logs[name] = dict(path=str(path), before_size=len(live_bytes[name]), before_sha256=_sha(live_bytes[name]),
                          append_size=len(suffix), after_sha256=_sha(live_bytes[name] + suffix))
    plan = dict(kind="adopt", project=config.project, sandbox=str(sandbox), receipt_sha256=_sha(raw), logs=logs,
                events=dict(sorted(kinds.items())), segmented_tail_rows=segments.get("tail", 0),
                live_opening_markers=len(markers))
    return plan, _sha(json.dumps(plan, sort_keys=True).encode()), appends


def _write_once(path: Path, value: dict[str, Any]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())


def _restore_bytes(logs: dict[str, dict[str, Any]]) -> bool:
    """Truncate every log back to its recorded size; True when each then matches its recorded digest."""
    ok = True
    for entry in reversed(list(logs.values())):
        path = Path(entry["path"])
        if path.exists():
            os.truncate(path, entry["before_size"])
        ok = ok and _sha(_bytes(path)) == entry["before_sha256"]
    return ok


def _engine_lock(config: Any, settings: dict[str, Any]) -> Any:
    scope = settings.get("user_scope")
    return impl._locked_all(impl._project_dir(config.engine_root, config.project),
                            impl._personal_dir(config.engine_root, scope) if isinstance(scope, str) else None)


def adopt(bridge: str, sandbox_path: str, approve: str | None) -> dict[str, Any]:
    """Preview by default. With the previewed digest, append the sandbox evidence to the live logs under the engine
    locks, project log first; any failure truncates them back to the exact previous bytes."""
    plan, digest, _ = adoption_plan(bridge, sandbox_path)
    if approve is None:
        return dict(mode="adopt-preview", digest=digest, events=plan["events"],
                    segmented_tail_rows=plan["segmented_tail_rows"],
                    live_opening_markers=plan["live_opening_markers"],
                    append_bytes={name: entry["append_size"] for name, entry in plan["logs"].items()})
    stale = "approval digest does not match the current plan; preview again"
    if approve != digest:
        raise Retry(stale)
    config, settings = live(bridge)
    try:
        with _engine_lock(config, settings):
            plan, digest, appends = adoption_plan(bridge, sandbox_path)
            if approve != digest:
                raise Retry(stale)
            # One attempt per sandbox, recorded before any live write.
            _write_once(Path(plan["sandbox"]) / ADOPTION, dict(plan=plan, digest=digest))
            try:
                for name, entry in plan["logs"].items():
                    fd = os.open(entry["path"], os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(appends[name])
                        handle.flush()
                        os.fsync(handle.fileno())
                    _require(_sha(_bytes(Path(entry["path"]))) == entry["after_sha256"], "append did not verify")
            except BaseException:
                restored = _restore_bytes(plan["logs"])
                raise Refused("adoption failed; live logs restored to their previous bytes" if restored else
                              "adoption failed and the live logs could not be restored; stop the hooks and run "
                              "restore") from None
    except impl._Refusal as refusal:
        raise Retry(f"live store {refusal.reason}; nothing was written") from None
    return dict(mode="adopt", digest=digest, adopted=True, events=plan["events"],
                practices=_practice_counts(config.engine_root, config.project))


def restore(bridge: str, sandbox_path: str, approve: str | None) -> dict[str, Any]:
    """Undo an adoption exactly, only while the live logs are still exactly what it produced (nothing after it)."""
    config, settings = live(bridge)
    sandbox = Path(os.path.realpath(sandbox_path))
    record = json.loads((sandbox / ADOPTION).read_bytes())
    plan = record["plan"]
    live_logs = _logs(config.engine_root, config.project, settings.get("user_scope"))
    recorded_paths = {name: entry["path"] for name, entry in plan["logs"].items()}
    expected_paths = {name: str(path) for name, path in live_logs.items()}
    _require(plan["project"] == config.project and recorded_paths == expected_paths,
             "adoption record is for another setup")

    def check() -> None:
        for name, entry in plan["logs"].items():
            _require(_sha(_bytes(Path(entry["path"]))) == entry["after_sha256"],
                     f"live {name} log changed after the adoption (or it was not applied); withdraw practices "
                     "individually with revoke_practice instead")
    check()
    digest = _sha(json.dumps(dict(kind="restore", adoption=record["digest"]), sort_keys=True).encode())
    if approve is None:
        return dict(mode="restore-preview", digest=digest)
    _require(approve == digest, "approval digest does not match; preview again")
    try:
        with _engine_lock(config, settings):
            check()
            _require(_restore_bytes(plan["logs"]), "restore did not verify; stop the hooks and inspect the logs")
    except impl._Refusal as refusal:
        raise Refused(f"live store {refusal.reason}; nothing was changed") from None
    return dict(mode="restore", restored=True, practices=_practice_counts(config.engine_root, config.project))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preview", "apply"):
        item = sub.add_parser(name)
        item.add_argument("--bridge", required=True, help="the enrolled project's absolute bridge.json")
        item.add_argument("--history", required=True, help="chronological JSONL of correction exchanges")
        item.add_argument("--max-calls", type=int, default=200, help=f"judge call budget (1 to {MAX_CALLS})")
        if name == "apply":
            item.add_argument("--sandbox", required=True, help="new absolute directory for the sandbox")
            item.add_argument("--learn-into-sandbox", action="store_true", required=True,
                              help="explicit consent to call the configured model and learn in the sandbox")
    item = sub.add_parser("verify")
    item.add_argument("--sandbox", required=True)
    item.add_argument("--task-file", required=True)
    item.add_argument("--arm", choices=("treatment", "control"), default="treatment")
    item.add_argument("--show", action="store_true", help="also print the rendered guidance")
    for name in ("adopt", "restore"):
        item = sub.add_parser(name)
        item.add_argument("--bridge", required=True)
        item.add_argument("--sandbox", required=True)
        item.add_argument("--approve", metavar="DIGEST", help="the digest printed by the preview of this command")
    args = parser.parse_args(argv)
    try:
        if args.command == "preview":
            output = preview(args.bridge, args.history, args.max_calls)
        elif args.command == "apply":
            output = apply(args.bridge, args.history, args.sandbox, args.max_calls)
        elif args.command == "adopt":
            output = adopt(args.bridge, args.sandbox, args.approve)
        elif args.command == "restore":
            output = restore(args.bridge, args.sandbox, args.approve)
        else:
            output = verify(args.sandbox, args.task_file, args.arm, args.show)
    except (Refused, OSError, ValueError, KeyError) as error:
        message = str(error) if isinstance(error, Refused) else type(error).__name__
        print(json.dumps(dict(refused=message)), file=sys.stderr)
        return 2
    print(json.dumps(output, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
