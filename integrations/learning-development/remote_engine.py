#!/usr/bin/env python3
"""Remote engine for ``client_hook.py`` over a private Unix socket.

The engine host (for example WSL) runs ``serve``. The host of the client (Claude Code or Antigravity) reaches
it through an OpenSSH remote Unix-socket forward (``ssh -R <client socket>:<engine socket>``) that the owner
starts. No TCP is opened here, and nothing here starts SSH.

Trust split:
- The client host keeps transcripts, secret hashes and the secret screen. It sends only the already masked
  and bounded prompt of one turn, its session ID and turn ID, plus the binding it expects.
- The engine host pins ``engine_root``, ``project``, ``client`` and ``account`` in its own private config.
  One socket serves exactly one binding. Reported commands and relative paths are data, never instructions to execute or open files. A request with an
  unknown or missing field, an unknown op, a binding that differs from the pinned one, a malformed value or
  more than ``MAX_REQUEST`` bytes is refused. Only the socket owner (checked by ``SO_PEERCRED``) is served.

Read-only by default: ``enabled`` and ``before`` (``before_action`` with ``turn_id=None`` and
``record_turn_id``, as the local read-only path). The session arm comes from the server's ``control_share``; a
control session gets no guidance text.

Reverse learning (``"learning": true`` in the server config, default off, needs ``control_share`` 0 and a
private ``state_directory``): a ``before`` that the client marks ``learn`` (an attributed turn of a client with
``human_attribution``) also gets an unguessable one-use token bound to the session, the turn, the session's turn
index (every ``before`` of the session counts) and the digest of the task as received. ``learn`` needs the prior turn's token
and the next turn's token of the same session, the prior task and the correction matching their digests; it
queues ``learn_from_exchange`` with the turn ID from the token. ``observe`` needs the turn's token and uses the
decision ID the server stored for it, once. The session's first ``before`` may carry an opening change only
when the client says so too. Jobs run in the existing ``universal_hook`` queue and worker (``drain``). Tokens
live in server memory only: after a restart every pending exchange is refused.

Trials (``"trial_enabled": true`` in the server config, default off, only on a learning server): a ``before``
that carries ``"trials": true`` runs ``before_action`` with ``trials=True`` only for a trusted turn (server learning,
client ``learn``, treatment arm). Any other turn runs with trials off.

Command outcomes (``"outcomes_enabled": true`` in the server config, default off, only on a learning server;
optional ``outcome_model`` only with it): a ``before`` that carries ``"outcomes": true`` binds the trusted turn's
token to one ``outcome`` report. ``outcome`` sends that token, the task as sent in ``before`` and the turn's
command steps, each exactly ``{"text", "exit", "failed", "tool_success"}`` with a positively known result.
Only to a ``before`` with ``"outcomes": true`` the result adds ``"outcomes"``: whether its token is bound to a report.
No other request field authorizes a report; a token issued without that acknowledgment is refused for it.
Claude Code and Antigravity may request "patch_excerpts" with outcomes. Only a server opted into both may grant a turn
bounded edit evidence, and only with a successful check after the edits. No transcript or command output.
The server rebuilds canonical steps and queues the existing background ``outcome`` engine job with the
token's turn ID, once per token. A marked receipt lets the client bundle its plain observation with
the report. Only the server may attach verified edit evidence to that observation. Trials are reconciled in that job only when the token's turn also had trials
authorized on both sides.

Decision checks judged on the reply (client opt-in ``decision_check_replies``): a ``before`` that carries
``"decision_check": true`` gets one more result key, ``"decision_check"``: true only when the turn is trusted, got a
token and its own decision has a conditional offer of a learned decision check. It is a boolean, never practice
content; the token still binds the one ``observe`` to that turn and decision. No server setting changes.

Previous task context (client opt-in ``previous_task_context``): a ``before`` may carry ``prior_token`` and
``previous_task`` together. The server uses the text only as selection context for a trusted, non-opening turn of a
learning server, when the token is live, of the same session, issued for the immediately preceding turn, within the
age limit, and the text matches its digest; each prior token gives context once, apart from its learning use.
Otherwise the pair is ignored. Nothing is stored and no extra call is made.

trials, outcomes, patch_excerpts, learn_opening, decision_check, prior_token, previous_task and outcome.observation are optional; a
request without them is the unchanged protocol 3 request, and an older server refuses them (fail closed).

The client side (``call``) never caches and never falls back: any failure returns None and the hook goes on
without guidance. See REMOTE.md.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import importlib.util
import json
import os
import pwd
import re
import secrets
import shlex
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

PROTOCOL = 3
SERVER_SCHEMA = "learning-remote-engine/1"
MAX_REQUEST = 128 * 1024  # One learn request: four bounded, masked texts.
MAX_RESPONSE = 64 * 1024
READ_SECONDS = 2.0  # A connected peer must send its whole request within this time.
CLIENT_SECONDS = 22.0  # Below the hook's own 25 s alarm; before_action may call the judge model.
CLIENTS = {"claude-code": "cc", "antigravity": "agy"}
_TURN = re.compile(r"t[0-9]{1,9}")
_ACCOUNT = re.compile(r"[a-z_][a-z0-9_.-]{0,31}")
_TOKENS = 4096  # Most recent turn tokens (and sessions) a learning server keeps; older ones are refused.
_BASE = {"v", "op", "account", "client", "project"}
_FIELDS = {"enabled": _BASE,
           "before": _BASE | {"session_id", "turn_id", "task", "opening", "learn"},
           "learn": _BASE | {"session_id", "prior_token", "token", "task", "action", "outcome", "correction"},
           "observe": _BASE | {"session_id", "token", "action", "outcome"},
           "outcome": _BASE | {"session_id", "token", "task", "steps"}}
# Optional per op; without them it is the unchanged protocol 3 request.
_EXTRA = {"before": {"trials", "outcomes", "patch_excerpts", "decision_check", "prior_token", "previous_task",
                     "learn_opening", "command_exits"},
          "outcome": {"observation", "partial"}}
_STEP_KEYS = {"text", "exit", "failed", "tool_success"}  # One command step of an outcome report: nothing else.
_SERVER_REQUIRED = {"schema", "enabled", "socket", "engine_root", "project", "client", "account"}
_ROUTER = {"router_pin", "router_state", "source_root"}
_PARENT = {"workspace_config", "workspace_proof"}
_SERVER_OPTIONAL = {"control_share", "learning", "state_directory", "trial_enabled", "outcomes_enabled",
                    "outcome_model", "patch_excerpts", "learn_opening", "command_exits"} | _ROUTER | _PARENT
# command_exits: opt-in name of the one authenticated client command transport (``mcp__<server>__<tool>``) whose
# observed process exits a claude-code client may report as integers, per turn, under its token grant.
_TRANSPORT = re.compile(r"mcp__[A-Za-z0-9-]+(?:_[A-Za-z0-9-]+)*__[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*")
_DRAIN: dict[str, Any] = {}  # The drain process's own loaded server config (binding and trial opt-in).
_REPLY_MARGIN = 1.0  # Seconds of CLIENT_SECONDS kept for writing the reply after method selection and the judge.
_MARKS = ("***", "[truncated]")  # Plus the bridge's masked, withheld and outcome-notice markers.


def _bridge() -> Any:
    """``universal_hook.py`` next to this file (shared with ``client_hook.py`` when it is already loaded)."""
    name = "_mnemostack_universal_hook"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().with_name("universal_hook.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("universal_hook.py not found")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def account() -> str:
    return pwd.getpwuid(os.geteuid()).pw_name


def _private_socket(path: Path) -> bool:
    """A socket owned by this user, unreadable by others, in a private directory owned by this user."""
    try:
        info, parent = path.lstat(), path.parent.lstat()
    except OSError:
        return False
    return (stat.S_ISSOCK(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077
            and stat.S_ISDIR(parent.st_mode) and parent.st_uid == os.geteuid() and not parent.st_mode & 0o077)


def _read_line(conn: socket.socket, limit: int) -> bytes | None:
    """One newline-terminated message of at most ``limit`` bytes and nothing after it, or None."""
    timeout = conn.gettimeout()
    deadline = time.monotonic() + timeout if timeout is not None else None
    data = b""
    while b"\n" not in data:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("message deadline exceeded")
            conn.settimeout(remaining)
        chunk = conn.recv(4096)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("message deadline exceeded")
        if not chunk:
            return None
        data += chunk
        if len(data) > limit + 1:
            return None
    line, _, rest = data.partition(b"\n")
    return line if not rest and len(line) <= limit else None


# ---------------------------------------------------------------- client side

def call(socket_path: Path, binding: dict[str, str], op: str, **fields: Any) -> Any:
    """Result of one op from the remote engine, or None on any failure (no retry, no cache, no fallback)."""
    if os.geteuid() == 0 or not socket_path.is_absolute() or not _private_socket(socket_path):
        return None
    request = {"v": PROTOCOL, "op": op, **binding, **fields}
    payload = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
    if len(payload) > MAX_REQUEST:
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(CLIENT_SECONDS)
            conn.connect(str(socket_path))
            conn.sendall(payload)
            conn.shutdown(socket.SHUT_WR)
            line = _read_line(conn, MAX_RESPONSE)
        reply = json.loads(line.decode("utf-8")) if line is not None else None
    except (OSError, ValueError):
        return None
    if not isinstance(reply, dict) or reply.get("ok") is not True or set(reply) != {"ok", "result"}:
        return None
    return reply["result"]


# ---------------------------------------------------------------- server side

def _router_source(state: str, root: str) -> tuple[dict[str, Any], tuple[Path, ...], str]:
    """Proof of one enrolled project: a direct workspace child or a Git root bound under an approved tree.

    The engine registry entry selects the path, never the config or a client. client_source then proves the
    same entry again (tree scope, identity, enrollment), so a revoked tree or a mode change refuses."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import universal_router as router

    base, path = router._canonical(state), router._canonical(root)
    data = router.workspace_binding(base)[0]
    engine = base / "engine"
    router._private(engine, directory=True)
    router._private(engine / router.S.ENROLLMENTS)
    registry, _ = router.S._registry(engine)
    entry = (registry or {}).get("projects", {}).get(router._child(base, path, data).project)
    router._require(isinstance(entry, dict) and entry.get("project_root") == root)
    tree = "tree" in entry
    source = router.client_source(base, path, root, tree=tree)
    guards = (Path(data["workspace"]), path.parent)
    if not tree:
        return source, guards, ""
    scope = entry["tree"]
    return source, (*guards, Path(scope["root"])), "tree:" + _bridge()._digest(json.dumps(scope, sort_keys=True))


def _validate_router(data: dict[str, Any]) -> str:
    source, guards, mode = _router_source(data["router_state"], data["source_root"])
    if _PARENT.intersection(data):  # Tree children only through an aliases channel; validate_child re-proves both.
        import remote_router
        remote_router.validate_child(data, source, tree=bool(mode))
    if (source["router_pin"] != data["router_pin"] or source["project"] != data["project"]
            or str(source["engine_root"]) != data["engine_root"]):
        raise ValueError("router source mismatch")
    for folder in (Path(data["socket"]).parent,
                   *([Path(data["state_directory"])] if "state_directory" in data else [])):
        info = folder.lstat()
        if (folder.resolve(strict=True) != folder or not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.geteuid() or info.st_mode & 0o077
                or any(folder.is_relative_to(guard) for guard in guards)):
            raise ValueError("unsafe remote directory")
    # Preserve the reviewed client pin, but never reuse a server's tokens or queue across a project disable.
    receipt = source["bridge_state"].parent / "disabled.json"
    try:
        info = receipt.lstat()
    except FileNotFoundError:
        return mode
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("unsafe disable receipt")
    return f"{info.st_ino}:{info.st_ctime_ns}{mode}"


def _live(server: dict[str, Any]) -> bool:
    """Recheck the local pin and the original authorization, even after a blocking call."""
    if "proof" not in server:
        return True
    try:
        path = server["bridge"].path
        raw = _bridge()._private_file(path, _bridge()._MAX_CONFIG)
        if raw is None or path.stat().st_mode & 0o077:
            return False
        return _bridge()._digest(raw.decode()) + _validate_router(json.loads(raw)) == server["proof"]
    except Exception:  # noqa: BLE001 - missing, malformed or unavailable source prevents all access
        return False


def load_server(config_path: str) -> dict[str, Any] | None:
    U = _bridge()
    path = Path(config_path)
    if not path.is_absolute():
        return None
    raw = U._private_file(path, U._MAX_CONFIG)
    if raw is None or path.stat().st_mode & 0o077:
        return None
    data = json.loads(raw.decode("utf-8"))
    if (not isinstance(data, dict) or not _SERVER_REQUIRED <= data.keys()
            or data.keys() - _SERVER_REQUIRED - _SERVER_OPTIONAL or data["schema"] != SERVER_SCHEMA
            or data["enabled"] is not True or data["client"] not in CLIENTS):
        return None
    if not isinstance(data["project"], str) or not U._ID.fullmatch(data["project"]):
        return None
    if not isinstance(data["account"], str) or not _ACCOUNT.fullmatch(data["account"]):
        return None
    share = data.get("control_share", 0.0)
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.0 <= share <= 1.0:
        return None
    for key in ("socket", "engine_root"):
        if not isinstance(data[key], str) or not os.path.isabs(data[key]):
            return None
    learning = data.get("learning", False)  # Explicit server authorization for reverse learning.
    proof = {}
    if (_ROUTER | _PARENT).intersection(data):
        try:
            proof["proof"] = U._digest(raw.decode()) + _validate_router(data)
        except Exception:  # noqa: BLE001 - partial and stale bindings are never treated as legacy
            return None
    state = Path(os.devnull)
    if not isinstance(learning, bool) or learning != ("state_directory" in data):
        return None
    openings = data.get("learn_opening", False)
    if not isinstance(openings, bool) or (openings and not (learning and proof)):
        return None
    if learning:  # A dedicated non-control channel with its own private job queue.
        if share or not isinstance(data["state_directory"], str) or not os.path.isabs(data["state_directory"]):
            return None
        state = U._private_dir(Path(os.path.realpath(data["state_directory"]))
                               / U._digest("remote", data["client"], data["project"], *proof.values()))
    trials = data.get("trial_enabled", False)  # Explicit server opt-in, only on top of reverse learning.
    if not isinstance(trials, bool) or (trials and not learning):
        return None
    outcomes = data.get("outcomes_enabled", False)  # Explicit server opt-in, only on top of reverse learning.
    if not isinstance(outcomes, bool) or (outcomes and not learning):
        return None
    patches = data.get("patch_excerpts", False)
    if not isinstance(patches, bool) or (patches and not outcomes):
        return None
    exits = data.get("command_exits", "")
    if exits != "" and not (isinstance(exits, str) and _TRANSPORT.fullmatch(exits) and outcomes
                            and data["client"] == "claude-code"):
        return None
    model = data.get("outcome_model")  # Background outcome steps only, and only with outcomes.
    if model is not None and not (outcomes and isinstance(model, str) and U._MODEL_ID.fullmatch(model)):
        return None
    engine = Path(os.path.realpath(data["engine_root"]))
    # The bridge config serves the engine boundary and the job queue only: no project root or transcripts here.
    # Trials stay off in it: a turn or an outcome job turns them on only when both sides authorized them.
    bridge = U._Config(path, Path(os.devnull), data["project"], engine, state, float(share),
                       Path(os.devnull), frozenset(), False, outcomes=outcomes, outcome_model=model,
                       learn_opening=openings)
    return {"socket": Path(data["socket"]), "binding": {"account": data["account"], "client": data["client"],
                                                        "project": data["project"]}, "bridge": bridge,
            "learning": learning, "trials": trials, "outcomes": outcomes, "patch_excerpts": patches,
            "command_exits": exits, "tokens": {}, "sessions": {}, **proof}


def _text(value: Any, limit: int) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit + len(" [truncated]")


def _spawn(server: dict[str, Any], job: dict[str, Any]) -> None:
    """Queue one fixed engine job in the server's own queue and start a detached ``drain`` worker."""
    U = _bridge()
    if "proof" in server:
        if not _live(server):
            raise ValueError("stale binding")
        job = {**job, "proof": server["proof"]}
    jobs = U._private_dir(server["bridge"].state / "jobs")
    if job["op"] in U._LEARNING:
        job = {**job, "mark": U._mark(server["bridge"])}  # Shared with local hooks on this engine root and project.
    try:
        U._write_private(jobs / f"{time.time_ns()}-{os.getpid()}-{job['op']}.json", job)
    except BaseException:
        U._unmark(server["bridge"], job.get("mark"))
        raise
    subprocess.Popen([sys.executable, "-IB", os.path.abspath(__file__), "drain", "--config",
                      str(server["bridge"].path), "--proof", server.get("proof", "")],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)


def _count(server: dict[str, Any], session: str) -> int:
    """This session's turn index: every ``before`` of the session counts, with or without a token, so a token
    pair is adjacent only when no other turn came between them. A restart starts again from no session."""
    sessions = server["sessions"]
    index = sessions.pop(session, 0) + 1
    sessions[session] = index
    while len(sessions) > _TOKENS:
        sessions.pop(next(iter(sessions)))
    return index


def _edit_observation(token: Any) -> bool:
    """Capability hint on an opaque receipt, never authority. Legacy token_urlsafe cannot contain a dot."""
    return isinstance(token, str) and re.fullmatch(r"eo1\.[A-Za-z0-9_-]{43}", token) is not None


def _issue(server: dict[str, Any], session: str, turn: str, task: str, decision: Any, observable: bool,
           index: int, outcome: bool, trials: bool, patches: bool = False, exits: bool = False,
           method: dict[str, str] | None = None) -> str:
    U = _bridge()
    token, tokens = secrets.token_urlsafe(32), server["tokens"]
    if patches and outcome and observable and decision:
        token = "eo1." + token
    tokens[token] = {"session": session, "turn": turn, "digest": U._digest(task), "decision": decision,
                     "observable": observable, "at": time.time(), "index": index, "spent": set(),
                     "outcome": outcome, "trials": trials, "patch_excerpts": patches,
                     **({"command_exits": True} if exits else {}),
                     # Private receipt of a projected method in this exact reply: decision and stamp only. Never sent,
                     # never proof of delivery (protocol 3 has no acknowledgment).
                     **({"method": method} if method else {})}
    while len(tokens) > _TOKENS:
        tokens.pop(next(iter(tokens)))
    return token


def _native(server: dict[str, Any]) -> Any:
    """Native destination bridge of this pinned learning server, derived only from its private config and the router
    registry, never from a request; None unless provably the same project, engine, source root and bridge state with
    the owner's method-sharing file present. The queue bridge (devnull root and sessions) is never elevated."""
    U = _bridge()
    if not ("proof" in server and server["learning"] and server["trials"] and server["outcomes"]):
        return None
    try:
        path = server["bridge"].path
        raw = U._private_file(path, U._MAX_CONFIG)
        if raw is None or path.stat().st_mode & 0o077:
            return None
        data = json.loads(raw.decode("utf-8"))
        if not _ROUTER <= data.keys() or U._digest(raw.decode()) + _validate_router(data) != server["proof"]:
            return None
        source = _router_source(data["router_state"], data["source_root"])[0]
        native = U._load(str(source["bridge_state"].parent / "bridge.json"), make_state=False)
        engine = source["engine_root"]
        if (native is None or source["router_pin"] != data["router_pin"] or source["project"] != data["project"]
                or native.project != data["project"] or native.engine_root != engine
                or engine != server["bridge"].engine_root
                or native.root != Path(os.path.realpath(data["source_root"]))
                or native.path != engine.parent / "projects" / native.project / "bridge.json"
                or native.verified_channel or native.session_only
                or not (engine.parent / "method-sharing.json").is_file()):
            return None
        return native
    except Exception:  # noqa: BLE001 - an unprovable binding only means no projection
        return None


def _method_current(server: dict[str, Any], native: Any, projection: Any, task: str) -> bool:
    """Second live recheck of a selected projection just before its reply: server binding, native destination, grant
    generation and the exact receipt under the projection's own guard. Sequential locks only, never nested."""
    try:
        import method_ledger as ledger  # Importable: _native put this directory on sys.path.

        if not _live(server) or _native(server) != native:
            return False
        with ledger._owner(native.engine_root.parent, projection.owner, True) as (_, _, generation):
            if generation != projection.generation:
                return False
        with projection.guard(native, task) as valid:
            current = valid is True
        return current and _live(server)
    except Exception:  # noqa: BLE001 - stale or unprovable: withhold
        return False


def _before(server: dict[str, Any], session: str, request: dict[str, Any], *,
            validate_only: bool = False) -> tuple[bool, Any]:
    U, cfg = _bridge(), server["bridge"]
    turn, task, opening, learn = request["turn_id"], request["task"], request["opening"], request["learn"]
    trials, outcomes = request.get("trials", False), request.get("outcomes", False)
    patches = request.get("patch_excerpts", False)
    if "patch_excerpts" in request and (patches is not True or outcomes is not True):
        return False, "value"
    transport = request.get("command_exits")
    # Shape only: routers validate with a stub server. The grant below needs this server's own claude-code opt-in.
    if "command_exits" in request and (not isinstance(transport, str) or not _TRANSPORT.fullmatch(transport)
                                       or outcomes is not True):
        return False, "value"
    checks = request.get("decision_check", False)
    paired = ("prior_token" in request, "previous_task" in request)
    if "learn_opening" in request and (request["learn_opening"] is not True or opening is not True
                                      or learn is not True or any(paired)):
        return False, "value"
    if paired != (False, False) and not (paired == (True, True) and isinstance(request["prior_token"], str)
                                         and _text(request["previous_task"], U._MAX_TASK)):
        return False, "value"
    if not (isinstance(turn, str) and _TURN.fullmatch(turn) and _text(task, U._MAX_TASK)
            and isinstance(opening, bool) and isinstance(learn, bool) and isinstance(trials, bool)
            and isinstance(outcomes, bool) and isinstance(checks, bool)):
        return False, "value"
    if validate_only:
        return True, None
    started = time.monotonic()
    if patches and any(t["session"] == session and t["turn"] == turn for t in server["tokens"].values()):
        return False, "token"  # A repeated before cannot mint a second edit grant for the same turn.
    arm = U._session_arm(cfg, session)  # The server's control_share, never the client's.
    index = _count(server, session) if server["learning"] else 0
    # Bilateral per turn: the server authorizes learning and the client marks this turn as attributed.
    trusted = server["learning"] and learn and arm == "treatment"
    # Diagnostic only. A false client flag gives no reason for the client's decision.
    reason = None
    if not server["learning"]:
        reason = "server_disabled"
    elif arm != "treatment":
        reason = "server_control"
    elif not learn:
        reason = "client_declined"
    # An opening change is recorded only when the client and the server both see the session's first prompt.
    opening = trusted and opening and index == 1
    # In-memory counters can reset on restart or eviction. Spend the first opportunity durably,
    # including on untrusted or withheld prompts. A later prompt invalidates an outstanding job.
    receipt = None
    if cfg.learn_opening and "proof" in server:
        folder = U._private_dir(cfg.state / "sessions")
        path = folder / (U._digest(cfg.project, session) + ".json")
        if opening and turn == "t1" and request.get("learn_opening") is True and not path.exists():
            receipt = path
        U._write_private(path, {"seen": True})
    # Trials need the client's request for this turn, the server's opt-in and a trusted turn; else off for it.
    trials = trusted and trials and server["trials"]
    engine_cfg = replace(cfg, trial_enabled=True) if trials else cfg
    # One outcome report needs the client's request for this turn, the server's opt-in and a trusted turn.
    outcome = trusted and outcomes and server["outcomes"]
    # Previous task as selection context: bilateral (trusted learning turn), never on an opening, and only when the
    # prior token proves the immediately preceding turn of this session with the same text. Spent once per token,
    # separately from its one-shot learning use.
    previous = None
    if paired[0] and trusted and not opening and index > 1:
        prior = _token(server, request["prior_token"], session)
        if (prior is not None and prior["index"] == index - 1 and prior["turn"] != turn
                and "context" not in prior["spent"] and U._digest(request["previous_task"]) == prior["digest"]):
            prior["spent"].add("context")
            previous = U.safe(request["previous_task"], U._MAX_TASK)
    # Older learning still pending here or in any local hook on this engine root and project: no stale guidance.
    withheld = U._learning_pending(cfg)
    if not _live(server):
        return False, "binding"
    # Approved portable method for an attributed trial-and-outcome turn with an unchanged screened request. Selection
    # (lexical, or a bounded semantic call) runs here, outside every lock; nothing is cached or replayed.
    projection = native = offer = projected = None
    if (trusted and trials and outcome and not withheld and len(task) <= U._MAX_TASK
            and task == U.safe(task, U._MAX_TASK)
            and not any(m in task for m in (*_MARKS, U._MASKED, U._WITHHELD, U._OUTCOME_NOTICE))
            and U._engine(cfg, "screen", values=[task]) is False):
        native = _native(server)
        if native is not None:
            import method_projection  # Same directory, on sys.path via _native.

            projection = method_projection.prepare(native, task,
                                                   deadline=started + CLIENT_SECONDS - _REPLY_MARGIN)
            if projection is not None and not _live(server):
                return False, "binding"
    snapshot = U._engine(cfg, "state") if "proof" in server and not withheld else None
    with U._marked(cfg, not withheld and opening) as finish:  # Pending until a detected change is queued.
        if projection is not None:
            from mnemostack.learning import universal

            # Guard admission only after this prompt's own marker is gone and the binding is still live.
            offer = projection.offer(native, task, lambda: finish() and _live(server))
            projected = universal.projection_id(cfg.project, offer)
        before = None if withheld else U._engine(engine_cfg, "before", task=U.safe(task, U._MAX_TASK),
                                                 session_id=session, arm=arm, turn_id=turn if opening else None,
                                                 record_turn_id=turn, remote_observation_eligible=trusted,
                                                 **({"remote_observation_reason": reason} if reason else {}),
                                                 **({"previous_task": previous} if previous else {}),
                                                 **({"projection": offer, "method_stamp": projection.stamp}
                                                    if offer is not None else {}))
        queued = False
        if before is not None and before[5] is not None:
            _spawn(server, {"op": "change", "kwargs": before[5]})  # Validated by this server's own worker.
            queued = True
    if before is None and not withheld:
        return False, "engine"
    decision, _, applicable, context, conditional = before[:5] if before else (None, None, [], "", [])
    if "proof" in server and context and (snapshot is None or snapshot != U._engine(cfg, "state")):
        return False, "stale"
    due = (receipt is not None and not queued and not withheld and before is not None
            and len(before) > 10 and before[10] is True and before[1] == "treatment" and before[5] is None
            and len(task) <= U._MAX_TASK and task == U.safe(task, U._MAX_TASK)
            and not any(m in task for m in ("***", U._MASKED, U._WITHHELD, "[truncated]", U._OUTCOME_NOTICE))
            and U._engine(cfg, "screen", values=[task]) is False and U._engine(cfg, "enabled") is True
            and snapshot is not None and (context or snapshot == U._engine(cfg, "state")) and _live(server))
    grant = bool(outcome and patches and not withheld and server.get("patch_excerpts") is True)
    # Typed exits only for the exact transport this server opted into; any other name is simply not granted.
    exits = bool(outcome and transport and server.get("command_exits") == transport)
    # Only a projection the engine actually selected and rendered whole into this reply's context.
    selected = bool(offer is not None and trusted and decision and before is not None and (projected, 1) in before[6]
                    and context.strip() and context == before[3])
    token = (_issue(server, session, turn, task, decision, bool(applicable or conditional), index, outcome, trials, grant,
                    exits, dict(decision=decision, stamp=projection.stamp) if selected else None)
             if trusted else None)
    context = context if arm == "treatment" else ""
    if selected and not _method_current(server, native, projection, task):
        server["tokens"].pop(token, None)  # Withhold the mixed reply and its receipt; never recompute.
        return False, "stale"
    if due:  # Only after the final recheck, so this prompt's own opening job never blocks it.
        data = dict(session_id=session, turn_id=turn, task=task.strip())
        at = time.time()
        U._write_private(receipt, {"seen": True, "opening": U._opening_key(cfg, **data, at=at)})
        _spawn(server, {"op": "opening", "at": at, "kwargs": data})
    if queued and token and arm == "treatment":
        # The fixed host status for this trusted opening turn's queued change, in band and only after the stale
        # check: a current client splits the exact prefix off (every engine render starts with a fixed header, never
        # this text); an older client shows it as host text. No other payload, field or call.
        context = U._CHANGE_STATUS + ("\n\n" + context if context else "")
    result = {"decision_id": decision, "applicable": applicable, "conditional": conditional,
              "context": context, "withheld": withheld, "token": token}
    if outcomes is True:  # Consent acknowledgment, only to a client that asked: whether the token may report.
        result["outcomes"] = bool(outcome and token)
    if patches:
        result["patch_excerpts"] = bool(grant and token)
    if transport is not None:  # Only to a client that asked: whether this token may carry that transport's exits.
        result["command_exits"] = bool(exits and token)
    if checks is True:  # Only to a client that asked: whether this trusted turn's own decision (bound to its token,
        # which observe spends once) carries a learned decision-check offer. A boolean, never practice content.
        result["decision_check"] = bool(token and decision and before is not None and len(before) > 7
                                        and before[7] is True)
    return True, result


def _token(server: dict[str, Any], value: Any, session: str) -> dict[str, Any] | None:
    entry = server["tokens"].get(value) if isinstance(value, str) else None
    if entry is None or entry["session"] != session or time.time() - entry["at"] > _bridge()._MAX_AGE:
        return None
    return entry


def _learn(server: dict[str, Any], session: str, request: dict[str, Any]) -> tuple[bool, Any]:
    U, cfg = _bridge(), server["bridge"]
    prior, current = _token(server, request["prior_token"], session), _token(server, request["token"], session)
    if (prior is None or current is None or current["index"] != prior["index"] + 1
            or "prior" in prior["spent"] or "current" in current["spent"]):
        return False, "token"
    task, action, outcome, correction = (request[k] for k in ("task", "action", "outcome", "correction"))
    if not (_text(task, U._MAX_TASK) and _text(correction, U._MAX_TASK) and _text(action, U._MAX_TEXT)
            and _text(outcome, U._MAX_TEXT)):
        return False, "value"
    if U._digest(task) != prior["digest"] or U._digest(correction) != current["digest"]:
        return False, "token"
    task, action, outcome, correction = (U.safe(task, U._MAX_TASK), U.safe(action, U._MAX_TEXT),
                                         U.safe(outcome, U._MAX_TEXT), U.safe(correction, U._MAX_TASK))
    if U._flagged(cfg, task, action, outcome, correction):
        return False, "secret"
    prior["spent"].add("prior")
    current["spent"].add("current")
    # Coverage of the prior turn's follow-up, from the already verified prior token, as the local hooks do.
    job = dict(task=task, action=action, outcome=outcome, correction=correction, session_id=session,
               turn_id=current["turn"], prior_turn_id=prior["turn"])
    # Protocol 3 proves only an offer. Bind the private receipt to this one already authenticated exchange.
    offered = prior.get("method")
    if ("proof" in server and offered and offered["decision"] == prior["decision"] and prior["decision"]
            and prior["trials"] and prior["outcome"] and current["trials"] and current["outcome"]
            and prior["turn"] != current["turn"] and task == request["task"] and correction == request["correction"]
            and not any(m in correction for m in (*_MARKS, U._MASKED, U._WITHHELD, U._OUTCOME_NOTICE))):
        job["method_offer"] = dict(decision=prior["decision"], proof=U._digest(
            offered["stamp"], session, prior["turn"], current["turn"], correction))
    _spawn(server, {"op": "learn", "kwargs": job})
    return True, "queued"


def _observe(server: dict[str, Any], session: str, request: dict[str, Any]) -> tuple[bool, Any]:
    U, cfg = _bridge(), server["bridge"]
    entry = _token(server, request["token"], session)
    if entry is None or "observe" in entry["spent"] or entry["decision"] is None or not entry["observable"]:
        return False, "token"
    action, outcome = request["action"], request["outcome"]
    if not (_text(action, U._MAX_TEXT) and _text(outcome, U._MAX_TEXT)):
        return False, "value"
    action, outcome = U.safe(action, U._MAX_TEXT), U.safe(outcome, U._MAX_TEXT)
    if U._flagged(cfg, action, outcome):
        return False, "secret"
    entry["spent"].add("observe")
    _spawn(server, {"op": "observe", "kwargs": {"decision_id": entry["decision"], "action": action,
                                                "outcome": outcome}})
    return True, "queued"


# Standalone clients lack the package. Mirror universal_outcomes._MAX_TEXT, checked at server ingress.
_COMMAND_EVIDENCE = 400  # Whole command evidence: mirrors universal_outcomes._MAX_TEXT.
_AGY_EDIT_COMMAND_LIMIT = _COMMAND_EVIDENCE


def _command_step(client: str, step: Any, *, edit_report: bool = False, exits: bool = False) -> dict[str, Any] | None:
    """The canonical bridge command step of one reported step, or None unless its result is positively known.

    Antigravity: an integer exit code (never a bool), ``failed`` exactly when it is nonzero, no tool attestation.
    Claude Code: no exit code and exactly one of ``failed`` and ``tool_success``. The text is bounded and masked.
    Claude Code reports and Antigravity edit reports carry the whole command up to ``_COMMAND_EVIDENCE``: a longer
    or cut text is refused, never shortened into a command that looks complete."""
    U = _bridge()
    whole = edit_report or client == "claude-code"
    limit = _COMMAND_EVIDENCE if whole else U._STEP_TEXT
    if not isinstance(step, dict) or set(step) != _STEP_KEYS or not _text(step["text"], limit):
        return None
    if whole and (len(step["text"]) > limit or step["text"].endswith(" [truncated]")):
        return None
    code, failed, attested = step["exit"], step["failed"], step["tool_success"]
    if not isinstance(failed, bool) or not isinstance(attested, bool):
        return None
    if client == "antigravity":
        if isinstance(code, bool) or not isinstance(code, int) or attested or failed != (code != 0):
            return None
    elif client != "claude-code":
        return None
    elif code is None:
        if failed == attested:
            return None
    elif not (exits and not edit_report and type(code) is int and not attested and failed == (code != 0)):
        return None  # An integer exit only under the token's transport grant, never with an attestation.
    status = "failed" if failed else "completed"
    return {"prefix": "command: ", "text": U.safe(step["text"], limit), "detail": [],
            "suffix": f" [{status}{'' if code is None else f' exit={code}'}]", "edit": False, "failed": failed,
            "status": status, "exit": code, "parse": [], "tool_success": attested}


_EDIT_KEYS = {"text", "detail", "paths", "edit"}
# Only metadata generated by the excerpt renderer, never an arbitrary line of prose or a raw tool result.
_HEADER = re.compile(
    r"@@ (?:-\d+(?:,\d+)? \+\d+(?:,\d+)?"
    r"|new file: \d+ line\(s\), empty lines skipped, line-numbered; \d+ of \d+ substantive line\(s\) shown"
    r"(?:; \d+ line\(s\) omitted at start)?(?:; \d+ line\(s\) omitted at end)?"
    r"|new file: \d+ substantive line\(s\) omitted before this part) @@")
_GAP = re.compile(r"@@ excerpt: (?:\d+ hunk\(s\), )?\d+ patch line\(s\) omitted here(?: \(\d+ added/removed\))? @@")


_DIFF = re.compile(r"\| @@ -([0-9]{1,9})(?:,([0-9]{1,9}))? \+([0-9]{1,9})(?:,([0-9]{1,9}))? @@")


def _complete_diff(rows: list[str]) -> bool:
    """Antigravity supplies complete, zero-context hunks. No samples, context, omission notes or file bodies."""
    i = old_end = new_end = 0
    while i < len(rows):
        match = _DIFF.fullmatch(rows[i])
        if not match:
            return False
        old, removed, new, added = (int(value or "1") for value in match.groups())
        # Unified diff ranges are one-based except for an empty side, which points just before the change.
        old -= int(removed > 0)
        new -= int(added > 0)
        if old < old_end or old - old_end != new - new_end or removed + added == 0:
            return False
        old_end, new_end = old + removed, new + added
        i += 1
        for count, prefix in ((removed, "| -"), (added, "| +")):
            if i + count > len(rows) or any(not row.startswith(prefix) for row in rows[i:i + count]):
                return False
            i += count
    return i > 0


def _edit_wire(step: Any, client: str = "claude-code") -> int:
    """Return the shared renderer budget consumed, or zero for a malformed edit. No filesystem reads."""
    U = _bridge()
    if not isinstance(step, dict) or set(step) != _EDIT_KEYS or step["edit"] is not True:
        return 0
    paths, detail = step["paths"], step["detail"]
    if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str):
        return 0
    path = paths[0]
    if (not path.strip() or path != path.strip() or len(path) > 200 or path.startswith(("<", "~"))
            or any(c in path for c in ("\\", ":", "***", "[truncated]"))
            or any(part in ("", ".", "..", ".git", ".ssh", ".aws", ".env", ".netrc") or part.startswith(".env.")
                   for part in path.casefold().split("/"))
            or any(not c.isprintable() for c in path)
            or not isinstance(detail, list) or not 3 <= len(detail) <= U._EXCERPT_LINES + 2
            or detail[0] != f"| patch excerpt {path}:"
            or not all(isinstance(row, str) for row in detail)):
        return 0
    rows = detail[1:]
    if client == "antigravity":
        if step["text"] != f"{path} (edit_file)" or not _complete_diff(rows):
            return 0
    elif client != "claude-code" or step["text"] not in (f"{path} (Edit)", f"{path} (Write)"):
        return 0
    if re.fullmatch(r"\[\d{1,10} patch line\(s\) not shown: excerpt bound\]", rows[-1]):
        rows.pop()
    if len(rows) > U._EXCERPT_LINES:
        return 0
    used, header, added = 0, False, False
    for row in rows:
        if not row.startswith("| ") or len(row) > U._EXCERPT_LINE + 2 or row.splitlines() != [row]:
            return 0
        line = row[2:]
        used += len(line) + 6
        if _HEADER.fullmatch(line):
            header = True
        elif _GAP.fullmatch(line):
            continue
        elif not header or line[:1] not in ("+", "-", " "):
            return 0
        elif line.startswith("+") and line[1:].strip():
            added = True
    # Masking is a reason to withhold the entire report. Do not modify or truncate evidence.
    text = "\n".join([path, *detail])
    if not added or used > U._EXCERPT_CHARS or U.safe(text, len(text)) != text:
        return 0
    return used


def _agy_precheck(text: str) -> bool:
    """Standalone read-only subset of codex_outcomes._classify. No shell syntax or command-running options."""
    return (isinstance(text, str)
            and re.fullmatch(r"(?:ls|pwd|cat|head|tail|wc|nl|grep)(?: +[A-Za-z0-9_./+-]+)*", text) is not None)


def _direct_check(text: str, path: str) -> bool:
    """A standalone command naming the edited file as an argument, never a stem, substring or redirection."""
    if any(c in text for c in "&|;\n\r<>$`"):
        return False
    try:
        args = shlex.split(text)
    except ValueError:
        return False
    return path in args[1:] or f"./{path}" in args[1:]


def _wire_steps(client: str, task: str, raw: Any, *, patches: bool, exits: bool = False) -> list[dict[str, Any]] | None:
    """Shared standalone transport checks. The engine host adds its policy and check-to-edit binding below."""
    U = _bridge()
    if not isinstance(raw, list) or not 0 < len(raw) <= U._MAX_STEPS:
        return None
    steps = []
    edits = any(isinstance(s, dict) and "edit" in s for s in raw)
    agy_edits = patches and client == "antigravity" and edits
    exits = exits and not edits  # Typed exits only in command-only reports; edit reports keep their own rules.
    budget = U._EXCERPT_TOTAL
    for wire in raw:
        if isinstance(wire, dict) and "edit" in wire:
            cost = _edit_wire(wire, client) if patches else 0
            if not cost or cost > budget:
                return None
            budget -= cost
            step = {**wire, "prefix": "edit: ", "suffix": " [completed]", "status": "completed",
                    "failed": False, "exit": None, "parse": [], "tool_success": False}
        else:
            step = _command_step(client, wire, edit_report=agy_edits, exits=exits)
            if step is None:
                return None
        steps.append(step)
    if budget == U._EXCERPT_TOTAL:
        return steps  # Existing command-only protocol.
    if client == "antigravity":
        # One optional pre-command, one edit, then successful commands.
        edits = [i for i, s in enumerate(steps) if s["edit"]]
        if edits not in ([0], [1]) or steps[-1]["edit"]:
            return None
        if edits == [1] and steps[0] not in steps[2:]:
            if not _agy_precheck(steps[0]["text"]) or not any(
                    _direct_check(s["text"], steps[1]["paths"][0]) for s in steps[2:]):
                return None
    elif not steps[-1]["tool_success"]:
        return None
    if (any(s["failed"] for s in steps)
            or any(s["text"] != wire["text"] for s, wire in zip(steps, raw, strict=True))
            or not _text(task, U._MAX_TASK) or U.safe(task, U._MAX_TASK) != task):
        return None
    return steps


def _screened_steps(client: str, cfg: Any, task: str, raw: Any, *, patches: bool, exits: bool = False
                    ) -> list[dict[str, Any]] | None:
    """Rebuild and re-screen at ingress and again in the worker, before storing any method evidence."""
    steps = _wire_steps(client, task, raw, patches=patches, exits=exits)
    if not steps or not any(s["edit"] for s in steps):
        return steps
    values = [task]
    for step in steps:
        values.append(step["text"])
        if step["edit"]:
            values.extend([*step["paths"], *step["detail"], "\n".join(row[2:] for row in step["detail"])])
    if _bridge()._engine(cfg, "screen", values=values) is not False:
        return None
    from mnemostack.learning import universal_outcomes as outcomes

    if client == "antigravity":
        from mnemostack.learning import codex_outcomes

        # Keep the full sequence. Recognized read-only inspections cannot certify a change.
        for step in steps:
            if step["edit"]:
                continue
            if len(step["text"]) > outcomes._MAX_TEXT:
                return None
            try:
                tokens = shlex.split(step["text"])
            except ValueError:
                return None
            if not tokens:
                return None
            tokens[0] = Path(tokens[0]).name
            if codex_outcomes._classify(tokens)[0] == "inspect":
                step["parse"] = ["read"]
    return steps


def _verified(client: str, steps: list[dict[str, Any]]) -> bool:
    from mnemostack.learning import universal_outcomes as outcomes

    records = outcomes.records_from_bridge_steps(steps)
    checks = outcomes._checks_after_edit(records, "", "", "complete")
    # Later unrelated successes do not erase a verified check. No prior check covers a later edit.
    final_edit = max(i for i, step in enumerate(steps) if step["edit"])
    verified = [c.at[1] for c in checks if c.kind == "verified_change" and c.at[1] > final_edit]
    if not verified:
        return False
    if client == "antigravity" and final_edit == 1 and steps[0] not in steps[2:]:
        # The inspection is evidence of ordering only. Do not credit comparisons or partial path matches.
        if not records[0].inspection or not any(
                _direct_check(records[i].text, steps[1]["paths"][0]) for i in verified):
            return False
    return True


def _report_steps(client: str, cfg: Any, task: str, raw: Any, *, patches: bool, exits: bool = False
                  ) -> list[dict[str, Any]] | None:
    steps = _screened_steps(client, cfg, task, raw, patches=patches, exits=exits)
    if steps and any(s["edit"] for s in steps) and not _verified(client, steps):
        return None
    return steps


def _edit_trace(cfg: Any, client: str, action: str, steps: list[dict[str, Any]]) -> str:
    """Match the ordinary trace in order, including its read placeholders. Never search the answer for edits."""
    U = _bridge()
    read = "tool: Read [completed]" if client == "claude-code" else "tool: read_file [unknown]"
    prefix = U._TRACE_HEAD + "\n"
    if not action.startswith(prefix):
        return action
    pos, number, first = len(prefix), 1, True
    rendered = [prefix]
    for step in [*steps, None]:
        # Reads have no wire step. Keep the original ordinal, never invent a read or move an edit.
        while action.startswith(line := f"{number}. {read}\n", pos):
            rendered.append(line)
            pos += len(line)
            number += 1
        if step is None:  # A final read after the last command.
            break
        if step["edit"]:
            label = "edit (first edit of the turn)" if first else "edit"
            first = False
            line = f"{number}. {label}: {step['text']} [completed]"
            expected = line + " (patch content not included)\n"
            rendered.append(line + "\n")
            rendered.extend("   " + row + "\n" for row in step["detail"])
        else:
            text = U.safe(step["text"], U._STEP_TEXT)
            expected = f"{number}. command: {text} [completed]\n"
            rendered.append(expected)
        if not action.startswith(expected, pos):
            return action
        pos += len(expected)
        number += 1
    # A shortened or ambiguous trace is observed as originally sent. No extra truncation or lost steps.
    if not action.startswith(f"{number}. final answer (", pos):
        return action
    enriched = "".join(rendered) + action[pos:]
    if (len(enriched) > U._TRACE_LIMIT or U.safe(enriched, U._TRACE_LIMIT) != enriched
            or U._engine(cfg, "screen", values=[enriched]) is not False):
        return action
    return enriched


def _plain_observation(cfg: Any, value: Any) -> bool:
    U = _bridge()
    return (isinstance(value, dict) and set(value) == {"action", "outcome"}
            and all(_text(v, U._MAX_TEXT) and U.safe(v, U._MAX_TEXT) == v and "| patch excerpt " not in v
                    for v in value.values())
            and U._engine(cfg, "screen", values=list(value.values())) is False)


def _recovery_suffix(client: str, steps: list[dict[str, Any]]) -> bool:
    """Bounded partial recovery only. The engine checks operation, kept relation and choice."""
    if not 2 <= len(steps) <= _bridge()._MAX_STEPS:
        return False
    words = []
    for step in steps:
        text = step.get("text")
        if (step.get("edit") or not isinstance(text, str) or len(text) > _COMMAND_EVIDENCE
                or not _bridge()._fixed_directory(text)
                or not re.fullmatch(r"[A-Za-z0-9_./+-]+(?: +[A-Za-z0-9_./,:=+@%-]+)*", text)
                or set(text.split()) & {"-h", "--help", "--version"}):
            return False
        words.append(text.split())
    if steps[0].get("failed") is not True or any(s.get("failed") is not False for s in steps[1:]):
        return False
    if client == "antigravity" or (client == "claude-code" and steps[0].get("exit") is not None):
        if any(type(s.get("exit")) is not int or not 0 <= s["exit"] < 126 for s in steps):
            return False
    elif client != "claude-code" or any(s.get("exit") is not None for s in steps):
        return False
    # Optional final comparison only for three independently exited foreground
    # commands. Keep all three on the wire. Never reinterpret an attestation as an exit.
    if len(words) == 3 and words[0][0] == words[1][0] and words[2][0] != words[0][0]:
        operands = [[t for t in w[1:] if not t.startswith("-")] for w in words]
        if (any(type(s.get("exit")) is not int or bool(s["exit"]) != s["failed"]
                or s.get("tool_success") is not False or len(s["text"]) > 200 for s in steps)
                or Path(words[0][0]).name == Path(words[2][0]).name
                or not operands[0] or not operands[0] == operands[1] == operands[2]
                or any("=" in t for t in words[2])
                or any(t.startswith("/") or ".." in Path(t).parts for t in operands[0])):
            return False
        words = words[:2]
    # Same conservative prefilter as the existing partial adapter. No position requirement.
    before, after = words[0], words[-1]
    return (before[0] == after[0] and len(after) > len(before)
            and all(after.count(word) >= before.count(word) for word in before)
            and all(Path(w[0]).name != Path(before[0]).name for w in words[1:-1]))


def _valid_partial(client: str, steps: list[dict[str, Any]]) -> bool:
    # Preserve Claude's older attested refusal path. Numeric partials are
    # exclusively post-edit and must pass the same checks at ingress and drain.
    return ((client == "claude-code" and all(s.get("exit") is None for s in steps))
            or _recovery_suffix(client, steps))


def _outcome(server: dict[str, Any], session: str, request: dict[str, Any]) -> tuple[bool, Any]:
    U, cfg = _bridge(), server["bridge"]
    if not server["outcomes"]:
        return False, "authority"
    entry = _token(server, request["token"], session)
    if entry is None or not entry["outcome"] or "outcome" in entry["spent"]:
        return False, "token"
    task, raw = request["task"], request["steps"]
    if not (_text(task, U._MAX_TASK) and isinstance(raw, list) and 0 < len(raw) <= U._MAX_STEPS):
        return False, "value"
    if U._digest(task) != entry["digest"]:
        return False, "token"
    grant = server.get("patch_excerpts") is True and entry.get("patch_excerpts") is True
    exits = bool(server.get("command_exits")) and entry.get("command_exits") is True
    client = server["binding"]["client"]
    steps = _screened_steps(client, cfg, task, raw, patches=grant, exits=exits)
    if steps is None:
        return False, "value"
    task = U.safe(task, U._MAX_TASK)
    edited = any(step["edit"] for step in steps)
    if not edited and U._flagged(cfg, task, *(step["text"] for step in steps)):
        return False, "secret"
    if "partial" in request and (request["partial"] is not True or edited
                                 or not _valid_partial(client, steps)
                                 or len(steps) < 2 or not steps[0]["failed"]
                                 or any(step["failed"] for step in steps[1:])):
        return False, "value"  # One failure, then only successful steps.
    bundled = "observation" in request
    if bundled:
        if (not edited or not grant or not _edit_observation(request["token"]) or not entry["observable"]
                or not entry["decision"] or "observe" in entry["spent"]):
            return False, "token"
        if not _plain_observation(cfg, request["observation"]):
            return False, "value"
    if edited and not _verified(client, steps):
        if not bundled:
            return False, "value"
        # An unlinked check cannot support learning. Preserve the ordinary observation without its edit.
        entry["spent"].add("outcome")
        return _observe(server, session, {"token": request["token"], **request["observation"]})
    entry["spent"].add("outcome")
    wire = [{k: s[k] for k in (_EDIT_KEYS if s["edit"] else _STEP_KEYS)} for s in steps]
    kwargs = {"session_id": session, "turn_id": entry["turn"], "task": task, "steps": wire,
              "trials": entry["trials"], "at": time.time()}
    if edited:
        kwargs["patch_excerpts"] = True
    if any(s["exit"] is not None for s in steps):
        kwargs["command_exits"] = True  # The drain accepts integer exits only with this and its own opt-in.
    if "partial" in request:
        kwargs["partial"] = True
    if bundled:
        entry["spent"].add("observe")
        kwargs.update(decision_id=entry["decision"], observation=request["observation"])
    _spawn(server, {"op": "outcome", "kwargs": kwargs})
    return True, "queued"


def _review_source(server: dict[str, Any], queued_at: float) -> Any:
    """The mapped server and any parent approval and registered alias must predate this job."""
    native = _native(server)
    if native is None:
        return None
    path = server["bridge"].path
    data = json.loads(_bridge()._private_file(path, _bridge()._MAX_CONFIG))
    pins = [path]
    if "workspace_config" in data:
        import remote_router
        parent = Path(data["workspace_config"])
        pins.extend([parent, parent.parent / "aliases" / (remote_router._alias(native.root) + ".json")])
    return native if all(p.stat().st_ctime <= queued_at for p in pins) else None


def _outcome_job(config: Any, kwargs: dict[str, Any], *, deadline: float, lock_wait: float) -> bool | frozenset | None:
    """The drain's ``outcome`` job: the server's checked steps, rebuilt again here; no rollout is read.

    Stands in for the rollout reader of ``universal_hook`` in the drain process only; that worker's queue, lock,
    arm check and deadline stay. One content-free stats line per job, as for local outcome jobs."""
    U = _bridge()
    if (not config.outcomes or not _DRAIN or not isinstance(kwargs.get("at"), (int, float))
            or time.time() - kwargs["at"] > U._JOB_STALE):
        return
    begun = time.monotonic()
    stats: dict[str, Any] = {"remote": True, "queued_s": round(time.time() - kwargs["at"], 2),
                             "lock_wait_s": lock_wait}
    try:
        session, turn, task, raw, trials = (kwargs.get(k) for k in ("session_id", "turn_id", "task", "steps",
                                                                     "trials"))
        patches = kwargs.get("patch_excerpts") is True and _DRAIN.get("patch_excerpts") is True
        exits = kwargs.get("command_exits") is True and bool(_DRAIN.get("command_exits"))
        steps = (_report_steps(_DRAIN["binding"]["client"], config, task, raw, patches=patches, exits=exits)
                 if _text(task, U._MAX_TASK) else None)
        if (not (isinstance(session, str) and U._ID.fullmatch(session) and isinstance(turn, str)
                 and _TURN.fullmatch(turn) and _text(task, U._MAX_TASK) and isinstance(trials, bool))
                or steps is None or patches != any(s["edit"] for s in steps)):
            stats["result"] = "invalid"
            return
        if "partial" in kwargs and (kwargs["partial"] is not True or patches or
                                    not _valid_partial(_DRAIN["binding"]["client"], steps)):
            stats["result"] = "invalid"
            return
        # Trials only when the server and the client authorized them for this turn (the engine decides its own).
        engine_cfg = replace(config, trial_enabled=trials and _DRAIN["trials"], patch_excerpts=patches)
        stats.update(steps=len(steps), trials=engine_cfg.trial_enabled)
        if "observation" in kwargs:
            observation, decision = kwargs["observation"], kwargs.get("decision_id")
            if not patches or not isinstance(decision, str) or not decision or not _plain_observation(config, observation):
                stats["result"] = "invalid"
                return
            action = _edit_trace(config, _DRAIN["binding"]["client"], observation["action"], steps)
            stats["edit_trace"] = action != observation["action"]
            U._engine(config, "observe", decision_id=decision, action=action, outcome=observation["outcome"])
        result = U._engine(engine_cfg, "outcome", session_id=session, turn_id=turn, task=U.safe(task, U._MAX_TASK),
                           steps=steps, status="partial" if kwargs.get("partial") is True else "complete",
                           deadline=deadline)
        stats.update(result if result is not None else {"result": "engine_error"})
        # Only a complete report accepted under the session token's outcome and trial grants.
        trusted = bool(config.verified_channel and _DRAIN.get("proof") and engine_cfg.trial_enabled
                       and "partial" not in kwargs and session.startswith(CLIENTS[_DRAIN["binding"]["client"]] + ":"))
        return U._method_signal(stats, trusted)
    finally:
        stats["elapsed_s"] = round(time.monotonic() - begun, 2)
        U._log_outcome(config, stats)


def prompt_counts(bridge: Path, client: str) -> dict[str, int] | None:
    """One private aggregate per socket client. Never repair a suspect file by resetting its counters."""
    path = bridge / f"remote-{CLIENTS[client]}-counts.json"
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.geteuid()
            or info.st_nlink != 1):
        raise ValueError("unsafe counts")
    raw = _bridge()._private_file(path, 256)
    data = json.loads(raw or b"{}")
    if (not isinstance(data, dict) or data.keys() != {"prepared", "offered", "withheld"}
            or not all(type(n) is int and 0 <= n < 2**63 for n in data.values())
            or not data["prepared"] or data["offered"] + data["withheld"] > data["prepared"]
            or json.dumps(data).encode() != raw):
        raise ValueError("invalid counts")
    return data


def _count_reply(server: dict[str, Any], result: dict[str, Any]) -> None:
    """Best effort, router-bound and trusted turns only. Count replies prepared, not receipt or use."""
    if "proof" not in server or not result.get("token"):
        return
    import fcntl

    cfg, client = server["bridge"], server["binding"]["client"]
    bridge = cfg.engine_root.parent / "projects" / cfg.project / "bridge"
    fd = os.open(bridge, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            return
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        counts = prompt_counts(bridge, client) or dict(prepared=0, offered=0, withheld=0)
        if counts["prepared"] == 2**63 - 1:
            return
        counts["prepared"] += 1
        counts["withheld"] += int(result["withheld"])
        # A status-only reply acknowledges a queued change, not a practice offer.
        counts["offered"] += int(bool(result["context"]) and result["context"] != _bridge()._CHANGE_STATUS)
        _bridge()._write_private(bridge / f"remote-{CLIENTS[client]}-counts.json", counts)
    finally:
        os.close(fd)


def handle(server: dict[str, Any], request: Any) -> tuple[bool, Any]:
    """(ok, result or refusal code) for one decoded request against the pinned binding."""
    if _live(server):
        result = _dispatch(server, request)
        if _live(server):
            if result[0] and request["op"] == "before":
                with contextlib.suppress(Exception):
                    _count_reply(server, result[1])
            return result
    server["tokens"].clear()
    return False, "binding"


def _dispatch(server: dict[str, Any], request: Any) -> tuple[bool, Any]:
    U = _bridge()
    if not isinstance(request, dict) or request.get("op") not in _FIELDS:
        return False, "op"
    op = request["op"]
    if (not _FIELDS[op] <= set(request) <= _FIELDS[op] | _EXTRA.get(op, set()) or request["v"] != PROTOCOL
            or isinstance(request["v"], bool)):
        return False, "fields"
    if any(request[key] != value for key, value in server["binding"].items()):
        return False, "binding"
    if op == "enabled":
        return True, U._engine(server["bridge"], "enabled") is True
    session = request["session_id"]
    prefix = CLIENTS[server["binding"]["client"]] + ":"
    if not isinstance(session, str) or not U._ID.fullmatch(session) or not session.startswith(prefix):
        return False, "value"
    if op == "before":
        return _before(server, session, request)
    if not server["learning"]:
        return False, "authority"
    return {"learn": _learn, "observe": _observe, "outcome": _outcome}[op](server, session, request)


def _reap() -> None:
    """Collect finished ``drain`` workers so a long-running server leaves no zombies."""
    with contextlib.suppress(ChildProcessError):
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass


def _peer_is_owner(conn: socket.socket) -> bool:
    creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    _, uid, _ = struct.unpack("3i", creds)
    return uid == os.geteuid()


def _listen(path: Path) -> socket.socket:
    import fcntl

    # Serialize the stale check through listen(): a socket just bound by a concurrent
    # starter also refuses connections until it starts listening.
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        parent = os.fstat(fd)
        if parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
            raise PermissionError("socket directory must be a private directory owned by this user")
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _bind_listener(path)
    finally:
        os.close(fd)


def _bind_listener(path: Path) -> socket.socket:
    with contextlib.suppress(FileNotFoundError):
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
            raise PermissionError("socket path is taken by something else")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.setblocking(False)
            if probe.connect_ex(str(path)) != errno.ECONNREFUSED or not os.path.samestat(info, path.lstat()):
                raise OSError(errno.EADDRINUSE, "socket path already in use")
        path.unlink()
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        old = os.umask(0o177)
        try:
            listener.bind(str(path))
        finally:
            os.umask(old)
        os.chmod(path, 0o600)
        listener.listen(8)
    except BaseException:
        listener.close()
        raise
    return listener


def serve(server: dict[str, Any], *, dispatch: Any = handle) -> None:
    """Serve one connection at a time until interrupted. Logs refusal codes only, never content."""
    path = server["socket"]
    listener = _listen(path)
    endpoint = path.lstat()
    print(f"serving {server['binding']['client']}/{server['binding']['project']} on {path}", file=sys.stderr)
    try:
        while True:
            conn, _ = listener.accept()
            _reap()
            with conn:
                ok, result = False, "peer"
                with contextlib.suppress(Exception):
                    if _peer_is_owner(conn):
                        result = "malformed"
                        conn.settimeout(READ_SECONDS)
                        line = _read_line(conn, MAX_REQUEST)
                        ok, result = (False, "size") if line is None else dispatch(server, json.loads(line))
                if not ok:
                    print(f"refused: {result if isinstance(result, str) else 'error'}", file=sys.stderr)
                reply = {"ok": True, "result": result} if ok else {"ok": False, "error": result}
                with contextlib.suppress(OSError):
                    conn.settimeout(READ_SECONDS)
                    conn.sendall(json.dumps(reply, ensure_ascii=False).encode("utf-8") + b"\n")
    finally:
        # Keep the listener live until unlink so a concurrent start cannot see it as stale.
        with listener, contextlib.suppress(FileNotFoundError):
            if os.path.samestat(endpoint, path.lstat()):
                path.unlink()


def _plan(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Print a router-backed server config without writing files.")
    for name in ("router-state", "project-root", "account", "socket"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--client", choices=sorted(CLIENTS), required=True)
    parser.add_argument("--learning", action="store_true")
    parser.add_argument("--learn-opening", action="store_true",
                        help="allow attributed first-turn standing instructions with --learning")
    parser.add_argument("--state-directory")
    parser.add_argument("--trials", action="store_true")
    parser.add_argument("--outcomes", action="store_true")
    parser.add_argument("--patch-excerpts", action="store_true",
                        help="allow checked edit excerpts with --learning --outcomes")
    args = parser.parse_args(argv)
    if args.patch_excerpts and not args.outcomes:
        parser.error("--patch-excerpts needs --learning --outcomes")
    if (not _ACCOUNT.fullmatch(args.account) or args.learning != bool(args.state_directory)
            or ((args.trials or args.outcomes or args.learn_opening) and not args.learning)):
        parser.error("check account, learning opt-in and state directory")
    try:
        source = _router_source(args.router_state, args.project_root)[0]
        data = dict(schema=SERVER_SCHEMA, enabled=True, socket=args.socket, engine_root=str(source["engine_root"]),
                    project=source["project"], client=args.client, account=args.account, router_state=args.router_state,
                    source_root=args.project_root, router_pin=source["router_pin"])
        if args.learning:
            data.update(learning=True, state_directory=args.state_directory, trial_enabled=args.trials,
                        outcomes_enabled=args.outcomes)
        if args.patch_excerpts:
            data["patch_excerpts"] = True
        if args.learn_opening:
            data["learn_opening"] = True
        _validate_router(data)
    except Exception:  # noqa: BLE001 - never print private binding details on failure
        parser.error("invalid router source or unsafe socket/state directory")
    print(json.dumps(data, indent=2))
    return 0


def _mapped_job(server: dict[str, Any], local: Any, cfg: Any, op: str, **kw: Any) -> Any:
    """Only inside a proof-admitted drain. Keep its queue profile for all ordinary learning and observation."""
    standalone = op == "change" and "method_stamp" in kw
    offer = kw.pop("method_offer", None) if op == "learn" else None
    if not standalone and offer is None:
        return local(cfg, op, **kw)
    if not cfg.verified_channel or "proof" not in server or not _live(server):
        return None
    native = _native(server)
    if native is not None:
        import method_followup

        def current():
            # Called under router.lock before extraction and again at the exact version's withdrawal.
            return _native(server) == native

        if standalone:
            return method_followup.standalone(native, client_check=current, **kw).status
        from mnemostack.learning import _universal, universal

        prior = kw.pop("prior_turn_id")
        exchange = universal.Exchange(**kw)
        followup = method_followup.prepare(native, exchange, prior, dict(offer, offer_only=True),
                                           client_check=current)
        if followup:
            return _universal.learn(cfg.engine_root, cfg.project, exchange, None, prior_turn_id=prior,
                                    interactive=True, method_followup=followup).status
        kw["prior_turn_id"] = prior
    if standalone or not _live(server):
        return None
    return local(cfg, op, **kw)


def _opening_job(server: dict[str, Any], job: dict[str, Any]) -> None:
    """Adapter attribution applies only to the exact opening saved by this pinned learning server."""
    cfg = server["bridge"]
    if (server["learning"] and cfg.learn_opening and "proof" in server
            and job.get("proof") == server["proof"] and job["kwargs"].get("turn_id") == "t1"):
        _bridge()._opening_job(replace(cfg, human_attribution=True), job, recheck=lambda: _live(server))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["plan"] and os.geteuid() != 0:
        return _plan(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["serve", "drain"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--proof", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if os.geteuid() == 0:
        print("refusing to run as root", file=sys.stderr)
        return 2
    if args.command == "drain":  # Detached worker of a learning server: runs only its own queued engine jobs.
        U = _bridge()
        signal.signal(signal.SIGALRM, U._expired)
        signal.alarm(U._WORKER_SECONDS)
        with contextlib.suppress(Exception, U._Deadline):
            server = load_server(args.config)
            if server is not None and server["learning"] and server.get("proof", "") == args.proof:
                _DRAIN.update(server)
                U._outcome_job = _outcome_job  # This process only: outcome jobs carry rebuilt steps, no rollout.
                if "proof" in server:
                    local = U._engine
                    U._engine = lambda cfg, op, **kw: _mapped_job(server, local, cfg, op, **kw)
                    U._worker(replace(server["bridge"], verified_channel=True), admit_job=lambda job: (
                        job.get("proof") == server["proof"] and _live(server)),
                        opening_job=lambda job: _opening_job(server, job),
                        method_source=lambda at: _review_source(server, at))
                else:
                    U._worker(server["bridge"])
        return 0
    server = load_server(args.config)
    if server is None:
        print("invalid or disabled server config", file=sys.stderr)
        return 2
    with contextlib.suppress(KeyboardInterrupt):
        serve(server)
    return 0


if __name__ == "__main__":
    sys.exit(main())
