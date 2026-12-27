#!/usr/bin/env python3
"""Cross-client hook adapter for universal practice learning in ordinary sessions.

Clients: Claude Code (``UserPromptSubmit``, ``Stop``) and Antigravity CLI (``PreInvocation``, ``Stop``).
The adapter only maps client events onto the bridge in ``universal_hook.py`` (bounds, masking, state,
queue and the single engine boundary ``_engine``) and on to ``mnemostack.learning.universal``. It holds
no practice, topic, keyword or client-specific lesson. stdout is always one JSON object and the exit
status is always 0: any doubt is a silent no-op for the client.

Read-only by default: guidance and the constant host notice are delivered, and observations are made
only from the client's own record of steps. A prompt becomes a candidate correction for
``learn_from_exchange`` only when the trusted config sets ``"human_attribution": true`` and the
prompt passes the generic attribution checks (not an echo of injected text, not a machine-wrapped
message, a new turn's input). Synthetic and injected steps are never learned from.

Control repeats (``"control_repeats": true``, default off, needs ``human_attribution``, local engine only): an
attributed prompt of a control session that follows a kept control turn of the same session goes, with that turn's
task, trace and outcome, to the bridge's ``measure`` op (``measure_repeat``: the treatment repeat classifier, nothing
learned). The pairing and input rules are those of ``learn``. Off, no control text leaves the adapter.

Trials (``"trial_enabled": true``, default off, needs ``human_attribution``): an attributed treatment turn calls
``before_action`` with ``trials=True``, so the engine may offer outcome-derived trials that are already active
(its own project ``trials`` flag still applies). Every other turn runs with trials off. Nothing here captures
outcomes or starts, ends or caches a trial.

Command outcomes (``"outcomes_enabled": true``, default off, needs ``human_attribution``): a
completed, bound, attributed treatment turn whose every step is one sequential command with an explicit result is
queued as an ``outcome`` job with those masked, bounded steps only. Of a turn with other calls only the commands
before its first write, concurrent call or unknown effect are used (``_segment``); read-only calls are passed over.
Antigravity gives a numeric exit; Claude Code
gives an explicit tool error or an affirmative, non-interrupted completion (``tool_success``, never an exit code).
The queue worker hands it to the bridge's ``outcome`` engine op (deterministic ``record_episode``, then the
existing model-backed steps where the engine allows them, and trial reconciliation only when ``trial_enabled`` is
set too). Nothing is re-read, inferred or retried. With ``engine_socket`` the same bound turn, only when a command
failed or, with ``trial_enabled``, a later successful command names an earlier one's target, is reported once over
the socket with the turn's one-use token (see REMOTE.md); the server decides the rest.

Successful edits (``"patch_excerpts": true``, default off, Claude Code only, needs
``outcomes_enabled``): a bound, attributed treatment turn of sequential direct ``Edit``/``Write`` and ``Bash`` calls,
every result matched to its call and successful, an edit result that repeats its own call (path, strings or content,
``userModified`` false, a well-formed ``structuredPatch``), and a ``Bash`` call with an affirmative result last, is
queued as an outcome job with each edit's bounded, screened patch excerpt (the bridge's own ``_hunks``/``_excerpt``).
A direct ``Read`` of a file that a later bound edit of the turn changes is allowed when its text result names that
file; it stays in the observation and is left out of the job (its content is never read). The engine counts the
affirmative check as an attested success, never as exit 0. Only the client's records are used, never the file on
disk. A failed, interrupted, parallel, unmatched, reinterpreted (``returnCodeInterpretation``) or unknown result,
any other tool or any other read queues no edit. Only local observation can show the screened excerpt.
Over a socket, only a trusted turn with both acknowledgments can send it, in the outcome report alone.

Interactive launch only (``"interactive_launch_only": true``, default off, needs ``human_attribution``, Linux): a
turn counts as human input only when the hook runs for exactly the client process that ``interactive_launch.py``
started on a terminal (see that module). Every other session of the same config, including ``-p``/``--print``
runs, piped or machine starts and clients started by another program, stays read-only: guidance only. The decision
is made once per prompt in ``_begin``; Stop, queued jobs and a remote server follow that turn's mode.

Interactive executable (``"interactive_executable": "<absolute client binary>"``, default off, needs
``human_attribution``, excludes ``interactive_launch_only``, Linux): the same per-prompt guard for a client started
with its normal command, no launcher: the first non-shell ancestor (past the hook's own first stage) must run exactly
that binary as the same user, interactively on its terminal and without a non-interactive switch (see
``interactive_launch.direct``). Anything uncertain is read-only.

See CLIENTS.md for setup and limits, REMOTE.md for an engine on another host.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import hashlib
import importlib.util
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


def _bridge() -> Any:
    """The Codex bridge module next to this file, loaded by path (``-I`` drops the script directory)."""
    path = Path(__file__).resolve().with_name("universal_hook.py")
    spec = importlib.util.spec_from_file_location("_mnemostack_universal_hook", path)
    if spec is None or spec.loader is None:
        raise ImportError("universal_hook.py not found")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


U = _bridge()


def _remote_module() -> Any:
    """Sibling socket adapter and shared Antigravity edit validators, loaded by path."""
    path = Path(__file__).resolve().with_name("remote_engine.py")
    spec = importlib.util.spec_from_file_location("_mnemostack_remote_engine", path)
    if spec is None or spec.loader is None:
        raise ImportError("remote_engine.py not found")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

SCHEMA = "learning-client-hook/1"
_REQUIRED = {"schema", "enabled", "client", "project_root", "project", "state_directory"}
# Exactly one of engine_root (local engine) and engine_socket (remote engine, see REMOTE.md).
_OPTIONAL = {"control_share", "secret_hashes", "human_attribution", "transcript_root", "engine_root",
             "engine_socket", "trial_enabled", "outcomes_enabled", "outcome_model", "patch_excerpts",
             "control_repeats", "decision_check_replies", "router_pin", "previous_task_context",
             "interactive_launch_only", "interactive_executable", "verify_edit_files", "learn_opening", "workspace_pin",
             "remote_workspace_pin", "remote_identity", "command_tool", "command_transport", "command_exits"}
# Client -> (session prefix, supported events). Anything else is skipped.
_CLIENTS = {"claude-code": ("cc", ("UserPromptSubmit", "Stop")),
            "antigravity": ("agy", ("PreInvocation", "Stop"))}
_INJECTED_HEAD = "[Host-injected context. Not written by the user.]"
_REPEAT_WINDOW = 600  # A repeated identical prompt before Stop within this window is the same turn.
_MAX_TRANSCRIPT = 8 * 1024 * 1024  # Only the tail of the client's own transcript is read.
_REREAD = (0.2, 0.3, 0.5)  # At most 1 s at Stop, only while a recovery's last command result is unwritten.
_EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
_BOUND_EDITS = {"Edit", "Write"}  # Edits whose result record repeats the call: success evidence with patch_excerpts.
_READ_KEYS = {"file_path", "offset", "limit"}  # A plain text Read call; any other argument is ambiguous.
_CLAUDE_READS = {"Read", "Glob", "Grep"}  # Client tools that change nothing: no evidence, no break in a segment.
_AGY_READS = {"read_file"}
_WRAPPED = re.compile(r"\s*<([A-Za-z][\w-]*)(?:\s[^>]*)?>.*</\1>\s*", re.S)  # Whole message is one markup element.
_AGY_LOGS = (".system_generated", "logs")  # Fixed directory under <root>/<conversationId>/.
_AGY_FILES = ("transcript.jsonl", "transcript_full.jsonl")
_AGY_SKIP = {("SYSTEM_SDK", "USER_INPUT"), ("SYSTEM", "SYSTEM_MESSAGE")}  # Client metadata: never evidence.
_AGY_REQUEST = re.compile(r"<USER_REQUEST>\n(.*?)\n</USER_REQUEST>", re.S)


@dataclass(frozen=True)
class _Client:
    name: str
    prefix: str
    events: tuple[str, ...]
    bridge: Any  # universal_hook._Config: same project, engine root and masking as the Codex bridge.
    human: bool
    transcripts: Path
    remote: Path | None = None  # engine_socket: remote engine; None keeps the local path unchanged.
    trials: bool = False  # trial_enabled: active trials on attributed turns only (needs human_attribution).
    # decision_check_replies: remote only, trusted profile; asks the server whether a trusted turn's decision has a
    # learned decision-check offer, so its observation may rest on the recorded reply (see U._observable).
    checks: bool = False
    router_pin: str = ""
    # previous_task_context: remote only, trusted profile; sends the previous trusted task with its token for
    # selection context. Off: the unchanged before request (an older server refuses the extra fields).
    previous: bool = False
    launch_only: bool = False  # interactive_launch_only: learn only from the stamped interactive launch.
    executable: str = ""  # interactive_executable: learn only from an interactive start of this exact binary.
    verify_edit_files: bool = False  # Antigravity only: confirm an edit against its local postimage at Stop.
    opening_pin: str = ""  # Exact private config at admission, only for opening checks.
    remote_workspace_pin: str = ""
    # command_tool / command_transport: opt-in MCP command transport (``mcp__<server>__<tool>``) and the pinned digest
    # of its user-scope server entry. Its calls count as commands only when grounded and typed (_transport_exit).
    command_tool: str = ""
    command_transport: str = ""
    command_exits: bool = False  # Opt-in: report that transport's typed exits when the server grants them per turn.
    workspace_pin: str = ""  # Local interactive workspace clients only.


def _pin(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _remote_router() -> Any:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import remote_client_router
        return remote_client_router
    finally:
        sys.path.pop(0)


def _router_check(path: Path, data: dict[str, Any], cwd: str) -> None:
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import universal_router as router

    router._private(path)
    base = path.parents[2]
    root = router._canonical(data["project_root"])
    tree = False
    if "workspace_pin" in data:
        import client_router
        tree = client_router.bound_tree(base, data["project"])
    source = router.client_source(base, root, cwd, tree=tree)
    state = base / "projects" / source["project"]
    router._require(path.parent == state and data["project"] == source["project"]
                    and data["router_pin"] == source["router_pin"] and data.get("engine_root") == str(base / "engine")
                    and data["state_directory"] == str(state / "clients"))
    router._private(state / "clients", directory=True)
    if "workspace_pin" in data:
        client_router.verify_child(base, data)


def _load(config_path: str, *, pin: str = "", cwd: str | None = None, make_state: bool = True) -> _Client | None:
    path = Path(config_path)
    if not path.is_absolute():
        return None
    raw = U._private_file(path, U._MAX_CONFIG)
    if raw is None or path.stat().st_mode & 0o077:
        return None
    data = json.loads(raw.decode("utf-8"))
    if (not isinstance(data, dict) or not _REQUIRED <= data.keys() or data.keys() - _REQUIRED - _OPTIONAL
            or data["schema"] != SCHEMA or data["enabled"] is not True or data["client"] not in _CLIENTS):
        return None
    if not isinstance(data["project"], str) or not U._ID.fullmatch(data["project"]):
        return None
    if "remote_workspace_pin" in data or "remote_identity" in data:
        _remote_router().verify_child(sys.modules[__name__], path, data, cwd)
    if pin and ("router_pin" not in data or _pin(data) != pin):
        return None
    if "workspace_pin" in data and "router_pin" not in data:
        return None
    if "router_pin" in data:
        _router_check(path, data, data["project_root"] if cwd is None else cwd)
    share = data.get("control_share", 0.0)
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.0 <= share <= 1.0:
        return None
    human = data.get("human_attribution", False)  # Opt-in only: without it nothing is learned.
    if not isinstance(human, bool):
        return None
    trials = data.get("trial_enabled", False)  # Opt-in only, and only together with human attribution.
    if not isinstance(trials, bool) or (trials and not human):
        return None
    # Command outcomes: opt-in, trusted profile only, and only for a client whose record carries explicit exits.
    outcomes, model = data.get("outcomes_enabled", False), data.get("outcome_model")
    if (not isinstance(outcomes, bool) or (outcomes and (not human or data["client"] not in _OUTCOME_CLIENTS))
            or (model is not None and not (outcomes and isinstance(model, str) and U._MODEL_ID.fullmatch(model)))):
        return None
    # Antigravity also needs explicit permission to verify the changed file on disk.
    excerpts = data.get("patch_excerpts", False)
    verify = data.get("verify_edit_files", False)
    if (not isinstance(excerpts, bool) or not isinstance(verify, bool) or (excerpts and not outcomes)
            or verify != (excerpts and data["client"] == "antigravity")):
        return None
    if ("engine_root" in data) == ("engine_socket" in data):
        return None
    # Control repeat measurement: opt-in, trusted profile and local engine only (the remote protocol has no measure).
    repeats = data.get("control_repeats", False)
    if not isinstance(repeats, bool) or (repeats and (not human or "engine_socket" in data)):
        return None
    # Reply-judged decision checks over the socket: opt-in, trusted profile and remote engine only (a local engine
    # returns the flag itself). Off: the exact legacy before request and reply.
    checks = data.get("decision_check_replies", False)
    if not isinstance(checks, bool) or (checks and (not human or "engine_socket" not in data)):
        return None
    launch_only = data.get("interactive_launch_only", False)  # Opt-in only, and only with human attribution.
    if not isinstance(launch_only, bool) or (launch_only and not human):
        return None
    executable = data.get("interactive_executable")  # Opt-in only: with human attribution, never with the launcher.
    if executable is not None and (not isinstance(executable, str) or not os.path.isabs(executable)
                                   or os.path.normpath(executable) != executable or not human or launch_only):
        return None
    opening = data.get("learn_opening", False)
    if not isinstance(opening, bool) or (opening and not (human and (launch_only or executable))):
        return None
    tool, transport = data.get("command_tool"), data.get("command_transport")
    if (tool is None) != (transport is None) or (tool is not None and not (
            isinstance(tool, str) and _COMMAND_TOOL.fullmatch(tool) and isinstance(transport, str)
            and re.fullmatch(r"[0-9a-f]{64}", transport) and outcomes and human and "engine_socket" in data
            and data["client"] == "claude-code")):
        return None
    exits = data.get("command_exits", False)
    if not isinstance(exits, bool) or (exits and tool is None):
        return None
    previous = data.get("previous_task_context", False)
    if not isinstance(previous, bool) or (previous and (not human or "engine_socket" not in data)):
        return None
    remote = data.get("engine_socket")
    if remote is not None:
        # The server owns the arm; learning needs human_attribution here and the server's own authorization.
        if not isinstance(remote, str) or not os.path.isabs(remote) or share or "outcome_model" in data:
            return None  # The outcome model is the server's own setting: a socket client refuses it.
        data = {**data, "engine_root": os.devnull}
    paths = {}
    for key in ("project_root", "engine_root", "state_directory"):
        value = data[key]
        if not isinstance(value, str) or not os.path.isabs(value):
            return None
        paths[key] = Path(os.path.realpath(value))
    if not paths["project_root"].is_dir() or (verify and data["project_root"] != str(paths["project_root"])):
        return None
    if data["client"] == "antigravity":
        default = Path.home() / ".gemini" / "antigravity-cli" / "brain"
    else:
        default = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"
    transcripts = data.get("transcript_root", str(default))
    if not isinstance(transcripts, str) or not os.path.isabs(transcripts):
        return None
    hashes: set[str] = set()
    if data.get("secret_hashes") is not None:
        hash_file = data["secret_hashes"]
        if not isinstance(hash_file, str) or not os.path.isabs(hash_file):
            return None
        content = U._private_file(Path(hash_file), 4 * 1024 * 1024)
        if content is None:
            return None
        hashes = set(re.findall(r"\b[0-9a-f]{64}\b", content.decode("utf-8", "replace").lower()))
    client = data["client"]
    root = paths["project_root"]
    # State is isolated per client and project; the engine root (learned store) is shared across clients.
    state = paths["state_directory"] / U._digest("client", client, str(root))
    if make_state:
        U._private_dir(state)
    # trial_enabled here drives reconciliation in outcome jobs only (both opt-ins, trusted profile); delivery
    # sets the trials flag per turn in _engine, so an unattributed turn never gets trials from it.
    bridge = U._Config(path, root, data["project"], paths["engine_root"], state, float(share),
                       Path(os.devnull), frozenset(hashes), excerpts, outcomes=outcomes,
                       trial_enabled=trials and outcomes and remote is None, outcome_model=model,
                       human_attribution=human, control_repeats=repeats, learn_opening=opening)
    prefix, events = _CLIENTS[client]
    return _Client(client, prefix, events, bridge, human, Path(os.path.realpath(transcripts)),
                   Path(remote) if remote is not None else None, trials, checks, _pin(data) if "router_pin" in data else "",
                   previous, launch_only, executable or "", verify, _pin(data) if opening else "",
                   data.get("remote_workspace_pin", ""), workspace_pin=data.get("workspace_pin", ""),
                   command_tool=tool or "", command_transport=transport or "",
                   command_exits=exits)


_COMMAND_TOOL = re.compile(r"mcp__([A-Za-z0-9-]+(?:_[A-Za-z0-9-]+)*)__([A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)")
_COMMAND_RESULT = {"exit_code", "timed_out", "output", "truncated"}
_COMMAND_INPUT = {"command", "cwd", "timeout_seconds", "max_output_chars"}


def _claude_config() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home()) / ".claude.json"


def _transport_digest(server: str, workspace: Path | None = None) -> str | None:
    """Digest of the user-scope MCP server entry (type, command, args; never env values), or None when it is missing,
    unreadable or malformed, or a project scope (``.claude.json`` project entry or ``.mcp.json``) defines the same
    name for ``workspace``. Never raises: a broken config withholds only this transport's evidence."""
    try:
        return _transport_entry(server, workspace)
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _transport_entry(server: str, workspace: Path | None) -> str | None:
    raw = U._private_file(_claude_config(), 32 * 1024 * 1024)
    if raw is None:
        return None
    data = json.loads(raw.decode("utf-8"))
    entry = (data.get("mcpServers") or {}).get(server) if isinstance(data, dict) else None
    if not isinstance(entry, dict) or not isinstance(entry.get("command"), str):
        return None
    if workspace is not None:
        project = (data.get("projects") or {}).get(str(workspace))
        if isinstance(project, dict) and server in (project.get("mcpServers") or {}):
            return None
        with contextlib.suppress(FileNotFoundError):
            local = json.loads((workspace / ".mcp.json").read_text(encoding="utf-8"))
            if not isinstance(local, dict) or server in (local.get("mcpServers") or {}):
                return None
    return hashlib.sha256(json.dumps([entry.get("type", "stdio"), entry["command"], entry.get("args", [])],
                                     sort_keys=True).encode()).hexdigest()


_DISCOVERY_INPUT = {"query", "max_results"}
_DISCOVERY_RESULT = {"matches", "query", "total_deferred_tools"}


def _discovery(use: dict[str, Any], entry: dict[str, Any], result: dict[str, Any]) -> bool:
    """A proven Claude Code native tool-schema lookup (``ToolSearch``): a direct call with only a text query whose
    result is exactly ``tool_reference`` blocks naming the same tools as its ``toolUseResult`` matches. It loads tool
    definitions, runs nothing and changes nothing, so it is turn metadata: never a step, evidence or support unit."""
    args, content, attached = use.get("input"), result.get("content"), entry.get("toolUseResult")
    caller = use.get("caller")
    if (use.get("name") != "ToolSearch" or not isinstance(caller, dict) or caller.get("type") != "direct"
            or not isinstance(args, dict) or not set(args) <= _DISCOVERY_INPUT or not isinstance(args.get("query"), str)
            or ("max_results" in args and type(args["max_results"]) is not int)
            or result.get("is_error", False) is not False or _denied(entry, result, attached)
            or not isinstance(content, list) or not isinstance(attached, dict) or set(attached) != _DISCOVERY_RESULT):
        return False
    names = [b.get("tool_name") for b in content if isinstance(b, dict) and set(b) == {"type", "tool_name"}
             and b.get("type") == "tool_reference" and isinstance(b.get("tool_name"), str)]
    return (len(names) == len(content) and names == attached["matches"] and attached["query"] == args["query"]
            and type(attached["total_deferred_tools"]) is int)


def _transport_call(client: _Client, use: dict[str, Any]) -> str | None:
    """The command of one call of the opted-in transport when its cwd is exactly the bound WSL project root (the
    launcher alias is ``local-`` + sha256(root)[:16], so nothing but this hash is compared) and the command has no
    directory-changing segment (``U._fixed_directory``: a syntactic filter, not proof of containment). The path itself is never stored or sent."""
    args = use.get("input")
    if not client.command_tool or use.get("name") != client.command_tool or not isinstance(args, dict):
        return None
    cwd, command = args.get("cwd"), args.get("command")
    if (not set(args) <= _COMMAND_INPUT or not isinstance(cwd, str) or not os.path.isabs(cwd)
            or os.path.normpath(cwd) != cwd or not U._fixed_directory(command)
            or "local-" + hashlib.sha256(cwd.encode()).hexdigest()[:16] != client.bridge.root.name):
        return None
    return command


def _transport_exit(client: _Client, entry: dict[str, Any], result: dict[str, Any]) -> int | None:
    """The adapter's own typed exit of one completed call, or None. The result must come from the named server
    (``mcpMeta`` serverInfo), not be an error or a timeout, and be exactly the adapter's JSON object. Output is
    never read for success."""
    meta = entry.get("mcpMeta")
    info = ((meta.get("_meta") or {}).get("io.modelcontextprotocol/serverInfo") if isinstance(meta, dict) else None)
    content = result.get("content")
    if (not isinstance(info, dict) or info.get("name") != _COMMAND_TOOL.fullmatch(client.command_tool)[1]
            or result.get("is_error", False) is not False or not isinstance(content, list) or len(content) != 1
            or entry.get("toolUseResult") != content or not isinstance(content[0], dict)
            or content[0].get("type") != "text" or not isinstance(content[0].get("text"), str)):
        return None
    with contextlib.suppress(ValueError):
        data = json.loads(content[0]["text"])
        if (isinstance(data, dict) and set(data) == _COMMAND_RESULT and type(data["exit_code"]) is int
                and data["timed_out"] is False):
            return data["exit_code"]
    return None


def _launch_module() -> Any:
    path = Path(__file__).resolve().with_name("interactive_launch.py")
    spec = importlib.util.spec_from_file_location("_mnemostack_interactive_launch", path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _interactive_launch() -> bool:
    """``interactive_launch.launched`` for this hook file; False on any error (read-only)."""
    try:
        return _launch_module().launched(str(Path(__file__).resolve())) is True
    except Exception:  # noqa: BLE001 - ambiguity is read-only
        return False


def _interactive_executable(expected: str) -> bool:
    """``interactive_launch.direct`` for this hook file and the configured binary; False on any error (read-only)."""
    try:
        return _launch_module().direct(str(Path(__file__).resolve()), expected) is True
    except Exception:  # noqa: BLE001 - ambiguity is read-only
        return False


def _interactive_start(client: Any) -> bool:
    """The shared per-prompt guard of both opt-ins; True when neither is configured."""
    if client.launch_only:
        return _interactive_launch()
    expected = getattr(client, "executable", "")
    return _interactive_executable(expected) if expected else True


# Clients whose own record gives every command an explicit result, with the stable turn ID each one binds.
_OUTCOME_TURN = {"antigravity": re.compile(r"i[0-9]{1,9}"),  # step_index of the explicit user input
                 "claude-code": re.compile(r"u[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")}  # uuid
_OUTCOME_CLIENTS = set(_OUTCOME_TURN)
_OUTCOME_STEP = ("prefix", "text", "suffix", "status", "exit", "failed", "edit", "tool_success")  # Job fields.
_EDIT_STEP = (*_OUTCOME_STEP, "detail", "paths")  # One edit of a local success job (patch_excerpts only).
_ATTRIBUTION_TURN = re.compile(r"t[1-9][0-9]{0,8}")  # The adapter's prompt-level turn ID (``pending["turn_id"]``).
_WIRE_STEP = ("text", "exit", "failed", "tool_success")
_WIRE_EDIT = ("text", "detail", "paths", "edit")
_LEARN_FIELDS = ("session_id", "prior_token", "token", "task", "action", "outcome", "correction")
_OBSERVE_FIELDS = ("session_id", "token", "action", "outcome")
_BEFORE_KEYS = {"decision_id", "applicable", "conditional", "context", "withheld", "token"}


def _engine(client: _Client, op: str, **kwargs: Any) -> Any:
    """``U._engine`` locally. With ``engine_socket``: ``enabled``, ``before`` (the server's reply dict) and, from
    the queue worker only, token-bound ``learn`` and ``observe`` over the socket. None on any failure (no cache, no
    fallback: the turn gets no guidance, the job is dropped)."""
    if client.remote is None:
        cfg = client.bridge
        if client.router_pin and _load(str(cfg.path), pin=client.router_pin, make_state=False) is None:
            return None  # A prior queued correction may have delayed this call past a disable.
        if op == "before":  # Per turn, whatever the bridge's reconciliation setting; the engine's flag still applies.
            cfg = replace(cfg, trial_enabled=kwargs.pop("trials", False) is True)
            kwargs.pop("outcomes", None)  # A socket-only request field.
        return U._engine(cfg, op, **kwargs)
    if client.remote_workspace_pin and _load(str(client.bridge.path), make_state=False) != client:
        return None  # A detached worker must still have the same workspace and child binding.
    remote = _remote_module()
    binding = {"account": remote.account(), "client": client.name, "project": client.bridge.project}
    # The event router already checked the synchronous prompt. Detached content jobs
    # must obtain fresh authority after waiting in the queue.
    if (client.remote_workspace_pin and op in ("learn", "observe", "outcome")
            and remote.call(client.remote, binding, "eligible") is not True):
        return None
    if op == "enabled":
        result = remote.call(client.remote, binding, "enabled")
        return result if isinstance(result, bool) else None
    if op == "before":
        patches = ((client.name == "claude-code" or client.verify_edit_files) and client.human and client.bridge.patch_excerpts
                   and client.bridge.outcomes and kwargs["learn"] is True and kwargs.get("outcomes") is True)
        exits = (client.command_exits and client.human and client.bridge.outcomes and kwargs["learn"] is True
                 and kwargs.get("outcomes") is True)
        result = remote.call(client.remote, binding, "before", session_id=kwargs["session_id"],
                             turn_id=kwargs["record_turn_id"], task=kwargs["task"],
                             opening=kwargs["turn_id"] is not None, learn=kwargs["learn"],
                             **({"learn_opening": True} if kwargs.get("learn_opening") is True
                                and client.bridge.learn_opening and kwargs["turn_id"] and kwargs["learn"] else {}),
                             **({"trials": True} if kwargs.get("trials") is True else {}),
                             **({"outcomes": True} if kwargs.get("outcomes") is True else {}),
                             **({"patch_excerpts": True} if patches else {}),
                             **({"command_exits": client.command_tool} if exits else {}),
                             **({"decision_check": True} if kwargs.get("checks") is True else {}),  # Old wire otherwise.
                             # Previous trusted task with its own token; the server verifies both or ignores them.
                             **({"prior_token": kwargs["prior_token"], "previous_task": kwargs["previous_task"]}
                                if isinstance(kwargs.get("prior_token"), str)
                                and isinstance(kwargs.get("previous_task"), str) else {}))
        # Each requested opt-in adds exactly one boolean acknowledgment.
        keys = (_BEFORE_KEYS | ({"outcomes"} if kwargs.get("outcomes") is True else set())
                | ({"patch_excerpts"} if patches else set()) | ({"command_exits"} if exits else set())
                | ({"decision_check"} if kwargs.get("checks") is True else set()))
        if (not isinstance(result, dict) or set(result) != keys or not isinstance(result["context"], str)
                or not isinstance(result.get("outcomes", False), bool)
                or not isinstance(result.get("patch_excerpts", False), bool)
                or not isinstance(result.get("command_exits", False), bool)
                or not isinstance(result.get("decision_check", False), bool)
                or not isinstance(result["applicable"], list) or not isinstance(result["conditional"], list)
                or not isinstance(result["withheld"], bool)
                or not (result["token"] is None or isinstance(result["token"], str))):
            return None
        return result
    if op == "outcome":
        steps = kwargs.get("steps")
        if (not client.human or not client.bridge.outcomes
                or not all(isinstance(kwargs.get(k), str) for k in ("session_id", "token", "task"))
                or not isinstance(steps, list) or not 0 < len(steps) <= U._MAX_STEPS):
            return None
        edits = not all(map(_wire, steps))
        if edits and not _authorized_edits(client, remote, kwargs):
            return None
        extra = {}
        if "observation" in kwargs:
            observation = kwargs["observation"]
            if (not edits or not remote._edit_observation(kwargs["token"])
                    or not _plain_observation(client.bridge, observation)):
                return None
            extra["observation"] = observation
        if kwargs.get("partial") is True:  # An older server refuses the field: the report is lost, never misread.
            extra["partial"] = True
        return remote.call(client.remote, binding, "outcome", session_id=kwargs["session_id"],
                           token=kwargs["token"], task=kwargs["task"], steps=steps, **extra)
    fields = {"learn": _LEARN_FIELDS, "observe": _OBSERVE_FIELDS}.get(op, ())
    if not fields or not client.human or not all(isinstance(kwargs.get(k), str) for k in fields):
        return None  # No other op goes remote; a job without tokens, or queued before an opt-out, is dropped.
    return remote.call(client.remote, binding, op, **{k: kwargs[k] for k in fields})


def _spawn(client: _Client, job: dict[str, Any]) -> None:
    """Queue one engine call in this client's queue and start a detached worker of this adapter."""
    jobs = U._private_dir(client.bridge.state / "jobs")
    if job["op"] in U._LEARNING and client.remote is None:  # A socket client never writes the engine host's signal.
        job = {**job, "mark": U._mark(client.bridge)}
    try:
        U._write_private(jobs / f"{time.time_ns()}-{os.getpid()}-{job['op']}.json", job)
    except BaseException:
        U._unmark(client.bridge, job.get("mark"))
        raise
    pin = ["--router-pin", client.router_pin] if client.router_pin else []
    if client.bridge.learn_opening:
        pin.append("--learn-opening")
    if client.remote_workspace_pin:
        pin.extend(["--remote-workspace-pin", client.remote_workspace_pin])
    subprocess.Popen([sys.executable, "-IB", os.path.abspath(__file__), "--config", str(client.bridge.path),
                      "--drain", *pin], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)


# ---------------------------------------------------------------- turn start

def _echo(task: str, state: dict[str, Any]) -> bool:
    """True when the text carries what this host injected: never a human message."""
    if any(p in task for p in U._NOTICE_PARTS) or U._CHANGE_STATUS in task or _INJECTED_HEAD in task:
        return True
    return U._digest(task) in (state.get("injected") or [])


def _method_bridge(client: _Client) -> Any:
    """Recheck both pins. The canonical parent is for ledger access only, never for client capture."""
    cfg = client.bridge
    if (client.remote is not None or client.remote_workspace_pin or not client.router_pin
            or not client.workspace_pin or not client.executable or client.name not in ("claude-code", "antigravity")
            or not client.human or not client.trials or not cfg.outcomes or not cfg.trial_enabled):
        return None
    try:
        if (cfg.path != cfg.engine_root.parent / "projects" / cfg.project / f"{client.name}.json"
                or not (cfg.engine_root.parent / "method-sharing.json").is_file()
                or _load(str(cfg.path), pin=client.router_pin, make_state=False) != client):
            return None
        parent = U._load(str(cfg.path.with_name("bridge.json")), make_state=False)
        if (parent and parent.root == cfg.root and parent.project == cfg.project
                and parent.engine_root == cfg.engine_root and parent.interactive_cli_only and parent.human_attribution
                and parent.outcomes and parent.trial_enabled and not parent.session_only and not parent.verified_channel):
            return parent
    except Exception:
        pass
    return None


def _routed_job(client: _Client, local: Any, cfg: Any, op: str, **kw: Any) -> Any:
    """The router worker rechecks each job. Never use the parent as the client's learning profile."""
    if _load(str(cfg.path), pin=client.router_pin, make_state=False) != client:
        return None
    if (op == "change" and "method_stamp" in kw) or (op == "learn" and "delivered_method" in kw):
        parent = _method_bridge(client) if kw.pop("method_pin", None) == client.router_pin else None
        if parent:
            import method_followup

            def current():
                return _method_bridge(client) == parent

            if op == "change":
                return method_followup.standalone(parent, client_check=current, **kw).status
            from mnemostack.learning import _universal, universal
            prior, delivered = kw.pop("prior_turn_id"), kw.pop("delivered_method")
            exchange = universal.Exchange(**kw)
            followup = method_followup.prepare(parent, exchange, prior, delivered, client_check=current)
            if followup:
                # This follow-up carries a live client check. Never opt the exchange into batch changes.
                return _universal.learn(cfg.engine_root, cfg.project, exchange, None, prior_turn_id=prior,
                                        interactive=True, method_followup=followup).status
            kw["prior_turn_id"] = prior
        if op == "change":
            return None
    return local(cfg, op, **kw)


def _begin(client: _Client, session: str, turn: str, text: Any, state: dict[str, Any], attributed: bool,
           stats: dict[str, Any] | None = None, *, first: bool = False) -> str:
    """Guidance for one new turn (empty when none) and, when attribution holds, the previous exchange queued.

    ``stats`` (optional) receives the content-free ``prompts.jsonl`` row of this turn; see CLIENTS.md."""
    cfg = client.bridge
    state.pop("opening", None)  # A later prompt supersedes an opening job that has not yet started.
    task = U.safe(text, U._MAX_TASK, cfg.hashes)
    if not task.strip() or _echo(task, state):
        return ""  # Injected or empty: no delivery, no decision, no learning; the stored turns are kept.
    if attributed and client.human and not _interactive_start(client):
        if client.remote_workspace_pin:
            return ""  # Workspace consent is restricted to the verified interactive executable.
        attributed = False  # Not a verified interactive start: guidance only, nothing learned or measured.
    previous, now = state.pop("previous", None), time.time()
    state.pop("pending", None)
    opening = not state.get("seen")
    state["seen"] = True
    # The session arm is fixed before anything is queued; a control session is read-only and never learns, also
    # after a settings change (a session once assigned control stays blind).
    arm = U._turn_arm(cfg, session, state)
    learn = client.human and attributed and arm == "treatment" and not _WRAPPED.fullmatch(task)
    trials = client.trials and learn  # Never a control, injected, machine-wrapped or unattributed turn.
    # Opt-in control measurement: the same human-input test, control arm and local engine only; never trains.
    measured = (cfg.control_repeats and client.human and client.remote is None and attributed and arm == "control"
                and not _WRAPPED.fullmatch(task))
    # Treatment turns kept before the arm marker existed carry none (control turns always did): unambiguous.
    exchange = (learn and isinstance(previous, dict) and previous.get("arm", "treatment") == "treatment"
                and now - previous.get("at", 0) <= U._MAX_AGE and previous.get("turn_id") != turn)
    withheld = U._learning_pending(cfg)
    ask = {"task": task, "session_id": session, "arm": arm, "record_turn_id": turn,
           "turn_id": turn if learn and opening and not exchange and not withheld else None,  # None: records nothing.
           "trials": trials}
    candidate = (first and cfg.learn_opening and ask["turn_id"] is not None and task == text
                 and len(task) <= U._MAX_TASK and not any(mark in task for mark in (
                     "***", U._MASKED, U._WITHHELD, "[truncated]", U._OUTCOME_NOTICE))
                 and (client.remote is not None or U._engine(cfg, "screen", values=[task]) is False))
    # Selection context: only the immediately preceding trusted task of this same fresh treatment exchange (already
    # masked when kept), never its action or outcome. Local engine: as in the Codex bridge. Remote: only with the
    # client opt-in and the prior token, so the server can bind it to that turn.
    if exchange and isinstance(previous.get("task"), str):
        if client.remote is None:
            ask["previous_task"] = previous["task"]
        elif client.previous and isinstance(previous.get("token"), str):
            ask.update(previous_task=previous["task"], prior_token=previous["token"])
    token, acknowledged, queued, patch_ack, exit_ack = None, False, False, False, False
    asked = time.monotonic()
    projection = projected_id = None
    clean = trials and task == text and not any(m in task for m in (
        "***", U._MASKED, U._WITHHELD, "[truncated]", U._OUTCOME_NOTICE))
    if client.remote is None:
        parent = _method_bridge(client) if clean and not withheld else None
        if parent:
            projection = U._projection(parent, task)
        with U._marked(cfg, not withheld and (ask["turn_id"] is not None or projection is not None)) as finish:
            if projection:
                from mnemostack.learning import universal

                offer = projection.offer(parent, task, finish)

                @contextlib.contextmanager
                def guard():
                    with offer.guard() as valid:
                        yield valid and _method_bridge(client) == parent

                projected_id = universal.projection_id(cfg.project, offer)
                ask.update(projection=replace(offer, guard=guard), method_stamp=projection.stamp)
            before = None if withheld else _engine(client, "before", **ask)
            answer = "skipped_pending" if withheld else "unavailable" if before is None else "ok"
            if before is not None and before[5] is not None:
                change = before[5]
                if projection and "method_stamp" in change:
                    change = dict(change, method_pin=client.router_pin)
                _spawn(client, {"op": "change", "kwargs": change})
                queued = True  # Socket clients learn it from the server's fixed status prefix (below).
    else:  # An attributed learning turn gets its token even while guidance is withheld on either side.
        # A trusted turn of an outcomes client asks for its token to cover one outcome report as well.
        reply = _engine(client, "before", **ask, **({"learn_opening": True} if candidate else {}),
                        learn=learn, outcomes=client.bridge.outcomes and learn,
                        checks=client.checks and learn)  # Asked only on a trusted turn that gets a token.
        answer = "unavailable" if reply is None else "withheld" if reply["withheld"] else "ok"
        token = reply["token"] if reply is not None and learn else None  # Untrusted turns never hold a token.
        acknowledged = bool(token and reply["outcomes"] is True) if "outcomes" in (reply or {}) else False
        withheld = withheld or bool(reply is not None and reply["withheld"])
        patch_ack = bool(acknowledged and not withheld and reply is not None and reply.get("patch_excerpts") is True)
        exit_ack = bool(acknowledged and reply is not None and reply.get("command_exits") is True)
        # The acknowledgment counts only together with this turn's token: the server binds it to that trusted
        # turn and its decision, and observe spends the same token.
        checked = bool(token and reply is not None and reply.get("decision_check") is True)
        # A current server prefixes the fixed change status to the context of a trusted opening turn whose change it
        # queued. Split only the exact constant (alone or followed by a blank line) before any accounting, delivery or
        # state; it counts only with this turn's token on an opening request. An older server never sends it.
        remote_context = reply["context"] if reply is not None else ""
        mark = U._CHANGE_STATUS
        if remote_context == mark or remote_context.startswith(mark + "\n\n"):
            remote_context = remote_context[len(mark) + 2:]
            queued = bool(token and learn and ask["turn_id"] is not None)
        before = None if reply is None or withheld else (reply["decision_id"], None, reply["applicable"],
                                                         remote_context, reply["conditional"], None, None, checked)
    before_ms = round((time.monotonic() - asked) * 1000)
    if exchange:
        job = {"task": previous["task"], "action": previous["action"], "outcome": previous["outcome"],
               "correction": task, "session_id": session, "turn_id": turn}
        if client.remote is not None:  # Bound to the prior and this turn by server-issued tokens, or dropped.
            job.update(prior_token=previous.get("token"), token=token)
        else:  # The engine binds the exchange to the prior turn's decision, as in the Codex bridge.
            job["prior_turn_id"] = previous["turn_id"]
            delivery = previous.get("delivered_method")
            if (clean and client.workspace_pin and isinstance(delivery, dict)
                    and delivery.get("pin") == client.router_pin):
                job.update(method_pin=client.router_pin, delivered_method=dict(
                    decision=delivery.get("decision"),
                    proof=U._digest(delivery.get("stamp"), session, previous["turn_id"], turn, task)))
        if client.remote is None or (job["prior_token"] and token):
            _spawn(client, {"op": "learn", "kwargs": job})
    if (measured and isinstance(previous, dict) and previous.get("arm") == "control"
            and now - previous.get("at", 0) <= U._MAX_AGE and previous.get("turn_id") != turn):
        # Same exchange and pairing rules as ``learn``; the engine only links a repeat to a control decision.
        _spawn(client, {"op": "measure", "kwargs": {
            "task": previous["task"], "action": previous["action"], "outcome": previous["outcome"],
            "correction": task, "session_id": session, "turn_id": turn, "prior_turn_id": previous["turn_id"]}})
    enabled = _engine(client, "enabled") if before is not None or withheld else None
    notice = U._NOTICE if enabled is True else ""
    if before is not None and enabled is not True:
        # Disabled or unreachable after the reply: its selection is stale. Not delivered, observed or kept as
        # this turn's decision; a remote token is dropped too, so the server observes nothing for it.
        before, token, acknowledged, answer = None, None, False, "lost_after_reply"
        # Prior learning already queued above stays; this turn neither trains, measures nor pairs at Stop.
        learn, trials, measured = False, False, False
    decision, _, applicable, context, conditional = before[:5] if before is not None else (None, None, [], "", [])
    status = U._CHANGE_STATUS if queued and notice else ""  # As in the Codex bridge; never stored or replayed.
    context = U._whole_guidance(context, U._room(notice, status)) if arm == "treatment" else ""
    if arm == "treatment" and before and before[3] and not context:
        applicable, conditional = [], []  # Do not observe an oversized legacy reply.
    if stats is not None:  # Codes, flags, counts and milliseconds only; the local arm only for a local engine.
        stats.update(client=client.name, engine="local" if client.remote is None else "remote", before=answer,
                     before_ms=before_ms, withheld=bool(withheld), offered=bool(context.strip()),
                     offered_chars=len(context) if context.strip() else 0, notice=bool(notice),
                     applicable=len(applicable) if isinstance(applicable, list) else 0,
                     conditional=len(conditional) if isinstance(conditional, list) else 0, change_queued=bool(status),
                     **({"arm": arm} if client.remote is None and arm in ("treatment", "control") else {}))
    delivered = (projected_id and decision and before and (projected_id, 1) in before[6]
                 and context.strip() and context == before[3])
    context = "\n\n".join(part for part in (notice, status, context) if part.strip())
    state["pending"] = {"turn_id": turn, "task": task, "prompt": U._digest(task), "decision_id": decision,
                        "arm": arm, "applicable": applicable, "conditional": conditional, "withheld": withheld,
                        # From the local engine, or a remote server's acknowledgment: see ``U._observable``.
                        "decision_check": bool(before is not None and len(before) > 7 and before[7] is True),
                        "at": now, "token": token, "session": session, "trials": trials,
                        "outcome_ack": acknowledged, "measured": measured,
                        "mode": "learn" if learn else "read-only", "notice_delivered": bool(notice),
                        "notice_chars": len(notice), "stopped": False, "observed": False}
    if delivered:
        state["pending"]["delivered_method"] = dict(decision=decision, stamp=projection.stamp, pin=client.router_pin)
    if exit_ack and token:
        state["pending"]["exit_ack"] = True  # This turn's token may carry the transport's typed exits.
    if patch_ack and token and task == text:
        state["pending"]["patch_grant"] = _patch_grant(client, session, token, task, now)
    if (candidate and client.remote is None and enabled is True and not queued and before is not None
            and len(before) > 10 and before[10] is True and before[1] == "treatment" and before[5] is None):
        state["opening"] = U._opening_key(cfg, session, turn, task.strip(), now)
    state["notice"] = {"turn_id": turn, "delivered": bool(notice), "chars": len(notice)}
    return context


def _claude_prompt(client: _Client, session: str, event: dict[str, Any], state: dict[str, Any],
                   stats: dict[str, Any] | None = None, *, first: bool = False) -> dict[str, Any]:
    task = U.safe(event.get("prompt"), U._MAX_TASK, client.bridge.hashes)
    pending = state.get("pending")
    if (isinstance(pending, dict) and not pending.get("stopped") and pending.get("prompt") == U._digest(task)
            and time.time() - pending.get("at", 0) <= _REPEAT_WINDOW):
        return {}  # Repeated invocation for the same turn: delivered once.
    state["turns"] = int(state.get("turns", 0)) + 1
    context = _begin(client, session, f"t{state['turns']}", event.get("prompt"), state, attributed=True,
                     stats=stats, first=first)
    if not context:
        return {}
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": context}}


def _agy_current(pending: dict[str, Any], text: Any) -> bool:
    """Only the original input or this receipt's exact host output, never a historical or masked echo."""
    return isinstance(text, str) and U._digest(text) in (pending.get("input_digest"), pending.get("injection"))


def _agy_prompt(client: _Client, session: str, event: dict[str, Any], state: dict[str, Any],
                stats: dict[str, Any] | None = None, *, first: bool = False) -> dict[str, Any]:
    steps, number, text = event.get("initialNumSteps"), event.get("invocationNum"), event.get("lastUserInput")
    if (not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (steps, number))
            or not isinstance(text, str)):
        state.pop("pending", None)
        return {}  # Unsupported shape.
    digest = U._digest(U.safe(text, U._MAX_TASK, client.bridge.hashes))
    key = [steps, digest]
    pending = state.get("pending")
    if number:
        # The client advances both counters after tools. Keep the original decision and its permissions;
        # never perform another before, pair another correction or upgrade an unattributed prompt.
        if isinstance(pending, dict) and not pending.get("stopped"):
            if (pending.get("session") != session or not _agy_current(pending, text)
                    or pending.get("invocation") != number - 1 or steps < pending.get("steps_seen", steps + 1)
                    or not 0 <= time.time() - pending.get("at", 0) <= U._MAX_AGE):
                state.pop("pending", None)
            else:
                pending.update(invocation=number, steps_seen=steps)
        return {}
    state.pop("pending", None)  # A reset must never reuse the prior turn's authority.
    if state.get("turn_key") == key:
        return {}
    # A new turn's input is attributable only when it differs from the previous turn's input.
    attributed = state.get("last_input") != digest
    state["turn_key"], state["last_input"] = key, digest
    state["turns"] = int(state.get("turns", 0)) + 1
    context = _begin(client, session, f"t{state['turns']}", text, state, attributed, stats=stats,
                     first=first and steps == 1)
    if isinstance(state.get("pending"), dict):
        state["pending"].update(invocation=0, steps_seen=steps, input_index=steps - 1, input_digest=U._digest(text),
                                verify_edit_files=client.verify_edit_files and text == state["pending"]["task"])
    if not context:
        return {}
    message = f"{_INJECTED_HEAD}\n\n{context}"
    state["pending"]["injection"] = U._digest(message)
    state["injected"] = [*(state.get("injected") or [])[-7:], U._digest(U.safe(message, U._MAX_TASK))]
    return {"injectSteps": [{"userMessage": message}]}


# ---------------------------------------------------------------- turn end

def _tail(path: Path) -> list[str] | None:
    """Complete lines of the last bytes of a regular file owned by this user, or None."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
            return None
        start = max(0, info.st_size - _MAX_TRANSCRIPT)
        source.seek(start)
        lines = source.read(_MAX_TRANSCRIPT).decode("utf-8", "replace").splitlines()
    return lines[1:] if start else lines


def _human_text(entry: dict[str, Any]) -> str | None:
    """Text of a plain user message entry; None for meta, tool results and anything else."""
    if entry.get("type") != "user" or entry.get("isMeta") or "toolUseResult" in entry:
        return None
    content = (entry.get("message") or {}).get("content") if isinstance(entry.get("message"), dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content and all(isinstance(b, dict) and b.get("type") == "text"
                                                     for b in content):
        return "\n".join(b.get("text") if isinstance(b.get("text"), str) else "" for b in content)
    return None


def _claude_steps(client: _Client, event: dict[str, Any], session_id: str, prompt: str, final: str | None = None,
                  exits: bool = False) -> tuple[list[dict[str, Any]], int, str | None, bool] | None:
    """(steps, unrecorded, outcome turn, pending) from Claude Code's own transcript, or None when the turn is
    unprovable. ``final`` (see _claude_outcome) is dropped when a later prompt closes the turn."""
    cfg = client.bridge
    path = event.get("transcript_path")
    if not isinstance(path, str) or not os.path.isabs(path):
        return None
    real = Path(os.path.realpath(path))
    if client.transcripts not in real.parents:
        return None
    lines = _tail(real)
    if lines is None:
        return None
    entries = []
    last_gap = -1
    deltas = []
    for line in lines:
        count = len(entries)
        with contextlib.suppress(ValueError):
            entry = json.loads(line)
            if isinstance(entry, dict) and entry.get("sessionId") == session_id and not entry.get("isSidechain"):
                entries.append(entry)
            elif (isinstance(entry, dict) and entry.get("type") in ("file-history-delta", "file-history-snapshot")
                  and "sessionId" not in entry):
                deltas.append((count, entry))
                continue  # Checked separately against this prompt's closed edits, only for the fallback.
        if len(entries) == count:
            last_gap = count
    start = next((i for i in reversed(range(len(entries)))
                  if (text := _human_text(entries[i])) is not None
                  and U._digest(U.safe(text, U._MAX_TASK, cfg.hashes)) == prompt), None)
    if start is None or U._owned(entries[start].get("cwd"), cfg.root) is None:
        return None
    turn = []
    for entry in entries[start + 1:]:
        if _human_text(entry) is not None:
            if client.remote is not None and cfg.patch_excerpts:
                cfg = replace(cfg, patch_excerpts=False)  # A newer prompt superseded this edit turn.
            final = None  # The next user message starts another turn: the Stop's message is not this turn's end.
            break  # The next user message starts another turn.
        turn.append(entry)
    errors: dict[str, bool] = {}
    results: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for entry in turn:
        if entry.get("type") != "user":
            continue  # Request records (``api-request-blob``) repeat results without their metadata: never a result.
        content = (entry.get("message") or {}).get("content") if isinstance(entry.get("message"), dict) else None
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("tool_use_id"), str):
                errors[block["tool_use_id"]] = block.get("is_error") is True
                results[block["tool_use_id"]] = (entry, block)
    # Typed exits of the opted-in command transport, only while its pinned user-scope entry is unchanged.
    typed: dict[str, int] = {}
    trusted: bool | None = None
    discovery: set[str] = set()  # Proven native tool lookups: turn metadata, never a step.
    steps: list[dict[str, Any]] = []
    ids: list[Any] = []  # tool_use ID of each recorded step, in order.
    unrecorded = 0
    for entry in turn:
        if entry.get("type") != "assistant":
            continue
        content = (entry.get("message") or {}).get("content") if isinstance(entry.get("message"), dict) else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            if (isinstance(block.get("id"), str) and block["id"] in results and block["id"] not in discovery
                    and _discovery(block, *results[block["id"]])):
                discovery.add(block["id"])
                continue
            if len(steps) >= U._MAX_STEPS or (block.get("name") == "Bash" and U._foreign_command(
                    (block["input"] if isinstance(block.get("input"), dict) else {}).get("command"), entry.get("cwd"), cfg.root)):
                unrecorded += 1  # Over the limit, or a command rooted in a separate nested checkout.
                continue
            command = _transport_call(client, block)
            if command is not None and block.get("id") in results:
                if trusted is None:
                    server = _COMMAND_TOOL.fullmatch(client.command_tool)[1]
                    trusted = _transport_digest(server, cfg.root) == client.command_transport
                code = _transport_exit(client, *results[block["id"]]) if trusted else None
                if code is not None and block["id"] not in typed:
                    typed[block["id"]] = code
            if block.get("id") in typed:
                status = "failed" if typed[block["id"]] else "completed"
                step = {"detail": [], "edit": False, "failed": status == "failed", "status": status,
                        "prefix": "command: ", "text": U.safe(command, U._STEP_TEXT, cfg.hashes), "suffix": f" [{status}]"}
            else:
                step = _claude_step(cfg, block, errors.get(block.get("id")))
            if U._flagged(cfg, step["prefix"] + step["text"] + step["suffix"]):
                step["text"] = U._WITHHELD
            steps.append(step)
            ids.append(block.get("id"))
    outcome, pending = (None, False) if unrecorded else _claude_outcome(entries[start], turn, steps, ids, final, cfg,
                                                                        typed, discovery, exits)
    # A complete turn always wins. Check an independently bound recovery before a leading
    # clean segment can mask it. A failure in the prefix rules out the fallback.
    if (outcome is None and not pending and not unrecorded and cfg.outcomes and start >= last_gap
            and start + 1 + len(turn) == len(entries)):
        outcome = _claude_after_edit(cfg, entries[start], turn, steps, ids, final, typed, discovery, exits,
                                     [row for index, row in deltas if index > start])
    if outcome is None and not pending and not unrecorded:
        outcome, pending = _claude_segment(entries[start], turn, steps, ids, final)
        if outcome is None and not pending:
            outcome = _claude_after_refusal(entries[start], turn, steps, ids, final)
    return steps, unrecorded, outcome, pending


_COMMAND_EVIDENCE = 400  # Whole command evidence: mirrors universal_outcomes._MAX_TEXT (remote_engine checks it again).


def _whole_command(cfg: Any, step: dict[str, Any], command: str) -> bool:
    """A command step whose display text is only the length cut of this exact command, and the whole command is within
    the evidence bound, unmasked and not flagged. Then the outcome job may carry the whole command; nothing else changes."""
    if cfg is None or step.get("prefix") != "command: " or len(command) > _COMMAND_EVIDENCE:
        return False
    whole = U.safe(command, _COMMAND_EVIDENCE, cfg.hashes)
    return (whole == command and step["text"] == U.safe(command, U._STEP_TEXT, cfg.hashes)
            and not U._flagged(cfg, "command: " + command))


def _permitted(value: Any) -> bool:
    """A recognized positive permission decision: the scalar ``"allow"`` or an object with ``decision: "accept"``."""
    return value == "allow" or (isinstance(value, dict) and value.get("decision") == "accept")


def _denied(*records: Any) -> bool:
    """True when any record carries a permission decision that is not a recognized positive form, or an
    interruption. Any other type, a negative or an unknown value counts as denied."""
    return any(isinstance(r, dict) and (("permissionDecision" in r and not _permitted(r["permissionDecision"]))
                                        or r.get("interrupted") is True) for r in records)


def _claude_outcome(start: dict[str, Any], turn: list[dict[str, Any]], steps: list[dict[str, Any]],
                    ids: list[Any], final: str | None = None, cfg: Any = None, typed: dict[str, int] | None = None,
                    discovery: set[str] | None = None, exits: bool = False) -> tuple[str | None, bool]:
    """Turn ID (``u<uuid of the prompt entry>``) for an outcome job when the turn is exact, else None.

    Exact: every call is a foreground ``Bash`` call made directly (``caller.type == "direct"``, no
    ``run_in_background``) with a string ID used once, alone in its assistant entry and made after the previous
    result; every user entry is one ``tool_result`` for the open call, either an explicit failure (``is_error``
    exactly true, ``toolUseResult`` a string) or an affirmative success (``is_error`` exactly false,
    ``toolUseResult`` a dict with ``interrupted`` exactly false); no entry, call or result carries a
    ``permissionDecision`` other than a recognized positive form (``_permitted``) or ``interrupted: true``; a failure
    also needs that positive decision on its result entry, since a denial can look the same; a result entry's
    ``sourceToolAssistantUUID``, when present, names the calling assistant entry; assistant text closes the turn
    after the last result, or ``final`` (the bound Stop's non-empty ``last_assistant_message``, passed only when no
    later prompt follows) stands in for that text. Returns (turn ID or None, pending): pending when only the last
    call's result is missing and an earlier call failed, so a brief reread may close a recovery. Result contents are never read and no exit code is made up: the steps get ``exit: None`` and
    ``tool_success`` true or false. Observation steps are unchanged when the turn is not exact.

    With ``cfg.patch_excerpts``, direct ``Edit``/``Write`` calls are exact too when ``_edit_bound`` holds for their
    result; such a turn is kept only when nothing failed, no success was reinterpreted and a ``Bash`` call is last.
    Each edit step then gets ``paths`` and ``excerpt`` (``_edit_detail``), used by the outcome job only. A direct
    ``Read`` is exact when ``_read_bound`` holds and a later bound edit changes the same file; its step is marked
    ``read`` and left out of the job, and its observation step is unchanged.

    ``typed`` maps calls of the opted-in command transport to the adapter's own typed exit (``_transport_exit``): such
    a call takes a ``Bash`` call's place, exit 0 as an affirmative success and any other exit as a failure.
    No other field of its result is read.

    ``discovery`` names proven native tool lookups (``_discovery``). Each keeps its place in the order (alone in its
    entry, its result before the next call) but adds no step, verdict or answer."""
    typed, discovery = typed or {}, discovery or set()
    turn_id = f"u{start.get('uuid')}"
    if not isinstance(start.get("uuid"), str) or not _OUTCOME_TURN["claude-code"].fullmatch(turn_id):
        return None, False
    open_id: str | None = None
    caller_uuid: Any = None  # uuid of the assistant entry that made the open call.
    commands: dict[str, str] = {}
    verdicts: dict[str, bool] = {}
    edits: dict[str, tuple[str, dict[str, Any], dict[str, Any]]] = {}  # ID -> (tool, input, result record).
    reads: dict[str, tuple[str, dict[str, Any]]] = {}  # ID -> (project-relative path, input) of a bound Read.
    interpreted = False  # A non-error result that Claude Code reinterpreted from a nonzero exit.
    answered = False
    for entry in turn:
        message = entry.get("message") if isinstance(entry.get("message"), dict) else {}
        blocks = message.get("content") if isinstance(message.get("content"), list) else []
        if entry.get("type") == "assistant":
            uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
            if not uses:
                answered = answered or (open_id is None and any(isinstance(b, dict) and b.get("type") == "text"
                                                                for b in blocks))
                continue
            use = uses[0]
            args = use.get("input") if isinstance(use.get("input"), dict) else {}
            caller = use.get("caller")
            editing = getattr(cfg, "patch_excerpts", False) is True and use.get("name") in _BOUND_EDITS
            reading = getattr(cfg, "patch_excerpts", False) is True and use.get("name") == "Read"
            command = use.get("name") == "Bash" or use.get("id") in typed
            lookup = use.get("id") in discovery
            if (len(uses) > 1 or open_id is not None or (not command and not editing and not reading and not lookup)
                    or _denied(entry, use) or not isinstance(use.get("id"), str) or use["id"] in commands
                    or not isinstance(caller, dict) or caller.get("type") != "direct"
                    or args.get("run_in_background", False) is not False
                    or (not lookup and not isinstance(args.get("command" if command else "file_path"), str))
                    or (reading and (not set(args) <= _READ_KEYS or any(
                        type(args[k]) is not int or args[k] < 0 for k in set(args) & {"offset", "limit"})))):
                return None, False  # Parallel, nested, background, other tool or reused ID: order or effect unknown.
            open_id, answered, caller_uuid = use["id"], False, entry.get("uuid")
            if lookup:
                continue
            if editing or reading:
                rel = U._relative(args["file_path"], cfg.root, cfg.hashes)
                if rel == "<outside>":
                    return None, False
            if reading:
                commands[open_id] = "Read"  # The step text _claude_step gives any other tool.
                reads[open_id] = (rel, args)
            elif editing:
                commands[open_id] = f"{rel} ({use['name']})"  # The step text _claude_step gives an edit.
                edits[open_id] = (use["name"], args, {})
            else:
                commands[open_id] = args["command"]
        elif entry.get("type") == "user":
            result = blocks[0] if len(blocks) == 1 and isinstance(blocks[0], dict) else {}
            attached = entry.get("toolUseResult")
            if (result.get("type") != "tool_result" or open_id is None or result.get("tool_use_id") != open_id
                    or _denied(entry, result, attached)
                    or ("sourceToolAssistantUUID" in entry
                        and (not isinstance(caller_uuid, str) or entry["sourceToolAssistantUUID"] != caller_uuid))):
                return None, False  # Meta or interrupt entries, or a result for another call.
            if open_id in discovery:
                open_id = None  # Metadata only: the next call may follow, no verdict and no answer.
                continue
            if open_id in typed:
                verdicts[open_id] = typed[open_id] == 0  # The adapter's typed exit: nothing read from output.
            elif open_id in reads:
                if not _read_bound(reads[open_id][1], result, attached):
                    return None, False  # Failed, unmatched or non-text read: what the agent saw is unknown.
                verdicts[open_id] = True
            elif open_id in edits:
                if not _edit_bound(edits[open_id][0], edits[open_id][1], result, attached):
                    return None, False  # Failed, unmatched or user-modified edit: its effect is unknown.
                edits[open_id] = (*edits[open_id][:2], attached)
                verdicts[open_id] = True
            elif (result.get("is_error") is True and isinstance(attached, str)
                    and _permitted(entry.get("permissionDecision"))):  # Else a denial is indistinguishable.
                verdicts[open_id] = False
            elif result.get("is_error") is False and isinstance(attached, dict) and attached.get("interrupted") is False:
                verdicts[open_id] = True
                interpreted = interpreted or "returnCodeInterpretation" in attached
            else:
                return None, False  # Missing, conflicting or interrupted status, or an unauthorized failure.
            open_id, answered = None, False
    if open_id is not None:
        # The last call's result is not written yet: a brief reread is due only when it may close a recovery.
        return None, not edits and not reads and False in verdicts.values() and ids == list(commands)
    # Stop can arrive before the final text is written: the bound Stop's own non-empty final message is then the
    # positive end-of-turn evidence, only after a complete last result and with no later prompt (see final).
    answered = answered or (final is not None and bool(verdicts))
    if not answered or not steps or ids != list(commands) or len(verdicts) != len(commands):
        return None, False
    for step, key in zip(steps, ids, strict=False):
        if step["failed"] == verdicts[key]:
            return None, False  # The observation status disagrees.
        if step["text"] != commands[key]:
            if not _whole_command(cfg, step, commands[key]):
                return None, False  # Masked, screened or over the evidence bound: never passed as complete.
            step["checked_command"] = commands[key]  # The job's text; the observation keeps the display cut.
    details: dict[str, list[str]] = {}
    last_edit = {commands[key].rsplit(" (", 1)[0]: i for i, key in enumerate(ids) if key in edits}
    if any(last_edit.get(rel, -1) < ids.index(key) for key, (rel, _) in reads.items()):
        return None, False  # A read is part of the evidence only for a file that a later bound edit changes.
    if edits:
        if False in verdicts.values() or interpreted or ids[-1] in edits:
            return None, False  # Success evidence needs every result successful and a check after the last edit.
        budget = {"excerpt": U._EXCERPT_TOTAL}
        for key in ids:
            if key in edits:
                details[key] = _edit_detail(cfg, *edits[key], budget)
    for step, key in zip(steps, ids, strict=False):
        if exits and key in typed and not edits:  # Granted typed exit of the pinned transport: kept as observed.
            step.update(exit=typed[key], tool_success=False)
        else:
            step.update(exit=None, tool_success=verdicts[key] and key not in edits and key not in reads)
        if key in reads:
            step["read"] = True  # Observation keeps the step; the outcome job leaves it out.
        if key in edits:
            step.update(paths=[commands[key].rsplit(" (", 1)[0]], excerpt=details[key])
    return turn_id, False


# A plain request for a program's own usage text. Stricter than the engine's ``ActionRecord.usage``: one program, at
# most one sub-command word, then the option last. No other option (it could take the next word as its value), quote,
# assignment, control operator, redirection or expansion, and no ``-h`` (an ordinary option of many programs).
_USAGE = re.compile(r"[A-Za-z0-9_./][A-Za-z0-9_./+-]*(?:(?: [A-Za-z][A-Za-z0-9_-]*)? --help| --version)")


def _usage(command: Any) -> bool:
    return isinstance(command, str) and _USAGE.fullmatch(command) is not None


def _program(step: dict[str, Any]) -> str:
    """The program a command line starts, at least as coarse as the engine's operation key; "" when withheld."""
    words = [w for w in step["text"].split() if not re.fullmatch(r"[A-Za-z_]\w*=\S*", w)]
    return re.split(r"[\\/]", words[0])[-1].casefold() if words and step["text"] != U._WITHHELD else ""


def _segment(commands: list[dict[str, Any]], steps: list[dict[str, Any]]) -> bool:
    """Mark the leading commands of a mixed turn as its outcome evidence (``_record``); False when none may be used.

    ``commands`` run from the start of the turn to its first write, concurrent call or unknown effect, so a first
    run is the turn's real first run and every change between two runs is recorded. Nothing after that point is
    joined to them. The engine reads a changed retry that failed as contrary evidence unless a later run recovers;
    that later run may lie outside the segment, so the segment ends before such a retry. A success is not reported
    when a left out run of the same program failed, or went to the background with no known result: the report would
    show only the favourable part. A bound usage request (``usage``) is in neither list: it never ran the operation,
    so it is no run, no failure, no success and no change between two runs."""
    failed: set[str] = set()
    for i, step in enumerate(commands):
        if step["failed"]:
            if _program(step) in failed and commands[i - 1]["text"] != step["text"]:
                commands = commands[:i]
                break
            failed.add(_program(step))
    kept = {id(step) for step in commands}
    passed = {_program(step) for step in commands if not step["failed"]}
    if passed and any((s["failed"] or s.get("background")) and s["prefix"] == "command: "
                      and _program(s) in passed | {""}
                      for s in steps if id(s) not in kept and s.get("usage") is not True):
        return False
    for step in commands:
        step["segment"] = True
    return bool(commands)


def _claude_group(rows: list[tuple[Any, ...]], number: int, ids: list[Any]
                  ) -> tuple[int | None, list[tuple[str, Any, Any]], bool]:
    """(next row, commands, a result still open) for all calls of the model response that starts at ``number``.

    The response may hold ``_CLAUDE_READS``, which change nothing, and one ``Bash`` call or only usage requests
    (``_usage``), each with its own single result, bound by call ID, before the next response. So no other effect runs
    beside a command, given as (ID, calling entry, result entry). Any other second command, any other tool, or a
    missing, extra or repeated result gives no next row."""
    response, waiting, known = rows[number][3], {}, set()
    commands: dict[str, tuple[str, Any, Any]] = {}
    asking = True  # Every command so far is a usage request.
    while number < len(rows):
        entry, blocks, uses, owner = rows[number]
        if entry["type"] == "assistant":
            if known and (response is None or owner != response):
                break
            for use in uses:
                key, name = use.get("id"), use.get("name")
                if name == "Bash":
                    asking = asking and isinstance(use.get("input"), dict) and _usage(use["input"].get("command"))
                if (not isinstance(key, str) or ids.count(key) != 1 or key in known
                        or (name not in _CLAUDE_READS and (name != "Bash" or (commands and not asking)))):
                    return None, [], False
                known.add(key)
                waiting[key] = entry.get("uuid")
                if name == "Bash":
                    commands[key] = (key, entry, None)
        else:
            key = blocks[0].get("tool_use_id") if len(blocks) == 1 else None
            if (not isinstance(key, str) or key not in waiting or blocks[0].get("type") != "tool_result"
                    or entry.get("sourceToolAssistantUUID", waiting[key]) != waiting[key]):
                return None, [], False
            del waiting[key]
            if key in commands:
                commands[key] = (*commands[key][:2], entry)
        number += 1
    return None if waiting else number, list(commands.values()), bool(waiting) and number == len(rows)


def _claude_segment(start: dict[str, Any], turn: list[dict[str, Any]], steps: list[dict[str, Any]],
                    ids: list[Any], final: str | None) -> tuple[str | None, bool]:
    """(turn ID, pending) as ``_claude_outcome``, for the leading commands of a completed turn that is not exact.

    Each command is checked alone by ``_claude_outcome`` against its own result. Read-only client tools are passed
    over, also beside each other or beside one command in a model response (``_claude_group``), and so are usage
    requests, never reported. Any other call, a missing or unclear result, or another second command of one response
    (made without seeing the first result) ends the segment. A denial or interruption anywhere gives no segment: the
    record does not show that a denied call never ran (see ``_claude_after_refusal`` for the one exception)."""
    rows = []
    answered = False
    for entry in turn:
        if entry.get("type") not in ("assistant", "user"):
            continue
        message = entry.get("message") if isinstance(entry.get("message"), dict) else {}
        content = message.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
        if _denied(entry, entry.get("toolUseResult"), *blocks):
            return None, False
        uses = [b for b in blocks if b.get("type") == "tool_use"]
        if entry["type"] == "assistant" and not uses:
            answered = answered or any(b.get("type") == "text" for b in blocks)
            continue  # Text and reasoning between calls.
        answered = False
        rows.append((entry, blocks, uses, message.get("id")))
    commands: list[tuple[Any, dict[str, Any]]] = []
    seen: set[Any] = set()
    turn_id = None
    number = 0
    while number < len(rows):
        entry, _, _, response = rows[number]
        if response is not None and response in seen:
            commands = [c for c in commands if c[0] != response]
            break
        if entry["type"] != "assistant":
            break
        seen.add(response)
        following, called, unfinished = _claude_group(rows, number, ids)
        if unfinished:  # A result may still be written: reread only for a command that can complete a recovery.
            return None, any(after is None for _, _, after in called) and any(c["failed"] for _, c in commands)
        if following is None:
            break
        asked = [steps[ids.index(key)] for key, _, _ in called]
        bound = [_claude_outcome(start, [call, after], [step], [key], "end")[0]
                 for (key, call, after), step in zip(called, asked, strict=True)]
        if None in bound:
            break
        if all(_usage(step["text"]) for step in asked):
            for step in asked:
                step["usage"] = True
        else:  # One command (see _claude_group).
            turn_id = bound[0]
            commands.append((response, asked[0]))
        number = following
    if not (answered or final is not None) or not _segment([c for _, c in commands], steps):
        return None, False
    return turn_id, False


def _mode_refusal(entry: dict[str, Any], blocks: list[dict[str, Any]]) -> bool:
    """A call refused by the permission mode alone: no person and no deny rule decided. Anything else is a decision
    that a later retry must not be learned from."""
    decision = entry.get("permissionDecision")
    return (entry.get("type") == "user" and entry.get("toolDenialKind") == "permission-rule"
            and isinstance(decision, dict) and decision.get("decision") == "reject"
            and decision.get("source") == "config" and decision.get("reasonType") == "mode"
            and isinstance(entry.get("toolUseResult"), str) and len(blocks) == 1
            and blocks[0].get("type") == "tool_result" and isinstance(blocks[0].get("tool_use_id"), str)
            and not _denied(*blocks))


def _recovery_cwd(cfg: Any, *records: Any) -> bool:
    """Each native cwd supplied by the client must belong to the same project, including prefix results."""
    return all(U._owned(row["cwd"], cfg.root) is not None
               for row in records if isinstance(row, dict) and "cwd" in row)


def _prior_command(step: dict, failed: dict) -> bool:
    """Never omit an earlier run of the failed program, an unresolved shell chain or a masked command."""
    return bool(_program(step) and _program(step) != _program(failed)
                and re.fullmatch(r"[A-Za-z0-9_./+-]+(?: +[A-Za-z0-9_./,:=+@%-]+)*", step["text"])
                and U._fixed_directory(step["text"]))


def _mark_recovery(client: str, suffix: list[dict[str, Any]]) -> bool:
    """Keep the whole contiguous failed-run-to-retry suffix. No edit, output or prefix steps."""
    record = _record(suffix)
    if len(record) != len(suffix) or not all(map(_typed, record)):
        return False
    validator = getattr(_remote_module(), "_recovery_suffix", None)
    if validator is None or not validator(client, record):
        return False
    for step in suffix:
        step.update(segment=True, partial=True, after_edit=True)
    return True


# Native Claude journal envelopes. API snapshots can contain copies of earlier
# requests and results. Never traverse their payloads or count them as actions.
_JOURNAL_FIELDS = {
    "last-prompt": "lastPrompt leafUuid", "mode": "mode", "permission-mode": "permissionMode",
    "session-owner": "accountUuid organizationUuid via", "atis-latch": "atis", "ai-title": "aiTitle",
    "tools-used": "tools", "api-request-route": "credential provider", "api-request-blob": "hash message",
    "api-request-shape": "shape shapeHash timestamp version",
    "api-request": ("cacheControl echoWireToolInputs id keep params querySource requestDigest "
                    "shapeHash tail thread timestamp version"),
    "call-started": "input lastRowUuid name promptUuid timestamp toolUseId",
    "attachment": "attachment cwd entrypoint gitBranch isSidechain parentUuid timestamp userType uuid version",
}
_CONTEXT_ATTACHMENTS = {"credential_org", "date", "environment", "hook_additional_context", "model",
                        "prompt_snapshot", "remote_session_change", "session_context", "silent_turn_reminder"}


def _journal_metadata(row: dict) -> bool:
    kind = row.get("type")
    if not isinstance(kind, str) or kind not in _JOURNAL_FIELDS:
        return False
    required = {"sessionId", "type", *_JOURNAL_FIELDS[kind].split()}
    optional = set()
    if kind == "attachment":
        item = row.get("attachment")
        if (not isinstance(item, dict) or not isinstance(item.get("type"), str)
                or item["type"] not in _CONTEXT_ATTACHMENTS or _denied(item)
                or item.keys() & {"message", "toolUseResult", "toolDenialKind", "backgroundTaskId"}):
            return False
        optional = {"session_id", "rendered", "renderedBesideToolResult", "renderedRole"}
    elif kind == "api-request":
        optional = {"base"}
    return required <= row.keys() <= required | optional


def _aligned_snapshot(row: dict, prompt: Any, backups: dict[str, dict]) -> bool:
    """A sessionless file-history snapshot of this prompt that only repeats backups already recorded, in order, by
    this turn's validated deltas (same relative path, identical backup). It is metadata: no action and no step."""
    snap = row.get("snapshot")
    if (row.keys() != {"type", "messageId", "isSnapshotUpdate", "snapshot"} or not isinstance(prompt, str)
            or row["messageId"] != prompt or not isinstance(row["isSnapshotUpdate"], bool)
            or not isinstance(snap, dict) or not {"messageId", "timestamp", "trackedFileBackups"} <= snap.keys()
            or snap.keys() - {"messageId", "timestamp", "trackedFileBackups", "hasUntrackedChanges"}
            or snap["messageId"] != prompt or not isinstance(snap["timestamp"], str)
            or not isinstance(snap.get("hasUntrackedChanges", False), bool)):
        return False
    tracked = snap["trackedFileBackups"]
    return (isinstance(tracked, dict) and bool(tracked)
            and all(path in backups and backup == backups[path] for path, backup in tracked.items()))


def _closed_stop_tail(answer: dict, tail: list[dict], calls: list[tuple]) -> bool:
    """After an end_turn answer, allow only linked, inert Stop receipts and session accounting.
    No receipt authorizes a call. The command results and the Stop event remain independently required.
    """
    msg = answer.get("message", {})
    if (not calls or answer.get("type") != "assistant" or msg.get("stop_reason") != "end_turn"
            or not msg.get("id") or any(msg["id"] == call["message"]["id"] for call, *_ in calls)
            or not msg.get("content") or any(b.get("type") != "text" for b in msg["content"])
            or not answer.get("parentUuid") or answer["parentUuid"] != calls[-1][2].get("uuid")):
        return False
    envelope = {"type", "parentUuid", "isSidechain", "uuid", "timestamp", "cwd", "sessionId",
                "userType", "entrypoint", "version", "gitBranch"}
    parent = answer.get("uuid")
    seen = {r.get("uuid") for pair in calls for r in (pair[0], pair[2])}
    receipts = []
    hook = None
    closed = timed = False
    for row in tail:
        kind = row.get("type")
        if kind == "cost-state":
            fields = {"totalCostUSD", "totalAPIDuration", "totalAPIDurationWithoutRetries", "totalToolDuration",
                      "totalLinesAdded", "totalLinesRemoved", "totalDuration", "startTime"}
            if (row.keys() != fields | {"type", "sessionId", "modelUsage", "hasUnknownModelCost"}
                    or not isinstance(row["modelUsage"], dict) or type(row["hasUnknownModelCost"]) is not bool
                    or any(type(row[k]) not in (int, float) or row[k] < 0 for k in fields)):
                return False
            continue
        if kind in ("last-prompt", "api-request-route"):
            if not _journal_metadata(row) or (kind == "last-prompt" and row["leafUuid"] != parent):
                return False
            continue
        if (not isinstance(parent, str) or not parent or parent in seen or row.get("parentUuid") != parent
                or row.get("cwd") != answer.get("cwd") or not isinstance(row.get("uuid"), str)
                or not row["uuid"] or row["uuid"] == parent or row["uuid"] in seen):
            return False
        seen.add(parent)
        parent = row["uuid"]
        keys = row.keys() - {"session_id"}
        if kind == "attachment" and not closed and keys == envelope | {"attachment"}:
            item = row["attachment"]
            if (not isinstance(item, dict) or item.keys() != {"type", "hookName", "hookEvent", "toolUseID",
                    "content", "stdout", "stderr", "exitCode", "command", "durationMs"}
                    or item["type"] != "hook_success" or item["hookEvent"] != "Stop"
                    or type(item["exitCode"]) is not int or item["exitCode"] != 0
                    or item["content"] != "" or item["stderr"] != "" or not isinstance(item["stdout"], str)
                    or not isinstance(item["toolUseID"], str) or not item["toolUseID"]
                    or (hook and item["toolUseID"] != hook) or any(item["toolUseID"] == use["id"] for _, use, *_ in calls)
                    or not isinstance(item["command"], str) or not item["command"]
                    or type(item["durationMs"]) is not int or item["durationMs"] < 0):
                return False
            # Empty stdout or an empty JSON object cannot supply instructions.
            if not re.fullmatch(r"\s*(?:\{\s*\})?\s*", item["stdout"]):
                return False
            hook = item["toolUseID"]
            receipts.append({"command": item["command"], "durationMs": item["durationMs"]})
        elif kind == "system" and row.get("subtype") == "stop_hook_summary" and not closed:
            if (keys != envelope | {"subtype", "hookCount", "hookInfos", "hookErrors", "failedHookErrorIndexes",
                    "hookAdditionalContext", "preventedContinuation", "stopReason", "hasOutput", "level", "toolUseID"}
                    or not hook or row["toolUseID"] != hook or row["hookInfos"] != receipts
                    or type(row["hookCount"]) is not int or row["hookCount"] != len(receipts)
                    or row["preventedContinuation"] is not False or row["stopReason"] != ""
                    or any(row[k] != [] for k in ("hookErrors", "failedHookErrorIndexes", "hookAdditionalContext"))):
                return False
            closed = True
        elif kind == "system" and row.get("subtype") == "turn_duration" and closed and not timed:
            if (keys != envelope | {"subtype", "durationMs", "messageCount", "isMeta"}
                    or any(type(row[k]) is not int or row[k] < 0 for k in ("durationMs", "messageCount"))):
                return False
            timed = True
        else:
            return False
    return closed or not receipts


def _closed_native_prefix(start: dict, turn: list[dict], calls: list[tuple], deltas: list[dict]) -> bool:
    """Validate journal links and response groups after serial call/result pairing.
    A shared response is an opaque group of native reads/writes. No order
    between its effects is inferred. Every command must have its own response.
    """
    session, prompt = start.get("sessionId"), start.get("uuid")
    previous = None
    groups: dict[str, bool] = {}
    uuids = set()
    edits = {}
    by_id = {}
    # A Bash announcement cannot precede the previous result or share a
    # response. Bind it to the exact intervening boundary, not just a tool ID.
    boundary = start
    for call, use, row, _ in calls:
        response, key = call["message"]["id"], use["id"]
        name, uid = use.get("name"), call.get("uuid")
        if not isinstance(name, str):
            return False
        native = (name in _CLAUDE_READS or name in _BOUND_EDITS) and (
            isinstance(uid, str) and bool(uid) and row.get("sourceToolAssistantUUID") == uid
            and isinstance(row.get("toolUseResult"), dict))
        if response in groups and (response != previous or not native or not groups[response]):
            return False
        previous = response
        groups[response] = native
        if uid is not None:
            if not isinstance(uid, str) or not uid or uid in uuids:
                return False
            uuids.add(uid)
        if native and name in _BOUND_EDITS:
            edits[uid] = use["input"].get("file_path")
            by_id[key] = (name, edits[uid], response, None)
        elif (name == "Bash" and uid and row.get("sourceToolAssistantUUID") == uid
              and isinstance(boundary.get("uuid"), str) and boundary["uuid"]):
            by_id[key] = (name, use["input"], response, boundary)
        boundary = row

    # Only a known backup tied to this prompt, edit UUID and exact path
    # may lack sessionId, and a snapshot that repeats such backups only.
    # Anonymous rows never enter ordinary turn parsing.
    backups: dict[str, dict] = {}
    for delta in deltas:
        if delta.get("type") == "file-history-snapshot":
            if not _aligned_snapshot(delta, prompt, backups):
                return False
            continue
        uid, path = delta.get("messageId"), delta.get("trackingPath")
        if (delta.keys() != {"type", "backup", "messageId", "snapshotMessageId", "timestamp", "trackingPath"}
                or not isinstance(uid, str) or uid not in edits or delta["snapshotMessageId"] != prompt
                or not isinstance(delta["timestamp"], str) or not isinstance(delta["backup"], dict)
                or delta["backup"].keys() != {"backupFileName", "backupTime", "realParentDir", "version"}
                or type(delta["backup"]["version"]) is not int
                or not isinstance(path, str) or not path or Path(path).is_absolute() or ".." in Path(path).parts
                or not isinstance(start.get("cwd"), str) or str(Path(start["cwd"]) / path) != edits.pop(uid)):
            return False
        backups[path] = delta["backup"]

    # An early write or Bash announcement must belong to the next response, and
    # every announced call must actually appear and have a paired result.
    announced = set()
    pending = set()
    expected = None
    last = start
    for index, row in enumerate(turn):
        if (row.get("sessionId") != session or row.get("session_id", session) != session
                or row.get("isSidechain", False) is not False):
            return False
        if row.get("type") in ("assistant", "user"):
            if row["type"] == "assistant" and pending:
                if row["message"].get("id") != expected:
                    return False
                for block in row["message"]["content"]:
                    if block.get("type") == "tool_use":
                        pending.discard(block["id"])
                if not pending:
                    expected = None
            last = row
            continue
        if not _journal_metadata(row):
            # Stop accounting may already be visible on a delayed read. Never skip
            # a gap before the answer or let this branch consume another action.
            tail = turn[index:]
            return (not pending and all(r.get("sessionId") == session and r.get("session_id", session) == session
                                        and r.get("isSidechain", False) is False for r in tail)
                    and _closed_stop_tail(last, tail, calls))
        if row["type"] == "call-started":
            key, args = row["toolUseId"], row["input"]
            if (not isinstance(key, str) or key not in by_id or key in announced or not isinstance(args, dict)
                    or row["promptUuid"] != prompt or not last.get("uuid") or row["lastRowUuid"] != last["uuid"]
                    or args.get("run_in_background", False) is not False or _denied(args)):
                return False
            name, target, response, prior = by_id[key]
            if row["name"] != name or (expected and response != expected):
                return False
            if name == "Bash":
                if (last is not prior or pending or not isinstance(row["timestamp"], str) or not row["timestamp"].strip()
                        or not isinstance(args.get("command"), str) or not args["command"].strip()
                        or args != target or args.keys() & {"backgroundTaskId", "toolDenialKind", "toolRefusal"}
                        or args.get("interrupted", False) is not False):
                    return False
            elif args.get("file_path") != target:
                return False
            announced.add(key)
            pending.add(key)
            expected = response
    return expected is None


def _claude_after_edit(cfg: Any, start: dict, turn: list[dict], steps: list[dict],
                       ids: list[Any], final: str | None, typed: dict[str, int],
                       discovery: set[str], exits: bool, deltas: list[dict] | None = None) -> str | None:
    """Fully pair the native turn before considering the suffix after its last write."""
    if (len(ids) != len(steps) or not all(isinstance(k, str) and k for k in ids)
            or len(set(ids)) != len(ids) or any(s.get("segment") for s in steps)):
        return None
    if not _recovery_cwd(cfg, start):
        return None
    found: set[str] = set()
    pairs, calls = [], []
    opened = None
    for row in turn:
        if (_denied(row) or row.keys() & {"toolDenialKind", "toolRefusal", "backgroundTaskId"}
                or not _recovery_cwd(cfg, row, row.get("toolUseResult"))):
            return None
        if row.get("type") not in ("assistant", "user"):
            continue  # Validated by _closed_native_prefix after pairing.
        msg = row.get("message")
        blocks = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            return None
        if row["type"] == "assistant":
            uses = [b for b in blocks if b.get("type") == "tool_use"]
            if not uses and all(b.get("type") in ("text", "thinking") for b in blocks):
                continue
            response = msg.get("id")
            if (opened or len(uses) != 1 or not isinstance(response, str) or not response
                    or any(b.get("type") not in ("tool_use", "text", "thinking") for b in blocks)
                    or _denied(row, uses[0]) or not isinstance(uses[0].get("caller"), dict)
                    or uses[0]["caller"].get("type") != "direct" or not isinstance(uses[0].get("input"), dict)
                    or uses[0]["input"].get("run_in_background", False) is not False):
                return None
            opened = row, uses[0]
        else:
            if not opened or len(blocks) != 1:
                return None
            call, use = opened
            result = blocks[0]
            if (result.get("type") != "tool_result" or result.get("tool_use_id") != use.get("id")
                    or _denied(row, result, row.get("toolUseResult"))
                    or ("sourceToolAssistantUUID" in row and (not isinstance(call.get("uuid"), str)
                        or row["sourceToolAssistantUUID"] != call["uuid"]))):
                return None
            # A pinned transport's input cwd names its WSL target, checked separately by _transport_call.
            if not _recovery_cwd(cfg, use, result, None if use.get("id") in typed else use["input"]):
                return None
            if (not isinstance(use.get("id"), str) or not use["id"]
                    or any(isinstance(r, dict) and (r.keys() & {"toolDenialKind", "toolRefusal", "backgroundTaskId"}
                           or r.get("interrupted", False) is not False)
                           for r in (call, use, row, result, row.get("toolUseResult")))):
                return None
            calls.append((call, use, row, result))
            if use["id"] in discovery:
                if use["id"] in found or not _discovery(use, row, result):
                    return None
                found.add(use["id"])
            else:
                pairs.append((call, use, row, result))
            opened = None
    if opened or [p[1].get("id") for p in pairs] != ids or not final:
        return None
    if found != discovery or discovery.intersection(ids):
        return None
    if not _closed_native_prefix(start, turn, calls, deltas or []):
        return None
    i = next((j for j, step in enumerate(steps) if step["failed"]), len(steps))
    if len(steps) - i < 2 or not any(s.get("edit") for s in steps[:i]):
        return None
    for j, (call, use, row, result) in enumerate(pairs[:i]):
        name, attached = use.get("name"), row.get("toolUseResult")
        if not isinstance(name, str) or result.get("is_error", False) is not False:
            return None
        if name in _CLAUDE_READS:
            continue
        if name == "Bash" or use["id"] in typed:
            if (not _prior_command(steps[j], steps[i]) or use["input"].get("command") != steps[j]["text"]
                    or (isinstance(attached, dict) and ("returnCodeInterpretation" in attached
                                                      or "backgroundTaskId" in attached))
                    or not _claude_outcome(start, [call, row], [dict(steps[j])], [ids[j]], final,
                                           cfg, typed, exits=exits)[0]):
                return None
            continue
        path = use["input"].get("file_path")
        if (name not in _BOUND_EDITS or U._owned(path, cfg.root) is None or not isinstance(attached, dict)
                or attached.get("userModified") is not False or attached.get("filePath") != path):
            return None
    # Reject mixed command transports. The existing adapter alone can populate typed after
    # checking the pinned tool, its server, project binding, actual exit and timeout status.
    transport = ids[i] in typed
    for (_, use, row, _), step in zip(pairs[i:], steps[i:], strict=True):
        if ((use["id"] in typed) != transport or (not transport and use.get("name") != "Bash")
                or use["input"].get("command") != step["text"]
                or (isinstance(row.get("toolUseResult"), dict) and any(
                    k in row["toolUseResult"] for k in ("returnCodeInterpretation", "backgroundTaskId")))):
            return None
    suffix = [r for call, _, result, _ in pairs[i:] for r in (call, result)]
    commands = [dict(step) for step in steps[i:]]
    bound, _ = _claude_outcome(start, suffix, commands, ids[i:], final, cfg, typed, exits=exits)
    if bound and _mark_recovery("claude-code", commands):
        steps[i:] = commands
        return bound
    return None


def _claude_after_refusal(start: dict[str, Any], turn: list[dict[str, Any]], steps: list[dict[str, Any]],
                          ids: list[Any], final: str | None) -> str | None:
    """Turn ID for one recovery wholly after the turn's last mode refusal, else None.

    The refused call may have run: it is never sent, and neither is anything before it. What is reported is an
    explicit failure and the next run of the same plain command, which kept every argument, added some and
    succeeded, with the commands between them. Its steps are marked ``partial``: the engine must not read the failure
    as the turn's first run. No other failure, no left out run of the same program and no background call may exist in
    the turn. Usage requests (``_usage``) are passed over, as in ``_claude_segment``."""
    last, refused, seen = None, set(), set()
    for number, entry in enumerate(turn):
        message = entry.get("message") if isinstance(entry.get("message"), dict) else {}
        content = message.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
        if _denied(entry, entry.get("toolUseResult"), *blocks):
            if not _mode_refusal(entry, blocks):
                return None
            last = number
            refused.add(blocks[0]["tool_use_id"])
        for use in blocks:
            args = use.get("input") if use.get("type") == "tool_use" else None
            if isinstance(args, dict) and args.get("run_in_background", False) is not False:
                return None  # It may end, and change the result, between the failure and the retry.
    if last is None or not refused <= set(ids):
        return None
    rows = []
    answered = False
    for number, entry in enumerate(turn):
        if entry.get("type") not in ("assistant", "user"):
            continue
        message = entry.get("message") if isinstance(entry.get("message"), dict) else {}
        content = message.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
        if number <= last:
            seen.add(message.get("id"))
            continue
        uses = [b for b in blocks if b.get("type") == "tool_use"]
        if entry["type"] == "assistant" and not uses:
            answered = answered or any(b.get("type") == "text" for b in blocks)
            continue
        answered = False
        rows.append((entry, blocks, uses, message.get("id")))
    commands: list[dict[str, Any]] = []
    turn_id = None
    number = 0
    while number < len(rows):
        entry, _, _, response = rows[number]
        if entry["type"] != "assistant" or not isinstance(response, str) or response in seen:
            break  # Also a call made beside the refused one, before its refusal was seen.
        seen.add(response)
        following, called, _ = _claude_group(rows, number, ids)
        if following is None:
            break
        asked = [steps[ids.index(key)] for key, _, _ in called]
        bound = [_claude_outcome(start, [call, after], [step], [key], "end")[0]
                 for (key, call, after), step in zip(called, asked, strict=True)]
        if None in bound:
            break
        if not all(_usage(step["text"]) for step in asked):  # One command (see _claude_group).
            turn_id = bound[0]
            commands.append(asked[0])
        number = following
    first = next((i for i, step in enumerate(commands) if step["failed"]), None)
    if first is None or not (answered or final is not None):
        return None
    failed = commands[first]
    program = _program(failed)
    retry = next((i for i in range(first + 1, len(commands))
                  if _program(commands[i]) == program), None)
    if not program or retry is None or commands[retry]["failed"]:
        return None
    before, after = failed["text"].split(), commands[retry]["text"].split()
    if (any(_SHELL.search(s["text"]) for s in (failed, commands[retry]))
            or len(after) <= len(before) or any(after.count(word) < before.count(word) for word in before)):
        return None
    kept = commands[first:retry + 1]
    inside = {id(step) for step in kept}
    for key, step in zip(ids, steps, strict=True):
        if key in refused or id(step) in inside or step["prefix"] != "command: " or _usage(step["text"]):
            continue
        if step["failed"] or _program(step) in (program, ""):
            return None
    if any(step["failed"] for step in kept[1:]):
        return None
    for step in kept:
        step.update(segment=True, partial=True)
    return turn_id


_SHELL = re.compile(r"[;&|<>`$()\n]")


def _patch_text(patch: Any) -> str | None:
    """Standalone equivalent of learning._claude_edit._hunks, without its engine and grader imports."""
    keys = {"lines", "newLines", "newStart", "oldLines", "oldStart"}
    if not isinstance(patch, list) or not patch:
        return None
    rows = []
    for hunk in patch:
        if (not isinstance(hunk, dict) or hunk.keys() != keys
                or not all(type(hunk[k]) is int and hunk[k] >= 0 for k in keys - {"lines"})
                or not isinstance(hunk["lines"], list) or not all(isinstance(r, str) for r in hunk["lines"])):
            return None
        rows.append(f"@@ -{hunk['oldStart']},{hunk['oldLines']} +{hunk['newStart']},{hunk['newLines']} @@")
        rows.extend(hunk["lines"])
    return "\n".join(rows) + "\n"


def _edit_bound(name: str, args: dict[str, Any], result: dict[str, Any], attached: Any) -> bool:
    """True when an ``Edit``/``Write`` result is a success that repeats its own call: no error flag, a result
    record with ``userModified`` false and the same path, the same strings (``Edit``) or content (``Write``), and
    a well-formed ``structuredPatch`` (empty only for a created file). The file itself is never read."""
    if (result.get("is_error", False) is not False or not isinstance(attached, dict)
            or attached.get("userModified") is not False or attached.get("filePath") != args.get("file_path")):
        return False
    if name == "Edit":
        old, new = args.get("old_string"), args.get("new_string")
        return (isinstance(old, str) and bool(old) and isinstance(new, str) and old != new
                and attached.get("oldString") == old and attached.get("newString") == new
                and attached.get("replaceAll") is args.get("replace_all", False)
                and _patch_text(attached.get("structuredPatch")) is not None)
    content = args.get("content")
    if not isinstance(content, str) or attached.get("content") != content:
        return False
    if attached.get("type") == "create":
        return attached.get("structuredPatch") == [] and attached.get("originalFile") is None
    return attached.get("type") == "update" and _patch_text(attached.get("structuredPatch")) is not None


def _read_bound(args: dict[str, Any], result: dict[str, Any], attached: Any) -> bool:
    """True when a ``Read`` result is a plain text read of the requested file: no error flag and a result record of
    ``type: "text"`` whose ``file.filePath`` is the call's path. The content is never looked at."""
    file = attached.get("file") if isinstance(attached, dict) else None
    return (result.get("is_error", False) is False and isinstance(attached, dict) and attached.get("type") == "text"
            and isinstance(file, dict) and file.get("filePath") == args.get("file_path"))


def _edit_detail(cfg: Any, name: str, args: dict[str, Any], attached: dict[str, Any],
                 budget: dict[str, int]) -> list[str]:
    """The bridge's patch excerpt of one bound edit, from its result record only: hunks of ``structuredPatch``, or
    a sample of a created file (``U._hunks``), screened and bounded by ``U._excerpt`` within the turn's budget."""
    chars = min(U._EXCERPT_CHARS, budget["excerpt"])
    if chars <= 0:
        return []
    change = ({"type": "add", "content": args["content"]} if name == "Write" and attached.get("type") == "create"
              else {"unified_diff": _patch_text(attached["structuredPatch"])})
    hunks, _, _ = U._hunks(change, cfg, chars)
    if not hunks:
        return []
    lines, notes = U._excerpt(cfg, hunks, chars)
    budget["excerpt"] -= sum(len(line) + 6 for line in lines)
    rel = U._relative(args["file_path"], cfg.root, cfg.hashes)
    return [f"| patch excerpt {rel}:", *("| " + line for line in lines), *notes] if lines or notes else []


def _claude_step(cfg: Any, block: dict[str, Any], error: bool | None) -> dict[str, Any]:
    """One recorded tool call. Facts only: tool output is never forwarded."""
    name = block.get("name") if isinstance(block.get("name"), str) else ""
    args = block.get("input") if isinstance(block.get("input"), dict) else {}
    status = "unknown" if error is None else ("failed" if error else "completed")
    step = {"detail": [], "edit": False, "failed": error is True, "status": status}
    if name == "Bash":
        return {**step, "prefix": "command: ", "text": U.safe(args.get("command"), U._STEP_TEXT, cfg.hashes),
                "suffix": f" [{status}]"}
    if name in _EDIT_TOOLS:
        rel = U._relative(args.get("file_path") or args.get("notebook_path"), cfg.root, cfg.hashes)
        return {**step, "prefix": "edit: ", "text": f"{rel} ({name})", "edit": True,
                "suffix": f" [{status}] (patch content not included)"}
    return {**step, "prefix": "tool: ", "text": U.safe(name, 120, cfg.hashes), "suffix": f" [{status}]"}


def _plain_observation(cfg: Any, value: Any) -> bool:
    """Only the ordinary observation pair. The edit report is the sole carrier of excerpts."""
    return (isinstance(value, dict) and set(value) == {"action", "outcome"}
            and all(isinstance(s, str) and s and U.safe(s, U._MAX_TEXT, cfg.hashes) == s and "| patch excerpt " not in s
                    for s in value.values()) and not U._flagged(cfg, value["action"], value["outcome"]))


def _finish(client: _Client, state: dict[str, Any], evidence: tuple[list[dict[str, Any]], int] | None,
            raw: Any, outcome_turn: str | None = None) -> dict[str, Any]:
    """Close the pending turn: observe once if there is recorded evidence, keep it for the next prompt.

    ``outcome_turn``: the turn's identity from the client's own record when every step is one command with an
    explicit numeric exit, matched one to one in order (else None: no outcome job)."""
    cfg = client.bridge
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return {}  # No turn start was seen: never pair actions with another task.
    answer = U._answer(raw, cfg.hashes)
    if evidence is not None:
        steps, unrecorded = evidence
        action = U._trace(cfg, steps, answer, unrecorded)
        if action is None:
            return {}  # The engine would refuse it; nothing is stored either.
        outcome = U._outcome("complete", steps, answer)
        if U._flagged(cfg, outcome):
            outcome = U._outcome("complete", steps, U._WITHHELD)
    else:
        if answer and U._flagged(cfg, answer):
            answer = U._WITHHELD
        action = ("No recorded steps are available from the client record for this turn. Final answer (the "
                  f"agent's own words; not evidence of external actions): {answer or '(none)'}")[:U._MAX_TEXT]
        outcome = f"turn ended; recorded steps unavailable; final answer: {answer or '(none)'}"[:U._MAX_TEXT]
    if U._is_control(cfg, pending):
        if pending.get("arm") != "control":
            return {}  # Markerless (legacy) turn: neither learning nor control measurement.
        if not pending.get("stopped"):  # Content-free aggregate measurement only; nothing reaches learning.
            steps = evidence[0] if evidence is not None else []
            U._log_outcome(cfg, {"arm": "control", "decision": bool(pending.get("decision_id")),
                                 "applicable": len(pending.get("applicable") or []),
                                 "conditional": len(pending.get("conditional") or []),
                                 "withheld": bool(pending.get("withheld")), "recorded": evidence is not None,
                                 "steps": len(steps), "failed": sum(1 for s in steps if s["failed"]),
                                 "edited": any(s["edit"] for s in steps)}, "control.jsonl")
        pending["stopped"] = True
        if pending.get("measured") and cfg.control_repeats:  # Kept only to pair the next prompt for ``measure``.
            state["previous"] = {"turn_id": pending["turn_id"], "task": pending["task"], "action": action,
                                 "outcome": outcome, "at": time.time(), "arm": "control"}
        return {}
    # Observation needs the client's own record of steps; repeated Stop events observe once.
    attached = None
    if (evidence is not None and not pending.get("observed") and U._due(cfg, pending, evidence[0], answer)
            and (client.remote is None or (client.human and pending.get("mode") == "learn" and pending.get("token")))):
        trace = action
        if _bound_success(client, pending, outcome_turn, evidence):
            # Validated bound edits only: the outcome job's own screened, bounded excerpt, in the same order.
            shown = [{**s, "detail": s["excerpt"], "suffix": " [completed]"}
                     if s.get("edit") is True and isinstance(s.get("excerpt"), list) and s["excerpt"] else {**s}
                     for s in evidence[0]]
            trace = U._trace(cfg, shown, answer, evidence[1]) or action
        observed_action, observed = U._observed(cfg, trace, answer, raw, "complete", evidence[0])
        bound = ({"decision_id": pending["decision_id"]} if client.remote is None
                 else {"session_id": pending["session"], "token": pending["token"]})  # The server's decision.
        pair = {"action": observed_action, "outcome": observed}
        if (client.remote is not None and outcome_turn is not None and any(s["edit"] for s in evidence[0])
                and _patch_allowed(client, pending, pending["session"])
                and _remote_module()._edit_observation(pending["token"]) and _plain_observation(cfg, pair)):
            attached = pair
        else:
            _spawn(client, {"op": "observe", "kwargs": {**bound, **pair}})
            pending["observed"] = True
    if outcome_turn is not None and evidence is not None:
        _queue_outcome(client, pending, outcome_turn, evidence, observation=attached)
    if attached and not pending.get("observed"):  # No eligible edit job. Keep the ordinary observation.
        _spawn(client, {"op": "observe", "kwargs": {"session_id": pending["session"], "token": pending["token"],
                                                    **attached}})
        pending["observed"] = True
    pending["stopped"] = True
    if client.human and pending.get("mode") == "learn":
        state["previous"] = {"turn_id": pending["turn_id"], "task": pending["task"], "action": action,
                             "outcome": outcome, "at": time.time(), "token": pending.get("token"),
                             "arm": "treatment"}
        if client.remote is None and pending.get("delivered_method"):
            state["previous"]["delivered_method"] = pending["delivered_method"]
    return {}


def _typed(step: Any) -> bool:
    """One command step with an explicit result: an integer exit, or no exit with an explicit failure or a literal
    ``tool_success`` (attested success, never an exit code). Anything else is not outcome evidence."""
    if (not isinstance(step, dict) or step.get("prefix") != "command: " or step.get("edit") is not False
            or not isinstance(step.get("text"), str) or step["text"] == U._WITHHELD):
        return False
    code, attested, failed, status = step.get("exit"), step.get("tool_success"), step.get("failed"), step.get("status")
    if isinstance(code, int) and not isinstance(code, bool):
        return attested is False and failed is bool(code) and status == ("failed" if code else "completed")
    return code is None and ((attested is True and failed is False and status == "completed")
                             or (attested is False and failed is True and status == "failed"))


def _edited(step: Any) -> bool:
    """One edit step of a local success job: exactly ``_EDIT_STEP``, completed, one project path, bounded excerpt."""
    return (isinstance(step, dict) and tuple(step) == _EDIT_STEP and step["prefix"] == "edit: "
            and step["edit"] is True and step["failed"] is False and step["status"] == "completed"
            and step["suffix"] == " [completed]" and step["exit"] is None and step["tool_success"] is False
            and isinstance(step["text"], str) and step["text"] != U._WITHHELD
            and isinstance(step["paths"], list) and len(step["paths"]) == 1 and isinstance(step["paths"][0], str)
            and not step["paths"][0].startswith("<") and isinstance(step["detail"], list)
            and len(step["detail"]) <= U._EXCERPT_LINES + 4
            and all(isinstance(line, str) and len(line) <= 2 * U._EXCERPT_LINE for line in step["detail"]))


def _inspection_checked(before: str, checks: list[str], path: str) -> bool:
    """A concurrent inspection must not look like a repeated baseline on the wire."""
    remote = _remote_module()
    return (before not in checks and remote._agy_precheck(before)
            and any(remote._direct_check(cmd, path) and not remote._agy_precheck(cmd) for cmd in checks))


def _success_turn(steps: Any, *, agy: bool = False) -> bool:
    """A local success job: bound edits and successful commands only, a successful command last."""
    if not (isinstance(steps, list) and any(map(_edited, steps)) and not _edited(steps[-1])
            and all(_edited(s) or (_typed(s) and tuple(s) == _OUTCOME_STEP and not s["failed"]) for s in steps)):
        return False
    if not agy:
        return steps[-1]["tool_success"] is True
    edits = [i for i, step in enumerate(steps) if step["edit"]]
    return (edits in ([0], [1]) and steps[edits[0]]["text"].endswith(" (edit_file)")
            and all(s["exit"] == 0 for s in steps if not s["edit"])
            and (edits == [0] or steps[0] in steps[2:] or _inspection_checked(
                steps[0]["text"], [s["text"] for s in steps[2:]], steps[1]["paths"][0])))


def _wire(step: Any) -> bool:
    """One step of a remote outcome report: exactly ``_WIRE_STEP``, with a result ``_typed`` accepts."""
    return (isinstance(step, dict) and tuple(step) == _WIRE_STEP and isinstance(step["failed"], bool)
            and _typed({"prefix": "command: ", "edit": False, "status": "failed" if step["failed"] else "completed",
                        **step}))


def _patch_grant(client: _Client, session: str, token: Any, task: Any, at: Any) -> str:
    """Bind the remote acknowledgment to this profile and turn across Stop and detached drain.

    This is a local consistency check only. The server enforces its own single-use token.
    """
    cfg = client.bridge
    if (client.remote is None or (client.name != "claude-code" and not client.verify_edit_files)
            or not client.human or not cfg.outcomes
            or not cfg.patch_excerpts or not isinstance(at, (int, float)) or not 0 <= time.time() - at <= U._MAX_AGE
            or not all(isinstance(x, str) and x for x in (session, token, task))):
        return ""
    return U._digest(client.name, str(cfg.path), str(cfg.root), cfg.project, str(client.remote), session, token, task, str(at))


def _patch_allowed(client: _Client, pending: dict[str, Any], session: str) -> bool:
    """Only a current treatment turn may collect edit evidence for a remote server."""
    grant = pending.get("patch_grant")
    return bool(grant and pending.get("session") == session and pending.get("mode") == "learn"
                and pending.get("arm") == "treatment" and pending.get("withheld") is False
                and pending.get("outcome_ack") is True and pending.get("stopped") is False
                and grant == _patch_grant(client, session, pending.get("token"), pending.get("task"), pending.get("at")))


def _authorized_edits(client: _Client, remote: Any, job: dict[str, Any]) -> bool:
    """Recheck a queued edit report at the transport boundary. No grant metadata goes on the wire."""
    grant = job.get("patch_grant")
    if not grant or grant != _patch_grant(client, job["session_id"], job["token"], job["task"], job.get("patch_at")):
        return False
    # The detached worker can outlive a profile change. Share the wire checks with the server,
    # leaving engine-only relevance and policy checks there (standalone clients have no package).
    cfg = client.bridge
    if _load(str(cfg.path), make_state=False) != client:
        return False
    steps = remote._wire_steps(client.name, job["task"], job["steps"], patches=True)
    if not steps or not any(step["edit"] for step in steps):
        return False
    values = [job["task"]]
    for step in steps:
        if step["edit"]:
            values.extend([*step["paths"], *step["detail"], "\n".join(line[2:] for line in step["detail"])])
        values.append(step["text"])
    return all(U.safe(v, len(v), cfg.hashes) == v for v in values) and not U._flagged(cfg, *values)


def _record(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The outcome job's steps: ``_OUTCOME_STEP`` fields, plus path and excerpt for an edit; bound reads left out.
    Of a mixed turn only the marked leading commands (``_segment``). Usage requests are left out, so none can serve as
    a success, a check or a step of a choice; an edit turn keeps its own exact sequence rules."""
    steps = [s for s in steps if s.get("segment") is True] or steps
    if not any(s.get("edit") for s in steps):
        steps = [s for s in steps if not (s["prefix"] == "command: " and _usage(s["text"]))]
    return [{**{k: s.get(k, False if k == "tool_success" else None) for k in _OUTCOME_STEP},
             **({"text": s["checked_command"]} if "checked_command" in s else {}),
             **({"prefix": "edit: ", "suffix": " [completed]", "detail": s.get("excerpt"), "paths": s.get("paths")}
                if s.get("edit") is True else {})}  # _trace relabels the first edit's prefix.
            for s in steps if s.get("read") is not True]  # A bound read is evidence of order, not of outcome.


def _whole(client: _Client, steps: list[dict[str, Any]]) -> bool:
    """The job's commands are all the turn did besides read-only client tools. Success alone is evidence only then:
    a left out edit or command could have changed or refuted the result."""
    reads = _CLAUDE_READS if client.name == "claude-code" else _AGY_READS
    return (not any(s.get("segment") is True for s in steps)
            or all(s.get("segment") is True or s.get("usage") is True
                   or (s["prefix"] == "tool: " and s["text"] in reads) for s in steps))


def _checked_target(record: list[dict[str, Any]]) -> bool:
    """A cheap superset of the engine's success evidence, for a socket client without the engine package: some later,
    different command names an operand (or its file stem) of an earlier one. Any other clean turn stays local."""
    lines = [s["text"].casefold() for s in record]
    for i, line in enumerate(lines):
        for word in line.split()[1:]:
            value = word.split("=", 1)[1] if word.startswith("-") and "=" in word else word
            name = re.split(r"[\\/]", value)[-1]
            stem = name.rsplit(".", 1)[0] if "." in name[1:] else name
            needle = stem if len(stem) >= 4 else value
            if (not value.startswith("-") and len(value) >= 3 and re.search("[a-z]", value)
                    and any(needle in later for later in lines[i + 1:] if later != line)):
                return True
    return False


def _bound_success(client: _Client, pending: dict[str, Any], turn: str | None,
                   evidence: tuple[list[dict[str, Any]], int] | None) -> bool:
    """A trusted local ``patch_excerpts`` turn whose steps form a success job (``_success_turn``): its edits are
    bound, so their excerpts may be shown to observation as well."""
    cfg = client.bridge
    return (cfg.patch_excerpts is True and cfg.outcomes and client.human and client.remote is None
            and pending.get("mode") == "learn" and evidence is not None and not evidence[1]
            and isinstance(turn, str) and bool(_OUTCOME_TURN[client.name].fullmatch(turn))
            and _success_turn(_record(evidence[0])))


def _queue_outcome(client: _Client, pending: dict[str, Any], turn: str,
                   evidence: tuple[list[dict[str, Any]], int], *, observation: dict[str, str] | None = None) -> None:
    """Queue one outcome job for a trusted, completed, unambiguous turn (generic: any client that binds turns).

    Dropped: outcomes off, an untrusted or read-only turn, a second Stop of the turn, a turn ID of another shape,
    unrecorded steps, a step without an explicit result (``_typed``), and secret-shaped or masked task or step
    text. Like the Codex bridge, only a
    turn with a failed command, or one that ran an operation with recorded recovery evidence, is queued. With
    trials on, so is a clean command turn (``_whole``) with success-only evidence.
    A bounded post-edit retry carries only a partial command sequence, never the edit or a complete turn.
    Remote: only a failed command turn, such a clean turn (``_checked_target``; the server decides) or a separately
    acknowledged bound edit turn.
    """
    cfg, (steps, unrecorded) = client.bridge, evidence
    if (not cfg.outcomes or not client.human or pending.get("mode") != "learn"
            or pending.get("outcome_queued") or unrecorded or not steps
            or not _OUTCOME_TURN[client.name].fullmatch(turn)):
        return
    record = _record(steps)
    if not record:
        return
    partial = any(s.get("partial") is True for s in steps)
    if partial and client.remote is None and not all(
            s.get("after_edit") is True for s in steps if s.get("partial")):
        return  # Existing refusal-only partials stay socket-only.
    edited = cfg.patch_excerpts and _success_turn(record, agy=client.verify_edit_files)
    if not edited and not all(_typed(s) for s in record):  # Masked, bounded facts only: no output.
        return
    task = pending.get("task")
    if not isinstance(task, str) or U._flagged(cfg, task):
        return
    if client.remote is not None:
        token = pending.get("token")
        if not isinstance(token, str) or pending.get("outcome_ack") is not True:
            return
        if edited:
            if not _patch_allowed(client, pending, pending["session"]):
                return
        elif not (any(s["failed"] for s in record)
                  or (client.trials and _whole(client, steps) and _checked_target(record))):
            return
        wire = [{k: s[k] for k in (_WIRE_EDIT if s["edit"] else _WIRE_STEP)} for s in record]
        grant = {"patch_grant": pending["patch_grant"], "patch_at": pending["at"]} if edited else {}
        if edited and observation and _remote_module()._wire_steps(client.name, task, wire, patches=True):
            grant["observation"] = observation
            pending["observed"] = True
        pending["outcome_queued"] = True
        _spawn(client, {"op": "outcome", "kwargs": {"session_id": pending["session"], "token": token, "task": task,
                                                    "steps": wire, "at": time.time(), **grant,
                                                    **({"partial": True} if partial else {})}})
        return
    # Of a partial turn only recovery relevance counts, never success-only evidence.
    asking = client if _whole(client, steps) else replace(client, bridge=replace(cfg, trial_enabled=False))
    if not (edited or any(s["failed"] for s in record) or _engine(asking, "relevant", steps=record) is True):
        return
    pending["outcome_queued"] = True
    attribution = pending.get("turn_id")  # Local only: the prompt-level turn the decision was recorded under.
    # A pin prevents reusing old jobs across profile changes. It grants no permission.
    bound = (client.workspace_pin and client.router_pin and pending.get("trials") is True
             and pending.get("arm") == "treatment" and not partial and _whole(client, steps))
    _spawn(client, {"op": "outcome", "kwargs": {"session_id": pending["session"], "turn_id": turn, "task": task,
                                                # An older local worker rejects this job (no complete steps).
                                                ("recovery_steps" if partial else "steps"): record, "at": time.time(),
                                                **({"method_pin": client.router_pin} if bound else {}),
                                                **({"attribution_turn_id": attribution}
                                                   if isinstance(attribution, str)
                                                   and _ATTRIBUTION_TURN.fullmatch(attribution) else {})}})


def _outcome_turn(client: _Client, kwargs: dict[str, Any], deadline: float) -> dict[str, Any] | None:
    """Worker side of an outcome job (replaces the Codex rollout re-read): the steps were bound and screened at
    Stop, so nothing is read again. Malformed jobs are refused; the engine op records and judges."""
    session, turn, steps = kwargs.get("session_id"), kwargs.get("turn_id"), kwargs.get("steps")
    if client.remote is not None:  # The server binds the turn by the token; one call, its reply only counted.
        if not (isinstance(session, str) and session.startswith(client.prefix + ":") and turn is None):
            return {"result": "invalid"}
        sent = _engine(client, "outcome", session_id=session, token=kwargs.get("token"), task=kwargs.get("task"),
                       steps=steps, patch_grant=kwargs.get("patch_grant"), patch_at=kwargs.get("patch_at"),
                       **({"observation": kwargs["observation"]} if "observation" in kwargs else {}),
                       **({"partial": True} if kwargs.get("partial") is True else {}))
        return {"result": "sent" if sent == "queued" else "refused"}
    recovery = "recovery_steps" in kwargs
    if "partial" in kwargs or (recovery and "steps" in kwargs):
        return {"result": "invalid"}
    if recovery:
        steps = kwargs["recovery_steps"]
    if not (isinstance(session, str) and U._ID.fullmatch(session) and session.startswith(client.prefix + ":")
            and isinstance(turn, str) and _OUTCOME_TURN[client.name].fullmatch(turn) and isinstance(steps, list)
            and 0 < len(steps) <= U._MAX_STEPS
            and (all(_typed(s) and tuple(s) == _OUTCOME_STEP for s in steps)
                 or (client.bridge.patch_excerpts and _success_turn(steps, agy=client.verify_edit_files)))):
        return {"result": "invalid"}
    if recovery and not _remote_module()._recovery_suffix(client.name, steps):
        return {"result": "invalid"}
    if (client.verify_edit_files and len(steps) >= 3 and steps[1]["edit"] and steps[0] not in steps[2:]):
        # The same ingress validator as the socket worker labels inspections and requires
        # an independent verified check. It runs only in the local, engine-equipped worker.
        wire = [{k: s[k] for k in (_WIRE_EDIT if s["edit"] else _WIRE_STEP)} for s in steps]
        steps = _remote_module()._report_steps(client.name, client.bridge, kwargs.get("task"), wire, patches=True)
        if not steps:
            return {"result": "invalid"}
    attribution = kwargs.get("attribution_turn_id")  # Optional; the native turn ID stays the episode ID.
    extra = ({"attribution_turn_id": attribution}
             if isinstance(attribution, str) and _ATTRIBUTION_TURN.fullmatch(attribution) else {})
    result = U._engine(client.bridge, "outcome", session_id=session, turn_id=turn,
                       task=U.safe(kwargs.get("task"), U._MAX_TASK, client.bridge.hashes), steps=steps,
                       status="partial" if recovery else "complete", deadline=deadline, **extra)
    if (result and result.get("result") == "recorded" and not recovery
            and (result.get("trials_started") or result.get("_method_refresh"))
            and extra and client.workspace_pin and client.router_pin and kwargs.get("method_pin") == client.router_pin):
        result["_native_trial"] = True  # Consumed in memory by the common outcome worker.
    return result


def _review_source(client: _Client, queued_at: float) -> Any:
    parent = _method_bridge(client)
    if parent is not None:
        import client_router
        approval = client_router._path(parent.engine_root.parent, client.name)
        if max(approval.stat().st_ctime, client.bridge.path.stat().st_ctime) <= queued_at:
            return parent
    return None


def _claude_stop(client: _Client, session: str, event: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return {}
    if client.remote is not None and client.bridge.patch_excerpts and not _patch_allowed(client, pending, session):
        client = replace(client, bridge=replace(client.bridge, patch_excerpts=False))
    final = event.get("last_assistant_message")
    final = final if isinstance(final, str) and final.strip() else None  # Never parsed: presence only.
    found = _claude_steps(client, event, event["session_id"], pending["prompt"], final,
                          client.command_exits and pending.get("exit_ack") is True)
    for delay in _REREAD:  # Only a pending recovery of a trusted outcomes turn: never a general wait.
        if (found is None or not found[3] or not client.bridge.outcomes or not client.human
                or pending.get("mode") != "learn"):
            break
        time.sleep(delay)
        found = _claude_steps(client, event, event["session_id"], pending["prompt"], final,
                          client.command_exits and pending.get("exit_ack") is True)
    return _finish(client, state, None if found is None else found[:2], event.get("last_assistant_message"),
                   None if found is None else found[2])


_AGY_FILE_LIMIT = 64 * 1024
_AGY_TIME = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)"
_AGY_RESULT = re.compile(rf"Created At: {_AGY_TIME}\nCompleted At: {_AGY_TIME}\n")
_AGY_EXIT = re.compile(_AGY_RESULT.pattern + r"Command exited with code (-?[0-9]+)\.(?:\n|\Z)")
_AGY_READ = re.compile(r"Showing lines 1-([1-9]\d{0,5}) of \1\n(.+)", re.S)


def _agy_matches(path: Path, expected: bytes) -> bool:
    """Compare bytes locally. Never follow a link, open a special file for reading or return file contents."""
    flags = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY
    with contextlib.ExitStack() as stack:
        directory = os.open("/", flags | os.O_DIRECTORY)
        stack.callback(os.close, directory)
        chain = []
        for name in path.parts[1:-1]:
            child = os.open(name, flags | os.O_DIRECTORY, dir_fd=directory)
            stack.callback(os.close, child)
            chain.append((directory, name, os.fstat(child)))
            directory = child
        before = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_uid != os.geteuid()
                or before.st_mode & 0o022 or before.st_size > _AGY_FILE_LIMIT):
            return False
        fd = os.open(path.name, flags, dir_fd=directory)
        stack.callback(os.close, fd)

        def unchanged(info: os.stat_result) -> bool:
            return (os.path.samestat(before, info) and before.st_ctime_ns == info.st_ctime_ns
                    and before.st_mtime_ns == info.st_mtime_ns and before.st_size == info.st_size)

        if not unchanged(os.fstat(fd)):
            return False
        # The full read renderer omits one terminal LF. No other whitespace or line-ending changes are inferred.
        data = os.read(fd, _AGY_FILE_LIMIT + 1)
        return (len(data) == before.st_size and data in (expected, expected + b"\n")
                and unchanged(os.fstat(fd)) and unchanged(os.stat(path.name, dir_fd=directory, follow_symlinks=False))
                and all(os.path.samestat(old, os.stat(part, dir_fd=parent, follow_symlinks=False))
                        for parent, part, old in chain))


def _agy_diff(cfg: Any, read: str, edit: dict[str, Any], result: str, rereads: list[str]) -> dict[str, Any] | None:
    """Reconstruct from a complete read and one literal edit. Only tool-argument changes enter the diff."""
    path, old, new = edit.get("Path"), edit.get("Target"), edit.get("Replacement")
    match = _AGY_READ.fullmatch(read)
    if (not match or not all(isinstance(v, str) and v for v in (path, old, new)) or old == new
            or set(edit) != {"Path", "Target", "Replacement"} or Path(path).anchor != "/"
            or str(Path(path)) != path or cfg.root not in Path(path).parents or ".." in Path(path).parts
            or U._owned(path, cfg.root) is None):
        return None
    rel = str(Path(path).relative_to(cfg.root))
    source = match[2]
    pos = source.find(old)
    if (pos < 0 or source.find(old, pos + 1) >= 0 or source.count("\n") + 1 != int(match[1])
            or max(len(source), len(new)) > _AGY_FILE_LIMIT or max(old.count("\n"), new.count("\n")) > 512):
        return None
    post = source[:pos] + new + source[pos + len(old):]
    for content in rereads:
        later = _AGY_READ.fullmatch(content)
        if not later or later[2] != post or post.count("\n") + 1 != int(later[1]):
            return None
    for value in (source, post, old, new, rel):
        if ("\r" in value or "\ufffd" in value or "[truncated]" in value or "***" in value
                or len(value.encode()) > _AGY_FILE_LIMIT or U.safe(value, len(value), cfg.hashes) != value
                or U._flagged(cfg, value)):
            return None
    start = source.count("\n", 0, pos)
    left, right = old.split("\n"), new.split("\n")
    plus = minus = 0
    hunks = []
    for op, a, b, c, d in difflib.SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        minus += b - a
        plus += d - c
        header = f"@@ -{start+a+int(b>a)},{b-a} +{start+c+int(d>c)},{d-c} @@"
        hunks.append([header, *("-" + v for v in left[a:b]), *("+" + v for v in right[c:d])])
    if result != f"Made 1 replacement in {path} starting at line {start + 1} (+{plus}/-{minus} lines).":
        return None
    lines, notes = U._excerpt(cfg, hunks, U._EXCERPT_CHARS)
    if notes or lines != [line for hunk in hunks for line in hunk]:
        return None
    wire = dict(text=f"{rel} (edit_file)", paths=[rel], edit=True,
                detail=[f"| patch excerpt {rel}:", *("| " + line for line in lines)])
    if not _remote_module()._edit_wire(wire, "antigravity"):
        return None
    return wire if _agy_matches(Path(path), post.encode()) else None


_AGY_TEXT_ARGS = frozenset({"Path", "Target", "Replacement", "CommandLine"})


def _agy_args(args: dict[str, Any]) -> dict[str, Any] | None:
    """Tool arguments as the CLI records them: each text argument a JSON string literal, decoded once."""
    decoded = dict(args)
    for key in _AGY_TEXT_ARGS & set(args):
        try:
            value = json.loads(args[key]) if isinstance(args[key], str) else None
        except ValueError:
            return None
        if not isinstance(value, str):
            return None  # Not a JSON string literal. A decoded value is never decoded again.
        decoded[key] = value
    return decoded


def _agy_pairs(turn: list[dict[str, Any]]) -> list[tuple[dict, dict]]:
    """Bind completed results in call-list order for indexing steps, never as an order of parallel effects."""
    pairs = []
    pos = 0
    while pos < len(turn) - 1:
        request = turn[pos]
        calls = request.get("tool_calls")
        if (request["type"] != "PLANNER_RESPONSE" or not isinstance(calls, list) or not calls
                or any(not isinstance(c, dict) or set(c) != {"name", "args"}
                       or not isinstance(c["args"], dict) for c in calls)):
            return []
        results = turn[pos+1:pos+1+len(calls)]
        if len(results) != len(calls) or any(r["type"] != "GENERIC" for r in results):
            return []
        if len(calls) > 1:
            # Only the initial read and inspection can share a response. Both must finish
            # before the next planner step. Only a command result carries an exit code.
            if (pos or len(calls) != 2 or {c["name"] for c in calls} != {"read_file", "run_command"}
                    or sum("exit_code" in r for r in results) != 1):
                return []
            if (calls[0]["name"] == "run_command") != ("exit_code" in results[0]):
                results.reverse()
        pairs.extend(zip(calls, results, strict=True))
        pos += 1 + len(calls)
    return pairs if pos == len(turn) - 1 else []


def _agy_verified(client: _Client, turn: list[dict[str, Any]], steps: list[dict[str, Any]], index: int) -> bool:
    """One full read and one edit followed by successful commands and optional matching re-reads."""
    if (len(steps) < 3 or not turn
            or any(row["step_index"] != index + i or row["source"] != "MODEL" or row["status"] != "DONE"
                   for i, row in enumerate(turn, 1)) or not turn[-1].get("content")):
        return False
    pairs = _agy_pairs(turn)
    if len(pairs) != len(steps):
        return False
    parallel = len(turn[0]["tool_calls"]) == 2
    results, args, names = [], [], []
    commands: dict[int, str] = {}
    limit = _remote_module()._AGY_EDIT_COMMAND_LIMIT  # The outcome engine limit, never the observation limit.
    for i, (call, response) in enumerate(pairs):
        name = call["name"]
        if (name not in ("read_file", "edit_file", "run_command")
                or not isinstance(response.get("content"), str)
                or set(response) != ({"step_index", "source", "type", "status", "created_at", "content"}
                                     | ({"exit_code"} if name == "run_command" else set()))):
            return False
        stamp = _AGY_RESULT.match(response["content"])
        if not stamp:
            return False
        result = response["content"][stamp.end():]
        decoded = _agy_args(call["args"])
        if decoded is None:
            return False
        args.append(decoded)
        names.append(name)
        results.append(result)
        if name == "run_command":
            command = args[i].get("CommandLine")
            if (not set(args[i]) <= {"CommandLine", "WaitMsBeforeAsync", "toolSummary"}
                    or not isinstance(command, str) or not command.strip() or steps[i]["text"] == U._WITHHELD
                    or U.safe(command, limit, client.bridge.hashes) != command or U._flagged(client.bridge, command)
                    or type(response["exit_code"]) is not int or response["exit_code"] != 0
                    or not result.startswith("Command exited with code 0.\n")):
                return False
            commands[i] = command
    first = int(names[0] == "run_command")
    change = 2 if parallel else first + 1
    if (names[first] != "read_file" or names[change:change+2] != ["edit_file", "run_command"]
            or names.count("edit_file") != 1):
        return False
    read, edit = args[first], args[change]
    reads = [i for i, name in enumerate(names) if name == "read_file"]
    if (read != {"Path": edit.get("Path")} or not isinstance(read["Path"], str)
            or any(args[i] != read for i in reads)):
        return False
    checks = [command for i, command in commands.items() if i > change]
    relative = str(Path(read["Path"]).relative_to(client.bridge.root))
    if parallel:
        if not _inspection_checked(commands[1 - first], checks, relative):
            return False
    elif first:
        if commands[0] not in checks:
            return False
    elif not any(relative in line for line in checks):
        return False  # The engine still independently checks relevance; no standalone guess from exit 0.
    wire = _agy_diff(client.bridge, results[first], edit, results[change], [results[i] for i in reads[1:]])
    if wire is None:
        return False
    for i in reads:
        steps[i]["read"] = True
    for i, command in commands.items():
        steps[i]["checked_command"] = command
    steps[change].update(text=wire["text"], prefix="edit: ", edit=True, status="completed",
                         suffix=" [completed] (patch content not included)", paths=wire["paths"],
                         excerpt=wire["detail"], exit=None, tool_success=False)
    return True


def _agy_stop(client: _Client, session: str, event: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return {}
    if (pending.get("session") != session or not 0 <= time.time() - pending.get("at", 0) <= U._MAX_AGE
            or pending.get("stopped") or not _agy_current(pending, event.get("lastUserInput"))):
        state.pop("pending", None)
        return {}
    verify = (client.verify_edit_files and pending.get("verify_edit_files") is True and client.human
              and pending.get("mode") == "learn" and pending.get("arm") == "treatment"
              and pending.get("withheld") is False and not pending.get("outcome_queued")
              and (client.remote is None or _patch_allowed(client, pending, session))
              and _load(str(client.bridge.path), make_state=False) == client)
    evidence = _agy_steps(client, event, pending["prompt"], receipt=pending,
                          verify_index=pending.get("input_index") if verify else None)
    if evidence is None:
        if pending.get("injection"):
            state.pop("pending", None)  # Never pair an unverified host echo with a later correction.
            return {}
        return _finish(client, state, None, "")  # Unprovable or still in progress: no observation, no answer.
    steps, unrecorded, raw, outcome_turn = evidence
    return _finish(client, state, (steps, unrecorded), raw, outcome_turn)


def _agy_request(row: dict[str, Any], hashes: frozenset[str]) -> str | None:
    """The user's text of an explicit input row: the single <USER_REQUEST> element at its start, else None."""
    content = row.get("content")
    if not isinstance(content, str) or content.count("<USER_REQUEST>") != 1 or content.count("</USER_REQUEST>") != 1:
        return None
    match = _AGY_REQUEST.match(content)
    return U.safe(match.group(1), U._MAX_TASK, hashes) if match else None


def _agy_bound(rows: list[dict[str, Any]], start: int, receipt: dict[str, Any]) -> bool:
    """Verify the explicit request and, if delivered, its single immediately following host injection."""
    user = rows[start]
    index = user.get("step_index")
    match = _AGY_REQUEST.match(user["content"])
    if (not match or type(index) is not int or index < 0 or index != receipt.get("input_index")
            or user.get("status") != "DONE" or user.get("tool_calls")
            or U._digest(match[1]) != receipt.get("input_digest")
            or any(r.get("step_index") == index for r in rows[:start])):
        return False
    inputs = [i for i in range(start + 1, len(rows)) if rows[i].get("type") == "USER_INPUT"]
    digest = receipt.get("injection")
    if digest is None:
        return not inputs
    if inputs != [start + 1]:
        return False
    row = rows[start + 1]
    content = row.get("content")
    sdk = _AGY_REQUEST.match(content) if isinstance(content, str) else None
    if not sdk or not isinstance(content, str):
        return False
    # The host appends its own metadata wrapper. It is outside the payload and never used for binding.
    return (row.get("source") == "SYSTEM_SDK" and row.get("status") == "DONE"
            and row.get("step_index") == index + 1 and not row.get("tool_calls")
            and sdk[1].startswith(_INJECTED_HEAD + "\n\n") and U._digest(sdk[1]) == digest
            and content.count("<USER_REQUEST>") == content.count("</USER_REQUEST>") == 1
            and re.fullmatch(r"(?:\n<ADDITIONAL_METADATA>[^<>]*</ADDITIONAL_METADATA>)?",
                             content[sdk.end():]) is not None)


def _agy_background(row: dict[str, Any], sid: str) -> bool:
    """The client's own notice that a command outlived its wait and became a background task of this conversation.
    It stands in that call's result place and stays ``RUNNING`` after the task ends, so it is no sign of an open turn
    (``fullyIdle`` is). It carries no result: the command stays unknown."""
    content = row.get("content")
    return (row.get("source") == "MODEL" and row.get("type") == "GENERIC" and row.get("status") == "RUNNING"
            and "exit_code" not in row and not row.get("tool_calls") and isinstance(content, str)
            and re.match(rf"Created At: {_AGY_TIME}\nTool is running as a background task with task id: "
                         rf"{re.escape(sid)}/task-[0-9]+\n", content) is not None)


def _agy_failed_reads(turn: list[dict[str, Any]]) -> tuple[set[int], bool]:
    """Positions of finished ``read_file`` results the client marked ``ERROR`` (binary or missing file, ...).

    Results name no call. Count one uncoded result per read and optionally one command with an independently
    identifiable successful result, all before the next response. Never attribute an error to a command by order.
    The row must repeat its own ``error`` as a finished result. The read stays unknown, never a success or a failed
    command, and neither text is forwarded."""
    found: set[int] = set()
    mixed = False
    for at, row in enumerate(turn):
        calls = row.get("tool_calls")
        if (row.get("source") != "MODEL" or row.get("type") != "PLANNER_RESPONSE" or row.get("status") != "DONE"
                or not isinstance(calls, list) or not calls
                or not all(isinstance(c, dict) and isinstance(c.get("name"), str) and c["name"] in _AGY_READS | {"run_command"}
                           for c in calls)):
            continue
        commands = sum(c["name"] == "run_command" for c in calls)
        if commands > 1 or commands == len(calls):
            continue
        end = at + 1 + len(calls)
        failed = set()
        coded = 0
        for number, result in enumerate(turn[at + 1:end], at + 1):
            if (result.get("source") != "MODEL" or result.get("type") != "GENERIC" or result.get("tool_calls")):
                break
            if "exit_code" in result:
                if (result.get("status") != "DONE" or type(result["exit_code"]) is not int
                        or result["exit_code"] != 0 or _agy_exit(result) != "0"):
                    break
                coded += 1
                continue
            if _agy_exit(result):
                break
            if result.get("status") == "ERROR":
                content, error = result.get("content"), result.get("error")
                stamp = _AGY_RESULT.match(content) if isinstance(content, str) else None
                if (not stamp or not isinstance(error, str) or not error
                        or content[stamp.end():] != f"Encountered error in step execution: {error}"):
                    break
                failed.add(number)
            elif result.get("status") != "DONE":
                break
        else:
            if (coded == commands and end < len(turn)
                    and (turn[end].get("source"), turn[end].get("type")) == ("MODEL", "PLANNER_RESPONSE")):
                found |= failed
                mixed |= bool(failed and commands)
    return found, mixed


def _agy_exit(row: dict[str, Any]) -> str:
    """The exit code in the client's own heading of a finished command's result, else "". Compared locally only."""
    match = _AGY_EXIT.match(str(row.get("content")))
    return match[1] if match else ""


def _agy_usage(text: str) -> bool:
    """A single usage request, or repeated help for one executable with optional quoted literal separators.

    Match the entire input. Only semicolons separate calls, no shell expansion, redirection, or data arguments.
    The shell only reports the last exit, so every component must be neutral by itself.
    """
    if _usage(text):
        return True
    parts = [part.strip(" ") for part in text.split(";")]
    if len(parts) < 2 or not parts[0].startswith(("./", "/")):
        return False
    program = parts[0].partition(" ")[0]
    for i, part in enumerate(parts):
        if 0 < i < len(parts) - 1 and re.fullmatch(r'''echo (?:'[^'\\\r\n]*'|"[^"$\x60!\\\r\n]*")''', part):
            continue
        if not (part.startswith(program + " ") and part.endswith(" --help") and _usage(part)):
            return False
    return True


def _agy_after_edit(cfg: Any, turn: list[dict], steps: list[dict], index: int) -> bool:
    """A completed native edit is only a boundary. Never decode its content or read the edited file."""
    if (len(turn) != 2 * len(steps) + 1 or not turn[-1].get("content") or not _recovery_cwd(cfg, *turn)
            or any(r.get("source") != "MODEL" or r.get("status") != "DONE" or r.get("step_index") != index + i
                   for i, r in enumerate(turn, 1))
            or any(not isinstance(r.get("tool_calls"), list) or len(r["tool_calls"]) != 1 for r in turn[:-1:2])):
        return False
    pairs = _agy_pairs(turn)
    i = next((j for j, step in enumerate(steps) if step["failed"]), len(steps))
    if len(pairs) != len(steps) or len(steps) - i < 2:
        return False
    written = False
    for j, (call, result) in enumerate(pairs):
        name, step = call["name"], steps[j]
        if result.get("tool_calls") or not _recovery_cwd(cfg, call, call["args"]):
            return False
        if name == "run_command":
            code = result.get("exit_code")
            if (type(code) is not int or code != step.get("exit") or _agy_exit(result) != str(code)
                    or not step.get("whole") or (j < i and not _prior_command(step, steps[i]))
                    or not set(call["args"]) <= {"CommandLine", "WaitMsBeforeAsync", "toolSummary"}):
                return False
            continue
        if (j >= i or "exit_code" in result or not isinstance(result.get("content"), str)
                or not _AGY_RESULT.match(result["content"])):
            return False
        if isinstance(name, str) and name in _AGY_READS:
            continue
        arg = call["args"].get("Path")
        try:
            path = json.loads(arg) if isinstance(arg, str) else None
        except ValueError:
            return False
        if name != "edit_file" or U._owned(path, cfg.root) is None:
            return False
        written = True
    # A following command can share relative targets only at the same bound cwd.
    # The existing retry-last path is unchanged.
    if len(steps) - i == 3 and _program(steps[i]) == _program(steps[i + 1]):
        if any(r.get("cwd") != str(cfg.root) for r in turn[2 * i:-1]):
            return False
    return written and _mark_recovery("antigravity", steps[i:])


def _agy_leading(turn: list[dict[str, Any]], steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The leading commands of the turn for ``_segment``: at most one per response, every call with its result before
    the next response. ``read_file`` changes nothing and is passed over, also beside the command. Results name no call,
    so beside reads the command's result is the only one with an exit code, and the client's own heading must state
    the same code. A response whose commands are all usage requests is passed over and marked ``usage`` when it holds
    one such result per command; which is whose is not known and not used. Any other call or second command, or an
    unclear result, ends them."""
    rows = [r for r in turn if r.get("source") == "MODEL" and (r.get("type") != "PLANNER_RESPONSE" or r.get("tool_calls"))]
    commands = []
    pos = done = 0  # The next row, and the steps of the responses before it: every call is one step.
    while pos < len(rows):
        calls = rows[pos].get("tool_calls")
        if rows[pos].get("type") != "PLANNER_RESPONSE" or not isinstance(calls, list):
            break
        results = rows[pos + 1:pos + 1 + len(calls)]
        if len(results) != len(calls) or any(r.get("type") != "GENERIC" for r in results):
            break
        ran = [i for i, c in enumerate(calls) if c.get("name") not in _AGY_READS]
        exits = [r for r in results if "exit_code" in r]
        if len(ran) != len(exits):
            break
        asked = [steps[done + i] for i in ran if calls[i].get("name") == "run_command"]
        if ran and len(asked) == len(ran) and all(s.get("whole") and _agy_usage(s["text"]) for s in asked):
            # Every request finished on its own: a code no signal gives, and one own heading per coded result.
            if (any(type(r["exit_code"]) is not int or not 0 <= r["exit_code"] < 128
                    or _agy_exit(r) != str(r["exit_code"]) for r in exits)
                    or sum(bool(_agy_exit(r)) for r in results) != len(exits)):
                break
            for step in asked:
                step["usage"] = True
        elif len(ran) > 1:
            break
        elif ran:
            step, code = steps[done + ran[0]], exits[0]["exit_code"]
            if (calls[ran[0]].get("name") != "run_command" or type(code) is not int or step.get("exit") != code
                    or not step.get("whole") or not _typed({**step, "tool_success": False})
                    or (len(calls) > 1 and [_agy_exit(r) for r in results if _agy_exit(r)] != [str(code)])):
                break
            commands.append(step)
        pos, done = pos + 1 + len(calls), done + len(calls)
    return commands


def _agy_steps(client: _Client, event: dict[str, Any], prompt: str, *, receipt: dict[str, Any] | None = None,
               verify_index: int | None = None
               ) -> tuple[list[dict[str, Any]], int, str, str | None] | None:
    """(steps, unrecorded, answer, outcome turn) of the finished turn from Antigravity's own transcript, or None.

    The outcome turn (``i<step_index of the user input>``) requires an exact command sequence, the
    separately opted-in verified edit sequence, or leading commands of a mixed turn (``_segment``). The injected row never becomes a task or a tool step."""
    cfg = client.bridge
    if event.get("fullyIdle") is not True or event.get("error"):
        return None  # The client is not done with the turn, or it failed: nothing is provable.
    sid, path = event["conversationId"], event.get("transcriptPath")
    allowed = {str(client.transcripts.joinpath(sid, *_AGY_LOGS, name)) for name in _AGY_FILES}
    if (not isinstance(path, str) or os.path.normpath(path) not in allowed
            or os.path.realpath(path) != os.path.normpath(path)):
        return None  # Only the exact file under the configured root, with no symlink on the way.
    expected = Path(os.path.normpath(path))
    lines = _tail(expected)
    if lines is None:
        return None
    rows = []
    for line in lines:
        with contextlib.suppress(ValueError):
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
    if len(lines) != len(rows):
        verify_index = None
    explicit = [i for i, row in enumerate(rows) if row.get("source") == "USER_EXPLICIT"]
    if not explicit or rows[explicit[-1]].get("type") != "USER_INPUT":
        return None
    start = explicit[-1]
    request = _agy_request(rows[start], cfg.hashes)
    if request is None or prompt not in (U._digest(request),
                                         U._digest(U.safe(rows[start]["content"], U._MAX_TASK, cfg.hashes))):
        return None  # The last explicit input is not this turn's prompt.
    if receipt is not None and (len(lines) != len(rows) or not _agy_bound(rows, start, receipt)):
        return None
    turn, last = rows[start + 1:], rows[start].get("step_index")
    failed_reads, mixed_failure = _agy_failed_reads(turn)
    for number, row in enumerate(turn):
        index = row.get("step_index")
        if (not isinstance(index, int) or isinstance(index, bool) or not isinstance(last, int)
                or index <= last or (row.get("status") != "DONE" and number not in failed_reads
                                     and not _agy_background(row, sid))):
            return None  # Out of order, unnumbered or unfinished rows: ambiguous.
        last = index
    final = turn[-1] if turn else {}
    if (final.get("source") != "MODEL" or final.get("type") != "PLANNER_RESPONSE" or final.get("tool_calls")
            or not isinstance(final.get("content"), str)):
        return None  # The turn has not reached its final answer.
    steps: list[dict[str, Any]] = []
    open_commands: list[dict[str, Any]] = []
    unrecorded = 0
    exact = isinstance(last, int)  # For outcomes only; observation keeps its in-order matching.
    background = False
    for row in turn:
        if row.get("source") != "MODEL":
            if (row.get("source"), row.get("type")) in _AGY_SKIP:
                continue  # Synthetic input and system metadata: never evidence, never a user message.
            return None  # Unknown non-model row: ambiguous.
        if row.get("status") == "RUNNING":  # Only ``_agy_background`` rows get here.
            if not open_commands:
                return None  # A notice without its call: ambiguous.
            done = open_commands.pop(0)
            if done is not None:
                done["background"] = True
            background, exact = True, False
            continue
        if row.get("type") == "GENERIC" and "exit_code" in row:
            code = row["exit_code"]
            if not open_commands or not isinstance(code, int) or isinstance(code, bool):
                return None  # A result without its call: ambiguous.
            done = open_commands.pop(0)
            if done is not None:
                status = "failed" if code else "completed"
                done.update(failed=bool(code), status=status, suffix=f" [{status}]", exit=code)
            continue
        calls = row.get("tool_calls") if row.get("type") == "PLANNER_RESPONSE" else None
        if isinstance(calls, list) and calls and (len(calls) > 1 or open_commands):
            exact = False  # Parallel calls, or a call before the previous result: order of effects unknown.
        for call in calls if isinstance(calls, list) else []:
            if not isinstance(call, dict):
                return None
            name = call.get("name") if isinstance(call.get("name"), str) else ""
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            step: dict[str, Any] | None = {"detail": [], "edit": False, "failed": False, "status": "unknown",
                                           "prefix": "tool: ", "text": U.safe(name, 120, cfg.hashes),
                                           "suffix": " [unknown]"}
            if name == "run_command":
                command = args.get("CommandLine")
                with contextlib.suppress(ValueError, TypeError):
                    decoded = json.loads(command)
                    command = decoded if isinstance(decoded, str) else command
                step.update(prefix="command: ", text=U.safe(command, U._STEP_TEXT, cfg.hashes))
                step["whole"] = isinstance(command, str) and step["text"] == command  # No mask, no cut.
                exact = exact and step["whole"]
            else:
                exact = False  # A tool whose effect is not recorded (it may edit): no outcome from this turn.
            if len(steps) >= U._MAX_STEPS or (name == "run_command"
                                               and U._foreign_command(command, str(cfg.root), cfg.root)):
                unrecorded += 1
                step = None
            else:
                if U._flagged(cfg, step["prefix"] + step["text"]):
                    step["text"] = U._WITHHELD
                steps.append(step)
            if name == "run_command":
                open_commands.append(step)
    if open_commands:
        return None  # A command without its result: the turn is not fully recorded.
    if (client.verify_edit_files and type(verify_index) is int and verify_index >= 0 and not unrecorded
            and not background and rows[start].get("status") == "DONE" and type(rows[start].get("step_index")) is int
            and rows[start]["step_index"] == verify_index):
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            offset = int(bool(receipt and receipt.get("injection")))
            exact = exact or _agy_verified(client, turn[offset:], steps, verify_index + offset)
    if not exact and not unrecorded and cfg.outcomes and receipt and not background and not mixed_failure:
        offset = int(bool(receipt.get("injection")))
        exact = (_recovery_cwd(cfg, rows[start], *turn[:offset])
                 and _agy_after_edit(cfg, turn[offset:], steps, rows[start]["step_index"] + offset))
    if not exact and not unrecorded:
        leading = _agy_leading(turn, steps)
        if mixed_failure:
            # Do not use later inspection as a quality check on unrelated setup in a degraded turn. Keep the
            # prefix through a successful retry, never omitting any preceding action or a later failed retry.
            failures = [i for i, cmd in enumerate(leading) if cmd["failed"]]
            if failures and failures[-1] + 1 < len(leading):
                i = failures[-1]
                first, retry = (cmd["text"] for cmd in leading[i:i + 2])
                if (first.split()[:2] == retry.split()[:2]
                        and all(_program(cmd) != _program(leading[i]) for cmd in leading[i + 2:])
                        and all(re.fullmatch(r"[a-zA-Z0-9_./= +:-]+", line) for line in (first, retry))):
                    leading = leading[:i + 2]
        exact = _segment(leading, steps)
    outcome = f"i{rows[start]['step_index']}" if exact and not unrecorded and steps else None
    return steps, unrecorded, final["content"], outcome  # Answer bounded and masked in _finish, from the full text.


# ---------------------------------------------------------------- dispatch

def _opening_job(client: _Client, job: dict[str, Any]) -> None:
    """Local only. The interactive check belongs to the prompt process, never the detached drain."""
    def current() -> bool:
        return (client.remote is None and bool(client.launch_only or client.executable)
                and bool(client.opening_pin) and job.get("opening_pin") == client.opening_pin
                and _load(str(client.bridge.path), pin=client.router_pin, make_state=False) == client)

    U._opening_job(client.bridge, job, recheck=current)


def _run(config_path: str, event_name: str, raw: bytes, *, pin: str = "", runner: str = "",
         learn_opening: bool = False, remote_pin: str = "") -> dict[str, Any]:
    begun = time.monotonic()  # In-process only: interpreter and secret-runner startup are not included.
    if os.geteuid() == 0:
        return {}  # User-level only: never runs with elevated privileges.
    if len(raw) > U._MAX_EVENT:
        return {}
    event = json.loads(raw.decode("utf-8"))
    if not isinstance(event, dict):
        return {}
    if remote_pin:
        config_path = _remote_router().resolve(sys.modules[__name__], config_path, remote_pin,
                                               event_name, event, learn_opening)
    client = _load(config_path, pin=pin, cwd=event.get("cwd"), make_state=not runner)
    if (client is None or event_name not in client.events or client.router_pin != pin
            or client.remote_workspace_pin != remote_pin
            or client.bridge.learn_opening is not learn_opening):
        return {}
    for field in ("hook_event_name", "hookEventName"):
        if field in event and event[field] != event_name:
            return {}  # The hook entry and the event disagree.
    sid = event.get("session_id" if client.name == "claude-code" else "conversationId")
    if not isinstance(sid, str) or not U._ID.fullmatch(sid) or U._owned(event.get("cwd"), client.bridge.root) is None:
        return {}  # Other projects and malformed events are ignored.
    session = f"{client.prefix}:{sid}"
    if not U._ID.fullmatch(session):
        return {}
    if runner:
        if not pin or not client.router_pin or not os.path.isabs(runner) or os.path.realpath(runner) != runner:
            return {}
        info = os.stat(runner)
        if (info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022 or not stat.S_ISREG(info.st_mode)
                or not os.access(runner, os.X_OK) or Path(runner).is_relative_to(client.bridge.root.parent)):
            return {}
        result = subprocess.run([runner, sys.executable, "-IB", str(Path(__file__).resolve()), "--config",
                                 config_path, "--event", event_name, "--router-pin", pin,
                                 *(["--learn-opening"] if learn_opening else [])],
                                input=raw, stdout=subprocess.PIPE, check=False, timeout=U._HOOK_SECONDS - 1)
        output = json.loads(result.stdout) if result.returncode == 0 else {}
        return output if isinstance(output, dict) and _load(config_path, pin=pin, cwd=event["cwd"],
                                                          make_state=False) else {}
    handler = {("claude-code", "UserPromptSubmit"): _claude_prompt, ("claude-code", "Stop"): _claude_stop,
               ("antigravity", "PreInvocation"): _agy_prompt, ("antigravity", "Stop"): _agy_stop}[
        (client.name, event_name)]
    sessions = U._private_dir(client.bridge.state / "sessions")
    key = U._digest(client.bridge.project, session)
    stats: dict[str, Any] = {}  # Filled only for a new, non-empty, non-echo prompt.
    prompt = event_name in ("UserPromptSubmit", "PreInvocation")
    with U._locked(sessions / f"{key}.lock", U._LOCK_SECONDS):
        if (pin or learn_opening or remote_pin) and _load(
                config_path, pin=pin, cwd=event["cwd"], make_state=False) != client:
            return {}
        path = sessions / f"{key}.json"
        state = U._read_state(path)
        text = event.get("prompt" if client.name == "claude-code" else "lastUserInput")
        first = (learn_opening and prompt and not state and not path.exists() and isinstance(text, str)
                 and not U._machine_input(event, text, None))
        output = handler(client, session, event, state, **({"stats": stats, "first": first} if prompt else {}))
        U._write_private(path, state)
        if first and client.remote is None and state.get("opening"):
            pending = state["pending"]
            with contextlib.suppress(OSError):
                _spawn(client, {"op": "opening", "at": pending["at"], "opening_pin": client.opening_pin,
                                "kwargs": {"session_id": session, "turn_id": pending["turn_id"],
                                           "task": pending["task"].strip()}})
    if stats:  # Best effort: a failure here never changes the output.
        with contextlib.suppress(Exception, U._Deadline):
            stats["elapsed_ms"] = round((time.monotonic() - begun) * 1000)
            U._log_outcome(client.bridge, stats, "prompts.jsonl")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--event", default="")
    parser.add_argument("--drain", action="store_true")
    parser.add_argument("--router-pin", default="")
    parser.add_argument("--workspace-pin", default="")
    parser.add_argument("--remote-workspace-pin", default="")
    parser.add_argument("--learn-opening", action="store_true", help="must match private learn_opening consent")
    parser.add_argument("--runner", default="")
    args = parser.parse_args(argv)
    signal.signal(signal.SIGALRM, U._expired)
    if args.remote_workspace_pin and (args.workspace_pin or args.runner or args.router_pin):
        return 0
    if args.workspace_pin and (args.drain or args.runner or args.router_pin):
        return 0
    if args.drain:
        signal.alarm(U._WORKER_SECONDS)
        with contextlib.suppress(Exception, U._Deadline):
            client = _load(args.config, pin=args.router_pin)
            if (client is not None and client.router_pin == args.router_pin
                    and client.remote_workspace_pin == args.remote_workspace_pin
                    and client.bridge.learn_opening is args.learn_opening):
                if client.router_pin:  # A drain can wait on another worker and serve multiple queued jobs.
                    local = U._engine
                    U._engine = lambda cfg, op, **kw: _routed_job(client, local, cfg, op, **kw)
                elif client.remote is not None:  # Queued jobs go to the server only; the screen stays local.
                    local = U._engine
                    U._engine = lambda cfg, op, **kw: (local(cfg, op, **kw) if op == "screen"
                                                       else _engine(client, op, **kw))
                # Outcome jobs carry their bound steps (or report them remotely): no Codex rollout is re-read.
                U._outcome_turn = lambda cfg, kw, deadline: _outcome_turn(client, kw, deadline)
                source = (lambda at: _review_source(client, at)) if client.workspace_pin and client.remote is None else None
                U._worker(client.bridge, opening_job=lambda job: _opening_job(client, job), method_source=source)
        return 0
    output: dict[str, Any] = {}
    signal.alarm(U._HOOK_SECONDS)
    try:
        raw = sys.stdin.buffer.read(U._MAX_EVENT + 1)
        if args.workspace_pin:
            # Keep the native process ancestry intact through the existing secret-runner gate.
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import client_router
            args.config, args.router_pin, args.runner = client_router.resolve(
                args.config, args.workspace_pin, args.event, raw, args.learn_opening)
        output = _run(args.config, args.event, raw, pin=args.router_pin, runner=args.runner,
                      learn_opening=args.learn_opening, remote_pin=args.remote_workspace_pin)
    except (Exception, U._Deadline):  # noqa: BLE001 - fail open for the client
        output = {}
    finally:
        signal.alarm(0)
    sys.stdout.write(json.dumps(output, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
