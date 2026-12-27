#!/usr/bin/env python3
"""Private Claude workspace approval for the standalone socket bridge. No client settings edits.

Adapted from Mnemostack client_router and universal_router. The launcher supplies an opaque
directory name. Only the server can resolve it to an approved source project.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import stat
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
APPROVAL = "remote-claude.json"
ALIAS = re.compile(r"local-[0-9a-f]{16}")


def _require(ok: Any) -> None:
    if not ok:
        raise ValueError("invalid or changed workspace binding")


def _path(value: str) -> Path:
    p = Path(value)
    _require(p.is_absolute() and str(p.resolve(strict=True)) == value)
    return p


def _identity(p: Path, *, private: bool = False) -> list[int]:
    _path(str(p))
    st = p.lstat()
    _require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid() != 0 and st.st_ino
             and not st.st_mode & (0o077 if private else 0o002))
    return [st.st_dev, st.st_ino]


def _read(C: Any, path: Path) -> dict:
    st = path.lstat()
    _require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and not st.st_mode & 0o077)
    raw = C.U._private_file(path, C.U._MAX_CONFIG)
    _require(raw)
    return json.loads(raw)


def _approval(C: Any, base: Path, workspace: str, socket: str, executable: str, opening: bool,
              outcomes: bool = False, trials: bool = False, tool: str = "", transport: str = "", exits: bool = False) -> dict:
    root, binary = _path(workspace), _path(executable)
    sock = Path(socket)
    # Opt-ins appear only when set, so existing approvals keep their pin. Trials reconcile in outcome jobs.
    _require(type(opening) is bool and type(outcomes) is bool and type(trials) is bool and (not trials or outcomes)
             and isinstance(tool, str) and isinstance(transport, str) and bool(tool) == bool(transport)
             and type(exits) is bool and (not exits or bool(tool))
             and (not tool or (outcomes and C._COMMAND_TOOL.fullmatch(tool) is not None
                               and re.fullmatch(r"[0-9a-f]{64}", transport) is not None))
             and not base.is_relative_to(root) and not root.is_relative_to(base)
             and not binary.is_relative_to(root) and not HERE.is_relative_to(root)
             and sock.is_absolute() and str(sock) == socket and sock.name not in ("", ".", "..")
             and not sock.is_relative_to(root))
    info = binary.stat()
    _require(stat.S_ISREG(info.st_mode) and info.st_uid in (0, os.geteuid()) and not info.st_mode & 0o022
             and os.access(binary, os.X_OK) and binary != Path(sys.executable).resolve())
    return dict(schema="learning-remote-workspace/1", enabled=True, client="claude-code",
                account=C._remote_module().account(), workspace=workspace, identity=_identity(root),
                state=str(base), state_identity=_identity(base, private=True), engine_socket=socket,
                socket_parent=_identity(sock.parent, private=True), interactive_executable=executable,
                binary_identity=[info.st_dev, info.st_ino],
                human_attribution=True, learn_opening=opening,
                **({"outcomes": True} if outcomes else {}), **({"trials": True} if trials else {}),
                **({"command_tool": tool, "command_transport": transport} if tool else {}),
                **({"command_exits": True} if exits else {}))


def _check(C: Any, base: Path, pin: str) -> dict:
    _identity(base, private=True)
    data = _read(C, base / APPROVAL)
    _require(C._pin(data) == pin)
    expected = _approval(C, base, data["workspace"], data["engine_socket"], data["interactive_executable"],
                         data["learn_opening"], data.get("outcomes", False), data.get("trials", False),
                         data.get("command_tool", ""), data.get("command_transport", ""), data.get("command_exits", False))
    _require(C._pin(expected) == pin)
    return data


def _child(C: Any, spec: dict, root: Path) -> dict:
    _require(root.parent == Path(spec["workspace"]) and ALIAS.fullmatch(root.name))
    return dict(schema=C.SCHEMA, enabled=True, client="claude-code", project=root.name, project_root=str(root),
                state_directory=spec["state"], human_attribution=True, learn_opening=spec["learn_opening"],
                interactive_executable=spec["interactive_executable"], engine_socket=spec["engine_socket"],
                remote_workspace_pin=C._pin(spec), remote_identity=_identity(root),
                **({"outcomes_enabled": True} if spec.get("outcomes") is True else {}),
                **({"trial_enabled": True} if spec.get("trials") is True else {}),
                **({k: spec[k] for k in ("command_tool", "command_transport", "command_exits") if k in spec}))


def verify_child(C: Any, path: Path, data: dict, cwd: str | None) -> None:
    """Also called in the detached queue and before each socket operation."""
    spec = _check(C, path.parent, data["remote_workspace_pin"])
    root = _path(data["project_root"])
    _require(path == path.parent / (root.name + ".json") and (cwd is None or cwd == str(root))
             and C._pin(_child(C, spec, root)) == C._pin(data) == C._pin(_read(C, path)))


def resolve(C: Any, config: str, pin: str, kind: str, event: dict, opening: bool) -> str:
    path = _path(config)
    _require(path.name == APPROVAL and kind in C._CLIENTS["claude-code"][1]
             and all(event.get(k, kind) == kind for k in ("hook_event_name", "hookEventName")))
    sid = event["session_id"]
    _require(isinstance(sid, str) and C.U._ID.fullmatch(sid) and C.U._ID.fullmatch("cc:" + sid))
    prompt = kind == "UserPromptSubmit"
    text = event["prompt"] if prompt else ""
    _require(isinstance(text, str) and not C.U._machine_input(event, text, None)
             and not any(event.get(k) is not None for k in ("agentId", "agentType", "parentSessionId"))
             and (not prompt or (text.strip() and not C._echo(text, {}))))
    base = path.parent
    spec = _check(C, base, pin)
    root = _path(event["cwd"])
    _require(Path.cwd() == root and opening is spec["learn_opening"]
             and C._interactive_executable(spec["interactive_executable"]))
    expected = _child(C, spec, root)
    child = base / (root.name + ".json")
    if os.path.lexists(child):
        verify_child(C, child, expected, str(root))
    else:
        _require(prompt)
    # The remote workspace may contain aliases for unrelated source trees. Ask only about
    # the opaque binding, before creating a child, a session or sending the user's input.
    binding = dict(account=spec["account"], client=spec["client"], project=root.name)
    _require(C._remote_module().call(Path(spec["engine_socket"]), binding, "eligible") is True)
    with C.U._locked(base / "remote-claude.lock", 2):
        _require(_child(C, _check(C, base, pin), root) == expected)
        if not os.path.lexists(child):
            _require(prompt)
            C.U._write_private(child, expected)
        verify_child(C, child, expected, str(root))
    return str(child)


def setup(C: Any, args: argparse.Namespace) -> dict:
    base = _path(args.state)
    _identity(base, private=True)
    path = base / APPROVAL
    with (contextlib.nullcontext() if args.action == "plan" else C.U._locked(base / "remote-claude.lock", 2)):
        old = _read(C, path) if os.path.lexists(path) else None
        if args.action == "disable":
            _require(isinstance(old, dict) and old.get("schema") == "learning-remote-workspace/1")
            C.U._write_private(path, dict(old, enabled=False))
            return dict(enabled=False)
        _require(args.human_attribution and args.workspace and args.engine_socket and args.interactive_executable
                 and os.path.isabs(args.interactive_executable))
        transport = ""
        if args.command_tool:  # Pin the user-scope server entry now; a later change withholds only its evidence.
            match = C._COMMAND_TOOL.fullmatch(args.command_tool)
            _require(match is not None)
            transport = C._transport_digest(match[1]) or ""
            _require(transport)
            if old is not None and old.get("command_tool") == args.command_tool:
                transport = old.get("command_transport", transport)
        spec = _approval(C, base, args.workspace, args.engine_socket,
                         str(Path(args.interactive_executable).resolve(strict=True)), args.learn_opening,
                         args.outcomes, args.trials, args.command_tool or "", transport, args.command_exits)
        _require(old is None or C._pin(dict(old, enabled=True)) == C._pin(spec))
        if args.action == "enable" and old != spec:
            C.U._write_private(path, spec)
        commands = {event: shlex.join([sys.executable, "-IB", str(HERE / "client_hook.py"), "--config",
                                       str(path), "--remote-workspace-pin", C._pin(spec), "--event", event,
                                       *(["--learn-opening"] if args.learn_opening else [])])
                    for event in C._CLIENTS["claude-code"][1]}
        return dict(action=args.action, approval=spec, commands=commands)


def main() -> int:
    sys.path.insert(0, str(HERE))
    import client_hook as C
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("plan", "enable", "disable"))
    parser.add_argument("--state", required=True)
    parser.add_argument("--workspace")
    parser.add_argument("--engine-socket")
    parser.add_argument("--interactive-executable")
    parser.add_argument("--human-attribution", action="store_true")
    parser.add_argument("--learn-opening", action="store_true")
    parser.add_argument("--outcomes", action="store_true", help="report bound command outcomes to the server")
    parser.add_argument("--trials", action="store_true", help="request active trials on attributed turns; needs --outcomes")
    parser.add_argument("--command-tool", help="opt-in MCP command transport mcp__<server>__<tool>; needs --outcomes")
    parser.add_argument("--command-exits", action="store_true", help="report that transport's typed exits; needs --command-tool")
    os.umask(0o077)
    try:
        print(json.dumps(setup(C, parser.parse_args())))
    except (OSError, ValueError, TypeError, KeyError, C.U._Busy) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
