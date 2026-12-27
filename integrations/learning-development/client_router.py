#!/usr/bin/env python3
"""Opt one local interactive client into an already approved workspace. No native hook edits.

Projects are chosen exactly as the Codex router chooses them: enrolled direct children of the workspace, else the
one Git root on the event path inside an authorized tree (tree.json), including a tree root that is itself a
repository. Nothing is walked or scanned; client trust prompts are untouched."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import setup_client as K  # noqa: E402
import universal_router as R  # noqa: E402

C, S, U = K.C, K.S, K.U
require = R._require


def _path(base: Path, name: str) -> Path:
    require(name in C._CLIENTS)
    return base / f"workspace-{name}.json"


def _approval(base: Path, name: str, executable: str, runner: str, opening: bool) -> tuple[dict, dict]:
    data, command, default_runner = R.workspace_binding(base)
    workspace = Path(data["workspace"])
    if opening and not data.get("learn_opening"):
        raise S.Refused("--learn-opening requires permission in the workspace router binding")
    secret = K._runner(runner or default_runner)
    binary = Path(K._executable(executable)).resolve(strict=True)
    require(R._canonical(str(secret)) == secret and not secret.is_relative_to(workspace)
            and not binary.is_relative_to(workspace) and binary != Path(sys.executable).resolve())
    return dict(schema="learning-workspace-client/1", client=name, enabled=True,
                human_attribution=True, interactive_executable=str(binary), runner=str(secret),
                learn_opening=opening, workspace=str(workspace), identity=R._identity(workspace),
                binding=C._pin(dict(binding=data, command=command))), data


_INHERIT = ("outcomes_enabled", "trial_enabled")


def _inherit(data: dict) -> dict:
    """The router's own outcome and trial opt-ins, never wider (trials need outcomes there)."""
    return {key: True for key in _INHERIT if data.get(key) is True}


def bound_tree(base: Path, project: str) -> bool:
    """Read-only: the engine registry binds this project through an authorized tree."""
    if not R._enrolled(base, project):
        return False
    registry, _ = S._registry(base / "engine")
    return "tree" in registry["projects"][project]


def _select(base: Path, data: dict, cwd: str) -> tuple[Path, list[int], dict | None]:
    """Read-only. The Codex choice of project root, its directory identity and its tree scope, if any."""
    root = R._codex_root(base, data, cwd)
    project = R._child(base, root, data).project
    if R._enrolled(base, project):
        scope = R._tree_scope(base, data, root) if bound_tree(base, project) else None
    elif data.get("enrolled_only", False):
        require(os.path.lexists(base / "tree.json"))  # Never a session-only fallback for this client.
        scope = R._tree_scope(base, data, root)
    else:
        scope = None
    if scope is not None:
        require(R.tree_root(base, cwd) == root)
    return root, R._identity(root), scope


def _single(base: Path, project: str, name: str) -> None:
    """A project with a single-project config for this client keeps that binding: no second route, no duplicates."""
    old = base / "projects" / project / f"{name}.json"
    if os.path.lexists(old):
        R._private(old)
        spec, _ = S._read_json(old)
        if not (isinstance(spec, dict) and "workspace_pin" in spec):
            raise S.Refused("project keeps its single-project client binding")


def _check(path: Path, pin: str) -> tuple[dict, dict]:
    R._private(path)
    spec, _ = S._read_json(path)
    require(isinstance(spec, dict) and C._pin(spec) == pin and path == _path(path.parent, spec["client"]))
    expected, data = _approval(path.parent, spec["client"], spec["interactive_executable"],
                               spec["runner"], spec["learn_opening"])
    require(C._pin(expected) == pin and type(spec["learn_opening"]) is bool)
    return spec, data


def verify_child(base: Path, config: dict) -> None:
    """Recheck consent in the hook, runner and any detached worker."""
    spec, data = _check(_path(base, config["client"]), config["workspace_pin"])
    require(all(config.get(key, False) is (data.get(key) is True) for key in _INHERIT)
            and config["human_attribution"] is True and config["interactive_executable"] == spec["interactive_executable"]
            and config.get("learn_opening", False) is spec["learn_opening"])


def _event(name: str, kind: str, raw: bytes) -> tuple[str, bool]:
    require(len(raw) <= U._MAX_EVENT)
    event = json.loads(raw.decode("utf-8"))
    prefix, events = C._CLIENTS[name]
    require(isinstance(event, dict) and kind in events and all(
        event.get(key, kind) == kind for key in ("hook_event_name", "hookEventName")))
    claude = name == "claude-code"
    sid = event["session_id" if claude else "conversationId"]
    require(isinstance(sid, str) and U._ID.fullmatch(sid) and U._ID.fullmatch(f"{prefix}:{sid}"))
    prompt = kind != "Stop"
    text = event["prompt" if claude else "lastUserInput"] if prompt else ""
    if prompt and not claude:
        require(all(type(event[k]) is int and event[k] >= 0 for k in ("invocationNum", "initialNumSteps")))
        # Continuations may echo injected context. The adapter verifies the pending turn.
        prompt = event["invocationNum"] == 0
    require(isinstance(text, str) and not U._machine_input(event, text if prompt else "", None))
    if prompt:
        require(text.strip() and not C._echo(text, {}))
    return event["cwd"], prompt


def resolve(config: str, pin: str, kind: str, raw: bytes, opening: bool) -> tuple[str, str, str]:
    """Admit one native event. The caller invokes the existing pinned gate outside the lock."""
    require(os.geteuid() != 0)
    path = R._canonical(config)
    base = path.parent
    spec, data = _check(path, pin)
    name = spec["client"]
    cwd, prompt = _event(name, kind, raw)
    root, identity, scope = _select(base, data, cwd)
    child = R._child(base, root, data)
    _single(base, child.project, name)
    require(opening is spec["learn_opening"] and C._interactive_executable(spec["interactive_executable"]))
    lock = base / "router.lock"
    R._private(lock)
    with U._locked(lock, 3.0):
        _check(path, pin)
        require(_select(base, data, cwd) == (root, identity, scope))
        _single(base, child.project, name)
        if not R._enrolled(base, child.project):
            # As Codex: only a proven opening prompt enrolls, and under enrolled_only only inside a tree.
            require(prompt and (scope is not None or not data.get("enrolled_only", False)))
            R._enroll(child, Path(data["codex_home"]), data["user_scope"], True, identity,
                      infer_personal=data.get("infer_personal", False), tree=scope)
        args = argparse.Namespace(client=name, project_root=str(root), router_state=str(base), config=None,
                                  client_state=None, human_attribution=True, interactive_launch_only=False,
                                  interactive_executable=spec["interactive_executable"], learn_opening=opening,
                                  secret_runner=spec["runner"], tree=scope is not None)
        # The ordinary installer verifies client_source and refuses any different per-project config.
        out, cfg, stamp, src = K._plan(args, workspace_pin=pin, inherit=_inherit(data))
        clients = Path(cfg["state_directory"])
        state = clients / U._digest("client", name, str(root))
        if src["old"] is None:
            require(prompt and stamp is None and not os.path.lexists(state))
            S._private_dir(clients)
            K._write_checked(out, cfg, None)
        R._private(state, directory=True)
        R._private(out)
        actual, _ = S._read_json(out)
        require(C._pin(actual) == C._pin(cfg) and R._identity(root) == identity)
    return str(out), C._pin(cfg), spec["runner"]


def setup(args: argparse.Namespace) -> dict:
    require(os.geteuid() != 0)
    base = R._canonical(args.router_state)
    R._private(base, directory=True)
    path = _path(base, args.client)
    lock = base / "router.lock"
    R._private(lock)
    with U._locked(lock, 3.0):
        R._optional(path)
        old, stamp = S._read_json(path)
        if args.action == "disable":
            require(isinstance(old, dict) and old.get("schema") == "learning-workspace-client/1"
                    and old.get("client") == args.client)
            S._write(path, dict(old, enabled=False), stamp)
            return dict(enabled=False, client=args.client)
        if not args.human_attribution or not args.interactive_executable:
            raise S.Refused("require --human-attribution and --interactive-executable PATH")
        spec, data = _approval(base, args.client, args.interactive_executable, args.secret_runner, args.learn_opening)
        if stamp is not None and not (isinstance(old, dict) and type(old.get("enabled")) is bool
                                      and C._pin(dict(old, enabled=True)) == C._pin(spec)):
            raise S.Refused("workspace client approval differs, left unchanged")
        if args.action == "enable" and old != spec:
            S._write(path, spec, stamp)
        commands = {kind: shlex.join([sys.executable, "-IB", str(HERE / "client_hook.py"), "--config", str(path),
                                      "--workspace-pin", C._pin(spec), "--event", kind,
                                      *(["--learn-opening"] if args.learn_opening else [])])
                    for kind in C._CLIENTS[args.client][1]}
        return dict(action=args.action, approval=spec, enrolled_only=data.get("enrolled_only", False),
                    commands=commands)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("plan", "enable", "disable"))
    parser.add_argument("--router-state", required=True)
    parser.add_argument("--client", choices=sorted(C._CLIENTS), required=True)
    parser.add_argument("--human-attribution", action="store_true")
    parser.add_argument("--interactive-executable")
    parser.add_argument("--secret-runner")
    parser.add_argument("--learn-opening", action="store_true")
    os.umask(0o077)
    try:
        print(json.dumps(setup(parser.parse_args())))
    except (S.Refused, U._Busy, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
