#!/usr/bin/env python3
"""One private Claude Code socket for a single explicitly approved WSL workspace.

With the opt-in ``aliases`` mode an alias resolves only through a private record that a local interactive launch
wrote from its own Git root (``register``). A record covers a direct workspace child or a Git root, at any depth
or the tree root itself, inside a tree the router already approved. Nothing is scanned and no path is taken from
the wire. Removing the record, the workspace approval or the tree, or replacing the directory, refuses."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import remote_engine as E  # noqa: E402
import universal_router as R  # noqa: E402

U = E._bridge()
_SCHEMA = "learning-remote-router/1"
_ALIAS = re.compile(r"local-[0-9a-f]{16}")
_RECORD = "learning-remote-alias/1"
_ARGS = ("router_state", "workspace", "user_scope", "account", "socket", "state_directory",
         "learning", "learn_opening")


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def plan(args: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the reviewed binding at admission and for every child worker."""
    base, workspace = R._canonical(args["router_state"]), R._canonical(args["workspace"])
    data, command, _ = R.workspace_binding(base)
    aliases = args.get("aliases", False)
    exits = args.get("command_exits") or ""
    R._require(isinstance(exits, str) and (not exits or (aliases and args["learning"] and E._TRANSPORT.fullmatch(exits)
                                                         and data.get("outcomes_enabled") is True)))
    R._require(type(aliases) is bool and data["workspace"] == str(workspace) and data["user_scope"] == args["user_scope"]
               and E._ACCOUNT.fullmatch(args["account"]) is not None
               and type(args["learning"]) is bool and type(args["learn_opening"]) is bool
               and (not args["learn_opening"] or (args["learning"] and data.get("learn_opening") is True)))
    sock = Path(args["socket"])
    R._require(str(sock) == args["socket"] and len(os.fsencode(sock)) < 108 and sock.name not in ("", ".", ".."))
    for path in (R._canonical(args["state_directory"]), R._canonical(str(sock.parent))):
        R._private(path, directory=True)
        for reserved in (workspace, base, Path(data["codex_home"])):
            R._require(not R.S._overlap(path, reserved))
    pin = _hash(json.dumps([data, command, R._identity(workspace), R._identity(base)], sort_keys=True))
    return dict(schema=_SCHEMA, enabled=True, workspace_pin=pin, **{k: args[k] for k in _ARGS},
                **({"aliases": True} if aliases else {}), **({"command_exits": exits} if exits else {}))


def load(path: Path) -> dict[str, Any]:
    R._require(R._canonical(str(path)) == path)
    R._private(path.parent, directory=True)
    R._private(path)
    raw = U._private_file(path, U._MAX_CONFIG)
    R._require(raw is not None)
    config = json.loads(raw)
    R._require(config.get("enabled") is True and plan(config) == config)
    info = path.stat()
    return dict(config=config, path=path, proof=U._digest(raw.decode(), str(info.st_ino), str(info.st_ctime_ns)),
                socket=Path(config["socket"]), binding=dict(client="claude-code", project="workspace"), children={})


def _alias(root: Path) -> str:
    return "local-" + _hash(str(root))[:16]


def _authorized(cfg: dict[str, Any], root: Path) -> dict | None:
    """Current approval of one exact root: a direct workspace child (None) or the scope of an approved tree.

    Codex's own selection decides, never the depth: with enrolled_only and a tree grant, only an existing direct
    enrollment stays direct; a new child of the workspace or a tree-enrolled root takes the tree binding."""
    base, workspace = Path(cfg["router_state"]), Path(cfg["workspace"])
    data = R.workspace_binding(base)[0]
    R._require(R._codex_root(base, data, str(root)) == root)
    project = R._child(base, root, data).project
    entry = R.S._registry(base / "engine")[0]["projects"][project] if R._enrolled(base, project) else None
    if entry is not None:
        tree = "tree" in entry
    else:
        tree = data.get("enrolled_only") is True and os.path.lexists(base / "tree.json")
    if not tree:
        R._require(root.parent == workspace and not root.name.startswith(".") and not root.is_symlink()
                   and R._project(workspace, str(root), base) == root)
        return None
    R._require(R.tree_root(base, str(root)) == root)
    return R._tree_scope(base, data, root)


def _record(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    return dict(schema=_RECORD, alias=_alias(root), root=str(root), identity=R._identity(root), uid=os.geteuid(),
                account=cfg["account"], user_scope=cfg["user_scope"], workspace_pin=cfg["workspace_pin"],
                tree=_authorized(cfg, root))


def _registered(parent: dict[str, Any], alias: str) -> tuple[Path, dict | None]:
    path = parent["path"].parent / "aliases" / (alias + ".json")
    R._private(path.parent, directory=True)
    R._private(path)
    record = R.S._read_json(path)[0]
    root = R._canonical(record["root"])
    R._require(record["alias"] == alias and record == _record(parent["config"], root))
    return root, record["tree"]


def register(config: Path, *, remove: bool = False) -> str:
    """Run by the local launcher from the trusted project root. Writes or removes one private record only."""
    parent = load(config)
    cfg = parent["config"]
    R._require(cfg.get("aliases") is True)
    root = R._canonical(os.getcwd())
    lock = Path(cfg["router_state"]) / "router.lock"
    R._private(lock)
    with U._locked(lock, 3.0):
        R._require(_fresh(parent))
        folder = parent["path"].parent / "aliases"
        path = folder / (_alias(root) + ".json")
        if remove:
            R._require(R._optional(folder, directory=True) and R._optional(path))
            path.unlink()
        else:
            record = _record(cfg, root)
            U._private_dir(folder)
            old, stamp = R.S._read_json(path) if R._optional(path) else (None, None)
            if old != record:
                R.S._write(path, record, stamp)
            R._require(_registered(parent, _alias(root)) == (root, record["tree"]))
    return _alias(root)


def _resolve(parent: dict[str, Any], alias: str) -> tuple[Path, dict | None]:
    # The alias contains no path components and is never used to construct a project path.
    cfg = parent["config"]
    if cfg.get("aliases") is True:
        return _registered(parent, alias)
    workspace, base = Path(cfg["workspace"]), Path(cfg["router_state"])
    matches = [p for p in workspace.iterdir() if "local-" + _hash(str(p))[:16] == alias]
    R._require(len(matches) == 1)
    root = matches[0]
    R._require(not root.name.startswith(".") and not root.is_symlink()
               and R._project(workspace, str(root), base) == root)
    return root, None


def _child_config(parent: dict[str, Any], root: Path, source: dict[str, Any], tree: dict | None = None
                  ) -> dict[str, Any]:
    cfg = parent["config"]
    child = dict(schema=E.SERVER_SCHEMA, enabled=True, socket=cfg["socket"], engine_root=str(source["engine_root"]),
                 client="claude-code", account=cfg["account"], project=source["project"],
                 router_pin=source["router_pin"], router_state=cfg["router_state"], source_root=str(root),
                 workspace_config=str(parent["path"]), workspace_proof=parent["proof"])
    R._require(tree is None or cfg.get("aliases") is True)  # Older workspace channels serve direct children only.
    if cfg["learning"]:
        child.update(learning=True, state_directory=cfg["state_directory"], learn_opening=cfg["learn_opening"])
        if cfg.get("aliases") is True:  # The router's own opt-ins, as for Codex. Older approvals stay unchanged.
            data = R.workspace_binding(Path(cfg["router_state"]))[0]
            child.update(trial_enabled=data.get("trial_enabled", False) is True,
                         outcomes_enabled=data.get("outcomes_enabled", False) is True)
            if child["outcomes_enabled"] and data.get("patch_excerpts", False) is True:
                child["patch_excerpts"] = True
            if child["outcomes_enabled"] and cfg.get("command_exits"):
                child["command_exits"] = cfg["command_exits"]  # The one transport whose typed exits it may grant.
    return child


def validate_child(child: dict[str, Any], source: dict[str, Any], *, tree: bool = False) -> None:
    """Rechecked by remote_engine during serve and detached drain, including after parent or alias revocation."""
    parent = load(Path(child["workspace_config"]))
    root = Path(child["source_root"])
    resolved, scope = _resolve(parent, _alias(root))
    R._require(resolved == root and (scope is not None) is tree
               and child == _child_config(parent, root, source, scope))


def _fresh(parent: dict[str, Any]) -> bool:
    return load(parent["path"])["proof"] == parent["proof"]


def _project_server(parent: dict[str, Any], root: Path, source: dict[str, Any], tree: dict | None
                    ) -> dict[str, Any]:
    child = _child_config(parent, root, source, tree)
    name = _hash(json.dumps(child, sort_keys=True))
    folder = U._private_dir(Path(parent["config"]["state_directory"]) / "bindings")
    path = folder / (name + ".json")
    if not R._optional(path):
        R.S._write(path, child, None)
    R._require(R.S._read_json(path)[0] == child)
    server = E.load_server(str(path))
    R._require(server is not None)
    cache = parent["children"]
    old = cache.pop(child["project"], None)
    if old and old["proof"] == server["proof"]:
        server = old
    if len(cache) >= 128:
        cache.pop(next(iter(cache)))
    cache[child["project"]] = server
    return server


def handle(parent: dict[str, Any], request: Any) -> tuple[bool, Any]:
    try:
        cfg = parent["config"]
        R._require(isinstance(request, dict) and (request.get("op") in E._FIELDS or request.get("op") == "eligible"))
        op = request["op"]
        fields = E._BASE if op == "eligible" else E._FIELDS[op]
        R._require(fields <= set(request) <= fields | E._EXTRA.get(op, set())
                   and type(request["v"]) is int and request["v"] == E.PROTOCOL
                   and request["account"] == cfg["account"] and request["client"] == "claude-code"
                   and _ALIAS.fullmatch(request["project"]) is not None)
        if op not in ("enabled", "eligible"):
            session = request["session_id"]
            R._require(U._ID.fullmatch(session) is not None and session.startswith("cc:") and len(session) > 3)
        if op == "before":
            R._require(E._before({"bridge": None}, session, request, validate_only=True)[0])
        R._require(_fresh(parent))
        base = Path(cfg["router_state"])
        root, scope = _resolve(parent, request["project"])
        tree = scope is not None
        project = "auto-" + _hash(str(root))
        if op in ("enabled", "eligible"):
            # Probe contains only an opaque alias. Never create state, take an enrollment action,
            # issue a token or run a model. A later before must still revalidate everything.
            identity = R._identity(root)
            if R._enrolled(base, project):
                R.client_source(base, root, str(root), tree=tree)
            else:
                if op == "enabled" or not cfg["learning"]:
                    return True, False
                data, _, _ = R._binding(base, root, str(root), tree=tree)
                if data.get("enrolled_only") and not tree:  # Never a fallback to all-interactive sessions.
                    return True, False
                R._enroll(R._child(base, root, data), Path(data["codex_home"]), cfg["user_scope"], True,
                          identity, verify_only=True, infer_personal=data.get("infer_personal") is True, tree=scope)
            return True, _fresh(parent) and identity == R._identity(root)
        if op != "before":
            # Follow-ups require a live token on the same cached server. Never create state for them.
            server = parent["children"].get(project)
            R._require(server is not None and cfg["learning"] and E._live(server))
        else:
            identity = R._identity(root)
            lock = base / "router.lock"
            R._private(lock)
            with U._locked(lock, 3.0):
                R._require(_fresh(parent) and identity == R._identity(root)
                           and _resolve(parent, request["project"]) == (root, scope))
                data, _, _ = R._binding(base, root, str(root), tree=tree)
                if not R._enrolled(base, project):
                    task = request["task"]
                    # Like Codex: the first attributed treatment prompt that reaches the router enrolls, whatever its
                    # turn number (after a refused, masked or empty earlier turn, or in a resumed session). An approved
                    # tree enrolls even when enrolled_only. Before enrollment no token exists, so none may be presented.
                    R._require(cfg["learning"] and (tree or not data.get("enrolled_only")) and request["learn"] is True
                               and "prior_token" not in request and task == U.safe(task, U._MAX_TASK)
                               and not any(m in task for m in ("***", U._MASKED, U._WITHHELD, "[truncated]")))
                    R._enroll(R._child(base, root, data), Path(data["codex_home"]), cfg["user_scope"], True,
                              identity, infer_personal=data.get("infer_personal") is True, tree=scope)
                    if request["turn_id"] != "t1":  # Enrollment never makes a later turn the session's opening.
                        request = {k: v for k, v in request.items() if k != "learn_opening"} | {"opening": False}
                source = R.client_source(base, root, str(root), tree=tree)
                server = _project_server(parent, root, source, scope)
        return E.handle(server, dict(request, project=project))
    except Exception:  # noqa: BLE001 - private paths, configuration and request data never go on the wire
        return False, "binding"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("plan")
    for key in _ARGS[:-2]:
        create.add_argument("--" + key.replace("_", "-"), required=True)
    create.add_argument("--learning", action="store_true")
    create.add_argument("--learn-opening", action="store_true")
    create.add_argument("--aliases", action="store_true", help="resolve only locally registered launch aliases")
    create.add_argument("--command-exits", default="", help="grant typed exits of this client transport mcp__<server>__<tool>")
    for name in ("serve", "register", "unregister"):
        commands.add_parser(name).add_argument("--config", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == "plan":
            print(json.dumps(plan(vars(args)), indent=2))
        elif args.action in ("register", "unregister"):
            print(register(Path(args.config), remove=args.action == "unregister"))
        else:
            E.serve(load(Path(args.config)), dispatch=handle)
    except KeyboardInterrupt:
        pass
    except Exception:  # noqa: BLE001
        parser.error("invalid workspace approval or server unavailable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
