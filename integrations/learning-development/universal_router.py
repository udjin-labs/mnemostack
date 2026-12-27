#!/usr/bin/env python3
"""Route interactive Codex events from an opted-in workspace to private per-project bridges."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shlex
import signal
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import setup_universal as S  # noqa: E402
import universal_hook as U  # noqa: E402

_FIELDS = {"version", "enabled", "workspace", "codex_home", "engine_root", "user_scope"}


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("router admission refused")


def _canonical(value: str) -> Path:
    path = Path(value)
    _require(path.is_absolute() and str(path.resolve(strict=True)) == value and not any(ord(c) < 32 for c in value))
    return path


def _private(path: Path, *, directory: bool = False) -> None:
    info = path.lstat()
    _require(info.st_uid == os.geteuid() and not info.st_mode & 0o077)
    _require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1)


def _optional(path: Path, *, directory: bool = False) -> bool:
    try:
        _private(path, directory=directory)
    except FileNotFoundError:
        return False
    return True


def _same_dir(a: Path, b: Path) -> bool:
    """Both are real directories (never through a final symlink) with the same device and inode."""
    try:
        x, y = a.lstat(), b.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(x.st_mode) and stat.S_ISDIR(y.st_mode) and (x.st_dev, x.st_ino) == (y.st_dev, y.st_ino)


def _child_name(workspace: Path, name: str, base: Path | None) -> str:
    """The one spelling of an immediate child: a registered spelling of the same directory, else its own entry.

    Only names that differ by case and are verified on disk as the same directory are aliases; case-distinct
    directories (Linux) stay distinct. Symlinks never count. Ambiguity fails closed. At most one listing."""
    target = workspace / name
    if base is not None and _optional(base / "engine", directory=True) and _optional(base / "engine" / S.ENROLLMENTS):
        registry, _ = S._registry(base / "engine")
        roots = {Path(entry["project_root"]) for entry in (registry or {}).get("projects", {}).values()}
        known = [r.name for r in roots if r.parent == workspace and r.name.casefold() == name.casefold()
                 and _same_dir(r, target)]
        _require(len(known) <= 1)  # The same directory enrolled under two spellings: ambiguous.
        if known:
            return known[0]
    matches = [e for e in os.listdir(workspace) if e.casefold() == name.casefold() and _same_dir(workspace / e, target)]
    _require(len(matches) == 1)
    return matches[0]


def _project(workspace: Path, cwd: str, base: Path | None = None) -> Path:
    path = _canonical(cwd)
    if not path.is_relative_to(workspace):
        # A case-only spelling of the approved workspace, verified as the same directory, maps to the approval.
        n = len(workspace.parts)
        prefix = Path(*path.parts[:n])
        _require(len(path.parts) >= n and str(prefix).casefold() == str(workspace).casefold()
                 and _same_dir(prefix, workspace))
        path = workspace.joinpath(*path.parts[n:])
    relative = path.relative_to(workspace)
    _require(path.is_dir() and bool(relative.parts) and not relative.parts[0].startswith(".")
             and not {".git", ".codex"}.intersection(part.casefold() for part in relative.parts))
    root = workspace / _child_name(workspace, relative.parts[0], base)
    path = root.joinpath(*relative.parts[1:])
    # Never consult project commands or follow a gitdir pointer. A nested checkout cannot share a binding.
    for parent in (path, *path.parents):
        if parent == root:
            if os.path.lexists(root / ".git"):
                _require(stat.S_ISDIR((root / ".git").lstat().st_mode))
        else:
            _require(not os.path.lexists(parent / ".git"))
        if parent.is_relative_to(workspace):
            _require(not os.path.lexists(parent / ".codex" / "hooks.json"))
    return root


def _standalone(root: Path) -> bool:
    """A separate checkout: its own ``.git`` directory owned by this user, never a gitdir pointer or a link."""
    try:
        info = (root / ".git").lstat()
    except OSError:
        return False
    # Mode bits are not checked: DrvFs reports 0777 for every Windows directory.
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()


def _separate(a: Path, b: Path) -> bool:
    """Two roots may nest only when the inner one is a standalone checkout. Each keeps its own events."""
    fa, fb = Path(str(a).casefold()), Path(str(b).casefold())
    inner = a if fb in fa.parents else b if fa in fb.parents else None
    return inner is not None and _standalone(inner)


def _identity(root: Path) -> list[int]:
    info = root.lstat()
    _require(stat.S_ISDIR(info.st_mode) and bool(info.st_ino))
    return [info.st_dev, info.st_ino]


def _enroll(config: U._Config, home: Path, owner: str, opening: bool, identity: list[int], *,
            verify_only: bool = False, disabled: bool = False, infer_personal: bool = False,
            tree: dict | None = None) -> None:
    from mnemostack.learning import _universal as engine
    from mnemostack.learning.universal import enable_project

    state, root, project = config.path.parent, config.engine_root, config.project
    mine: dict = {"state": str(state), "project_root": str(config.root), "codex_home": str(home)}
    if tree is not None:
        mine["tree"] = tree
    bridge = {
        "schema": U.SCHEMA, "enabled": True, "client": "codex", "project": project,
        "project_root": str(config.root), "engine_root": str(root), "state_directory": str(state / "bridge"),
        "codex_home": str(home), "human_attribution": True, "interactive_cli_only": True}
    if config.learn_opening:
        bridge["learn_opening"] = True
    if config.outcomes:
        bridge["outcomes_enabled"] = True
    if config.patch_excerpts:
        _require(config.outcomes)
        bridge["patch_excerpts"] = True
    if config.trial_enabled:
        bridge["trial_enabled"] = True
    if not opening:
        _private(state, directory=True)
    if verify_only:
        _private(state.parent, directory=True)
        _private(root, directory=True)
    else:
        S._private_dir(state.parent)
        S._private_dir(root)
    _optional(root / S.ENROLLMENTS)
    registry, stamp = S._registry(root)
    if registry is None:
        _require(opening and not any(root.iterdir()))
        registry = dict(schema=S.ENROLL_SCHEMA, user_scope=owner, projects={})
    _require(registry["user_scope"] == owner)
    enrolled = registry["projects"]
    for key, entry in enrolled.items():
        if key != project:
            _require(isinstance(entry, dict) and (not S._overlap(config.root, Path(entry["project_root"]))
                                                  or _separate(config.root, Path(entry["project_root"])))
                     and Path(entry["state"]) != state)
    project_dir = engine._project_dir(root, project)
    if config.outcomes:
        outcomes = root / "universal_outcomes" / project_dir.name
        _optional(outcomes.parent, directory=True)
        if _optional(outcomes, directory=True):
            _require(project in enrolled)
            for entry_path in outcomes.iterdir():
                _optional(entry_path)
        _optional(config.state / "outcome_operations.json")
    personal = engine._personal_dir(root, owner)
    for folder in (personal.parent, personal, project_dir, state, state / "bridge", config.state,
                   config.state / "sessions", config.state / "jobs"):
        _optional(folder, directory=True)
    for folder in (personal, project_dir):
        for name in (".lock", "events.jsonl", "config.json", "usage.jsonl", "refusals.jsonl"):
            _optional(folder / name)
    for name in ("engine.lock", "prompts.jsonl", "outcomes.jsonl"):
        _optional(config.state / name)
    if project in enrolled:
        # Missing or disabled components are never repaired or re-enabled on a prompt.
        _require(enrolled[project] == mine)
        _private(state / "identity.json")
        saved, _ = S._read_json(state / "identity.json")
        _require(saved == identity)
        _private(config.path)
        stored, _ = S._read_json(config.path)
        _require(stored == bridge and stored.get("learn_opening", False) is config.learn_opening
                 and stored.get("patch_excerpts", False) is config.patch_excerpts)
        if disabled:
            _require(verify_only and not opening)
            current, _ = S._read_json(project_dir / "config.json")
            _require(isinstance(current, dict) and current.get("project") == project and current.get("enabled") is False)
        else:
            current = engine._config(root, project)
        _require(current is not None and current.get("user_scope") == owner
                 and current.get("trials", False) is config.trial_enabled
                 and (current.get("infer_personal") is True) is infer_personal)  # No drift either way.
        return
    _require(opening and not os.path.lexists(state) and not os.path.lexists(project_dir))
    if verify_only:
        return  # Read-only preflight for a fresh child, after checking all enrollment collisions.
    S._private_dir(state)
    S._private_dir(state / "bridge")
    S._write(state / "identity.json", identity, None)
    enrolled[project] = mine
    S._write(root / S.ENROLLMENTS, registry, stamp)
    enable_project(root, project, model="gpt-6.1-terra", user_scope=owner, trials=config.trial_enabled,
                   infer_personal=infer_personal)
    S._write(config.path, bridge, None)


def workspace_binding(base: Path) -> tuple[dict, str, str]:
    """Reconstruct the live workspace approval without requiring a first project."""
    import setup_router as setup

    _require(_canonical(str(base)) == base)
    _private(base, directory=True)
    _private(base / "router.json")
    _private(base / "router-setup.json")
    data, _ = S._read_json(base / "router.json")
    record, _ = S._read_json(base / "router-setup.json")
    _require(isinstance(data, dict) and isinstance(record, dict) and record.get("schema") == setup.OWNER
             and record.get("binding") == data and data.get("enabled") is True and type(data["version"]) is int)
    argv = shlex.split(record["command"])
    runner = argv[argv.index("--runner") + 1]
    # Reconstruct the exact recorded command. Setup already handled default-profile consent at installation.
    default = record.get("default_profile") is True
    binding, command, _ = setup.binding(argparse.Namespace(
        workspace=data["workspace"], codex_home=data["codex_home"], runner=runner, user_scope=data["user_scope"],
        outcomes=data.get("outcomes_enabled", False), trials=data.get("trial_enabled", False),
        patch_excerpts=data.get("patch_excerpts", False), enrolled_only=data.get("enrolled_only", False),
        infer_personal=data.get("infer_personal", False), learn_opening=data.get("learn_opening", False),
        allow_default_profile=default, acknowledge_cli_origin_not_human=default), base)
    _require(binding == data and command == record["command"]
             and all(data.get(k, False) is binding.get(k, False) for k in
                     ("patch_excerpts", "outcomes_enabled", "trial_enabled", "learn_opening")))
    return binding, command, runner


def tree_scope(base: Path, tree: Path) -> dict:
    """Bind a single parent without walking its descendants or changing workspace policy."""
    import setup_router as setup

    data, _, runner = workspace_binding(base)
    _require(data.get("enrolled_only") is True and _canonical(str(tree)) == tree
             and tree != tree.parent and not tree.name.startswith("."))
    for protected in (base, Path(data["codex_home"]), setup.HERE.parents[1], Path(runner)):
        _require(not S._overlap(Path(str(tree).casefold()), Path(str(protected).casefold()))
                 and not _same_dir(tree, protected))
    _require(not any(os.path.lexists(d / ".git") for d in tree.parents))
    scope = dict(root=str(tree), identity=_identity(tree))
    # Pin the distinction. Losing a checkout must never expand its approval to future descendants.
    if os.path.lexists(tree / ".git"):
        _require(not Path(data["workspace"]).is_relative_to(tree))
        scope["repository"] = _identity(tree / ".git")
    return scope


def _tree_scope(base: Path, data: dict, root: Path) -> dict:
    import setup_router as setup

    record = setup.tree_receipt(base, data)
    matches = [s for s in (record or {}).get("trees", []) if U._inside(str(root), Path(s["root"]))]
    _require(len(matches) == 1)
    scope = matches[0]
    _require(scope == tree_scope(base, Path(scope["root"])))
    return scope


def tree_root(base: Path, cwd: str) -> Path:
    """Prove exactly one standalone Git root on the current path inside the authorized tree."""
    data = workspace_binding(base)[0]
    scope = _tree_scope(base, data, Path(cwd))
    tree = Path(scope["root"])
    given = _canonical(cwd)
    relative = U._under(str(given), tree)
    _require(relative is not None)
    path = tree / relative
    _require(_same_dir(path, given) and path.is_relative_to(tree)
             and not any(part.startswith(".") for part in path.relative_to(tree).parts))
    roots = []
    for d in (path, *path.parents):
        if not d.is_relative_to(tree):
            break
        _require(not os.path.lexists(d / ".codex" / "hooks.json"))
        if os.path.lexists(d / ".git"):
            roots.append(d)
    # The nearest checkout owns the path. An outer one stays its own project; a nested one must be standalone.
    _require(bool(roots) and stat.S_ISDIR((roots[0] / ".git").lstat().st_mode)
             and (len(roots) == 1 or _standalone(roots[0])))
    root = roots[0]
    _require(not Path(data["workspace"]).is_relative_to(root))
    engine = base / "engine"
    _private(engine, directory=True)
    _optional(engine / S.ENROLLMENTS)
    registry, _ = S._registry(engine)
    _require(registry is None or registry["user_scope"] == data["user_scope"])
    entries = (registry or {}).get("projects", {}).values()
    # DrvFs may preserve the lowercased turn cwd even when the session header used mixed case.
    # Keep an existing binding (including disabled ones) or derive one stable spelling from disk.
    known = [Path(e["project_root"]) for e in entries
             if e["project_root"].casefold() == str(root).casefold() and _same_dir(Path(e["project_root"]), root)]
    _require(len(known) <= 1)
    if known:
        root = known[0]
        _require(_canonical(str(root)).is_relative_to(tree))
    else:
        actual = tree
        for part in root.relative_to(tree).parts:
            actual /= _child_name(actual, part, None)
        _require(_same_dir(actual, root))
        root = actual
    for entry in entries:
        other = Path(entry["project_root"])
        if other == root:
            _require(entry.get("tree") == scope)
        else:
            _require((not S._overlap(Path(str(root).casefold()), Path(str(other).casefold()))
                      or _separate(root, other)) and not _same_dir(root, other))
    return root


def _codex_root(base: Path, data: dict, cwd: str) -> Path:
    workspace = Path(data["workspace"])
    if data.get("enrolled_only") is not True or not os.path.lexists(base / "tree.json"):
        return _project(workspace, cwd, base)
    # Existing direct children retain their original approval, including disabled bindings.
    if Path(cwd.casefold()).is_relative_to(Path(str(workspace).casefold())):
        _private(base / "engine", directory=True)
        _optional(base / "engine" / S.ENROLLMENTS)
        registry, _ = S._registry(base / "engine")
        for entry in (registry or {}).get("projects", {}).values():
            root = Path(entry["project_root"])
            if ("tree" not in entry and root.parent == workspace
                    and Path(cwd.casefold()).is_relative_to(Path(str(root).casefold()))):
                try:
                    return _project(workspace, cwd, base)
                except ValueError:
                    if U._owned(cwd, root) is not None:
                        raise
                break  # A checkout nested in a direct child routes through its tree, never to the child.
    return tree_root(base, cwd)


def _binding(base: Path, root: Path, cwd: str, *, tree: bool = False) -> tuple[dict, str, str]:
    binding = workspace_binding(base)
    selected = tree_root(base, cwd) if tree else _project(Path(binding[0]["workspace"]), cwd, base)
    _require(selected == root)
    return binding


def chosen_root(base: Path, cwd: str) -> Path:
    """The single project root for an explicit ``--project-root``: an immediate child only, never a descendant.

    ``cwd`` must be the same directory at the same depth as the chosen root; only its letter case may differ."""
    _private(base / "router.json")
    data, _ = S._read_json(base / "router.json")
    _require(isinstance(data, dict) and isinstance(data.get("workspace"), str))
    given = _canonical(cwd)
    root = _project(_canonical(data["workspace"]), cwd, base)
    _require(len(given.parts) == len(root.parts) and _same_dir(given, root))
    return root


def _child(base: Path, root: Path, data: dict) -> U._Config:
    project = "auto-" + hashlib.sha256(str(root).encode()).hexdigest()
    state = base / "projects" / project
    return U._Config(state / "bridge.json", root, project, base / "engine",
                     state / "bridge" / U._digest("project", str(root)), 0.0, Path(data["codex_home"]) / "sessions",
                     frozenset(), data.get("patch_excerpts", False), outcomes=data.get("outcomes_enabled", False),
                     learn_opening=data.get("learn_opening", False),
                     trial_enabled=data.get("trial_enabled", False), human_attribution=True, interactive_cli_only=True)


def client_source(base: Path, root: Path, cwd: str, *, tree: bool = False) -> dict:
    """Read-only proof of an existing project, with the same checks at plan and event time."""
    from mnemostack.learning import _universal as engine

    data, command, runner = _binding(base, root, cwd, tree=tree)
    identity = _identity(root)
    child = _child(base, root, data)
    project, state = child.project, child.path.parent
    for folder in (state.parent, state, state / "bridge"):
        _private(folder, directory=True)
    _private(state / "bridge.json")
    config = U._load(str(state / "bridge.json"), make_state=False)
    _require(config is not None and config.root == root and config.project == project
             and config.engine_root == base / "engine" and config.human_attribution and config.interactive_cli_only
             and config.outcomes is data.get("outcomes_enabled", False)
             and config.trial_enabled is data.get("trial_enabled", False)
             and config.learn_opening is data.get("learn_opening", False)
             and config.patch_excerpts is data.get("patch_excerpts", False))
    _enroll(config, Path(data["codex_home"]), data["user_scope"], False, identity, verify_only=True,
            tree=_tree_scope(base, data, root) if tree else None, infer_personal=data.get("infer_personal", False) is True)
    current = engine._config(config.engine_root, project)
    _require(current is not None and engine._personal(config.engine_root, project, current)[0] is not None)
    pin = hashlib.sha256(json.dumps([data, command, identity], sort_keys=True).encode()).hexdigest()
    return dict(project=project, engine_root=config.engine_root, bridge_state=state / "bridge",
                control_share=0.0, model=current["model"], python=sys.executable, runner=runner, router_pin=pin)


def _enrolled(base: Path, project: str) -> bool:
    """Read-only: the engine registry already lists this child. Creates nothing."""
    root = base / "engine"
    if not _optional(root, directory=True) or not _optional(root / S.ENROLLMENTS):
        return False
    registry, _ = S._registry(root)
    return isinstance(registry, dict) and project in registry.get("projects", {})


def interactive_version(base: Path, data: dict) -> int:
    """Keep prompt-only consent distinct from opt-in to the ordinary filtered outcome pipeline."""
    marker = base / "all-interactive.json"
    if not _optional(marker) or data.get("learn_opening") is not True or data.get("enrolled_only") is not True:
        return 0
    scope, _ = S._read_json(marker)
    if not isinstance(scope, dict) or scope.get("enabled") is not True:
        return 0
    for version in (1, 2):
        if scope == dict(schema=f"all-interactive/{version}", enabled=True, user_scope=data["user_scope"],
                         codex_home=data["codex_home"]):
            if version == 2 and not all(data.get(k) is True for k in ("outcomes_enabled", "trial_enabled", "infer_personal")):
                return 0
            return version
    return 0


def all_interactive(base: Path, data: dict) -> bool:
    return bool(interactive_version(base, data))


def _session_binding(base: Path, data: dict, root: Path, sid: str) -> tuple[U._Config, dict]:
    _require(isinstance(sid, str) and bool(U._ID.fullmatch(sid)))
    full = interactive_version(base, data) == 2
    key, project = U._interactive_keys(root, sid, full)
    state = base / "interactive" / key
    config = U._Config(state / "bridge.json", root, project, base / "engine",
                       state / "bridge" / U._digest("project", str(root)), 0.0,
                       Path(data["codex_home"]) / "sessions", frozenset(), False,
                       human_attribution=True, interactive_cli_only=True, learn_opening=True, session_only=True,
                       outcomes=full, trial_enabled=full)
    bridge = dict(schema=U.SCHEMA, enabled=True, client="codex", project=project, project_root=str(root),
                  engine_root=str(config.engine_root), state_directory=str(state / "bridge"),
                  codex_home=data["codex_home"], human_attribution=True, interactive_cli_only=True,
                  learn_opening=True, session_only=True)
    if full:
        bridge.update(outcomes_enabled=True, trial_enabled=True)
    return config, bridge


def _unregistered(base: Path, data: dict, root: Path) -> None:
    # A disabled, moved or malformed project is never silently opted back in as a session.
    _private(base / "engine", directory=True)
    _private(base / "engine" / S.ENROLLMENTS)
    registry, _ = S._registry(base / "engine")
    _require(registry is not None and registry["user_scope"] == data["user_scope"])
    for entry in registry["projects"].values():
        _require(not U._inside(str(root), Path(entry["project_root"])))


def validate_interactive_bridge(base: Path, requested: Path, runner: str) -> None:
    """Runner-side proof for an already created session. Never creates or re-enables a bridge."""
    from mnemostack.learning import _universal as engine

    data, _, bound = workspace_binding(base)
    _require(bound == runner and all_interactive(base, data))
    state = requested.parent
    _require(state.parent == base / "interactive" and requested.name == "bridge.json")
    for folder in (state.parent, state, state / "bridge"):
        _private(folder, directory=True)
    _private(requested)
    _private(state / "identity.json")
    binding, _ = S._read_json(state / "identity.json")
    stored, _ = S._read_json(requested)
    root = _canonical(stored["project_root"])
    _unregistered(base, data, root)
    config, bridge = _session_binding(base, data, root, binding["session_id"])
    _require(config.path == requested and binding["identity"] == _identity(root)
             and stored == bridge and U._load(str(requested), make_state=False) == config)
    directory = engine._project_dir(config.engine_root, config.project)
    _private(directory, directory=True)
    _private(directory / "config.json")
    settings = engine._config(config.engine_root, config.project)
    _require(settings is not None and settings.get("user_scope") == data["user_scope"]
             and settings.get("trials", False) is config.trial_enabled
             and settings.get("infer_personal", False) is config.outcomes
             and engine._personal(config.engine_root, config.project, settings)[0] is not None)


def _interactive_route(base: Path, data: dict, runner: Path, event: dict, raw: bytes) -> int | None:
    """No repository enrollment. Full bridges share local learning only within one directory identity."""
    from mnemostack.learning import _universal as engine
    from mnemostack.learning.universal import enable_project

    if not all_interactive(base, data):
        return None
    root = _canonical(event["cwd"])
    sid = event["session_id"]
    config, bridge = _session_binding(base, data, root, sid)
    identity = _identity(root)
    _require(U._admit(config, raw) is not None)
    if event["hook_event_name"] == "Stop":
        _require(isinstance(event.get("last_assistant_message", ""), str))
    opening = event["hook_event_name"] == "UserPromptSubmit"
    if opening:
        _require(isinstance(event.get("prompt"), str) and bool(event["prompt"].strip()))
    state = config.path.parent
    lock = base / "router.lock"
    _optional(lock)
    with U._locked(lock, 3.0):
        approved, _, bound = workspace_binding(base)
        _require(approved == data and bound == str(runner)
                 and interactive_version(base, data) == (2 if config.outcomes else 1)
                 and _identity(root) == identity)
        _unregistered(base, data, root)
        if not _optional(state.parent, directory=True):
            _require(opening)
            S._private_dir(state.parent)
        if not _optional(state, directory=True):
            directory = engine._project_dir(config.engine_root, config.project)
            _require(opening)
            if not _optional(directory, directory=True):
                enable_project(config.engine_root, config.project, model="gpt-6.1-terra",
                               user_scope=data["user_scope"], trials=config.trial_enabled,
                               infer_personal=config.outcomes)
            else:
                # Never re-enable disabled scopes or treat two sessions as distinct votes for promotion.
                _private(directory / "config.json")
                settings = engine._config(config.engine_root, config.project)
                _require(config.outcomes and settings is not None and settings.get("user_scope") == data["user_scope"]
                         and settings.get("trials") is True and settings.get("infer_personal") is True)
            S._private_dir(state)
            S._private_dir(state / "bridge")
            S._write(state / "identity.json", dict(identity=identity, session_id=sid), None)
            S._write(config.path, bridge, None)
        validate_interactive_bridge(base, config.path, str(runner))
    return U._gate(str(config.path), str(root), str(runner), raw, learn_opening=True)


def _route(config_path: str, workspace_path: str, runner_path: str, raw: bytes, *,
           patch_excerpts: bool = False, enrolled_only: bool = False, infer_personal: bool = False,
           learn_opening: bool = False) -> int | None:
    from mnemostack.learning._codex_edit import _MAX_HEAD, _event, _locate

    path, workspace, runner = map(_canonical, (config_path, workspace_path, runner_path))
    base = path.parent
    _private(base, directory=True)
    _private(path)
    _require(path.name == "router.json" and workspace != workspace.parent and not S._overlap(base, workspace))
    info = runner.stat()
    _require(stat.S_ISREG(info.st_mode) and info.st_uid in (0, os.geteuid()) and not info.st_mode & 0o022
             and os.access(runner, os.X_OK) and not runner.is_relative_to(workspace))
    settings = U._private_file(path, U._MAX_CONFIG)
    _require(settings is not None and len(raw) <= U._MAX_EVENT)
    data = json.loads(settings or b"")
    _require(isinstance(data, dict)
             and _FIELDS <= set(data) <= _FIELDS | {"outcomes_enabled", "trial_enabled", "patch_excerpts", "enrolled_only",
                                                  "infer_personal", "learn_opening"}
             and type(data["version"]) is int
             and data["version"] == 1 and data["enabled"] is True and data["workspace"] == str(workspace)
             and data["engine_root"] == str(base / "engine") and bool(U._ID.fullmatch(data["user_scope"])))
    outcomes, trials = data.get("outcomes_enabled", False), data.get("trial_enabled", False)
    _require(type(outcomes) is bool and type(trials) is bool and (not trials or outcomes))
    _require(data.get("patch_excerpts", False) is patch_excerpts and (not patch_excerpts or outcomes))
    _require(data.get("enrolled_only", False) is enrolled_only)
    _require(data.get("infer_personal", False) is infer_personal)
    _require(data.get("learn_opening", False) is learn_opening)
    home = _canonical(data["codex_home"])
    _require(home.is_dir() and home.stat().st_uid == os.geteuid() and not home.stat().st_mode & 0o022
             and not S._overlap(home, workspace) and not S._overlap(home, base))
    event = json.loads(raw.decode("utf-8"))
    try:
        root = _codex_root(base, data, event["cwd"])
    except ValueError:
        return _interactive_route(base, data, runner, event, raw)
    if not Path(event["cwd"]).is_relative_to(root):
        relative = U._under(event["cwd"], root)
        _require(relative is not None and _same_dir(root / relative, Path(event["cwd"])))
        event["cwd"] = str(root / relative)
        raw = json.dumps(event, ensure_ascii=False, separators=(",", ":")).encode()
    identity = _identity(root)
    config = _child(base, root, data)
    opening = event["hook_event_name"] == "UserPromptSubmit"
    scope = None
    if enrolled_only:
        _private(base / "engine", directory=True)
        _optional(base / "engine" / S.ENROLLMENTS)
        registry, _ = S._registry(base / "engine")
        entry = (registry or {}).get("projects", {}).get(config.project)
        if entry is None and not os.path.lexists(base / "tree.json"):
            return _interactive_route(base, data, runner, event, raw)
        if entry is None or "tree" in entry:
            _require(entry is not None or opening)
            _require(tree_root(base, event["cwd"]) == root)
            scope = _tree_scope(base, data, root)
            if entry is not None:
                client_source(base, root, event["cwd"], tree=True)
    _require(U._admit(config, raw) is not None)
    if opening:
        _require(isinstance(event.get("prompt"), str) and bool(event["prompt"].strip()))
    if event["hook_event_name"] == "Stop":
        _require(isinstance(event.get("last_assistant_message", ""), str))
    # Admission proves the CLI origin and containment. Also reject a nested repository at session start.
    transcript = _locate(config.sessions, event["session_id"], event.get("transcript_path"))
    if transcript is None:
        return None
    with os.fdopen(os.open(transcript, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
        meta = _event(source.readline(_MAX_HEAD + 1))
    _require(meta is not None and _codex_root(base, data, meta[1]["cwd"]) == root)
    session = U._digest(config.project, event["session_id"])
    for suffix in (".lock", ".json"):
        _optional(config.state / "sessions" / (session + suffix))
    lock = base / "router.lock"
    _optional(lock)
    with U._locked(lock, 3.0):
        _require(U._private_file(path, U._MAX_CONFIG) == settings)
        if outcomes or learn_opening:
            manifest = base / "router-setup.json"
            _private(manifest)
            record, _ = S._read_json(manifest)
            _require(isinstance(record, dict) and record.get("schema") == "learning-router-setup/1"
                     and record.get("binding") == data
                     and record["binding"].get("learn_opening", False) is learn_opening
                     and ("--learn-opening" in shlex.split(record["command"])) is learn_opening
                     and record["binding"].get("patch_excerpts", False) is patch_excerpts
                     and (not patch_excerpts or record["command"].endswith(" --patch-excerpts")))
        _require(_identity(root) == identity)
        if scope is not None:
            _require(_tree_scope(base, data, root) == scope and tree_root(base, event["cwd"]) == root)
        # Only a proven CLI prompt may create a binding. Existing records are always verified.
        _enroll(config, home, data["user_scope"], opening and (not enrolled_only or scope is not None), identity,
                infer_personal=infer_personal, tree=scope)
    _require(_identity(root) == identity)
    return U._gate(str(config.path), str(root), str(runner), raw, learn_opening=learn_opening)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--patch-excerpts", action="store_true")
    parser.add_argument("--enrolled-only", action="store_true")
    parser.add_argument("--learn-opening", action="store_true")
    parser.add_argument("--infer-personal", action="store_true")
    for key in ("config", "workspace", "runner"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGALRM, U._expired)
    signal.alarm(U._HOOK_SECONDS)
    with contextlib.suppress(Exception, U._Deadline):
        status = _route(args.config, args.workspace, args.runner, sys.stdin.buffer.read(U._MAX_EVENT + 1),
                        patch_excerpts=args.patch_excerpts, enrolled_only=args.enrolled_only,
                        infer_personal=args.infer_personal, learn_opening=args.learn_opening)
        if status is not None:
            return status
    signal.alarm(0)
    print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
