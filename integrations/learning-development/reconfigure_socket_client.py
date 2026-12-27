#!/usr/bin/env python3
"""Switch learning options of one existing socket client and pin its two hooks to reviewed adapter modules (owner opt-in).

Usage:
  reconfigure_socket_client.py [preview|apply] --client {claude-code,antigravity} --config /ABS/client.json
      [--learn-opening {on,off}] [--outcomes {on,off}] [--trials {on,off}] --bundle /ABS/BUNDLE --bundle-sha256 HEX
      [--home /ABS/ISOLATED_HOME] [--approve DIGEST]
  reconfigure_socket_client.py restore --backup /ABS/BACKUP_DIR [--allow-reactivation] [--approve DIGEST]

Offline, stdlib only, no package: copy this one file to the host. ``preview`` (default) and ``restore`` without
``--approve`` only read and print one JSON plan with its digest. With ``--approve`` of that same digest the plan is
applied: only the named options (``learn_opening``, ``outcomes_enabled``, ``trial_enabled``; an omitted option keeps
its value) change in the private client config, and ``--learn-opening`` plus the client_hook.py path in exactly the two
native hook commands of that config follow; nothing else. The reviewed modules are copied into a
fresh read-only sibling of the old private bin directory, which stays intact for rollback. Backups are written before
any change; any error rolls back. See RECONFIGURE_SOCKET_CLIENT.md. Exit 0 done, 2 refused, 1 failed (rolled back).
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "reconfigure-socket-client/1"
PYTHON = "/usr/bin/python3"
MODULES = ("client_hook.py", "universal_hook.py", "remote_engine.py", "interactive_launch.py")
BUNDLE_DIR = "integrations/learning-development"
EVENTS = {"claude-code": ("UserPromptSubmit", "Stop"), "antigravity": ("PreInvocation", "Stop")}
HOOK_SET = "mnemostack-learning"  # Antigravity named hook set.
CONFIG_SCHEMA = "learning-client-hook/1"
FORBIDDEN = ("engine_root", "router_pin", "workspace_pin", "remote_workspace_pin", "remote_identity",
             "interactive_launch_only")
BACKUPS = "reconfigure-socket-backups"
OPTIONS = {"learn_opening": "learn_opening", "outcomes": "outcomes_enabled", "trials": "trial_enabled"}  # arg: key
LIMIT = 4 * 1024 * 1024
_CHECK = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("_reconfigure_client_hook", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
c = m._load(sys.argv[2], make_state=False)
b = None if c is None else c.bridge
print(json.dumps(None if c is None else {
    "client": c.name, "opening": getattr(b, "learn_opening", False), "outcomes": getattr(b, "outcomes", False),
    "trials": getattr(c, "trials", False), "excerpts": getattr(b, "patch_excerpts", False), "events": list(c.events),
    "outcome_clients": sorted(getattr(m, "_OUTCOME_CLIENTS", ())), "remote": c.remote is not None,
    "executable": getattr(c, "executable", "")}))
"""


class Refused(Exception):
    pass


def _require(ok: object, reason: str) -> None:
    if not ok:
        raise Refused(reason)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _abs(value: str, what: str) -> Path:
    _require(isinstance(value, str) and os.path.isabs(value) and os.path.normpath(value) == value
             and not any(c in value for c in "\r\n\0"), f"{what} must be an absolute normalized path")
    return Path(value)


def _dir(path: Path, what: str, private: bool = False) -> None:
    try:
        info = os.lstat(path)
    except OSError:
        raise Refused(f"{what} {path} does not exist") from None
    _require(stat.S_ISDIR(info.st_mode) and info.st_uid in (0, os.geteuid()) and not info.st_mode & 0o022
             and os.path.realpath(path) == str(path), f"{what} {path} must be a real directory owned by you or root, "
             "not writable by others, reached without symlinks")
    _require(not private or (info.st_uid == os.geteuid() and not info.st_mode & 0o077), f"{what} {path} must be private")


def _read(path: Path, what: str, private: bool = False, owners: tuple = ()) -> tuple[bytes, os.stat_result]:
    """Exact bytes of a regular, unlinked-once file owned by you (or ``owners``), not writable by others."""
    _dir(path.parent, f"directory of {what}")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise Refused(f"{what} {path} cannot be opened (missing or a symlink)") from None
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        data = handle.read(LIMIT + 1)
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and len(data) <= LIMIT
             and info.st_uid in ((os.geteuid(),) + owners) and not info.st_mode & 0o022,
             f"{what} {path} must be a regular single-link file owned by you, not writable by others")
    _require(not private or not info.st_mode & 0o077, f"{what} {path} must be private (0600)")
    return data, info


# ------------------------------------------------------------------ bundle and stage

def _bundle(root: Path, expected: str) -> dict:
    """The needed modules of the reviewed bundle, checked against its SHA256SUMS whose digest the owner approved."""
    _require(re.fullmatch(r"[0-9a-f]{64}", expected or ""), "--bundle-sha256 must be 64 lowercase hex digits")
    _dir(root, "bundle")
    sums, _ = _read(root / "SHA256SUMS", "bundle SHA256SUMS", owners=(0,))
    _require(_sha(sums) == expected, "bundle SHA256SUMS does not match --bundle-sha256; not the reviewed bundle")
    listed: dict = {}
    for line in sums.decode("utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\S.*)", line)
        _require(match and match[2] not in listed, "bundle SHA256SUMS is malformed")
        listed[match[2]] = match[1]
    modules = {}
    for name in MODULES:
        rel = f"{BUNDLE_DIR}/{name}"
        _require(rel in listed, f"bundle lacks {rel}")
        path = root / rel
        _require(os.path.realpath(path) == str(path), f"bundle {rel} is reached through a symlink")
        data, _ = _read(path, f"bundle {rel}", owners=(0,))
        _require(_sha(data) == listed[rel], f"bundle {rel} differs from SHA256SUMS")
        modules[name] = data
    return modules


def _literal(tree: ast.Module, name: str) -> ast.AST:
    found = [n.value for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name]
    _require(len(found) == 1, f"bundle client_hook.py has no single {name}")
    return found[0]


def _supports(source: bytes, client: str, outcomes: bool) -> None:
    """Read (never run) the bundle's own client table: this client's events and, if asked, outcome support."""
    tree = ast.parse(source)
    clients = ast.literal_eval(_literal(tree, "_CLIENTS"))
    _require(isinstance(clients, dict) and client in clients and tuple(clients[client][1]) == EVENTS[client],
             f"bundle client_hook.py does not handle {client} with events {'/'.join(EVENTS[client])}")
    turn = _literal(tree, "_OUTCOME_TURN")
    keys = {k.value for k in turn.keys if isinstance(k, ast.Constant)} if isinstance(turn, ast.Dict) else set()
    _require(not outcomes or client in keys, f"bundle client_hook.py does not support command outcomes for {client}")


def _stage_path(old_bin: Path, modules: dict) -> Path:
    digest = _sha(_canon({n: _sha(b) for n, b in modules.items()}))[:16]
    return old_bin.parent / f"{re.sub(r'-[0-9a-f]{16}$', '', old_bin.name)}-{digest}"


def _stage_ok(stage: Path, modules: dict) -> bool:
    """True for an intact read-only stage of exactly these modules, False if absent; anything else is refused."""
    try:
        info = os.lstat(stage)
    except FileNotFoundError:
        return False
    _require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o500
             and sorted(os.listdir(stage)) == sorted(modules), f"{stage} exists and is not an intact stage; refused")
    for name, data in modules.items():
        got, meta = _read(stage / name, f"staged {name}")
        _require(got == data and stat.S_IMODE(meta.st_mode) == 0o400, f"staged {stage / name} differs; refused")
    return True


def _stage(stage: Path, modules: dict) -> None:
    """Create the stage under a temporary sibling, make it read-only, then rename it into place exclusively."""
    tmp = stage.parent / f".{stage.name}.{os.getpid()}.tmp"
    os.mkdir(tmp, 0o700)
    made = []
    try:
        for name, data in modules.items():
            fd = os.open(tmp / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            made.append(tmp / name)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
                os.fchmod(handle.fileno(), 0o400)
        os.chmod(tmp, 0o500)
        _require(not os.path.lexists(stage), f"{stage} appeared meanwhile; refused")
        os.rename(tmp, stage)
    except BaseException:
        if os.path.lexists(tmp):  # Only the exact files this run created, then the empty directory.
            os.chmod(tmp, 0o700)
            for path in made:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
            os.rmdir(tmp)
        raise
    _fsync_dir(stage.parent)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# ------------------------------------------------------------------ native hooks

def _command(cmd: object, event: str) -> tuple[Path, str, bool]:
    """(bin dir, config, --learn-opening) of the exact native command form; anything else is refused."""
    _require(isinstance(cmd, str), "hook command is not a string")
    try:
        argv = shlex.split(cmd)
    except ValueError:
        raise Refused("hook command cannot be parsed") from None
    _require(shlex.join(argv) == cmd, f"hook command is not in canonical form: {cmd}")
    opening = argv[-1:] == ["--learn-opening"]
    argv = argv[:-1] if opening else argv
    _require(len(argv) == 7 and argv[0] == PYTHON and argv[1] == "-IB" and argv[3] == "--config"
             and argv[5] == "--event" and argv[6] == event and Path(argv[2]).name == "client_hook.py",
             f"hook command is not '{PYTHON} -IB /abs/bin/client_hook.py --config /abs/client.json --event {event}'")
    return _abs(argv[2], "hook client_hook.py").parent, argv[4], opening


def _render(bin_dir: Path, config: str, event: str, opening: bool) -> str:
    return shlex.join([PYTHON, "-IB", str(bin_dir / "client_hook.py"), "--config", config, "--event", event]
                      + (["--learn-opening"] if opening else []))


def _entries(client: str, data: object) -> list:
    """(hook set or None, event, entry) for every hook entry of the native file, in file order."""
    found = []
    if client == "claude-code":
        _require(isinstance(data, dict) and isinstance(data.get("hooks"), dict), "settings have no hooks object")
        for event, groups in data["hooks"].items():
            _require(isinstance(groups, list), f"hooks.{event} is not a list")
            for group in groups:
                _require(isinstance(group, dict) and isinstance(group.get("hooks"), list),
                         f"hooks.{event} has a group without a hooks list")
                found.extend((None, event, entry) for entry in group["hooks"])
    else:
        _require(isinstance(data, dict) and isinstance(data.get(HOOK_SET), dict), f"hooks.json has no {HOOK_SET} set")
        for name, events in data.items():
            if isinstance(events, dict):
                for event, hooks in events.items():
                    if isinstance(hooks, list):
                        found.extend((name, event, entry) for entry in hooks)
    return found


def _binding(client: str, data: object, config: str) -> dict:
    """event -> entry for exactly the two hooks of this config; refused if any other entry names it."""
    binding = {}
    for name, event, entry in _entries(client, data):
        command = entry.get("command") if isinstance(entry, dict) else None
        if not isinstance(command, str) or config not in command:
            continue
        _require(name in (None, HOOK_SET) and event in EVENTS[client] and event not in binding
                 and entry.get("type") == "command", f"unexpected hook naming {config} under {name or 'hooks'}.{event}")
        _require(_command(command, event)[1] == config, f"hook {event} names {config} but binds another config")
        binding[event] = entry
    _require(sorted(binding) == sorted(EVENTS[client]), f"need exactly the {'/'.join(EVENTS[client])} hooks of {config}")
    return binding


def _swap(text: str, old: str, new: str) -> str:
    """Replace the one JSON-encoded occurrence of a command string, keeping the rest of the file byte for byte."""
    hits = [enc for enc in {json.dumps(old), json.dumps(old, ensure_ascii=False)} if enc in text]
    _require(len(hits) == 1 and text.count(hits[0]) == 1, "hook command is not uniquely encoded in the file; refused")
    return text.replace(hits[0], json.dumps(new, ensure_ascii=False) if hits[0] != json.dumps(old) else json.dumps(new))


# ------------------------------------------------------------------ plan

def _client_state(config: dict) -> Path:
    digest = hashlib.sha256(json.dumps(("client", config["client"], os.path.realpath(config["project_root"])),
                                       ensure_ascii=False).encode("utf-8")).hexdigest()[:32]
    return Path(os.path.realpath(config["state_directory"])) / digest


def _overlap(a: Path, b: Path) -> bool:
    a, b = Path(os.path.realpath(a)), Path(os.path.realpath(b))
    return a == b or a in b.parents or b in a.parents


def _others(config: Path, old_bin: Path, stage: Path, bundle: Path, data: dict) -> dict:
    return {"client config": config, "config directory": config.parent, "private bin": old_bin, "stage": stage,
            "approved runtime": bundle, "state directory": Path(data["state_directory"])}


def _root(client: str, data: dict, others: dict) -> dict:
    """Project root identity (path, st_dev, st_ino), bound into the approval digest.

    Claude Code reads its settings file under the root, so the root keeps the trusted-directory check. For Antigravity
    the root is only the authorized project identifier: nothing under it is read, executed, written or copied, so its
    apparent mode (a DrvFs mount shows 0777) is not trusted and not checked. It must be the exact canonical path of an
    existing directory and must not overlap any file or directory this tool or the client consumes.
    """
    value = data.get("project_root") or ""
    if client == "claude-code":
        root = Path(os.path.realpath(_abs(value, "project_root")))
        _dir(root, "project_root")
    else:
        root = _abs(value, "project_root")
        _require(os.path.realpath(root) == value, "project_root must be the exact canonical path, without symlinks")
        for what, path in others.items():
            _require(not _overlap(root, path), f"project_root overlaps the {what}; refused")
    try:
        info = os.lstat(root)
    except OSError:
        raise Refused(f"project_root {root} does not exist") from None
    _require(stat.S_ISDIR(info.st_mode), f"project_root {root} is not a directory")
    return dict(path=str(root), dev=info.st_dev, ino=info.st_ino)


def _plan(args: argparse.Namespace) -> dict:
    _require(os.geteuid() != 0, "run as the user who runs the client, never as root")
    _require(os.path.isfile(PYTHON), f"{PYTHON} is missing")
    config_path = _abs(args.config, "--config")
    raw, info = _read(config_path, "client config", private=True)
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise Refused("client config is not JSON") from None
    _require(isinstance(data, dict) and data.get("schema") == CONFIG_SCHEMA and data.get("enabled") is True
             and data.get("client") == args.client, f"{config_path} is not an enabled {args.client} client config")
    _require(not any(k in data for k in FORBIDDEN) and isinstance(data.get("engine_socket"), str),
             "only a single-project socket client without router or launcher options is supported")
    _abs(data["engine_socket"], "engine_socket")
    _require(data.get("human_attribution") is True, "client config lacks human_attribution")
    _abs(data.get("interactive_executable") or "", "interactive_executable")
    _dir(_abs(data.get("state_directory") or "", "state_directory"), "state_directory")
    if args.client == "claude-code":  # Its settings file is read from the root: the root must be trusted.
        _dir(Path(os.path.realpath(_abs(data.get("project_root") or "", "project_root"))), "project_root")
    new, options = dict(data), {}
    for arg, key in OPTIONS.items():  # Only named options change; an omitted one keeps its current value.
        value = data.get(key, False)
        _require(isinstance(value, bool), f"{key} must be a boolean")
        want = value if getattr(args, arg) is None else getattr(args, arg) == "on"
        options[key] = [value, want]
        if want and not value:
            new[key] = True
        elif value and not want:
            del new[key]
    _require(not (data.get("patch_excerpts") is True and not options["outcomes_enabled"][1]),
             "patch_excerpts is on and needs outcomes; turning outcomes off would change patch excerpt permission")
    before, after = options["learn_opening"]
    new_raw = raw if new == data else (json.dumps(new, indent=2) + "\n").encode("utf-8")

    if args.client == "claude-code":
        _require(args.home is None, "--home is for antigravity only")
        settings = Path(os.path.realpath(data["project_root"])) / ".claude" / "settings.local.json"
    else:
        _require(args.home is not None, "antigravity needs --home (the isolated HOME of the client)")
        settings = _abs(args.home, "--home") / ".gemini" / "config" / "hooks.json"
    old_settings, sinfo = _read(settings, "native settings")
    try:
        text = old_settings.decode("utf-8")
        native = json.loads(text)
    except ValueError:
        raise Refused(f"{settings} is not JSON") from None
    binding = _binding(args.client, native, str(config_path))
    parsed = {event: _command(entry["command"], event) for event, entry in binding.items()}
    bins = {p[0] for p in parsed.values()}
    _require(len(bins) == 1 and all(p[2] is before for p in parsed.values()),
             "the two hooks disagree with each other or with learn_opening in the config; refused")
    old_bin = bins.pop()
    _dir(old_bin.parent, "parent of the private bin")
    _dir(old_bin, "old private bin")
    _read(old_bin / "client_hook.py", "old client_hook.py", owners=(0,))
    modules = _bundle(_abs(args.bundle, "--bundle"), args.bundle_sha256)
    _supports(modules["client_hook.py"], args.client, options["outcomes_enabled"][1])
    stage = _stage_path(old_bin, modules)
    staged = _stage_ok(stage, modules)
    bundle = _abs(args.bundle, "--bundle")
    root = _root(args.client, data, _others(config_path, old_bin, stage, bundle, data))
    commands, expected = {}, copy.deepcopy(native)
    for event, entry in _binding(args.client, expected, str(config_path)).items():
        commands[event] = [binding[event]["command"], _render(stage, str(config_path), event, after)]
        entry["command"] = commands[event][1]
        if commands[event][0] != commands[event][1]:
            text = _swap(text, *commands[event])
    new_settings = text.encode("utf-8")
    _require(json.loads(text) == expected, "settings rewrite would change more than the two commands; refused")
    plan = dict(schema=SCHEMA, action="apply", client=args.client, config=str(config_path), settings=str(settings),
                learn_opening=[before, after], options=options, commands=commands, old_bin=str(old_bin), stage=str(stage),
                stage_exists=staged, bundle=str(bundle), bundle_sha256=args.bundle_sha256, root=root,
                modules={n: _sha(b) for n, b in modules.items()}, state=str(_client_state(data)),
                old=dict(config=_sha(raw), settings=_sha(old_settings)),
                new=dict(config=_sha(new_raw), settings=_sha(new_settings)),
                modes=dict(config=stat.S_IMODE(info.st_mode), settings=stat.S_IMODE(sinfo.st_mode)))
    plan["digest"] = _sha(_canon(plan))
    return dict(plan=plan, raw=dict(config=raw, settings=old_settings), new=dict(config=new_raw, settings=new_settings),
                modules=modules)


# ------------------------------------------------------------------ apply, restore

@contextlib.contextmanager
def _quiet(state: Path):
    """Refuse while this client has queued or running jobs; hold its worker lock while files change."""
    if not os.path.lexists(state):
        yield
        return
    _dir(state, "client state", private=True)
    jobs = state / "jobs"
    _require(not os.path.lexists(jobs) or not os.listdir(jobs), f"{jobs} has queued or running jobs; busy, retry later")
    lock = state / "engine.lock"
    if not os.path.lexists(lock):
        yield
        return
    fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused("a worker of this client is running; busy, retry later") from None
        yield
    finally:
        os.close(fd)


def _write_new(path: Path, data: bytes, mode: int) -> Path:
    fd, name = _mkstemp(path)
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        os.unlink(name)
        raise
    return Path(name)


def _mkstemp(path: Path) -> tuple[int, str]:
    for _ in range(20):
        name = path.parent / f".{path.name}.reconfigure-{os.getpid()}-{os.urandom(4).hex()}"
        try:
            return os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), str(name)
        except FileExistsError:
            continue
    raise OSError("no temporary name")


def _place(tmp: Path, path: Path, expect: str, what: str) -> None:
    """Move a written temporary file over ``path`` only if ``path`` still holds the expected bytes."""
    try:
        current, _ = _read(path, what)
        _require(_sha(current) == expect, f"{path} changed after the plan; nothing more is written")
        os.replace(tmp, path)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)
    _fsync_dir(path.parent)


def _effective(config: bytes) -> dict:
    data = json.loads(config.decode("utf-8"))
    return dict(client=data["client"], opening=data.get("learn_opening", False) is True,
                outcomes=data.get("outcomes_enabled", False) is True, trials=data.get("trial_enabled", False) is True,
                excerpts=data.get("patch_excerpts", False) is True)


def _loader(hook: Path, config: Path, want: dict) -> None:
    """The real loader of ``hook`` must accept ``config`` with exactly the wanted effective settings."""
    out = subprocess.run([PYTHON, "-IB", "-c", _CHECK, str(hook), str(config)], cwd="/", stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=60)
    try:
        got = json.loads(out.stdout) if out.returncode == 0 else None
    except ValueError:
        got = None
    _require(isinstance(got, dict) and got["remote"] and got["executable"], f"{hook} rejects the config {config}")
    _require(all(got[k] == v for k, v in want.items()) and tuple(got["events"]) == EVENTS[want["client"]]
             and (not want["outcomes"] or want["client"] in got["outcome_clients"]),
             f"{hook} loads {config} with other effective settings: {json.dumps(got)}")


def _switch(files: list, plan: dict, hook: Path) -> None:
    """files: (kind, path, old bytes, new bytes, mode). Config first, checked by ``hook``; rolls back on any error."""
    done = []
    want = _effective(next(new for kind, _, _, new, _ in files if kind == "config"))
    try:
        for kind, path, old, new, mode in files:
            if old == new:
                continue
            tmp = _write_new(path, new, mode)
            if kind == "config":
                try:
                    _loader(hook, tmp, want)
                except BaseException:
                    os.unlink(tmp)
                    raise
            _place(tmp, path, _sha(old), kind)
            done.append((kind, path, old, new, mode))
        for kind, path, _, new, _ in files:
            _require(_sha(_read(path, kind)[0]) == _sha(new), f"{path} does not hold the planned bytes")
        _loader(hook, Path(plan["config"]), want)
    except BaseException:
        for kind, path, old, new, mode in reversed(done):
            with contextlib.suppress(Exception):
                _place(_write_new(path, old, mode), path, _sha(new), kind)
        raise


def _terminate(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)  # Unwinds through the finally blocks that restore modes and roll back.


@contextlib.contextmanager
def _writable(dirs: list):
    """Add only the owner write bit, for the duration of the change, to each of your own private directories that
    lacks it (a read-only 0500 private layout); the exact original mode is put back on any exit. Other directories
    are left alone; their own checks (_dir) still apply and nothing else is loosened."""
    old = {sig: signal.signal(sig, _terminate) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    opened = []
    try:
        for path in dict.fromkeys(Path(os.path.realpath(d)) for d in dirs):
            _dir(path, "directory to write")
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            info = os.fstat(fd)
            mode = stat.S_IMODE(info.st_mode)
            if info.st_uid != os.geteuid() or mode & 0o200:
                os.close(fd)
                continue
            opened.append((path, fd, mode))
            os.fchmod(fd, mode | 0o200)
        yield
    finally:
        failed = []
        for path, fd, mode in reversed(opened):
            try:
                os.fchmod(fd, mode)
                if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
                    failed.append(str(path))
            except OSError:
                failed.append(str(path))
            finally:
                os.close(fd)
        for sig, handler in old.items():
            signal.signal(sig, handler)
        if failed:
            raise OSError(f"could not restore the original mode of {', '.join(failed)}; fix it by hand")


def _apply(built: dict, approve: str) -> dict:
    plan = built["plan"]
    _require(approve == plan["digest"], "--approve does not match the current plan digest; run preview again")
    with _quiet(Path(plan["state"])), _writable(([] if plan["stage_exists"] else [Path(plan["stage"]).parent])
                                                         + [Path(plan["config"]).parent]):
        stage = Path(plan["stage"])
        if not _stage_ok(stage, built["modules"]):
            _stage(stage, built["modules"])
        _require(_stage_ok(stage, built["modules"]), "stage check failed after creation")
        config = Path(plan["config"])
        root = config.parent / BACKUPS
        if not os.path.lexists(root):
            os.mkdir(root, 0o700)
        _dir(root, "backup root", private=True)
        backup = root / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{plan['digest'][:12]}-{os.urandom(4).hex()}"
        os.mkdir(backup, 0o700)
        for name, data in (("config.bak", built["raw"]["config"]), ("settings.bak", built["raw"]["settings"]),
                           ("manifest.json", json.dumps(plan, indent=2).encode() + b"\n")):
            _place_new(backup / name, data)
        files = [("config", config, built["raw"]["config"], built["new"]["config"], plan["modes"]["config"]),
                 ("settings", Path(plan["settings"]), built["raw"]["settings"], built["new"]["settings"],
                  plan["modes"]["settings"])]
        _switch(files, plan, stage / "client_hook.py")
    return dict(status="applied", digest=plan["digest"], backup=str(backup), stage=str(stage), old_bin=plan["old_bin"],
                options={k: v[1] for k, v in plan["options"].items()}, restore=f"restore --backup {backup}")


def _place_new(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _restore(args: argparse.Namespace) -> dict:
    _require(os.geteuid() != 0, "run as the user who runs the client, never as root")
    backup = _abs(args.backup, "--backup")
    _dir(backup, "backup", private=True)
    raw, _ = _read(backup / "manifest.json", "backup manifest", private=True)
    plan = json.loads(raw.decode("utf-8"))
    _require(isinstance(plan, dict) and plan.get("schema") == SCHEMA and plan.get("digest")
             == _sha(_canon({k: v for k, v in plan.items() if k != "digest"})), "backup manifest is not intact")
    _require(backup.parent == Path(plan["config"]).parent / BACKUPS, "backup does not belong to its config")
    old = {k: _read(backup / f"{k}.bak", f"backup {k}", private=True)[0] for k in ("config", "settings")}
    _require(all(_sha(old[k]) == plan["old"][k] for k in old), "backup files differ from the manifest")
    current = {k: _read(Path(plan[k]), k)[0] for k in ("config", "settings")}
    if all(_sha(current[k]) == plan["old"][k] for k in current):
        return dict(status="unchanged", reason="already restored", backup=str(backup))
    _require(all(_sha(current[k]) == plan["new"][k] for k in current),
             "config or settings changed since apply; restore refused, nothing changed")
    config = Path(plan["config"])
    others = _others(config, Path(plan["old_bin"]), Path(plan["stage"]), Path(plan["bundle"]), json.loads(old["config"]))
    _require(_root(plan["client"], json.loads(old["config"]), others) == plan["root"],
             "project_root is not the approved directory any more (path or st_dev/st_ino changed); restore refused")
    old_hook = Path(plan["old_bin"]) / "client_hook.py"
    _read(old_hook, "old client_hook.py", owners=(0,))
    # Restoring an older config can switch learning back on. Every option the restore would turn on is listed, bound
    # into the digest, and needs --allow-reactivation as well (works for backups of any earlier version).
    was, now = json.loads(old["config"].decode("utf-8")), json.loads(current["config"].decode("utf-8"))
    reactivates = sorted(k for k, v in was.items() if v is True and now.get(k) is not True)
    deactivates = sorted(k for k, v in now.items() if v is True and was.get(k) is not True)
    digest = _sha(_canon(dict(action="restore", manifest=plan["digest"], reactivates=reactivates,
                              current={k: _sha(v) for k, v in current.items()})))
    view = dict(status="preview", action="restore", backup=str(backup), config=plan["config"],
                settings=plan["settings"], effective=_effective(old["config"]), reactivates=reactivates,
                deactivates=deactivates, old_bin=plan["old_bin"],
                commands={e: c[0] for e, c in plan["commands"].items()}, digest=digest)
    if args.approve is None:
        return dict(view, apply=f"rerun with {'--allow-reactivation ' if reactivates else ''}--approve {digest}")
    _require(args.approve == digest, "--approve does not match the current restore digest; run restore again")
    _require(not reactivates or args.allow_reactivation,
             f"restore would switch on {', '.join(reactivates)}; add --allow-reactivation to consent")
    with _quiet(Path(plan["state"])), _writable([config.parent]):
        files = [(k, Path(plan[k]), current[k], old[k], plan["modes"][k]) for k in ("config", "settings")]
        _switch(files, plan, old_hook)
    return dict(view, status="restored")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", nargs="?", default="preview", choices=("preview", "apply", "restore"))
    parser.add_argument("--client", choices=sorted(EVENTS))
    parser.add_argument("--config")
    parser.add_argument("--learn-opening", choices=("on", "off"), help="omitted: keep the current value")
    parser.add_argument("--outcomes", choices=("on", "off"), help="outcomes_enabled; omitted: keep the current value")
    parser.add_argument("--trials", choices=("on", "off"), help="trial_enabled; omitted: keep the current value")
    parser.add_argument("--allow-reactivation", action="store_true",
                        help="restore: consent to switching back on the options its preview lists")
    parser.add_argument("--bundle", help="reviewed runtime bundle root (package_runtime.py layout)")
    parser.add_argument("--bundle-sha256", help="approved SHA-256 of the bundle's SHA256SUMS file")
    parser.add_argument("--home", help="isolated HOME of the Antigravity client")
    parser.add_argument("--backup", help="restore: backup directory printed by apply")
    parser.add_argument("--approve", help="digest printed by the preview of the same plan")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        if args.action == "restore":
            _require(args.backup and not any((args.client, args.config, args.learn_opening, args.outcomes, args.trials,
                                              args.bundle, args.bundle_sha256, args.home)),
                     "restore takes only --backup, --allow-reactivation and --approve")
            result = _restore(args)
        else:
            _require(all((args.client, args.config, args.bundle, args.bundle_sha256)) and not args.backup
                     and not args.allow_reactivation, "need --client, --config, --bundle and --bundle-sha256")
            built = _plan(args)
            plan = built["plan"]
            if plan["old"] == plan["new"]:
                result = dict(status="unchanged", config=plan["config"], options={k: v[1] for k, v in plan["options"].items()})
            elif args.action == "preview":
                _require(args.approve is None, "preview takes no --approve; use apply")
                result = dict({k: v for k, v in plan.items() if k not in ("old", "new", "modes", "schema")},
                              status="preview", apply=f"rerun apply with the same options and --approve {plan['digest']}")
            else:
                _require(args.approve, "apply needs --approve DIGEST from preview")
                result = _apply(built, args.approve)
    except Refused as exc:
        print(json.dumps(dict(status="refused", reason=str(exc))))
        return 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(status="failed", reason=f"{type(exc).__name__}: {str(exc)[:300]}",
                              note="any change was rolled back")))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
