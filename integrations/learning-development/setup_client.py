#!/usr/bin/env python3
"""Onboard Claude Code or Antigravity CLI to an enabled local Codex learning setup (POSIX). See CLIENTS.md, Onboarding.

``plan`` (default) validates and prints; it writes nothing. ``enable`` writes one private (0600) ``client_hook.py``
config. Project, real project root and engine root come only from the enabled Codex setup (``setup.json`` and its
``bridge.json``), and the engine's own project record supplies the model, so the client reads the same learned store:
a correction or revocation recorded through any client is visible to the next prompt of the others. Nothing is copied
and the project is not enabled a second time. The client gets its own state directory. Read-only unless
``--human-attribution`` is given. No native client settings, hook registration or trust is changed: the command
prints the hook entries to add by hand. Any mismatch is refused, and an existing config is never replaced: an identical
one is kept as is, any other one (manual options included) is refused and left unchanged. Outcomes, trials, patch
excerpts and Antigravity edit verification are explicit opt-ins (``--outcomes``, ``--trials``, ``--patch-excerpts``,
``--verify-edit-files``): each needs ``--human-attribution`` and the same consent in the Codex setup, none implies
another, and router clients keep them off.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import client_hook as C  # noqa: E402  (the adapter's own config validation)
import setup_universal as S  # noqa: E402  (manifest schema, private file and directory rules)

U = C.U  # The bridge module exactly as the adapter loads it.
_NATIVE = {"claude-code": ("PROJECT/.claude/settings.local.json", ("UserPromptSubmit", "Stop")),
           "antigravity": ("~/.gemini/config/hooks.json of an isolated HOME", ("PreInvocation", "Stop"))}


def _source(state: Path, root: Path) -> dict[str, Any]:
    """The enabled local Codex setup in ``state``, checked against its bridge config and the engine's record."""
    manifest, _ = S._read_json(state / "setup.json")
    settings = manifest.get("settings") if isinstance(manifest, dict) else None
    if (not isinstance(settings, dict) or manifest.get("schema") != S.MANIFEST_SCHEMA
            or manifest.get("status") != "enabled" or settings.get("client") != "codex"):
        raise S.Refused(f"{state}: no enabled Codex setup recorded (run setup_universal.py enable first)")
    if manifest.get("project_root") != str(root) or settings.get("project_root") != str(root):
        raise S.Refused(f"{state} is the setup of {manifest.get('project_root')}, not {root}; refused")
    bridge_path = state / "bridge.json"
    bridge, _ = S._read_json(bridge_path)
    if bridge != settings:
        raise S.Refused(f"{bridge_path} differs from the recorded setup; run setup_universal.py plan and fix it first")
    if "engine_socket" in settings or not isinstance(settings.get("engine_root"), str):
        raise S.Refused("only a local engine is supported here; for a remote engine see REMOTE.md")
    loaded = U._load(str(bridge_path), make_state=False)  # The bridge's own validation, nothing created.
    if loaded is None or loaded.root != root or loaded.project != manifest.get("project"):
        raise S.Refused(f"{bridge_path} is not a valid enabled bridge for {root}; refused")
    try:
        argv = shlex.split(manifest["command"])
        python, runner = argv[0], argv[argv.index("--runner") + 1]
    except (KeyError, TypeError, ValueError, IndexError):
        raise S.Refused("the recorded hook command has no interpreter and runner; refused") from None
    try:
        from mnemostack.learning import _universal as E
    except ImportError:
        raise S.Refused(f"{sys.executable} cannot import mnemostack; run this with {python}") from None
    record = E._config(loaded.engine_root, loaded.project)  # Read only; the engine's own enabled project record.
    if record is None or not U._MODEL_ID.fullmatch(str(record.get("model", ""))):
        raise S.Refused(f"project {loaded.project} is not enabled in {loaded.engine_root}; refused")
    return dict(project=loaded.project, engine_root=loaded.engine_root, bridge_state=Path(settings["state_directory"]),
                control_share=settings.get("control_share", 0.0), model=record["model"], python=python, runner=runner,
                parent={key: settings.get(key, False) is True for key in ("outcomes_enabled", "trial_enabled",
                                                                          "patch_excerpts")})


def _runner(value: str) -> Path:
    """An explicit runner, checked like setup_universal.py's --secret-runner; it is only named, never run or changed."""
    runner = S._path(value, "secret-runner")
    info = runner.lstat() if runner.exists() else None
    if (info is None or not stat.S_ISREG(info.st_mode) or not os.access(runner, os.X_OK)
            or info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022):
        raise S.Refused("--secret-runner must be an executable regular file owned by you or root, not writable by others")
    return runner


def _executable(value: str) -> str:
    """The expected client binary: absolute, normalized, an executable native ELF file (through any symlink) that is
    owned by you or root and not writable by others. Only named and inspected, never run."""
    if not os.path.isabs(value) or os.path.normpath(value) != value:
        raise S.Refused("--interactive-executable must be an absolute normalized path")
    real = Path(os.path.realpath(value))
    try:
        info = real.stat()
        with open(real, "rb") as handle:
            magic = handle.read(4)
    except OSError:
        raise S.Refused(f"--interactive-executable {value} cannot be read") from None
    if (not stat.S_ISREG(info.st_mode) or not os.access(real, os.X_OK) or info.st_uid not in (0, os.geteuid())
            or info.st_mode & 0o022 or magic != b"\x7fELF" or real.name in ("sh", "bash", "dash", "zsh")):
        raise S.Refused("--interactive-executable must be the client's own native executable (ELF), owned by you or "
                        "root and not writable by others; a script or wrapper never matches the running client")
    return value


# CLI flag -> client config key. Each is set only by its own flag; the Codex setup must hold the same consent.
_OPTIONS = (("--outcomes", "outcomes", "outcomes_enabled"), ("--trials", "trials", "trial_enabled"),
            ("--patch-excerpts", "patch_excerpts", "patch_excerpts"))


def _options(args: argparse.Namespace, config: dict[str, Any], src: dict[str, Any]) -> None:
    """Explicit opt-ins only, checked before the adapter's loader sees them: no option implies another or a wider
    permission than the parent Codex setup recorded. Router clients keep them off (CLIENTS.md, workspace router)."""
    chosen = [(flag, key) for flag, attr, key in _OPTIONS if getattr(args, attr, False) is True]
    verify = getattr(args, "verify_edit_files", False) is True
    named = [flag for flag, _ in chosen] + (["--verify-edit-files"] if verify else [])
    if not named:
        return
    if args.router_state:
        raise S.Refused(f"{named[0]} is not available for router clients; trials, outcomes and patch excerpts stay off")
    if not args.human_attribution:
        raise S.Refused(f"{named[0]} needs --human-attribution")
    for flag, key in chosen:
        if src["parent"].get(key) is not True:
            raise S.Refused(f"{flag} needs {key} in the Codex setup itself (setup_universal.py); not widened here")
    if args.patch_excerpts and not args.outcomes:
        raise S.Refused("--patch-excerpts needs --outcomes")
    if verify and args.client != "antigravity":
        raise S.Refused("--verify-edit-files applies to --client antigravity only")
    if args.client == "antigravity" and args.patch_excerpts != verify:
        raise S.Refused("for antigravity, --patch-excerpts and --verify-edit-files must be given together")
    for _, key in chosen:
        config[key] = True
    if verify:
        config["verify_edit_files"] = True


def _forwarded(config: dict[str, Any], model: str) -> list[str]:
    """What each enabled option sends, by field name only. Empty without options (unchanged output)."""
    lines = []
    if config.get("outcomes_enabled"):
        lines.append(f"outcomes: ON. A qualifying attributed treatment turn queues one local outcome job with the "
                     f"session ID, turn ID, masked task and, per command, its masked line, status, exit code (or "
                     f"tool_success) and failed flag; no output, answer or transcript. The engine may judge it with "
                     f"model {model}")
    if config.get("trial_enabled"):
        lines.append("trials: ON. Attributed treatment turns may receive trials already active in the engine (its own "
                     "trials flag applies); outcome jobs also reconcile trials. Nothing else is captured")
    if config.get("patch_excerpts"):
        lines.append("patch excerpts: ON. In a bound successful edit turn, each edit adds its project-relative path and "
                     "a masked, bounded patch excerpt to the outcome job and to that turn's observation trace (judged by "
                     f"model {model}); no other file content")
    if config.get("verify_edit_files"):
        lines.append("verify edit files: ON. At Stop the edited project file is compared locally with the edit "
                     "reconstructed from the client's record; only the match result is used, the file is not sent")
    return lines


def _plan(args: argparse.Namespace, *, workspace_pin: str = "", inherit: dict[str, bool] | None = None) -> tuple[Path, dict[str, Any], tuple[int, int, int] | None, dict[str, Any]]:
    if os.geteuid() == 0:
        raise S.Refused("run as the user who runs the client, never as root")
    root = S._path(args.project_root, "project-root")
    if args.router_state:
        import universal_router as router
        if args.config or args.client_state or args.project_root != str(root):
            raise S.Refused("router clients require a canonical root and fixed isolated state and config paths")
        base = router._canonical(args.router_state)
        src = router.client_source(base, root, str(root), tree=getattr(args, "tree", False) is True)
        state = base / "projects" / src["project"]
        router._optional(state / "clients", directory=True)
        router._optional(state / f"{args.client}.json")
    else:
        state = S._path(args.state, "state")
        src = _source(state, root)
    out = S._path(args.config, "config") if args.config else state / f"{args.client}.json"
    clients = S._path(args.client_state, "client-state") if args.client_state else state / "clients"
    for other, name in ((src["engine_root"], "engine root"), (src["bridge_state"], "Codex bridge state")):
        if S._overlap(clients, Path(os.path.realpath(other))):
            raise S.Refused(f"--client-state overlaps the {name}; client state must be separate")
    if not out.parent.is_dir():
        raise S.Refused(f"{out.parent} does not exist")
    config = {"schema": C.SCHEMA, "enabled": True, "client": args.client, "project_root": str(root),
              "project": src["project"], "engine_root": str(src["engine_root"]), "state_directory": str(clients),
              "control_share": src["control_share"], "human_attribution": args.human_attribution}
    if getattr(args, "learn_opening", False) is True:
        if not args.human_attribution or not (args.interactive_launch_only or args.interactive_executable):
            raise S.Refused("--learn-opening needs --human-attribution and either --interactive-launch-only "
                            "or --interactive-executable")
        config["learn_opening"] = True
    if args.interactive_launch_only:
        if not args.human_attribution:
            raise S.Refused("--interactive-launch-only needs --human-attribution")
        config["interactive_launch_only"] = True
    if args.interactive_executable:
        if not args.human_attribution:
            raise S.Refused("--interactive-executable needs --human-attribution")
        config["interactive_executable"] = _executable(args.interactive_executable)
    _options(args, config, src)
    if args.router_state:
        config["router_pin"] = src["router_pin"]
        if workspace_pin:
            config["workspace_pin"] = workspace_pin
            config.update(inherit or {})  # Workspace clients only: the router's own outcome and trial opt-ins.
    old, stamp = S._read_json(out)
    if old is not None and old != config:
        raise S.Refused(f"{out} exists and differs from the generated config; left unchanged, with any manual options "
                        "(see CLIENTS.md, Onboarding, to reconfigure)")
    runner = str(_runner(args.secret_runner)) if args.secret_runner else None
    if args.router_state and runner and (runner != args.secret_runner or Path(runner).is_relative_to(root.parent)):
        raise S.Refused("use a canonical runner outside the workspace")
    return out, config, stamp, {**src, "old": old, "own_runner": runner}


def _write_checked(out: Path, config: dict[str, Any], stamp: tuple[int, int, int] | None) -> None:
    """Validate the exact file with the adapter's loader before it takes the config's place."""
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(config, indent=2) + "\n")
        if C._load(tmp) is None:
            raise S.Refused("client_hook.py rejects the generated config; nothing was written")
        if S._stamp(out) != stamp:
            raise S.Refused(f"{out} changed meanwhile; nothing was written, run again")
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", nargs="?", default="plan", choices=("plan", "enable"))
    parser.add_argument("--client", required=True, choices=sorted(_NATIVE))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--state", help="the --state of the enabled setup_universal.py setup")
    source.add_argument("--router-state", help="the --state of an enabled setup_router.py setup")
    parser.add_argument("--project-root", required=True, help="must equal the Codex setup's project root")
    parser.add_argument("--config", help="client config path (default <state>/<client>.json)")
    parser.add_argument("--client-state", help="client state directory (default <state>/clients)")
    parser.add_argument("--secret-runner", help="absolute runner for the client hook (default: the Codex setup's runner, "
                        "assumed to run any argv)")
    parser.add_argument("--human-attribution", action="store_true",
                        help="assert that prompts of this client in this project are typed by a person (learning)")
    parser.add_argument("--learn-opening", action="store_true",
                        help="allow learning from the first prompt of a verified interactive human session")
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument("--interactive-launch-only", action="store_true",
                      help="learn only from sessions started through interactive_launch.py on a terminal (Linux); "
                           "every other session of this config stays read-only")
    gate.add_argument("--interactive-executable", metavar="PATH",
                      help="learn only from interactive terminal starts of this exact client binary, run with its "
                           "normal command (Linux); every other session of this config stays read-only")
    parser.add_argument("--outcomes", action="store_true",
                        help="queue qualifying attributed turns as outcome jobs (needs --human-attribution and "
                             "outcomes in the Codex setup)")
    parser.add_argument("--trials", action="store_true",
                        help="offer already active trials to attributed turns (needs --human-attribution and trials "
                             "in the Codex setup)")
    parser.add_argument("--patch-excerpts", action="store_true",
                        help="add bounded edit excerpts to qualifying outcome jobs (needs --outcomes and patch "
                             "excerpts in the Codex setup)")
    parser.add_argument("--verify-edit-files", action="store_true",
                        help="Antigravity only, required with --patch-excerpts: compare the edited file locally at Stop")
    args = parser.parse_args(argv)
    try:
        out, config, stamp, src = _plan(args)
        if args.action == "enable" and src["old"] is None:
            S._private_dir(Path(config["state_directory"]))
            _write_checked(out, config, stamp)
    except (S.Refused, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    done = args.action == "enable" or src["old"] is not None
    print(f"source: project {src['project']}, root {config['project_root']}, engine {config['engine_root']}, "
          f"model {src['model']} (the engine's own record; shared live, nothing copied)")
    print(("config: " if done else "would write (0600): ") + f"{out} {json.dumps(config)}"
          + (" (already present, unchanged)" if src["old"] is not None else ""))
    print("learning: " + ("ON, only for sessions started with interactive_launch.py" if args.interactive_launch_only
                          else f"ON, only for interactive terminal starts of {config['interactive_executable']}"
                          if args.interactive_executable
                          else "ON, prompts are attributed to a human" if args.human_attribution
                          else "read-only (delivery and observation only; add --human-attribution to learn)"))
    for line in _forwarded(config, src["model"]):
        print(line)
    runner = src["own_runner"] or src["runner"]
    if src["own_runner"] is None:
        print(f"assumption: the Codex setup's runner {runner} runs any argv it is given. A runner restricted to the "
              "universal_hook.py command cannot start client_hook.py; then pass --secret-runner")
    where, events = _NATIVE[args.client]
    print(f"native step, by hand, in {where} (shape: CLIENTS.md, Setup); then review the hooks in the client:")
    for event in events:
        argv = [src["python"], "-IB", str(HERE / "client_hook.py"), "--config", str(out), "--event", event]
        if config.get("learn_opening"):
            argv.append("--learn-opening")
        if args.router_state:
            argv.extend(["--router-pin", C._pin(config), "--runner", runner])
        else:
            argv.insert(0, runner)
        print(f"  {event}: " + shlex.join(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
