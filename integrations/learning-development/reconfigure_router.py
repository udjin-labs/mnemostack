#!/usr/bin/env python3
"""Offline change of the consent options of an existing Codex workspace router.

Changes only ``learn_opening``, ``infer_personal`` and, on explicit request, ``outcomes_enabled`` and
``trial_enabled`` of an enabled binding made by setup_router.py: the router settings and manifest, the three owned
hook slots (only when the command changes), each enrolled project's bridge and engine setting, and the disable
receipts of disabled projects (they stay disabled). Turning outcomes or trials on is refused while a project holds
outcome evidence or trials from an earlier period, so they never return silently. Never touches journals, evidence,
practices, withdrawals, identities, trust settings, client configurations, launchers or other hooks. A preview only reads. Apply needs the expected
binding digest, a new private backup file and acknowledged rotation of dependent pins. ``--restore`` reverses one
backup. Exit 0 done, 2 refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import setup_router as setup  # noqa: E402
import universal_router as router  # noqa: E402

S = setup.S
Refused = S.Refused
BACKUP = "learning-router-reconfigure/1"
EXPORT = "learning-router-pins/1"
CLIENTS = ("claude-code", "antigravity")
OPTIONS = ("learn_opening", "infer_personal", "outcomes_enabled", "trial_enabled")
_PROJECT = re.compile(r"auto-[0-9a-f]{64}")


def _sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _text(value: object) -> str:
    return json.dumps(value, indent=2) + "\n"  # The installer's own file format (setup_universal._write).


def _flip(value: dict, key: str, on: bool) -> dict:
    out = {k: v for k, v in value.items() if k != key}
    if on:
        out[key] = True
    return out


def _with(value: dict, wanted: dict) -> dict:
    for key, on in wanted.items():
        value = _flip(value, key, on)
    return value


def _read(path: Path, *, private: bool = True) -> str:
    if private:
        router._private(path)
    elif S._stamp(path) is None or path.lstat().st_nlink != 1:
        raise Refused(f"{path.name}: missing or linked")
    return path.read_text(encoding="utf-8")


def _put(path: Path, text: str, expect: str) -> None:
    """Atomic same-directory replace with the original mode, refused unless the current content is ``expect``."""
    if _read(path, private=path.name != "hooks.json") != expect:
        raise Refused(f"{path.name} changed during reconfiguration; stopped")
    mode = path.lstat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise


def _new_file(value: str, name: str, avoid: list[Path]) -> Path:
    path = setup.canonical(value, name)
    if os.path.lexists(path):
        raise Refused(f"--{name} must name a new file")
    setup.directory(path.parent, private=True)
    if any(S._overlap(path, other) for other in avoid):
        raise Refused(f"--{name} must lie outside the workspace, state, profile and runtime")
    return path


def _create(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())


def _installer(state: Path, data: dict, runner: str, default: bool, wanted: dict) -> tuple[dict, str]:
    """The installer's own binding and trusted command, with every other recorded choice unchanged."""
    binding, command, _ = setup.binding(argparse.Namespace(
        workspace=data["workspace"], codex_home=data["codex_home"], runner=runner, user_scope=data["user_scope"],
        outcomes=wanted["outcomes_enabled"], trials=wanted["trial_enabled"],
        patch_excerpts=data.get("patch_excerpts", False), enrolled_only=data.get("enrolled_only", False),
        infer_personal=wanted["infer_personal"], learn_opening=wanted["learn_opening"],
        allow_default_profile=default, acknowledge_cli_origin_not_human=default), state)
    if binding != _with(data, wanted):
        raise Refused("the installer would change more than the consent options")
    return binding, command


def _prior(state: Path, project: str, outcomes: bool, trials: bool) -> dict:
    """What turning the option on would resume from an earlier period: {} when nothing.

    ``outcome_evidence``: line count per non-empty file of the project's outcome store. ``trials``: ``resume``
    counts trials the engine would deliver again; ``stay_off`` counts revoked, ended or suppressed ones, which the
    engine never revives here (an ended trial resumes only on new contrary-free evidence, as the engine decides).
    ``fingerprint``: a digest of each evidence file's content and of each trial's identity and replayed state
    (status, versions, suppression), so the approval goes stale on any change, not only a changed count. Only
    counts and digests are shown, never content.
    """
    from mnemostack.learning import _universal as engine

    found: dict = {}
    marks: dict = {}
    directory = engine._project_dir(state / "engine", project)
    store = state / "engine" / "universal_outcomes" / directory.name  # universal_outcomes._store, never created here
    if outcomes and os.path.lexists(store):
        router._private(store, directory=True)
        files, sums = {}, {}
        for entry in sorted(store.iterdir()):
            if entry.is_symlink() or not entry.is_file():
                raise Refused(f"project {project[:13]} outcome store holds an unexpected entry; review by hand")
            if entry.stat().st_size:
                digest, lines = hashlib.sha256(), 0
                with entry.open("rb") as source:  # Streamed in fixed chunks: bounded memory for any file size.
                    for chunk in iter(lambda: source.read(1 << 16), b""):
                        digest.update(chunk)
                        lines += chunk.count(b"\n")
                files[entry.name], sums[entry.name] = lines, digest.hexdigest()
        if files:
            found["outcome_evidence"] = files
            marks["outcome_evidence"] = sums
    if trials:
        practices = engine._replay(engine._events(directory))[0]
        ids = {pid for pid, entry in practices.items() if entry.get("scope") == "trial"}
        if ids:
            live = {pid for pid, _ in engine._active(practices, None)} & ids
            found["trials"] = dict(resume=len(live), stay_off=len(ids - live))
            marks["trials"] = {pid: _sha(json.dumps([pid in live, practices[pid]], sort_keys=True, default=str))
                               for pid in sorted(ids)}
    if found:
        found["fingerprint"] = _sha(json.dumps(marks, sort_keys=True))
    return found


def _pins(state: Path, data: dict, command: str, identities: dict[str, list[int]]) -> dict:
    """Pins that dependent clients and servers hold: client_router approvals, client router_pin, remote_router."""
    import client_hook as client

    remote = [data, command, router._identity(Path(data["workspace"])), router._identity(state)]
    return dict(binding=client._pin(dict(binding=data, command=command)),
                remote_workspace=_sha(json.dumps(remote, sort_keys=True)),
                projects={p: _sha(json.dumps([data, command, i], sort_keys=True)) for p, i in identities.items()})


def _project_paths(state: Path, project: str) -> tuple[Path, Path]:
    from mnemostack.learning import _universal as engine

    if not _PROJECT.fullmatch(project):
        raise Refused("invalid project id")
    return state / "projects" / project / "bridge.json", engine._project_dir(state / "engine", project) / "config.json"


def _projects(state: Path, data: dict, command: str, runner: str) -> list[dict]:
    """Verify every enrolled project against the current binding exactly as the router and setup do."""
    from mnemostack.learning import _universal as engine

    registry, _ = S._registry(state / "engine")
    if registry and registry["user_scope"] != data["user_scope"]:
        raise Refused("engine owner differs from the binding")
    out = []
    for project, entry in sorted((registry or {}).get("projects", {}).items()):
        child = entry.get("project_root") if isinstance(entry, dict) else None
        if (not isinstance(child, str) or project != "auto-" + _sha(child)
                or str(Path(child).parent) != data["workspace"]):
            raise Refused("unrecognized enrollment; review it by hand")
        try:
            root = Path(child)
            identity = router._identity(root)
            cfg = router._child(state, root, data)
            bridge, config = _project_paths(state, project)
            current, _ = S._read_json(config)
            disabled = isinstance(current, dict) and current.get("enabled") is False
            router._enroll(cfg, Path(data["codex_home"]), data["user_scope"], False, identity, verify_only=True,
                           disabled=disabled, infer_personal=data.get("infer_personal", False) is True)
            router._require(engine._personal(cfg.engine_root, project, current)[0] is not None)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Refused(f"project {project[:13]} failed verification (missing, replaced or changed directory, "
                          f"settings or membership): {type(exc).__name__}") from None
        if disabled:
            saved, _ = S._read_json(cfg.path.parent / "disabled.json")
            if saved != setup.disable_receipt(cfg, (data, command, runner), identity):
                raise Refused(f"disabled project {project[:13]} has no matching disable receipt; no safe handling")
        out.append(dict(project=project, root=child, identity=identity, disabled=disabled,
                        pending=setup.pending_work(cfg),
                        clients=[n for n in CLIENTS if os.path.lexists(cfg.path.parent / f"{n}.json")]))
    return out


def _binding(state: Path) -> tuple[dict, str, str, dict]:
    setup.directory(state, private=True)
    data, command, runner = router.workspace_binding(state)
    record = json.loads(_read(state / "router-setup.json"))
    return data, command, runner, record


def _plan(state: Path, choice: dict) -> dict:
    data, command, runner, record = _binding(state)
    default = record.get("default_profile") is True
    # An omitted outcome option keeps its current value; the two opening options are always stated.
    wanted = {k: data.get(k, False) is True if choice.get(k) is None else choice[k] for k in OPTIONS}
    if wanted["trial_enabled"] and not wanted["outcomes_enabled"]:
        raise Refused("trials need outcomes: add --outcomes on, or state --trials off")
    if data.get("patch_excerpts") is True and not wanted["outcomes_enabled"]:
        raise Refused("patch excerpts need outcomes; to drop them, disable the binding and plan a fresh one")
    new, new_command = _installer(state, data, runner, default, wanted)
    if new == data:
        raise Refused("all options already have the requested values; nothing to change")
    same = new_command == command  # Outcome options live in the binding only, never in the trusted command.
    files = [dict(role="router", before=_read(state / "router.json"), after=_text(new)),
             dict(role="manifest", before=_read(state / "router-setup.json"),
                  after=_text(dict(record, binding=new, command=new_command)))]
    hooks_path = Path(data["codex_home"]) / "hooks.json"
    raw = _read(hooks_path, private=False)
    doc = S._hooks(json.loads(raw), hooks_path)
    owned = [(e, g, i) for e, g, i, c in S._commands(doc) if c == command]
    if (sorted(e for e, *_ in owned) != sorted(S.EVENTS)
            or any(i != 0 or doc["hooks"][e][g] != setup.group(e, command) for e, g, i in owned)
            or (not same and any(c == new_command for *_, c in S._commands(doc)))):
        raise Refused("router hooks are not exactly the three owned slots of an enabled binding; review by hand")
    trust = S._trust(Path(data["codex_home"]), hooks_path, doc, command)
    for event, g, _ in owned:
        doc["hooks"][event][g] = setup.group(event, new_command)  # Same slot; other groups and hooks untouched.
    files.append(dict(role="hooks", before=raw, after=raw if same else _text(doc)))
    projects = _projects(state, data, command, runner)
    upgrade = {k: wanted[k] and data.get(k, False) is not True for k in ("outcomes_enabled", "trial_enabled")}
    # Earlier evidence or trials never resume silently: apply needs --approve-reactivation with this plan's digest.
    resumes = [dict(project=item["project"], **found) for item in projects
               if (found := _prior(state, item["project"], upgrade["outcomes_enabled"], upgrade["trial_enabled"]))]
    for item in projects:
        bridge, config = _project_paths(state, item["project"])
        # Unchanged files are kept with before == after: their exact content (enabled state, permissions) is pinned.
        old = _read(bridge)
        changed = _text(_with(json.loads(old), {k: wanted[k] for k in ("learn_opening", "outcomes_enabled",
                                                                         "trial_enabled")}))
        files.append(dict(role="bridge", project=item["project"], before=old,
                          after=old if json.loads(changed) == json.loads(old) else changed))
        old = _read(config)
        changed = _text(_with(json.loads(old), dict(infer_personal=wanted["infer_personal"],
                                                    trials=wanted["trial_enabled"])))
        files.append(dict(role="engine", project=item["project"], before=old,
                          after=old if json.loads(changed) == json.loads(old) else changed))
    approvals = {}
    for name in CLIENTS:
        if os.path.lexists(state / f"workspace-{name}.json"):
            spec = setup._private_record(state / f"workspace-{name}.json")
            approvals[name] = dict(learn_opening=isinstance(spec, dict) and spec.get("learn_opening") is True)
    identities = {item["project"]: item["identity"] for item in projects}
    pins = dict(current=_pins(state, data, command, identities), prospective=_pins(state, new, new_command, identities))
    # Tied to this exact plan: both binding pins (with every enrollment identity) and what resumes per project.
    reactivation = _sha(json.dumps(dict(pins=pins, resumes=resumes), sort_keys=True)) if resumes else None
    return dict(state=state, data=data, command=command, runner=runner, new=new, new_command=new_command,
                same_command=same, resumes=resumes, reactivation=reactivation, files=files, projects=projects,
                approvals=approvals, trust=trust, pins=pins)


def _path(state: Path, data: dict, entry: dict) -> Path:
    """Paths are always derived from the state and the binding, never read from a backup."""
    if entry["role"] in ("router", "manifest"):
        return state / ("router.json" if entry["role"] == "router" else "router-setup.json")
    if entry["role"] == "hooks":
        return Path(data["codex_home"]) / "hooks.json"
    bridge, config = _project_paths(state, entry["project"])
    if entry["role"] in ("bridge", "engine"):
        return bridge if entry["role"] == "bridge" else config
    raise Refused("unknown backup entry")


def _converge(state: Path, data: dict, files: list[dict], target: str, receipts: list[dict],
              binding: tuple[dict, str, str], started: list[bool]) -> None:
    """Bring every owned file to ``target`` ("before" or "after"). Routing stays off in between.

    router.json first gets the disabled target binding, so no hook, client or server is admitted while files
    disagree, and its final value last. Disable receipts are reissued for the target binding and directory.
    """
    paths = [_path(state, data, f) for f in files]
    router_file = files[0]
    interim = {k: _text(dict(json.loads(router_file[k]), enabled=False)) for k in ("before", "after")}
    current = [_read(p, private=f["role"] != "hooks") for p, f in zip(paths, files)]
    for f, now in zip(files, current):
        known = {f["before"], f["after"], *(interim.values() if f["role"] == "router" else ())}
        if now not in known:
            raise Refused(f"{f['role']} changed outside this tool; nothing was written")
    if all(now == f[target] for f, now in zip(files, current)) and not receipts:
        return
    started.append(True)
    _put(paths[0], interim[target], current[0])
    for p, f, now in zip(paths[1:], files[1:], current[1:]):
        if now != f[target]:
            _put(p, f[target], now)
    for item in receipts:
        cfg = router._child(state, Path(item["root"]), binding[0])
        path = cfg.path.parent / "disabled.json"
        S._write(path, setup.disable_receipt(cfg, binding, item["identity"]), S._stamp(path))
    _put(paths[0], router_file[target], interim[target])


def _side_effects(plan: dict) -> list[str]:
    files = plan["files"]
    count = {role: sum(f["role"] == role and f["before"] != f["after"] for f in files) for role in ("bridge", "engine")}
    disabled = sum(p["disabled"] for p in plan["projects"])
    hooks = (["keeps the trusted router command: hooks.json and its /hooks approval are unchanged"]
             if plan["same_command"] else
             ["replaces the router command in its 3 owned hooks.json slots; other hooks and the trust store are "
              "unchanged", "Codex treats the new command as unreviewed: approve it in /hooks; the old trusted "
              "command stops routing"])
    return [
        "rewrites router.json and router-setup.json with only the requested consent options changed",
        *hooks,
        f"updates the bridge setting of {count['bridge']} and the engine setting of {count['engine']} projects",
        f"reissues the disable receipt of {disabled} disabled projects; they stay disabled",
        "every dependent pin rotates: reprovision local clients, workspace client approvals and remote servers",
        "never changes journals, evidence, practices, withdrawals, project identities, client configs, launchers "
        "or trust; turning outcomes or trials off keeps their evidence and trials on disk but unused",
    ]


def _summary(plan: dict, apply: bool) -> dict:
    data, new = plan["data"], plan["new"]
    clients = sum(len(p["clients"]) for p in plan["projects"])
    return dict(
        action="reconfigure", apply=apply, current_binding=plan["pins"]["current"]["binding"],
        prospective_binding=plan["pins"]["prospective"]["binding"],
        learn_opening=[data.get("learn_opening", False), new.get("learn_opening", False)],
        infer_personal=[data.get("infer_personal", False), new.get("infer_personal", False)],
        outcomes=[data.get("outcomes_enabled", False), new.get("outcomes_enabled", False)],
        trials=[data.get("trial_enabled", False), new.get("trial_enabled", False)],
        unchanged=dict(enrolled_only=new.get("enrolled_only", False), patch_excerpts=new.get("patch_excerpts", False)),
        command=plan["new_command"], side_effects=_side_effects(plan),
        projects=dict(enrolled=len(plan["projects"]), disabled=sum(p["disabled"] for p in plan["projects"]),
                      affected=len({f["project"] for f in plan["files"] if "project" in f and f["before"] != f["after"]}
                                   | {p["project"] for p in plan["projects"] if p["disabled"]}),
                      pending_work=sum(p["pending"] for p in plan["projects"])),
        trust=dict(review_required=not plan["same_command"], current_slots=plan["trust"]),
        dependents=dict(
            refresh_required=True, local_client_configs=clients,
            projects_with_local_clients=sum(bool(p["clients"]) for p in plan["projects"]),
            workspace_client_approvals=sorted(plan["approvals"]),
            approvals_needing_narrower_opening=sorted(
                n for n, a in plan["approvals"].items() if a["learn_opening"] and not new.get("learn_opening")),
            remote_servers="not discoverable offline; reprovision every server bound to this router",
            client_consent="unchanged; this never widens a client, opening learning for a client needs its own "
                           "onboarding"),
        resumes_earlier_evidence=plan["resumes"], reactivation_digest=plan["reactivation"],
        apply_requires=["--apply", "--expect <current_binding>", "--backup <new private file>",
                        "--acknowledge-dependency-rotation", "no pending project work",
                        *(["--approve-reactivation <reactivation_digest>"] if plan["resumes"] else [])])


def _export(path: Path, plan: dict) -> None:
    current, prospective = plan["pins"]["current"], plan["pins"]["prospective"]
    clients = {p["project"]: p["clients"] for p in plan["projects"]}
    _create(path, _text(dict(
        schema=EXPORT, note="prospective pins of the reconfigured binding; valid only while nothing else changes",
        binding=dict(current=current["binding"], prospective=prospective["binding"]),
        remote_workspace_pin=dict(current=current["remote_workspace"], prospective=prospective["remote_workspace"]),
        projects=[dict(project=p, current_router_pin=pin, prospective_router_pin=prospective["projects"][p],
                       local_clients=clients[p]) for p, pin in sorted(current["projects"].items())],
        client_consent="unchanged; reprovision each dependent with its own existing consent")))


def reconfigure(args: argparse.Namespace, state: Path) -> dict:
    choice = dict(learn_opening=args.learn_opening == "on", infer_personal=args.infer_personal == "on",
                  outcomes_enabled=None if args.outcomes is None else args.outcomes == "on",
                  trial_enabled=None if args.trials is None else args.trials == "on")
    plan = _plan(state, choice)
    data = plan["data"]
    avoid = [Path(data["workspace"]), state, Path(data["codex_home"]), HERE.parents[1]]
    if args.export and args.apply:
        raise Refused("--export is preview-only; export first, then apply without it")
    export = _new_file(args.export, "export", avoid) if args.export else None
    if (export or args.apply) and not args.acknowledge_dependency_rotation:
        raise Refused("exports and apply need --acknowledge-dependency-rotation")
    if not args.apply:
        if export:
            _export(export, plan)
        return _summary(plan, False)
    if not args.expect or not args.backup:
        raise Refused("apply needs --expect <current_binding> and --backup <new private file>")
    backup = _new_file(args.backup, "backup", avoid)
    lock = state / "router.lock"
    router._private(lock)
    os.umask(0o077)
    with S.U._locked(lock, 3.0):
        plan = _plan(state, choice)  # Re-read everything under the lock that every routed event takes.
        if plan["pins"]["current"]["binding"] != args.expect:
            raise Refused("binding differs from --expect; review the preview again")
        if args.approve_reactivation != plan["reactivation"]:
            raise Refused("earlier evidence or trials would resume; review resumes_earlier_evidence in a fresh preview "
                          "and pass its reactivation_digest as --approve-reactivation" if plan["resumes"] else
                          "nothing resumes; drop --approve-reactivation")
        if any(p["pending"] for p in plan["projects"]):
            raise Refused("pending project work remains; let it finish or review it first")
        files, disabled = plan["files"], [p for p in plan["projects"] if p["disabled"]]
        record = dict(schema=BACKUP, status="prepared", state=str(state), files=files,
                      projects=[{k: p[k] for k in ("project", "root", "identity", "disabled")}
                                for p in plan["projects"]],
                      before=plan["pins"]["current"]["binding"], after=plan["pins"]["prospective"]["binding"])
        _create(backup, _text(record))
        started: list[bool] = []
        old = (data, plan["command"], plan["runner"])
        try:
            _converge(state, data, files, "after", disabled, (plan["new"], plan["new_command"], plan["runner"]),
                      started)
        except BaseException as exc:
            if not started:
                S._write(backup, dict(record, status="not_applied"), S._stamp(backup))
                raise
            try:
                _converge(state, data, files, "before", disabled, old, [])
            except BaseException:
                raise Refused(f"apply failed ({type(exc).__name__}) and rollback did not complete; routing stays "
                              f"off; use --restore {backup}") from None
            S._write(backup, dict(record, status="rolled_back"), S._stamp(backup))
            raise Refused(f"apply failed ({type(exc).__name__}: {exc}); all changes were rolled back") from None
        try:
            S._write(backup, dict(record, status="applied"), S._stamp(backup))
        except (Refused, OSError) as exc:  # The change is committed; only the backup label is stale.
            return dict(_summary(plan, True), backup=str(backup),
                        backup_status_warning=f"change applied, backup still says prepared ({type(exc).__name__}); "
                                              "--restore accepts it as is")
    return dict(_summary(plan, True), backup=str(backup))


def restore(args: argparse.Namespace, state: Path) -> dict:
    """Return the owned files of one backup to their recorded state; refuse any other change since then."""
    setup.directory(state, private=True)
    path = setup.canonical(args.restore, "restore")
    record = setup._private_record(path)
    if (not isinstance(record, dict) or record.get("schema") != BACKUP or record.get("state") != str(state)
            or record.get("status") not in ("prepared", "applied", "rolled_back")):
        raise Refused("not a reconfiguration backup of this state")
    files = record["files"]
    if [f["role"] for f in files[:3]] != ["router", "manifest", "hooks"]:
        raise Refused("unrecognized backup")
    data, before_record = json.loads(files[0]["before"]), json.loads(files[1]["before"])
    after, after_record = json.loads(files[0]["after"]), json.loads(files[1]["after"])
    argv = shlex.split(before_record["command"])
    runner = argv[argv.index("--runner") + 1]
    default = before_record.get("default_profile") is True
    for binding, manifest in ((data, before_record), (after, after_record)):
        regenerated = setup.binding(argparse.Namespace(
            workspace=binding["workspace"], codex_home=binding["codex_home"], runner=runner,
            user_scope=binding["user_scope"], outcomes=binding.get("outcomes_enabled", False),
            trials=binding.get("trial_enabled", False), patch_excerpts=binding.get("patch_excerpts", False),
            enrolled_only=binding.get("enrolled_only", False), infer_personal=binding.get("infer_personal", False),
            learn_opening=binding.get("learn_opening", False), allow_default_profile=default,
            acknowledge_cli_origin_not_human=default), state)[:2]
        if regenerated != (manifest["binding"], manifest["command"]) or manifest["binding"] != binding:
            raise Refused("backup does not match the installer's binding")
    if _with(after, {k: data.get(k, False) is True for k in OPTIONS}) != data:
        raise Refused("backup changes more than the consent options")
    projects = record["projects"]
    _restore_checks(state, data, files, projects)
    changes = sorted({f["role"] for f in files
                      if _read(_path(state, data, f), private=f["role"] != "hooks") != f["before"]})
    consent, resumes = _reactivation(state, data, projects)
    out = dict(action="restore", apply=args.apply, binding=record["before"], restores=changes, consent=consent,
               resumes_earlier_evidence=resumes, reactivation_acknowledged=bool(resumes) and args.acknowledge_reactivation,
               trust=dict(review_required=before_record["command"] != after_record["command"]),
               dependents=dict(refresh_required=True))
    if not args.apply:
        return out
    if not args.acknowledge_dependency_rotation:
        raise Refused("restore apply needs --acknowledge-dependency-rotation")
    if resumes and not args.acknowledge_reactivation:
        raise Refused("this restore turns outcomes or trials back on and resumes earlier evidence or trials; review "
                      "resumes_earlier_evidence and add --acknowledge-reactivation")
    lock = state / "router.lock"
    router._private(lock)
    os.umask(0o077)
    with S.U._locked(lock, 3.0):
        _restore_checks(state, data, files, projects)  # Anything may have changed while waiting for the lock.
        if _reactivation(state, data, projects)[1] and not args.acknowledge_reactivation:
            raise Refused("earlier evidence or trials would resume; add --acknowledge-reactivation after review")
        disabled = [p for p in projects if p["disabled"]]
        _converge(state, data, files, "before", disabled, (data, before_record["command"], runner), [])
        try:
            S._write(path, dict(record, status="restored"), S._stamp(path))
        except (Refused, OSError) as exc:  # Files are restored; only the backup label is stale.
            out["backup_status_warning"] = f"restored, backup label not updated ({type(exc).__name__})"
    return out


def _reactivation(state: Path, data: dict, projects: list[dict]) -> tuple[dict, list[dict]]:
    """Consent [current, restored] per option, and the earlier evidence or trials a restore would resume.

    Restoring the backup of a downgrade turns outcomes or trials back on; like ``_plan`` it must never resume an
    earlier period silently. The current values come from router.json on disk (also its routing-off interim).
    """
    current = json.loads(_read(state / "router.json"))
    consent = {k: [current.get(k, False) is True, data.get(k, False) is True] for k in OPTIONS}
    turning = {k: v == [False, True] for k, v in consent.items()}
    resumes = []
    for item in projects:
        found = _prior(state, item["project"], turning["outcomes_enabled"], turning["trial_enabled"])
        if found:
            resumes.append(dict(project=item["project"], **found))
    return consent, resumes


def _restore_checks(state: Path, data: dict, files: list[dict], projects: list[dict]) -> None:
    """Same enrollments, directories, enabled state and settings as recorded, and no pending work.

    Every project's bridge and engine file must be one of its two recorded contents (``_converge`` checks the
    content again just before writing), so a project disabled, enabled or reconfigured since is refused and a
    disabled project is never re-enabled here.
    """
    registry, _ = S._registry(state / "engine")
    if sorted((registry or {}).get("projects", {})) != sorted(p["project"] for p in projects):
        raise Refused("enrollments changed since the backup; review by hand")
    for item in projects:
        pinned = {f["role"]: f for f in files if f.get("project") == item["project"]}
        if set(pinned) != {"bridge", "engine"}:
            raise Refused("backup does not pin every project; review by hand")
        bridge, config = _project_paths(state, item["project"])
        if (router._identity(Path(item["root"])) != item["identity"]
                or json.loads(_read(bridge.parent / "identity.json")) != item["identity"]):
            raise Refused(f"project {item['project'][:13]} directory changed; no safe handling")
        for role, path in (("bridge", bridge), ("engine", config)):
            if _read(path) not in (pinned[role]["before"], pinned[role]["after"]):
                raise Refused(f"project {item['project'][:13]} {role} settings changed since the backup")
        if (json.loads(pinned["engine"]["before"]).get("enabled") is False) is not item["disabled"]:
            raise Refused("backup enabled state is inconsistent")
        if setup.pending_work(router._child(state, Path(item["root"]), data)):
            raise Refused("pending project work remains; let it finish or review it first")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--state", required=True)
    parser.add_argument("--learn-opening", choices=("on", "off"))
    parser.add_argument("--infer-personal", choices=("on", "off"),
                        help="on permits inference from matching projects or one independently confirmed "
                             "standing preference")
    parser.add_argument("--outcomes", choices=("on", "off"), help="omitted: unchanged")
    parser.add_argument("--trials", choices=("on", "off"), help="omitted: unchanged; on needs outcomes on")
    parser.add_argument("--export", help="new private file for prospective dependent pins")
    parser.add_argument("--restore", help="reconfiguration backup to reverse")
    parser.add_argument("--acknowledge-dependency-rotation", action="store_true")
    parser.add_argument("--approve-reactivation", help="reactivation_digest from the preview of the same plan")
    parser.add_argument("--acknowledge-reactivation", action="store_true",
                        help="restore only: allow resuming earlier outcome evidence or trials shown in the preview")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--expect", help="current_binding digest from the preview")
    parser.add_argument("--backup", help="new private file for the reversible backup")
    args = parser.parse_args(argv)
    try:
        state = setup.canonical(args.state, "state")
        if args.restore:
            if (args.learn_opening or args.infer_personal or args.outcomes or args.trials or args.export
                    or args.expect or args.backup or args.approve_reactivation):
                raise Refused("--restore takes only --state, --apply, --acknowledge-dependency-rotation and "
                              "--acknowledge-reactivation")
            print(json.dumps(restore(args, state)))
        else:
            if args.acknowledge_reactivation:
                raise Refused("--acknowledge-reactivation applies to --restore only")
            if not args.learn_opening or not args.infer_personal:
                raise Refused("state both --learn-opening and --infer-personal explicitly (on or off)")
            print(json.dumps(reconfigure(args, state)))
        return 0
    except (Refused, OSError, KeyError, ValueError, TypeError, IndexError, S.U._Busy) as exc:
        print(f"reconfigure refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
