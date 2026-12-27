"""Opt-in Codex workspace routing. A dry run never creates a directory or lock."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import pwd
import re
import secrets
import shlex
import stat
import sys
import time
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import setup_universal as S  # noqa: E402

Refused = S.Refused
ROUTER = HERE / "universal_router.py"
OWNER = "learning-router-setup/1"
POSTTOOL = "PostToolUse"  # Standard group, same command; only with outcomes and opening learning.
_VERDICTS = ("eligible_for_trial", "insufficient_evidence", "contrary_evidence", "rejected",
             "judge_unavailable", "refused", "not_recorded", "unknown")  # latest verification of a hypothesis
_PROMPT_TIME = ("method_select", "apply", "change_only", "posttool")  # engine usage phases billed to the turn, as in the Inspector


def _cost_bucket(phase: object) -> str:
    """Foreground stages (the apply selection, a trusted opening's change-only reading, which runs inside the
    same prompt handler with or without a decision, and the PostToolUse check) are "selection"; every other
    stage is "background"."""
    return "selection" if phase in _PROMPT_TIME else "background"


def canonical(value: str, name: str) -> Path:
    path = S._path(value, name)
    if str(path) != value or any(ord(c) < 32 for c in value):
        raise Refused(f"--{name} needs a canonical absolute path")
    return path


def directory(path: Path, *, private: bool = False) -> None:
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & (0o077 if private else 0o022)):
        raise Refused(f"unsafe directory: {path}")


def binding(args: argparse.Namespace, state: Path) -> tuple[dict, str, bool]:
    if args.patch_excerpts and not args.outcomes:
        raise Refused("--patch-excerpts needs --outcomes")
    if args.trials and not args.outcomes:
        raise Refused("--trials needs --outcomes")
    home = canonical(args.codex_home, "codex-home")
    workspace = canonical(args.workspace, "workspace")
    runner = canonical(args.runner, "runner")
    if not S.U._ID.fullmatch(args.user_scope):
        raise Refused("invalid user scope")
    protected = {Path.home() / ".codex", Path(pwd.getpwuid(os.geteuid()).pw_dir) / ".codex"}
    if os.environ.get("CODEX_HOME"):
        protected.add(Path(os.environ["CODEX_HOME"]))
    default = any(p.resolve() == home for p in protected)
    if default and not (args.allow_default_profile and args.acknowledge_cli_origin_not_human):
        raise Refused("selected/default profile needs --allow-default-profile and --acknowledge-cli-origin-not-human")
    directory(home)
    if not workspace.is_dir() or workspace == workspace.parent:
        raise Refused("select an existing workspace other than /")
    if any(os.path.lexists(d / ".git") for d in (workspace, *workspace.parents)):
        raise Refused("workspace must be outside any repository")
    runtime = HERE.parents[1]
    directory(runtime, private=True)
    if (Path(sys.executable) != runtime / "venv/bin/python" or S._stamp(ROUTER) is None
            or not sys.flags.isolated):
        raise Refused(f"run with the packaged runtime's own interpreter path {runtime / 'venv/bin/python'} and -IB "
                      "(not through a symlinked runtime path)")
    if any(S._overlap(a, b) for a, b in combinations((home, workspace, state, runtime, runner), 2)):
        raise Refused("profile, workspace, state, runtime and runner must be disjoint")
    info = runner.lstat()
    if (not stat.S_ISREG(info.st_mode) or not os.access(runner, os.X_OK)
            or info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022):
        raise Refused("runner must be a trusted executable")
    enrolled_only = getattr(args, "enrolled_only", False) is True
    learn_opening = getattr(args, "learn_opening", False) is True
    infer = getattr(args, "infer_personal", False) is True
    command = shlex.join([sys.executable, "-IB", str(ROUTER), "--config", str(state / "router.json"),
                          "--workspace", str(workspace), "--runner", str(runner)]
                         + (["--enrolled-only"] if enrolled_only else [])
                         + (["--infer-personal"] if infer else [])
                         + (["--learn-opening"] if learn_opening else []))
    desired = dict(version=1, enabled=True, workspace=str(workspace), codex_home=str(home),
                   engine_root=str(state / "engine"), user_scope=args.user_scope)
    # Explicit enrollment only: pinned in the trusted command and the binding; absent in older bindings (all children).
    if enrolled_only:
        desired["enrolled_only"] = True
    if learn_opening:
        desired["learn_opening"] = True
    # Opt-in personal inference for every routed child (engine infer_personal); absent in older bindings (off).
    if infer:
        desired["infer_personal"] = True
    # The trusted command pins the opt-in independently of writable state.
    if args.patch_excerpts:
        command += " --patch-excerpts"
        desired["patch_excerpts"] = True
    if args.outcomes:
        desired["outcomes_enabled"] = True
    if args.trials:
        desired["trial_enabled"] = True
    return desired, command, default


def group(event: str, command: str) -> dict:
    return {**({"matcher": S.MATCHERS[event]} if event in S.MATCHERS else {}),
            "hooks": [{"type": "command", "timeout": 30, "command": command}]}


def router_events(desired: dict) -> tuple[str, ...]:
    """This setup's events; S.EVENTS stays shared and unchanged."""
    opted = desired.get("outcomes_enabled") is True and desired.get("learn_opening") is True
    return (*S.EVENTS, *((POSTTOOL,) if opted else ()))


def plan(args: argparse.Namespace, state: Path, apply: bool) -> None:
    enabling = args.action == "enable"
    config = state / "router.json"
    manifest = state / "router-setup.json"
    record, stamp = S._read_json(manifest)
    old, config_stamp = S._read_json(config)
    if stamp is None:
        if not enabling or (state.exists() and any(p.name != "router.lock" for p in state.iterdir())):
            raise Refused("need a dedicated empty state directory for a new setup")
    elif (not isinstance(record, dict) or record.get("schema") != OWNER
          or not isinstance(record.get("binding"), dict) or not isinstance(record.get("command"), str)
          or not isinstance(record.get("created_events"), list)):
        raise Refused("unrecognized setup manifest")
    if enabling:
        desired, command, default = binding(args, state)
        if record and (record["binding"] != desired or record["command"] != command
                       or (record["default_profile"] and not (
                           args.allow_default_profile and args.acknowledge_cli_origin_not_human))):
            raise Refused("binding, command or default-profile acknowledgement differs from recorded setup")
    else:
        desired, command = record["binding"], record["command"]
    if ("patch_excerpts" in desired and (desired["patch_excerpts"] is not True
                                         or desired.get("outcomes_enabled") is not True)
            or command.endswith(" --patch-excerpts") != (desired.get("patch_excerpts") is True)
            or (isinstance(old, dict) and old.get("patch_excerpts") is not desired.get("patch_excerpts"))):
        raise Refused("patch excerpt consent mismatch")
    if (("enrolled_only" in desired and desired["enrolled_only"] is not True)
            or ("--enrolled-only" in shlex.split(command)) != (desired.get("enrolled_only") is True)
            or (isinstance(old, dict) and old.get("enrolled_only") is not desired.get("enrolled_only"))):
        raise Refused("enrollment mode mismatch")
    if (("infer_personal" in desired and desired["infer_personal"] is not True)
            or ("--infer-personal" in shlex.split(command)) != (desired.get("infer_personal") is True)
            or (isinstance(old, dict) and old.get("infer_personal") is not desired.get("infer_personal"))):
        raise Refused("personal inference mismatch")
    if (("learn_opening" in desired and desired["learn_opening"] is not True)
            or ("--learn-opening" in shlex.split(command)) != (desired.get("learn_opening") is True)
            or (isinstance(old, dict) and old.get("learn_opening") is not desired.get("learn_opening"))):
        raise Refused("opening learning mismatch")
    if desired.get("engine_root") != str(state / "engine"):
        raise Refused("state does not match the recorded binding")
    if config_stamp and (old not in (desired, dict(desired, enabled=False)) or config.stat().st_mode & 0o077):
        raise Refused("router.json differs from recorded binding or is not private")
    home = canonical(desired["codex_home"], "codex-home")
    directory(home)
    path = home / "hooks.json"
    raw, hooks_stamp = S._read_json(path)
    if raw is None and hooks_stamp:
        raise Refused("unexpected null hooks document")
    doc = S._hooks(raw, path)
    hooks = doc["hooks"]
    events = router_events(desired)
    installed = []
    for event, index, _, cmd in S._commands(doc):
        if cmd == command:
            if not record or event not in events or event in installed or hooks[event][index] != group(event, cmd):
                raise Refused("unowned, duplicate or modified router hook")
            installed.append(event)
    projects = state / "projects"
    for d in (projects, state / "engine"):
        if os.path.lexists(d):
            directory(d, private=True)
    if args.action == "status":
        registry, _ = S._registry(state / "engine")
        if registry and registry["user_scope"] != desired["user_scope"]:
            raise Refused("engine owner differs from recorded setup")
        count = sum(1 for d in projects.glob("auto-*") if not d.is_symlink()
                    and S._file_marker(d / "bridge.json") is not None)
        print(json.dumps(dict(enabled=bool(old and old["enabled"]), events=installed,
                              enrolled_only=desired.get("enrolled_only", False),
                              infer_personal=desired.get("infer_personal", False),
                              learn_opening=desired.get("learn_opening", False),
                              outcomes=desired.get("outcomes_enabled", False), trials=desired.get("trial_enabled", False),
                              patch_excerpts=desired.get("patch_excerpts", False),
                              enrolled_projects=len(registry["projects"]) if registry else 0, project_bridges=count,
                              trust=S._trust(home, path, doc, command))))
        return
    grown = False
    if enabling:
        foreign = any("universal_router.py" in c and c != command for *_, c in S._commands(doc))
        if foreign or S._competing(dict(doc=doc, hooks_path=path, home=home, root=Path(desired["workspace"])),
                                   {command}):
            raise Refused("possible competing Learning hook or unreadable configuration; no automatic replacement")
        if not record:
            record = dict(schema=OWNER, binding=desired, command=command, default_profile=default,
                          created_events=[e for e in events if e not in hooks])
        elif POSTTOOL in events and POSTTOOL not in hooks and POSTTOOL not in record["created_events"]:
            # Older manifest: record the newly created event so disable removes it again.
            record = dict(record, created_events=[*record["created_events"], POSTTOOL])
            grown = True
        for event in events:
            if event not in installed:
                hooks.setdefault(event, []).append(group(event, command))
    else:
        S._unregister(doc, command, record["created_events"])
    if not apply and args.apply:
        return  # Validate a new state before creating it. Print only the locked plan.
    print(json.dumps(dict(action=args.action, apply=apply, command=command, events=list(events),
                          enrolled_only=desired.get("enrolled_only", False),
                          infer_personal=desired.get("infer_personal", False),
                          learn_opening=desired.get("learn_opening", False),
                          outcomes=desired.get("outcomes_enabled", False), trials=desired.get("trial_enabled", False),
                          patch_excerpts=desired.get("patch_excerpts", False),
                          registered_before=installed, trust="Review exact commands in /hooks")))
    if not apply:
        return
    if enabling:
        if stamp is None or grown:
            S._write(manifest, record, stamp)
        for d in (state / "engine", projects):
            S._private_dir(d)
        if len(installed) != len(events):
            S._write(path, doc, hooks_stamp)
        if old != desired:
            S._write(config, desired, config_stamp)
    else:
        if old and old["enabled"]:
            S._write(config, dict(desired, enabled=False), config_stamp)
        if installed:
            S._write(path, doc, hooks_stamp)


def _journal(path: Path) -> list[dict] | None:
    """Never follow journal links. Only whole readable journals contribute."""
    stamp = S._stamp(path)
    if stamp is None:
        return None
    if path.lstat().st_nlink != 1:
        raise Refused("linked journal")
    result = S._rows(path)
    if not result or result[1] or S._stamp(path) != stamp:
        raise Refused("incomplete journal")
    return result[0]


def _personal_events(root: Path, config: dict, views: dict | None = None) -> tuple[str, list[dict]]:
    """The binding owner's own personal log, read-only: ("recorded", rows) or ("missing"/"invalid", [])."""
    from mnemostack.learning import _universal as engine

    try:
        store = engine._personal_dir(root, config["user_scope"])  # Never another scope's store.
        if not os.path.lexists(store.parent) or not os.path.lexists(store):
            return "missing", []
        for d in (store.parent, store):
            directory(d, private=True)
        events = _journal(store / "events.jsonl")
        if events is not None:
            if views is not None and any(row.get("type") == "practice_learned"
                                         and row.get("opening_offset") is not False
                                         and row.get("origin") in views and views[row["origin"]] is None
                                         for row in events):
                return "invalid", []
            events = engine._visible_events(store, events, views or {})
    except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError):
        return "invalid", []
    return ("missing", []) if events is None else ("recorded", events)


def _personal_practices(root: Path, config: dict, snapshot: tuple[str, list[dict]] | None = None) -> dict:
    """Current personal practices of the binding owner by origin, whatever the inference setting.

    Replayed once from the owner's personal log with the engine's own replay and origin rules; not per project.
    ``declared``: every version from the user's explicit personal change. ``inferred``: promoted by inference.
    ``unknown``: any other origin, including older records and explicit revisions of inferred content. Each is split
    into ``active``, ``suppressed`` (active, latest version suppressed) and ``revoked``. No IDs or text.
    """
    from mnemostack.learning import _universal as engine

    out: dict = dict(inference_enabled=config.get("infer_personal") is True)
    status, events = snapshot or _personal_events(root, config)
    if status != "recorded":
        return dict(out, status=status)
    try:
        origins = engine._personal_origins(events)
        counts = {kind: dict(active=0, suppressed=0, revoked=0) for kind in ("declared", "inferred", "unknown")}
        for pid, entry in engine._replay(events)[0].items():
            kind = origins.get(pid) if origins.get(pid) in ("declared", "inferred") else "unknown"
            if entry["status"] == "revoked":
                counts[kind]["revoked"] += 1
            elif entry["status"] == "active":
                counts[kind]["suppressed" if entry["versions"][-1].get("suppressed") else "active"] += 1
            else:
                raise ValueError("unexpected personal practice status")
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return dict(out, status="invalid")
    return dict(out, status="recorded", **counts)


def _personal_learning(root: Path, config: dict, snapshot: tuple[str, list[dict]] | None = None) -> dict:
    """Aggregate inferred personal learning of the binding owner's own personal store only; no IDs or text.

    Replayed read-only with the engine's own functions. ``disabled``: the binding does not infer. ``missing``: no
    personal store or log yet. ``invalid``: unsafe, linked, incomplete or malformed. Counts only with ``recorded``.
    """
    if config.get("infer_personal") is not True:
        return dict(status="disabled")
    from mnemostack.learning import _universal as engine

    status, events = snapshot or _personal_events(root, config)
    if status != "recorded":
        return dict(status=status)
    try:
        found = engine._candidates(events)
        supports = {(str(e["candidate_id"]), e["source"]) for e in events
                    if e["type"] in ("candidate", "candidate_support") and str(e.get("candidate_id", "")) in found}
        origins = engine._personal_origins(events)
        inferred = [entry for pid, entry in engine._replay(events)[0].items() if origins.get(pid) == "inferred"]
        active = [entry for entry in inferred if entry["status"] == "active"]
        return dict(status="recorded", candidates=len(found), support_events=len(supports),
                    open_candidates=sum(not c["promoted"] and not c["blocked"] for c in found.values()),
                    blocked_candidates=sum(c["blocked"] and not c["promoted"] for c in found.values()),
                    promoted_candidates=sum(c["promoted"] for c in found.values()),
                    active_inferred_practices=len(active),
                    suppressed_inferred_practices=sum(bool(e["versions"][-1].get("suppressed")) for e in active),
                    revoked_inferred_practices=sum(e["status"] == "revoked" for e in inferred))
    except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        return dict(status="invalid")


def _private_record(path: Path) -> dict | list:
    """An owner-only, unlinked record at a fixed name under a checked state directory."""
    info = path.lstat()
    if info.st_mode & 0o077 or info.st_nlink != 1:
        raise Refused("unsafe binding record")
    value, stamp = S._read_json(path)
    if not isinstance(value, (dict, list)) or S._stamp(path) != stamp:
        raise Refused("invalid binding record")
    return value


def _client_prompts(base: Path, project: Path, child: str, manifest: dict, name: str) -> list[dict] | None:
    """Historical binding only. Never resolve saved workspace, profile, binary, runner or config paths."""
    clients = project / "clients"
    path = project / f"{name}.json"
    logs = clients / S.U._digest("client", name, child)
    if os.path.lexists(clients):
        directory(clients, private=True)
    if not os.path.lexists(path):
        if os.path.lexists(logs):
            raise Refused("unbound client journal")
        return None
    import client_hook as client

    config = _private_record(path)
    identity = _private_record(project / "identity.json")
    binding = manifest["binding"]
    command = manifest["command"]
    if (not isinstance(identity, list) or len(identity) != 2 or any(type(n) is not int for n in identity)
            or not isinstance(command, str)):
        raise Refused("invalid router identity")
    pin = hashlib.sha256(json.dumps([binding, command, identity], sort_keys=True).encode()).hexdigest()
    if (not isinstance(config, dict) or config.get("schema") != client.SCHEMA or config.get("client") != name
            or config.get("enabled") is not True or config.get("project_root") != child
            or config.get("project") != project.name or config.get("router_pin") != pin
            or config.get("engine_root") != str(base / "engine") or "engine_socket" in config
            or config.get("state_directory") != str(clients)):
        raise Refused("unverified client binding")
    if "workspace_pin" in config:
        approval = _private_record(base / f"workspace-{name}.json")
        if (not isinstance(approval, dict) or approval.get("schema") != "learning-workspace-client/1"
                or approval.get("client") != name or approval.get("workspace") != binding["workspace"]
                or type(approval.get("enabled")) is not bool
                or approval.get("binding") != client._pin(dict(binding=binding, command=command))
                or config["workspace_pin"] != client._pin(dict(approval, enabled=True))
                or config.get("human_attribution") is not True
                or config.get("interactive_executable") != approval["interactive_executable"]
                or config.get("learn_opening", False) is not approval["learn_opening"]):
            raise Refused("unverified workspace client")
    if not os.path.lexists(logs):
        return []
    directory(logs, private=True)
    rows = _journal(logs / "prompts.jsonl") or []
    if any(row.get("client") != name or row.get("engine") != "local" for row in rows):
        raise Refused("unexpected client journal")
    return rows


def _add_prompts(bucket: dict, rows: list[dict]) -> bool:
    tally = S._prompts((rows, 0))
    bucket["invalid_records_or_sources"] += tally["unknown_arm_rows"]
    bucket["projects_checked"] += 1
    for row in rows:
        if row.get("arm") in ("treatment", "control") and S._count(row.get("elapsed_ms")) is not None:
            bucket["times"].append(row["elapsed_ms"])
    for key in bucket["prompts"]:
        bucket["prompts"][key] += sum(tally[arm][key] for arm in ("treatment", "control"))
    observed = any(tally[a]["prompts"] for a in ("treatment", "control"))
    bucket["projects_with_prompts"] += int(observed)
    return observed


def _project_practices(events: list[dict], counts: dict) -> None:
    """Add one project's current project and trial practices (engine replay, read-only) to ``counts``; no IDs or text.
    Personal practices are counted once from the personal store instead."""
    from mnemostack.learning import _universal as engine

    for entry in engine._replay(events)[0].values():
        scope = entry.get("scope", "project")
        if scope in ("project", "trial"):
            key = ("suppressed" if entry["versions"][-1].get("suppressed") else "active"
                   ) if entry["status"] == "active" else "revoked"
            counts[scope][key] += 1


def _conditional_choices(root: Path, project: str, events: list[dict]) -> int:
    """Count descriptive matches only. A successful retry must never stand in for a first attempt."""
    from collections import Counter

    from mnemostack.learning import _universal as engine
    from mnemostack.learning import universal_outcomes as outcomes
    from mnemostack.learning import universal_verification as verify

    decisions = [e for e in events if e["type"] == "decision"]
    identifiers = Counter(e["decision_id"] for e in decisions)
    turns = Counter((e["session_id"], e.get("turn_id")) for e in decisions)
    repeats = {(e["session_id"], e["turn_id"]) for e in events if e["type"] == "repeated_correction"}
    trials = {e["practice_id"]: e for e in events if e["type"] == "trial_started"}
    observed: dict = {}
    for event in events:
        if event["type"] == "observation":
            for result in event["results"]:
                observed.setdefault((event["decision_id"], result["id"]), []).append(result)
    selected = {}
    for d in decisions:
        turn = d["session_id"], d.get("turn_id")
        if (not turn[1] or d["arm"] != "treatment" or turns[turn] != 1 or turn in repeats
                or identifiers[d["decision_id"]] != 1 or d.get("deferred")):
            continue
        for item in d.get("conditional", ()):
            trial = trials.get(item["id"])
            results = observed.get((d["decision_id"], item["id"]), [])
            if not trial or trial["seq"] >= d["seq"] or len(results) != 1:
                continue
            result = results[0]
            spec = trial["provenance"]["measure"]
            if (trial["version"] == item["version"] == result["version"] == 1 and result.get("conditional") is True
                    and result.get("first_step") == "unknown" and result.get("first_uncertainty") == "condition_unproven"
                    and not result.get("first_gap") and spec.get("mode") == "conditional"
                    and spec.get("signal") == "recovery" and spec.get("choice")):
                selected.setdefault(turn, []).append((d, spec))
    if not selected:
        return 0
    folder = root / "universal_outcomes" / engine._project_dir(root, project).name
    if not os.path.lexists(folder.parent) or not os.path.lexists(folder):
        return 0
    for path in (folder.parent, folder):
        directory(path, private=True)
    rows = _journal(folder / "episodes.jsonl") or []
    bindings = Counter(verify._turn_key(r) for r in rows)
    episodes = Counter(r["episode"] for r in rows)
    matched = 0
    for row in rows:
        key = verify._turn_key(row)
        if (key not in selected or bindings[key] != 1 or episodes[row["episode"]] != 1 or len(selected[key]) != 1
                or row["turn_status"] != "complete" or row.get("task_complete") is not True
                or row["episode"] != outcomes._episode_id(row["session_id"], row["turn_id"])):
            continue
        d, spec = selected[key][0]
        if row["at"] < d["ts"] or hashlib.sha256(row["task"].encode()).hexdigest() != d["task_sha256"]:
            continue
        records = outcomes._row_records(outcomes._unattributed(row))
        op = spec["operation"]
        runs = [i for i, r in enumerate(records) if outcomes._in(r.operation, op)]
        if len(runs) != 1:
            continue
        first = runs[0]
        # Require the capture-time first-run marker and the same unique operation today.
        markers = [s for s in row["signals"] if s["kind"] == "first_run" and s["operation"] == op]
        if (len(markers) != 1 or markers[0]["at"] != [first, first]
                or markers[0]["session_id"] != key[0] or markers[0]["turn_id"] != row["turn_id"]
                or any(not p.startswith(("arg:", "step:")) for p in spec["choice"])
                or any(r.kind != "command" or not r.operation or not r.observed_success or type(r.exit_code) is not int
                       for r in records[:first + 1])):
            continue
        if (outcomes._scoped(records[first], op, spec.get("context", ()))
                and outcomes._has_choice(records, first, spec["choice"])):
            matched += 1
    return matched


def _first_uncertainty(events: list[dict], summary: dict) -> dict:
    """Keep engine denominators. Link reduction markers only to the same selected version and offer kind."""
    from mnemostack.learning import _universal as engine

    if "first_step_unknown" not in summary or "first_step_unknown" not in summary["conditional"]:
        return {}
    repeats = {(e["session_id"], e["turn_id"]) for e in events if e["type"] == "repeated_correction"}
    observed = {e["decision_id"]: {r["id"]: r for r in e["results"]}
                for e in events if e["type"] == "observation"}
    out = {}
    for kind, block in (("applicable", summary), ("conditional", summary["conditional"])):
        reduced = matched_unknown = 0
        for e in events:
            if (e["type"] != "decision" or e["arm"] != "treatment"
                    or (e.get("turn_id") and (e["session_id"], e["turn_id"]) in repeats)):
                continue
            for offer in e.get(kind, []):
                row = observed.get(e["decision_id"], {}).get(offer["id"])
                if (not row or row.get("version") != offer.get("version")
                        or row.get("conditional", False) is not (kind == "conditional")):
                    continue
                step = engine._step_key(row)
                reduced += step == "unknown" and row.get("first_gap") == "evidence_truncated"
                matched_unknown += step == "matched" and row.get("verdict") == "unknown"
        out[kind] = dict(steps=block["first_steps"], matched_with_unknown_verdict=matched_unknown,
                         reasons=block["first_step_unknown"], reduced=reduced,
                         unobserved=block["first_steps"]["missing"])
    return out


def _first_task(events: list[dict]) -> dict | None:
    """Keep only attribution metadata for the earliest recorded task, never search for a better offer."""
    from mnemostack.learning import _universal as engine

    first = next((e for e in events if e["type"] in ("decision", "opening_seen", *engine._LEARN_EVENTS)), None)
    if first is None:
        return None
    if first["type"] != "decision" or first.get("arm") != "treatment" or first.get("deferred"):
        return {}
    decision = first["decision_id"]
    seen = [e for e in events if e.get("decision_id") == decision]
    checked = bool(first.get("turn_id")) and any(
        e["type"] == "repeat_check" and e.get("arm") == "treatment"
        and e.get("session_id") == first.get("session_id") and e.get("prior_turn_id") == first["turn_id"]
        for e in events)
    offers = []
    for kind in ("applicable", "conditional"):
        for item in first.get(kind, []):
            pid, version = item["id"], item["version"]
            if not isinstance(pid, str) or not pid.startswith("u-"):
                continue
            observations = [r for e in seen if e["type"] == "observation" for r in e["results"]
                            if r.get("id") == pid and r.get("version") == version
                            and r.get("conditional", False) is (kind == "conditional")]
            step = engine._step_key(observations[0] if observations else None) if len(observations) <= 1 else "unknown"
            repeated = kind == "applicable" and any(
                e["type"] == "repeated_correction" and e.get("practice_id") == pid and e.get("version") == version
                and e.get("miss") == "delivery" and e.get("arm", "treatment") == "treatment" for e in seen)
            offers.append((pid, version, kind, step, repeated))
    # A positive link can also exist when nothing was selected. Keep no message text.
    unselected = [(e["practice_id"], e["version"], e["turn_id"], e.get("message_chars")) for e in seen
                  if e["type"] == "repeated_correction" and e.get("miss") in ("selection", "preselection")
                  and e.get("arm", "treatment") == "treatment" and e.get("session_id") == first.get("session_id")
                  and isinstance(e.get("turn_id"), str) and e["turn_id"]
                  and isinstance(e.get("practice_id"), str) and e["practice_id"].startswith("u-")
                  and type(e.get("version")) is int]
    opening = [e.get("items") for e in seen if e["type"] == "opening_repeats"]
    spans = {}
    if len(opening) == 1 and isinstance(opening[0], list) and 1 <= len(opening[0]) <= 4:
        for item in opening[0]:
            if (isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].startswith("u-")
                    and type(item.get("version")) is int and type(item.get("chars")) is int
                    and 3 <= item["chars"] <= 1000
                    and dict(id=item["id"], version=item["version"]) in first.get("judged", [])):
                spans[item["id"], item["version"]] = item["chars"]
        if len(spans) != len(opening[0]):
            spans = {}
    return dict(at=first.get("ts"), checked=checked, offers=offers, unselected=unselected, opening=spans)


def _first_transfer(tasks: dict, personal: tuple[str, list[dict]], enrolled: int,
                    *, detail: bool = False) -> dict:
    """Historical version and owner at selection time. Do not substitute today's version or binding."""
    status, events = personal
    result = dict(owner_status=status, projects_recorded=len(tasks), projects_unrecorded=enrolled - len(tasks),
                  treatment_decisions=0, projects_offered=0, unknown_origin=0, same_project=0,
                  applicable=0, conditional=0, checked_projects=0, repeat_projects=0,
                  first_steps=dict(matched=0, missed=0, not_applicable=0, unknown=0, missing=0))
    opening = dict(projects=0, practices=0, chars=0, selected=0)
    missed = dict(projects=0, messages=0, message_chars=0, unmeasured=0)
    for project, task in tasks.items():
        if not task:
            continue
        result["treatment_decisions"] += 1
        offered = applicable = repeated = False
        at = task["at"]

        def origin_for(pid, version):
            origin = None
            if type(at) in (int, float) and type(version) is int and version > 0:
                members = set()
                for row in events:
                    if type(row.get("ts")) not in (int, float) or row["ts"] >= at:
                        continue
                    if row.get("type") == "member":
                        member = row.get("project")
                        if not isinstance(member, str):
                            origin = None
                            break
                        if row.get("bound") is True:
                            members.add(member)
                        else:
                            members.discard(member)
                    if row.get("practice_id") != pid:
                        continue
                    if row.get("type") in ("practice_learned", "practice_revised", "practice_restored"):
                        source = row.get("origin")
                        origin = (source if type(row.get("version")) is int and row["version"] == version
                                  and isinstance(source, str) and source in members and not row.get("inferred")
                                  else None)
                    elif row.get("type") in ("practice_revoked", "suppressed"):
                        origin = None
                if project not in members:
                    origin = None
            return origin

        for pid, version, kind, step, repeat in task["offers"]:
            origin = origin_for(pid, version)
            if not origin:
                result["unknown_origin"] += 1
            elif origin == project:
                result["same_project"] += 1
            else:
                offered = True
                applicable |= kind == "applicable"
                repeated |= repeat
                result[kind] += 1
                result["first_steps"][step] += 1
        result["projects_offered"] += offered
        result["checked_projects"] += repeated or (applicable and task["checked"])
        result["repeat_projects"] += repeated
        if detail:
            spans = {key: size for key, size in task.get("opening", {}).items()
                     if (source := origin_for(*key)) and source != project}
            opening["projects"] += bool(spans)
            opening["practices"] += len(spans)
            opening["chars"] += sum(spans.values())
            opening["selected"] += len(spans.keys() & {(pid, v) for pid, v, *_ in task["offers"]})
            messages = {}
            for pid, version, turn, size in task.get("unselected", ()):
                source = origin_for(pid, version)
                if source and source != project:
                    sizes = messages.setdefault(turn, set())
                    if type(size) is int and size > 0:
                        sizes.add(size)
            missed["projects"] += bool(messages)
            missed["messages"] += len(messages)
            for sizes in messages.values():
                if len(sizes) == 1:
                    missed["message_chars"] += next(iter(sizes))
                else:
                    missed["unmeasured"] += 1
    if opening["projects"]:
        result["opening_repeats"] = opening
    if missed["messages"]:
        result["unselected_repeats"] = missed
    return result


def _by_signal(measures: list) -> dict:
    """Counts by the outcome a hypothesis or trial came from; an unreadable or unlisted origin is unknown."""
    counts = dict(total=len(measures), recovery=0, success=0, repeated_failure=0, unknown=0)
    names = dict(recovery="recovery", verified_change="success", verified_success="success",
                 repeated_failure="repeated_failure")
    for measure in measures:
        signal = measure.get("signal") if isinstance(measure, dict) else None
        counts[names.get(signal, "unknown") if isinstance(signal, str) else "unknown"] += 1
    return counts


def _scope_checks(logs: Path, proposed: dict, verdicts: list[dict]) -> dict | None:
    """Latest scope check per hypothesis and turn that no later verdict covers, or None without anything to show.
    A check is neither a verdict nor a success. ``unrecorded``: hypotheses whose checks are absent or unreadable."""
    counts: dict = dict.fromkeys(("total", "in", "out", "unclear", "unknown", "unrecorded"), 0)
    try:
        rows = _journal(logs / "scopes.jsonl") if os.path.lexists(logs) else None
        judged = {r["hypothesis_id"]: float(r["at"]) for r in verdicts}
        checks = {(r["hypothesis_id"], r["episode"]): (r["scope"], float(r["at"])) for r in rows or []}
        for (item, _), (scope, at) in checks.items():
            if item in proposed and at > judged.get(item, float("-inf")):
                counts["total"] += 1
                counts[scope if scope in ("in", "out", "unclear") else "unknown"] += 1
        seen = {item for item, _ in checks}
        counts["unrecorded"] = sum(item not in judged and item not in seen for item in proposed)
    except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        counts = dict(dict.fromkeys(counts, 0), unrecorded=len(proposed))
    return counts if counts["total"] or counts["unrecorded"] else None


def _workflow_outcomes(root: Path, project: str, events: list[dict]) -> dict:
    """One descriptive result per observed workflow turn. No inference about first action or delivery."""
    from mnemostack.learning import _universal as engine
    from mnemostack.learning import universal_outcomes as outcomes
    from mnemostack.learning import universal_workflow as miner
    from mnemostack.learning import universal_workflow_trial as workflow

    trials = {e["practice_id"]: e for e in events if e["type"] == "trial_started"
              and e["provenance"].get("measure", {}).get("mode") == workflow.MODE}
    if not trials:
        return {}
    selected, decisions, observations, repeats = {}, {}, {}, set()
    decision_ids = set()
    for e in events:
        if e["type"] == "observation":
            for row in e["results"]:
                observations.setdefault((e["decision_id"], row["id"]), []).append(row)
        elif e["type"] == "repeated_correction":
            repeats.add((e["session_id"], e["turn_id"]))
        elif e["type"] == "decision" and e.get("turn_id"):
            if e["decision_id"] in decision_ids:
                raise Refused("ambiguous decision")
            decision_ids.add(e["decision_id"])
            turn = e["session_id"], e["turn_id"]
            decisions[turn] = decisions.get(turn, 0) + 1
            if e["arm"] == "treatment" and not e.get("deferred"):
                for kind in ("applicable", "conditional"):
                    for item in e.get(kind, []):
                        if item["id"] in trials:
                            selected.setdefault(turn, []).append((e, item, kind == "conditional"))
    if not selected:
        return {}

    folder = root / "universal_outcomes" / engine._project_dir(root, project).name
    if not os.path.lexists(folder.parent) or not os.path.lexists(folder):
        return {"unknown": len(selected)}
    for path in (folder.parent, folder):
        directory(path, private=True)
    episodes, proposals = {}, {}
    for row in _journal(folder / "episodes.jsonl") or []:
        turn = row["session_id"], row.get("attribution_turn_id", row["turn_id"])
        episodes.setdefault(turn, []).append(row)
    for row in _journal(folder / "hypotheses.jsonl") or []:
        if row.get("event") == "proposed":
            h = row["hypothesis"]
            proposals.setdefault(h["hypothesis_id"], []).append(h)

    def result(turn, offers):
        if turn in repeats or decisions[turn] != 1 or len(offers) != 1:
            return "unknown"
        decision, item, conditional = offers[0]
        trial = trials[item["id"]]
        provenance = trial["provenance"]
        hid = provenance["hypothesis_id"]
        seen = observations.get((decision["decision_id"], item["id"]), [])
        if (decision.get("remote_observation_eligible") is False
                or len(seen) != 1 or seen[0].get("conditional", False) is not conditional
                or not trial["version"] == item["version"] == seen[0]["version"] == 1
                or len(proposals.get(hid, [])) != 1):
            return "unknown"
        h = proposals[hid][0]
        spec = h["measure"]
        if (h["project"] != project or spec != provenance["measure"]
                or trial["practice_id"] != "t-" + hashlib.sha256(f"{project}\0{hid}".encode()).hexdigest()[:12]
                or not trial["ts"] < decision["ts"]
                or any(h[k].strip() != trial[k] for k in ("statement", "applies_when", "criterion"))):
            return "unknown"
        if seen[0]["verdict"] == "not_applicable":
            return "not_applicable"
        if seen[0]["verdict"] not in ("followed", "violated") or len(episodes.get(turn, [])) != 1:
            return "unknown"
        row = episodes[turn][0]
        if (row["episode"] in provenance["supporting_episodes"] or row["episode"] in h["provenance"]["episodes"]
                or not decision["ts"] < row["at"]
                or row["episode"] != outcomes._episode_id(row["session_id"], row["turn_id"])
                or outcomes._screen_task(decision["task"]) != (row["task"], True)):
            return "unknown"
        # Recompute signals from screened records. Omission alone says nothing about scope.
        checked = outcomes._reanalysed(outcomes._unattributed(row))
        x = miner._example(checked)
        if x and list(x.checks) == spec["checks"]:
            label = miner._label(spec["roles"], x, spec["operation"])
            if label in ("support", "failed"):
                return "passed" if label == "support" else "failed"
        return miner.observed_group(spec["roles"], spec["checks"], checked)

    counts = dict.fromkeys(("passed", "failed", "group_passed", "group_failed", "not_applicable", "unknown"), 0)
    for turn, offers in selected.items():
        counts[result(turn, offers)] += 1
    return counts


def _portable_feedback(events: list[dict], project: str, owner: str) -> dict:
    """A subset of treatment offers. No new task, practice, correction or effort event."""
    from mnemostack.learning import _universal as engine

    refs, measured, withdrawals = {}, {}, set()
    openings = {}
    repeats = {(e["session_id"], e["turn_id"]) for e in events if e["type"] == "repeated_correction"}
    counts = {}
    for event in events:
        kind, key = event["type"], event.get("decision_id")
        if kind == "decision" and (ref := engine._method_receipt(event)):
            refs[key] = ref, (event.get("session_id"), event.get("turn_id")) in repeats
        elif kind == "decision" and event.get("method_change") and event.get("arm") == "treatment":
            # An opening withdrawal was judged but never offered. Match only the exact reviewed turn.
            ref = event["method_change"]
            pid = engine._projection_key(project, owner, ref["receipt"], ref["receipt_version"])
            if (key and not event.get("projected") and ref["id"] == pid and event.get("task_sha256")
                    and event.get("session_id") and event.get("turn_id")
                    and event["judged"].count(dict(id=pid, version=1)) == 1
                    and not any(r["id"] == pid for group in ("applicable", "conditional")
                                for r in event.get(group, []))):
                openings[key, event["session_id"], event["turn_id"], event["task_sha256"]] = ref
        elif kind in ("observation", "method_withdrawn"):
            if kind == "method_withdrawn" and event.get("opening") is True:
                ref = openings.get((key, event.get("session_id"), event.get("turn_id"), event.get("correction_digest")))
                if not ref:
                    continue
            elif key in refs:
                ref = refs[key][0]
            else:
                continue
            for row in event["results"] if kind == "observation" else [event]:
                if (row.get("method_receipt") != ref["receipt"]
                        or row.get("method_version") != ref["receipt_version"]):
                    continue
                if kind == "method_withdrawn":
                    turn = row["session_id"], row["turn_id"]
                    if row.get("scope") in ("project", "owner") and turn not in withdrawals:
                        withdrawals.add(turn)
                        _tally(counts.setdefault("withdrawals", {}), row["scope"])
                elif (row["id"] == ref["id"] and row["version"] == 1
                      and row.get("conditional", False) is (ref["selection"] == "conditional")):
                    measured.setdefault(key, []).append(row)
    for key, (ref, repeated) in refs.items():
        if repeated:
            continue
        _tally(counts.setdefault("offers", {}), ref["selection"])
        rows = measured.get(key, [])
        step = engine._step_key(rows[0] if rows else None) if len(rows) <= 1 else "unknown"
        _tally(counts.setdefault("steps", {}), step)
        if len(rows) == 1 and rows[0].get("regression") is True:
            counts["regressions"] = counts.get("regressions", 0) + 1
    return counts


def _edit_inputs(items: object) -> dict:
    """One optional block per pass. Ignore it as a whole on any mismatch, keeping ordinary pass counts."""
    if not isinstance(items, list) or not 1 <= len(items) <= 5:
        return {}
    fields = ("rows", "marked", "omitted", "clauses")
    flags = ("coverage", "destination")
    totals = dict.fromkeys(fields, 0)
    states = {key: dict.fromkeys(("included", "omitted", "absent"), 0) for key in flags}
    for item in items:
        if (not isinstance(item, dict) or set(item) != set(fields + flags)
                or not all(type(item[k]) is int for k in fields)
                or not 4 <= item["rows"] <= 6  # Two or three sources, reserve, later support, bounded by _MAX_OCCURRENCES.
                or not all(0 <= item[k] <= item["rows"] for k in fields[1:])
                or (item["marked"] and item["omitted"])  # The pre-edit positions are kept or dropped together.
                or not all(isinstance(item[k], str) and item[k] in states[k] for k in flags)
                or (not item["clauses"] and item["coverage"] != "absent")):
            return {}
        for k in fields:
            totals[k] += item[k]
        for k in flags:
            states[k][item[k]] += 1
    return dict(edit_inputs=dict(attempts=len(items), **totals, **states))


def _portable_passes(rows: list[dict]) -> dict:
    import router_summary as summary

    counts = dict(passes=len(rows), calls=0, admitted=0, refused=0, negative=0, reasons={})
    for row in rows:
        calls = S._count(row.get("calls"))
        if calls is None or calls > 5:
            raise Refused("invalid method review counts")
        counts["calls"] += calls
        if "edit_inputs" in row:
            _merge(counts, _edit_inputs(row["edit_inputs"]))
        status = row.get("status")
        if status == "admitted":
            counts["admitted"] += 1
            continue
        if status == "review_negative":
            counts["negative"] += 1
            code = row.get("review")
            if row.get("stage") == "confirmation" and isinstance(code, str):
                code = "confirmation_" + code
        else:
            counts["refused"] += status == "admission_refused"
            code = status
        code = row.get("blocked") or code
        reason = code if isinstance(code, str) and code in summary.METHOD_REASONS else "unknown"
        counts["reasons"][reason] = counts["reasons"].get(reason, 0) + 1
    return counts


def _method_outcomes(root: Path, project: str, events: list[dict]) -> dict:
    """Descriptive same-turn evidence for applicable method selections with no clear first step.
    Only read existing journals. In particular, the engine's _store and _locked helpers write.
    """
    from mnemostack.learning import _universal as engine
    from mnemostack.learning import universal_outcomes as outcomes
    from mnemostack.learning import universal_success as success

    trials = {e["practice_id"]: e for e in events if e["type"] == "trial_started"
              and e["provenance"].get("measure", {}).get("mode") == "method"}
    if not trials:
        return {}
    observed = {(e["decision_id"], r["id"]): r for e in events if e["type"] == "observation"
                for r in e["results"]}
    repeats = {(e["session_id"], e["turn_id"]) for e in events if e["type"] == "repeated_correction"}
    selected = []
    for d in events:
        if d["type"] != "decision" or d["arm"] != "treatment" or not d.get("turn_id"):
            continue
        turn = d["session_id"], d["turn_id"]
        if turn in repeats:
            continue
        for item in d["applicable"]:
            trial = trials.get(item["id"])
            step = engine._step_key(observed.get((d["decision_id"], item["id"])))
            if trial and step in ("missing", "unknown") and trial["version"] == item["version"] == 1:
                selected.append((turn, trial))
    if not selected:
        return {}

    counts = dict.fromkeys(("passed", "failed", "irrelevant", "absent", "ungrounded", "legacy", "unchecked"), 0)
    folder = root / "universal_outcomes" / engine._project_dir(root, project).name
    if not os.path.lexists(folder.parent) or not os.path.lexists(folder):
        return {"unchecked": len(selected)}
    for path in (folder.parent, folder):
        directory(path, private=True)

    def index(name, key):
        rows = _journal(folder / name) or []
        result = {key(r): r for r in rows}
        if len(rows) != len(result):
            raise Refused("ambiguous method evidence")
        return result

    by_turn: dict = {}
    for row in _journal(folder / "episodes.jsonl") or []:
        # A remote attribution ID, when present, is the preflight key instead of the native ID.
        turn = row["session_id"], row.get("attribution_turn_id") or row["turn_id"]
        by_turn.setdefault(turn, []).append(row)
    methods = {}
    for row in _journal(folder / "hypotheses.jsonl") or []:
        if row.get("event") == "proposed":
            h = row["hypothesis"]
            if h["hypothesis_id"] in methods:
                raise Refused("ambiguous method")
            methods[h["hypothesis_id"]] = h
    labels = index(success._LABELS, lambda r: (r["key"], r["episode"]))
    evidence = index(success._EVIDENCE, lambda r: r["episode"])
    checker = success.fingerprint()

    def result(turn, trial):
        hid = trial["provenance"]["hypothesis_id"]
        h = methods.get(hid)
        if (not h or h["project"] != project or h["measure"] != trial["provenance"]["measure"]
                or any(h[k].strip() != trial[k] for k in ("statement", "applies_when", "criterion"))
                or len(by_turn.get(turn, ())) != 1):
            return "unchecked"
        row = by_turn[turn][0]
        eid = row["episode"]
        label, edit = labels.get((hid, eid)), evidence.get(eid)
        if (not label or not edit or row["turn_status"] != "complete"
                or eid != outcomes._episode_id(row["session_id"], row["turn_id"])
                or edit["session_id"] != turn[0] or edit["at"] != row["at"]):
            return "unchecked"
        if label.get("checker") != checker:
            return "legacy"
        if not all(type(label.get(k)) is bool for k in ("relevant", "applies", "grounded")):
            return "unchecked"
        if not label["relevant"]:
            return "irrelevant"
        if not label["applies"]:
            return "absent"
        cited = label.get("cited")
        if not label["grounded"] or not cited or not set(cited) <= success._numbered(edit)[1]:
            return "ungrounded"
        records = outcomes._row_records(outcomes._unattributed(row))
        signals = outcomes.extract_signals(records, session_id=turn[0], turn_id=row["turn_id"], turn_status="complete")
        checks = [s for s in signals if s.kind in success._KINDS]
        if (not any(outcomes._check_matches(records, s, h["measure"]["operation"]) for s in checks)
                or [(s.kind, s.operation) for s in checks] != [(s["kind"], s["operation"]) for s in edit["checks"]]):
            return "unchecked"
        return "passed" if all(s.kind == "verified_change" for s in checks) else "failed"

    for turn, trial in selected:
        counts[result(turn, trial)] += 1
    return counts


def _proposal_rejections(rows: list[dict]) -> dict:
    """Count each recorded non-acceptance once, separating positive-method validation from judge decisions."""
    from router_summary import (POSITIVE_REASONS, POSITIVE_REFUSALS, PROCEDURE_REASONS, PROCEDURE_REFUSALS,
                                RECOVERY_REASONS, WORKFLOW_REASONS)

    workflow = dict.fromkeys(("total", *WORKFLOW_REASONS), 0)
    recovery = dict.fromkeys(("total", *RECOVERY_REASONS), 0)
    positive = dict.fromkeys(("total", *POSITIVE_REASONS), 0)
    refused = dict.fromkeys(("total", *POSITIVE_REFUSALS), 0)
    procedure = dict.fromkeys(("total", *PROCEDURE_REASONS), 0)
    declined = dict.fromkeys(("total", *PROCEDURE_REFUSALS), 0)
    for row in rows:
        if row.get("procedure") is True:
            result = row.get("result")
            if result == "rejected_by_judge":
                code = row.get("category")
                detail = row.get("diagnostic")
                if code == "unsupported" and isinstance(detail, dict):
                    cause = detail.get("cause")
                    if cause in ("disagreement", "unclear_role"):
                        code = "unsupported_" + cause
                procedure["total"] += 1
                procedure[code if code in PROCEDURE_REASONS else "unspecified"] += 1
            elif result != "accepted":
                if isinstance(result, str) and result.startswith("judge_unparseable:"):
                    result = "judge_unparseable"
                declined["total"] += 1
                declined[result if result in PROCEDURE_REFUSALS else "unspecified"] += 1
            continue
        # Workflow also has shown, recovery also category.
        if "workflow_family" not in row and "category" in row and isinstance(row.get("shown"), list):
            result = row.get("result")
            if result == "rejected_by_judge":
                positive["total"] += 1
                reason = row["category"]
                positive[reason if reason in POSITIVE_REASONS else "unspecified"] += 1
            elif result in POSITIVE_REFUSALS:
                refused["total"] += 1
                refused[result] += 1
            continue
        if row.get("result") != "rejected_by_judge":
            continue
        if "workflow_family" in row:
            workflow["total"] += 1
            reasons = row.get("workflow_reasons")
            if not isinstance(reasons, list) or not reasons:
                reasons = ["unknown"]
            for code in {r if r in WORKFLOW_REASONS else "unknown" for r in reasons}:
                workflow[code] += 1
        elif "category" in row and "shown" not in row:
            # Positive-method proposals also write category, always with shown episode ids.
            recovery["total"] += 1
            code = row["category"]
            recovery[code if code in RECOVERY_REASONS else "unknown"] += 1
    return dict(workflow_rejections=workflow, corroborated_recovery_rejections=recovery,
                positive_rejections=positive, positive_refusals=refused,
                procedure_rejections=procedure, procedure_refusals=declined)


def _count_condition(counts: dict, value: object) -> None:
    """One recorded verdict per refusal. Cited parts can be incomplete and never add refusals."""
    parts = ("task", "pre_edit_code", "unclear")
    if not isinstance(value, dict) or set(value) != {"verdict", *parts}:
        return
    verdict = value["verdict"]
    if (verdict not in ("full", "need_only")
            or any(type(value[k]) is not int or value[k] < 0 for k in parts)
            or not 1 <= sum(value[k] for k in parts) <= 4
            or (verdict == "full" and (value["pre_edit_code"] or value["unclear"]))):
        return
    counts["total"] += 1
    counts[verdict] += 1
    for k in parts:
        counts[k] += value[k]


def _edit_rejections(rows: list[dict]) -> dict:
    """Count method outcomes once. A group result summarizes its children, even on partial acceptance."""
    from router_summary import EDIT_BEFORE, EDIT_CONSTRAINTS, EDIT_GAPS, EDIT_HOLDOUT, EDIT_REASONS, EDIT_REFUSALS

    before = dict.fromkeys(("total", *EDIT_BEFORE), 0)
    conditions = dict(total=0, full=0, need_only=0, task=0, pre_edit_code=0, unclear=0)
    gaps = dict.fromkeys(("total", *EDIT_GAPS), 0)
    constraints = dict.fromkeys(("total", *EDIT_CONSTRAINTS), 0)
    rejected = dict.fromkeys(("total", *EDIT_REASONS), 0)
    held = dict.fromkeys(("total", *EDIT_HOLDOUT), 0)
    other = dict.fromkeys(("total", *EDIT_REFUSALS), 0)
    for row in rows:
        methods = row.get("methods", [row])
        if not isinstance(methods, list) or not 1 <= len(methods) <= 2:
            methods = [{}]
        for method in methods:
            result = method.get("result") if isinstance(method, dict) else None
            if result == "accepted":
                continue
            if result in ("rejected_by_judge", "generic"):
                counts = rejected
                reason = method.get("reason_code")
                code = reason if reason in EDIT_REASONS else "unknown"
                source = method.get("constraint_source")
                if code != "unknown" and isinstance(source, str) and source in EDIT_CONSTRAINTS:
                    constraints["total"] += 1
                    constraints[source] += 1
            elif isinstance(result, str) and result.partition(":")[0] == "held_out_not_supported":
                counts = held
                # A difference in incidental details is a modifier of this refusal, never a second vote.
                reason = result.removesuffix(":specifics_differ").partition(":")[2]
                code = reason if reason in EDIT_HOLDOUT else "unknown"
                gap, episode = method.get("grounding_gap"), method.get("held_out")
                if (code == "ungrounded" and isinstance(episode, str) and episode.strip()
                        and isinstance(gap, str) and gap in EDIT_GAPS):
                    gaps["total"] += 1
                    gaps[gap] += 1
                evidence = method.get("before_gap")
                if code == "not_relevant" and isinstance(episode, str) and episode.strip():
                    if isinstance(evidence, str) and evidence in EDIT_BEFORE:
                        before["total"] += 1
                        before[evidence] += 1
                    if evidence != "conflict":
                        _count_condition(conditions, method.get("condition_evidence"))
            else:
                counts = other
                reason = result.partition(":")[0] if isinstance(result, str) else None
                code = reason if reason in EDIT_REFUSALS else "unknown"
            counts["total"] += 1
            counts[code] += 1
    out = dict(edit_rejections=rejected, edit_holdout_refusals=held, edit_other_refusals=other)
    if gaps["total"]:
        out["edit_grounding_gaps"] = gaps
    if before["total"]:
        out["edit_before_gaps"] = before
    if conditions["total"]:
        out["edit_condition_evidence"] = conditions
    if constraints["total"]:  # Older refusals carry no attribution, even for an otherwise known reason.
        out["edit_constraint_sources"] = constraints
    return out


def _within_support(rows: list[dict]) -> dict:
    """Latest recorded support blockers only, one per draft. Never reconstruct past reasons from unit counts."""
    from router_summary import WITHIN_SUPPORT

    latest = {row["seed"]: row["reason"] for row in rows}
    counts = {key: 0 for key, _ in WITHIN_SUPPORT}
    for reason in latest.values():
        if reason in counts:
            counts[reason] += 1
    return dict(total=sum(counts.values()), **counts)


def _project_progress(root: Path, project: str, recorded: dict | None = None) -> dict | None:
    """One project's shared engine evidence, or None. Avoids the engine's store helpers: they create directories."""
    from mnemostack.learning import _universal as engine
    from mnemostack.learning import universal_outcomes as outcomes

    store = engine._project_dir(root, project)
    logs = root / "universal_outcomes" / store.name
    kept = {}
    stages = ("episodes", "hypotheses", "verifications", "judgements", "success_judgements", "within_session")
    for folder, names in ((store, ("events",)), (logs, stages)):
        present = os.path.lexists(folder.parent) and os.path.lexists(folder)
        for d in (folder.parent, folder) if present else ():
            directory(d, private=True)
        for name in names:
            if name == "events" and recorded is not None:
                if project not in recorded:
                    raise Refused("invalid project journal")
                kept[name] = recorded[project]
            else:
                kept[name] = _journal(folder / f"{name}.jsonl") if present else None
    if all(rows is None for rows in kept.values()):
        return None
    turns = dict(total=0, recovery=0, success=0, repeated_failure=0, other=0)
    for row in kept["episodes"] or []:
        kinds = {s["kind"] for s in outcomes._reanalysed(outcomes._unattributed(row))["signals"]}
        found = [key for key, wanted in (("recovery", {"recovery"}),
                                         ("success", {"verified_change", "verified_success"}),
                                         ("repeated_failure", {"repeated_failure"})) if kinds & wanted]
        for key in ("total", *(found or ["other"])):
            turns[key] += 1
    proposals = {r["hypothesis"]["hypothesis_id"]: r["hypothesis"] for r in kept["hypotheses"] or []
                 if r.get("event") == "proposed"}
    proposed = {key: h.get("measure") for key, h in proposals.items()}
    latest = {r["hypothesis_id"]: r["status"] for r in kept["verifications"] or []}
    verdicts = dict.fromkeys(_VERDICTS, 0)
    for item in proposed:
        status = latest.get(item, "not_recorded")
        verdicts[status if status in _VERDICTS else "unknown"] += 1
    events = kept["events"] or []
    trials = {e["practice_id"]: e["provenance"].get("measure") for e in events if e["type"] == "trial_started"}
    # A stage whose own journal is absent is left out: unknown, never zero.
    out: dict = {}
    if any(kept[name] is not None for name in ("episodes", "hypotheses", "verifications")):
        out.update(turns=turns, hypotheses=_by_signal(list(proposed.values())), verification=verdicts)
        # Same project-local IDs as the proposal counts. No label or excerpt access.
        incompatible = dict(total=0, different=0, missing_or_invalid=0)
        checker = None
        for key, measure in proposed.items():
            if (not isinstance(measure, dict) or measure.get("mode") != "method"
                    or measure.get("signal") != "verified_change"):
                continue
            if checker is None:
                from mnemostack.learning import universal_success

                checker = universal_success.fingerprint()
            proof = proposals[key].get("provenance")
            stamp = proof.get("success_engine") if isinstance(proof, dict) else None
            if stamp != checker:
                valid = isinstance(stamp, str) and re.fullmatch("[0-9a-f]{64}", stamp)
                incompatible["different" if valid else "missing_or_invalid"] += 1
                incompatible["total"] += 1
        if incompatible["total"]:
            out["edit_incompatible_proofs"] = incompatible
        checks = _scope_checks(logs, proposed, kept["verifications"] or [])
        if checks:
            out["scope_checks"] = checks
    if kept["within_session"] is not None:
        out["within_support"] = _within_support(kept["within_session"])
    if kept["judgements"] is not None:
        out.update(_proposal_rejections(kept["judgements"]))
    if kept["success_judgements"] is not None:
        out.update(_edit_rejections(kept["success_judgements"]))
    if kept["events"] is not None:
        out.update(trials_started=_by_signal(list(trials.values())),
                   engine_events=dict(decisions=sum(e["type"] == "decision" for e in events),
                                      observations=sum(e["type"] == "observation" for e in events)))
    return out


def _outcome_progress(root: Path, projects: list[str], recorded: dict | None = None) -> dict:
    """Read-only totals from recorded turns to trials in the shared engine; no text or IDs. Local and socket clients
    write the same journals without an origin, so they are counted together. A project counts whole or not at all."""
    out: dict = dict(projects_recorded=0, projects_missing=0, projects_invalid=0)
    for project in projects:
        try:
            found = _project_progress(root, project, recorded)
        except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError,
                RecursionError):
            out["projects_invalid"] += 1
            continue
        if found is None:
            out["projects_missing"] += 1
            continue
        out["projects_recorded"] += 1
        for stage, counts in found.items():
            totals = out.setdefault(stage, dict(dict.fromkeys(counts, 0), projects=0))
            totals["projects"] += 1
            for key, value in counts.items():
                totals[key] += value
    return out


def _partial_recoveries(root: Path, projects: list[str]) -> dict:
    """Read-only count of kept partial recoveries, apart from outcome progress; no text or IDs. An absent journal is
    not an unreadable one. A journal with any malformed row adds only to ``projects_invalid``."""
    from mnemostack.learning import _universal as engine

    out = dict(projects_recorded=0, projects_missing=0, projects_invalid=0, recoveries=0)
    for project in projects:
        try:
            logs = root / "universal_outcomes" / engine._project_dir(root, project).name
            present = os.path.lexists(logs.parent) and os.path.lexists(logs)
            for d in (logs.parent, logs) if present else ():
                directory(d, private=True)
            rows = _journal(logs / "partial_recoveries.jsonl") if present else None
            seen = {row["episode"] for row in rows or []}
            if len(seen) != len(rows or []) or any(
                    not isinstance(row["episode"], str) or row["turn_status"] != "partial" or not row["signals"]
                    or any(signal["kind"] != "recovery" for signal in row["signals"]) for row in rows or []):
                raise Refused("malformed partial recovery")
        except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            out["projects_invalid"] += 1
            continue
        out["projects_missing" if rows is None else "projects_recorded"] += 1
        out["recoveries"] += len(rows or [])
    return out


_WORD = re.compile(r"[a-z][a-z0-9_]{0,40}")  # engine identifiers only; anything else counts as "other"
_EFFORT_ROWS = ("practice_learned", "practice_revised", "practice_revoked", "personal_evidence")
_EFFORT_SIZES = ("message_chars", "grounded_chars", "spans", "unmatched")  # engine user_effort fields
_REMOTE = {"learning-remote-engine/1": "socket", "learning-remote-router/1": "alias router"}


def _word(value: object) -> str:
    return value if isinstance(value, str) and _WORD.fullmatch(value) else "other"


def _tally(counts: dict, value: object) -> None:
    key = _word(value)
    counts[key] = counts.get(key, 0) + 1


def _detail_project(root: Path, store: Path, logs: Path, events: list) -> dict:
    """One project's learning detail, merged whole or not at all. Counts and engine identifiers only: no text, IDs,
    paths or quotes.
    The caller has validated ``events``; side journals are read whole or the project counts as invalid."""
    rows = {}
    outcomes = root / "universal_outcomes" / store.name
    for name, path in (("refusals", store / "refusals.jsonl"), ("steering", logs / "steering.jsonl"),
                       ("drafts", outcomes / "outcome_drafts.jsonl")):
        present = os.path.lexists(path.parent)
        if present:
            directory(path.parent, private=True)
        rows[name] = _journal(path) if present else None
    detail = _learning_detail()
    learned, withdrawn, late = detail["learned"], detail["withdrawn"], detail["late"]
    late_decisions = set()
    measured: dict = {}
    changes, openings = set(), set()
    # Multiple practice links can refer to one screened message, even when a change was refused.
    repeats: dict[tuple, set[int]] = {}
    for e in events:
        kind = e["type"]
        key = (e.get("session_id"), e.get("turn_id"))
        if kind in _EFFORT_ROWS and isinstance(e.get("evidence_quote"), str) and isinstance(key[0], str):
            changes.add(key)
        if kind == "user_effort":
            if (e.get("source") not in ("opening", "followup") or key in measured or not all(
                    type(e.get(k)) is int and e[k] >= 0 for k in _EFFORT_SIZES)):
                raise Refused("invalid effort record")
            measured[key] = e
        elif kind == "practice_learned":
            learned["project"] += 1
            learned["from_correction" if e.get("correction") else "from_other_evidence"] += 1
            learned["linked_personal_candidate"] += bool(e.get("candidate"))
        elif kind == "personal_evidence" and e.get("change") == "practice_learned":
            learned["personal_from_project"] += 1
        elif kind == "practice_revoked":
            withdrawn["owner" if e.get("owner_action") else "replaced" if e.get("replaced_by")
                      else "correction" if e.get("correction") else "other"] += 1
        elif kind == "owner_revoked":
            withdrawn["owner_personal"] += 1
        elif kind == "suppressed":
            _tally(detail["suppressed"], e.get("reason"))
        elif kind == "one_off":
            detail["effort"]["one_off_corrections"] += 1
        elif kind == "repeat_check":
            detail["effort"]["followups_checked"] += 1
        elif kind == "opening_seen":
            detail["effort"]["openings_seen"] += 1
            openings.add(key)
        elif kind == "opening_committed":
            detail["effort"]["openings_learned"] += 1
        elif kind == "change_unconfirmed":
            detail["effort"]["changes_unconfirmed"] += 1
        elif kind == "repeated_correction":
            sizes = repeats.setdefault((key, e.get("arm", "treatment")), set())
            size = e.get("message_chars")
            if type(size) is int and size > 0:
                sizes.add(size)
            _tally(detail["repeat_misses"], e.get("miss") if e.get("arm", "treatment") == "treatment" else "control")
        elif kind == "decision":
            detail["decisions"]["total"] += 1
            detail["decisions"]["applicability_unknown"] += bool(e.get("unknown"))
            detail["decisions"]["control"] += e.get("arm") == "control"
        elif kind == "posttool_offer":
            late_decisions.add(e.get("decision_id"))
            late["versions"] += len(e.get("offered") or [])
        elif kind == "posttool_harm":
            for item in e.get("results") or []:
                late["rows"] += 1
                late["harm"] += item.get("regression") is True
        elif kind == "observation":
            for item in e.get("results") or []:
                detail["assessed"]["rows"] += 1
                _tally(detail["assessed"]["first_step"], item.get("first_step"))
                detail["assessed"]["regression"] += item.get("regression") is True
    late["decisions"] = len(late_decisions)
    effort = detail["user_effort"]
    for key, row in measured.items():
        block = effort[row["source"]]
        block["messages"] += 1
        for size in _EFFORT_SIZES:
            block[size] += row[size]
    for key in changes - set(measured):
        effort["opening" if key in openings else "followup"]["unmeasured"] += 1
    effort["repeats"] = dict(treatment=sum(arm == "treatment" for _, arm in repeats),
                             control=sum(arm == "control" for _, arm in repeats))
    for (key, arm), sizes in repeats.items():
        if arm not in effort["repeat_sizes"]:
            continue
        overlap = key in changes or key in measured
        block = effort["repeat_sizes"][arm]["with_change" if overlap else "repeat_only"]
        # An older link may have a measured change on that very message. Never guess between conflicting sizes.
        if key in measured and measured[key]["message_chars"] > 0:
            sizes.add(measured[key]["message_chars"])
        if len(sizes) == 1:
            block["messages"] += 1
            block["message_chars"] += next(iter(sizes))
        else:
            block["unmeasured"] += 1
    for row in rows["refusals"] or []:
        _tally(detail["refusals"].setdefault(_word(row.get("phase")), {}), row.get("reason"))
        if row.get("phase") == "portable" and row.get("reason") == "no_evidence":
            from mnemostack.learning import _universal as engine

            code = row.get("detail")
            _tally(detail.setdefault("portable_no_evidence", {}),
                   code if code in engine._PORTABLE_DETAILS else "unspecified")
        if row.get("phase") == "scope":
            from mnemostack.learning import _universal as engine

            reason, code = _word(row.get("reason")), row.get("detail")
            if reason in engine._STANDING_DETAILS:
                counts = detail.setdefault("standing_checks", {}).setdefault(reason, {})
                _tally(counts, code if code in engine._STANDING_DETAILS[reason] else "unspecified")
    for row in rows["steering"] or []:
        _tally(detail["steering"], row.get("result"))
    for row in rows["drafts"] or []:
        _tally(detail["drafts"], row.get("result"))
    for name, journal in rows.items():
        detail["journals"][name] += journal is not None
    return detail


def _merge(total: dict, part: dict) -> None:
    for key, value in part.items():
        if isinstance(value, dict):
            _merge(total.setdefault(key, {}), value)
        else:
            total[key] = total.get(key, 0) + value


def _learning_detail() -> dict:
    return dict(projects=0, projects_invalid=0,
                learned=dict(project=0, from_correction=0, from_other_evidence=0, linked_personal_candidate=0,
                             personal_from_project=0),
                withdrawn=dict(correction=0, owner=0, replaced=0, other=0, owner_personal=0), suppressed={},
                refusals={}, steering={}, drafts={}, repeat_misses={},
                effort=dict(followups_checked=0, one_off_corrections=0, openings_seen=0, openings_learned=0,
                            changes_unconfirmed=0),
                decisions=dict(total=0, applicability_unknown=0, control=0),
                assessed=dict(rows=0, first_step={}, regression=0),
                late=dict(decisions=0, versions=0, rows=0, harm=0),
                user_effort=dict(repeats=dict(treatment=0, control=0),
                                 repeat_sizes={arm: {k: dict(messages=0, message_chars=0, unmeasured=0)
                                                     for k in ("repeat_only", "with_change")}
                                               for arm in ("treatment", "control")}, **{
                    source: dict(messages=0, unmeasured=0, **dict.fromkeys(_EFFORT_SIZES, 0))
                    for source in ("opening", "followup")}),
                journals=dict(refusals=0, steering=0, drafts=0))


def _remote_sessions(state: Path, paths: list[str]) -> list[dict]:
    """Session markers of named remote learning servers bound to this router state. Counts files only."""
    out = []
    for value in paths:
        item = dict(client="unknown", kind="unknown", sessions=None)
        try:
            path = canonical(value, "remote-server")
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
                raise Refused("unsafe remote config")
            data = json.loads(path.read_bytes()[:65536])
            kind = _REMOTE.get(data.get("schema"))
            if kind is None or data.get("router_state") != str(state):
                raise Refused("not bound to this router")
            client = data.get("client", "claude-code")
            item.update(kind=kind, client=client if client in ("claude-code", "antigravity") else "other")
            folder = Path(data["state_directory"]) if data.get("learning") is True else None
            if folder is None or not os.path.lexists(folder):
                item["sessions"] = 0 if folder else None
            else:
                directory(folder, private=True)
                count = 0
                for sub in folder.iterdir():
                    marks = sub / "sessions"
                    if sub.is_symlink() or not sub.is_dir() or not os.path.lexists(marks):
                        continue
                    directory(marks, private=True)
                    count += sum(1 for f in marks.iterdir() if f.suffix == ".json" and not f.is_symlink())
                item["sessions"] = count
        except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError):
            item["sessions"] = "invalid"
        out.append(item)
    return out


def report(state: Path, *, summary_extra: bool = False, remote_servers: tuple = ()) -> dict:
    """Read fixed local journal names only. No hooks, profiles, shared observations or project files.

    ``summary_extra`` (``--summary`` only) adds router opt-in flags, current project practice counts, shared
    engine outcome progress and partial recoveries; the default JSON is unchanged."""
    from mnemostack.learning import _universal as engine

    directory(state, private=True)
    root, projects = state / "engine", state / "projects"
    for d in (root, projects):
        directory(d, private=True)
    manifest, _ = S._read_json(state / "router-setup.json")
    config, _ = S._read_json(state / "router.json")
    registry, _ = S._registry(root)
    if (manifest["schema"] != OWNER or dict(config, enabled=True) != manifest["binding"]
            or config["engine_root"] != str(root) or (registry and registry["user_scope"] != config["user_scope"])
            or (not registry and (any(root.iterdir()) or any(projects.iterdir())))):
        raise Refused("unverified enrollment")
    entries = registry["projects"] if registry else {}
    remote = {}
    eligibility = None
    uncertainty = {}
    if summary_extra:
        # Older pinned report engines cannot split permission. Omit this optional view there.
        if hasattr(engine, "_observation_class"):
            eligibility = {key: dict(eligible=0, guidance_only=0, unknown=0)
                           for key in ("missing_verdicts", "applicable_turns", "unchecked_turns")}
            if hasattr(engine, "_OBSERVATION_REASONS"):
                eligibility["guidance_reasons"] = {key: {} for key in eligibility}
        import remote_engine
        remote = {name: dict(prepared=0, offered=0, withheld=0, recorded=0, invalid=0)
                  for name in remote_engine.CLIENTS}
    observed = dict(prompts=0, usage=0, events=0)
    prompts = dict(prompts=0, offered=0, withheld=0, offered_unknown=0, withheld_unknown=0)
    clients = {name: dict(prompts=prompts.copy(), times=[], projects_checked=0, projects_with_prompts=0,
                          invalid_records_or_sources=0) for name in ("codex", "claude-code", "antigravity")}
    elapsed: list[int] = []
    costs = {k: dict(calls=0, input_tokens=0, output_tokens=0) for k in ("selection", "background")}
    verification = dict(jobs=0, calls=0, input_tokens=0, output_tokens=0)
    capture = dict(jobs=0, no_native=0, unproven=0, target=0, screen=0, empty=0, no_check=0,
                   not_stored=0, retained=0, post_mismatch=0)
    contrasts = dict.fromkeys(("failed_then_passed", "still_failing", "regressed", "unchanged_pass",
                               "contradicted", "alternative_failed"), 0)
    first = dict(followed=0, violated=0, unknown=0, missing=0, not_applicable=0)
    conditional = first.copy()
    arms = {arm: dict.fromkeys(S._ARM_COUNTS, 0) for arm in ("treatment", "control")}
    metrics = dict(independent_tasks=0, repeated_correction_tasks=0, repeated_correction_events=0,
                   selection_miss_events=0)
    tree_projects = regressions = invalid = inactive = unconfirmed = command_only = 0
    practices = dict(status="recorded", **{scope: dict(active=0, suppressed=0, revoked=0)
                                           for scope in ("project", "trial")})
    views: dict = {engine._project_dir(root, key).name: None for key in entries if isinstance(key, str) and key.strip() and len(key) <= 512}
    portable: dict = {}
    method_outcomes: dict = {}
    conditional_choices: dict = {}
    workflow_outcomes: dict = {}
    progress: dict = {}
    detail = _learning_detail()
    first_tasks: dict = {}
    for project, entry in entries.items():
        try:
            # Only derive paths from validated digests. Registry paths are compared as strings.
            child = entry["project_root"]
            if (project != "auto-" + hashlib.sha256(child.encode()).hexdigest()
                    or Path(child).name.startswith(".")
                    or entry["codex_home"] != config["codex_home"] or entry["state"] != str(projects / project)):
                raise Refused("invalid project")
            store = engine._project_dir(root, project)
            bridge = projects / project / "bridge"
            logs = bridge / S.U._digest("project", child)
            for d in (store, bridge.parent, bridge):
                directory(d, private=True)
            if "tree" in entry:
                scope = entry["tree"]
                if (not isinstance(scope, dict) or not isinstance(scope.get("root"), str)
                        or not Path(scope["root"]).is_absolute() or Path(scope["root"]) not in Path(child).parents
                        or config.get("enrolled_only") is not True or ".." in Path(child).parts
                        or not isinstance(scope.get("identity"), list) or len(scope["identity"]) != 2
                        or not all(type(v) is int for v in scope["identity"])):
                    raise Refused("invalid tree root")
                tree_projects += 1
            elif str(Path(child).parent) != config["workspace"]:
                raise Refused("invalid project")
            for client, totals in remote.items():
                try:
                    counts = remote_engine.prompt_counts(bridge, client)
                    if counts is not None:
                        totals["recorded"] += 1
                        for key, value in counts.items():
                            totals[key] += value
                except (OSError, ValueError, TypeError, RecursionError):
                    totals["invalid"] += 1
            # The bridge creates its log directory on the first admitted prompt. Absent: no activity, not invalid.
            codex_prompts = False
            logged = False
            recorded = observed_prompt = False
            for name, bucket in clients.items():
                try:
                    if name == "codex":
                        if os.path.lexists(logs):
                            directory(logs, private=True)
                            logged = True
                        rows = _journal(logs / "prompts.jsonl") if logged else None
                        if any(r.get("client", "codex") != name or r.get("engine", "local") != "local"
                               for r in rows or []):
                            raise Refused("unexpected Codex journal")
                    else:
                        rows = _client_prompts(state, bridge.parent, child, manifest, name)
                        if rows is None:
                            continue
                    present = _add_prompts(bucket, rows or [])
                    if name == "codex":
                        codex_prompts = present
                    observed_prompt |= present
                    recorded |= bool(rows)
                except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
                    bucket["invalid_records_or_sources"] += 1
            observed["prompts"] += int(observed_prompt)
            usage = _journal(store / "usage.jsonl")
            recorded |= usage is not None
            if usage:
                observed["usage"] += 1
            outcomes = root / "universal_outcomes"
            if S._safe_dir(outcomes) and S._safe_dir(outcomes / store.name):
                extra = _journal(outcomes / store.name / "usage.jsonl")
                usage = (usage or []) + (extra or [])
            for row in usage or []:
                bucket = costs[_cost_bucket(row.get("phase"))]
                if not row.get("phase") or any(S._count(row.get(k)) is None for k in bucket):
                    invalid += 1
                    continue
                for key in bucket:
                    bucket[key] += row[key]
                if summary_extra and row["phase"] in ("method_review", "method_select"):
                    _merge(portable, {row["phase"]: {k: row[k] for k in bucket}})
            # Verification is reported by the bridge outside the engine usage journals.
            jobs = _journal(logs / "outcomes.jsonl") if logged else None
            # Stop queues outcomes conditionally. A missing or empty journal cannot establish why.
            if config.get("outcomes_enabled") is True and codex_prompts and not jobs:
                unconfirmed += 1
            if config.get("outcomes_enabled") is True and codex_prompts:
                try:  # A completed command may lack an exit code. Count only explicitly unqueued Stops.
                    rows = _journal(logs / "stops.jsonl") if logged else None
                    command_only += sum(1 for r in rows or [] if r.get("event") == "unqueued"
                                        and r.get("kind") == "commands_only"
                                        and type(r.get("steps")) is int and r["steps"] > 0)
                except (Refused, OSError, ValueError, TypeError, AttributeError):
                    invalid += 1
            for job in jobs or []:
                flags = job.get("codex_capture")
                if (summary_extra and isinstance(flags, list) and 0 < len(flags) < len(capture)
                        and all(isinstance(k, str) and k != "jobs" and k in capture for k in flags)
                        and len(set(flags)) == len(flags)
                        and not ("post_mismatch" in flags and "retained" in flags)
                        and ("retained" in flags) == (job.get("method_evidence") is True)):
                    capture["jobs"] += 1
                    for flag in flags:
                        capture[flag] += 1
                if "verify_calls" not in job:
                    continue
                tokens = job.get("verify_tokens")
                if (S._count(job["verify_calls"]) is None or not isinstance(tokens, list)
                        or len(tokens) != 2 or any(S._count(v) is None for v in tokens)):
                    invalid += 1
                    continue
                verification["jobs"] += 1
                verification["calls"] += job["verify_calls"]
                verification["input_tokens"] += tokens[0]
                verification["output_tokens"] += tokens[1]
                label = job.get("confirmation_contrast")
                if isinstance(label, str) and label in contrasts:
                    contrasts[label] += 1
            # The same validated snapshot feeds counts, progress and the owner's batch receipts.
            events = _journal(store / "events.jsonl")
            views[store.name] = engine._batch_visibility(events or [])
            if events is not None:
                events = engine._visible_events(store, events, {})
            if summary_extra:
                incomplete = False
                try:
                    reviews = _journal(logs / "method_review.jsonl") if logged else None
                    if reviews:
                        _merge(portable, _portable_passes(reviews))
                except Exception:
                    incomplete = True
                try:
                    _merge(portable, _portable_feedback(events or [], project, config["user_scope"]))
                except Exception:
                    incomplete = True
                if incomplete:
                    _merge(portable, {"invalid": 1})
                progress[project] = None if events is None else [
                    {k: e[k] for k in ("type", "practice_id", "provenance") if k in e} for e in events
                    if e["type"] in ("trial_started", "decision", "observation")]
                if events is not None:
                    if config.get("outcomes_enabled") is True:
                        try:
                            matches = _conditional_choices(root, project, events)
                            if matches:
                                _merge(conditional_choices, {"matched": matches})
                        except Exception:  # Optional evidence never changes first-step counts.
                            _merge(conditional_choices, {"invalid": 1})
                        try:
                            _merge(workflow_outcomes, _workflow_outcomes(root, project, events))
                        except Exception:  # Optional evidence never invalidates other project measurements.
                            _merge(workflow_outcomes, {"invalid": 1})
                    if config.get("patch_excerpts") is True:
                        try:
                            _merge(method_outcomes, _method_outcomes(root, project, events))
                        except Exception:  # Optional evidence must never invalidate other project measurements.
                            _merge(method_outcomes, {"invalid": 1})
                    try:
                        _merge(detail, _detail_project(root, store, logs, events))
                        detail["projects"] += 1
                    except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
                        detail["projects_invalid"] += 1
            # Valid project whose journals do not exist yet: shown apart, neither invalid nor observed.
            inactive += not (recorded or jobs is not None or events is not None)
            if events:
                summary = (engine._summary_events(events, eligibility=eligibility) if eligibility is not None
                           else engine._summary_events(events))
                if summary_extra:
                    _merge(uncertainty, _first_uncertainty(events, summary))
                if (first_task := _first_task(events)) is not None:
                    first_tasks[store.name] = first_task
                count = sum(item["regression"] is True for e in events if e["type"] == "observation"
                            for item in e["results"])
                for key in metrics:
                    metrics[key] += summary[key]
                for key in first:
                    first[key] += summary["first_actions"][key]
                    conditional[key] += summary["conditional"]["first_actions"][key]
                for arm, totals in arms.items():
                    for key in totals:
                        totals[key] += summary["arms"][arm][key]
                regressions += count
                observed["events"] += 1
                if summary_extra and practices["status"] == "recorded":
                    try:
                        _project_practices(events, practices)
                    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
                        practices = dict(status="invalid")
        except (Refused, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            invalid += 1
    # Pool denominators, never averages of project rates. A last turn without a
    # classified follow-up gives no evidence that a correction was unnecessary.
    repeats = {}
    for arm, totals in arms.items():
        checked = totals["checked_tasks"]
        rate = round(100 * totals["repeated_correction_tasks"] / checked, 2) if checked else None
        complete = not totals["unobserved_tasks"] and observed["events"] == len(entries)
        repeats[arm] = dict(totals, rate_per_100_checked=rate, rate_per_100=rate if complete else None)
    action_coverage = {
        kind: dict(eligible=sum(counts.values()), observed=sum(counts.values()) - counts["missing"],
                   missing=counts["missing"], unknown=counts["unknown"])
        for kind, counts in (("applicable", first), ("conditional", conditional))
    }
    for bucket in clients.values():
        times = bucket.pop("times")
        counts = bucket["prompts"]
        invalid += bucket["invalid_records_or_sources"]
        bucket["hook_latency_ms"] = S._spread(times, counts["prompts"] - len(times))
        bucket["projects_without_prompts"] = bucket["projects_checked"] - bucket["projects_with_prompts"]
        gaps = (bucket["invalid_records_or_sources"] or bucket["projects_without_prompts"]
                or bucket["hook_latency_ms"]["unknown"] or counts["offered_unknown"] or counts["withheld_unknown"])
        bucket["coverage"] = "unavailable" if not counts["prompts"] else "partial" if gaps else "recorded"
        for key in prompts:
            prompts[key] += counts[key]
        elapsed.extend(times)
    unknown = prompts["prompts"] - len(elapsed)
    partial = (invalid or unconfirmed or unknown or prompts["offered_unknown"] or prompts["withheld_unknown"]
               or any(n < len(entries) for n in observed.values()))
    personal = _personal_events(root, config, views)
    result = dict(schema="learning-router-report/1", enrolled_only=config.get("enrolled_only", False) is True,
                infer_personal=config.get("infer_personal", False) is True,
                learn_opening=config.get("learn_opening", False) is True,
                first_project_transfer=_first_transfer(first_tasks, personal, len(entries), detail=summary_extra),
                personal_learning=_personal_learning(root, config, personal),
                personal_practices=_personal_practices(root, config, personal),
                projects_without_activity=inactive,
                coverage="unavailable" if not any(observed.values()) else
                "partial" if partial else "recorded", enrolled_projects=len(entries), projects_with_data=observed,
                invalid_records_or_sources=invalid, prompts=prompts, hook_latency_ms=S._spread(elapsed, unknown),
                local_clients=clients, remote_prompt_coverage="unavailable",
                journal_costs=costs, background_verification_outside_journals=verification,
                first_actions=first, conditional_first_actions=conditional,
                action_coverage=action_coverage, repeat_coverage=repeats,
                observed_regressions=regressions, **metrics)
    if unconfirmed:
        result["projects_with_unconfirmed_outcomes"] = unconfirmed
    if command_only:
        result["command_only_turns_without_outcome"] = command_only
    if summary_extra:
        count = len((tree_receipt(state, config) or {}).get("trees", []))
        result["summary_extra"] = dict(tree_projects=tree_projects, tree_count=count,
                                       tree_enabled=count > 0,
                                       outcomes=config.get("outcomes_enabled", False) is True,
                                       trials=config.get("trial_enabled", False) is True,
                                       patch_excerpts=config.get("patch_excerpts", False) is True,
                                       project_practices=practices,
                                       outcome_progress=_outcome_progress(root, list(entries), progress),
                                       remote_replies=remote, observation_eligibility=eligibility,
                                       partial_recoveries=_partial_recoveries(root, list(entries)),
                                       learning_detail=detail,
                                       remote_sessions=_remote_sessions(state, list(remote_servers)))
        if config.get("patch_excerpts") is not True:
            result["summary_extra"]["codex_excerpts"] = _scoped_excerpts(state)
    if summary_extra and uncertainty:
        result["summary_extra"]["first_step_uncertainty"] = uncertainty
    if summary_extra and workflow_outcomes:
        result["summary_extra"]["workflow_outcomes"] = workflow_outcomes
    if summary_extra and portable:
        result["summary_extra"]["portable_methods"] = portable
    if summary_extra and conditional_choices:
        result["summary_extra"]["conditional_choices"] = conditional_choices
    if summary_extra and method_outcomes:
        result["summary_extra"]["method_outcomes"] = method_outcomes
    if summary_extra and capture["jobs"]:
        if not capture["post_mismatch"]:
            del capture["post_mismatch"]  # No recorded mismatch does not mean a comparison ran.
        result["summary_extra"]["codex_capture"] = capture
    if summary_extra and any(contrasts.values()):
        result["summary_extra"]["confirmation_contrast"] = contrasts
    return result


def disable_receipt(cfg: S.U._Config, binding: tuple[dict, str, str], identity: list[int]) -> dict:
    """The private proof that this tool disabled the project under this exact binding, directory and settings."""
    import universal_router as router

    from mnemostack.learning import _universal as engine

    state = cfg.path.parent
    path = engine._project_dir(cfg.engine_root, cfg.project) / "config.json"
    router._private(path)
    return dict(schema="router-disable/1", project=cfg.project, stamp=list(S._stamp(path) or ()),
                changed_ns=path.stat().st_ctime_ns, digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                source=S.U._digest(json.dumps(binding, sort_keys=True), str(identity),
                                   str(S._stamp(state / "identity.json")), str(S._stamp(cfg.path))))


def pending_work(cfg: S.U._Config) -> bool:
    """Queued local or client jobs, or engine learning markers, of one project."""
    import universal_router as router

    state = cfg.path.parent
    queues = [cfg.state / "jobs"]
    if router._optional(state / "clients", directory=True):
        for child in (state / "clients").iterdir():
            router._private(child, directory=True)
            queues.append(child / "jobs")
    markers = cfg.engine_root / S.U._PENDING
    if router._optional(markers, directory=True):
        queues.append(markers / S.U._digest("pending", cfg.project))
    return any(router._optional(queue, directory=True) and any(queue.iterdir()) for queue in queues)


def _toggle_project(cfg: S.U._Config, binding: tuple[dict, str, str], identity: list[int], *,
                    restore: bool, apply: bool) -> None:
    """Change only the enabled bit. A disabled project must match our exact disable receipt."""
    import universal_router as router

    from mnemostack.learning import _universal as engine

    data = binding[0]
    owner = data["user_scope"]
    base = cfg.engine_root.parent
    registry, _ = S._registry(cfg.engine_root)
    entry = (registry or {}).get("projects", {}).get(cfg.project, {})
    scope = router._tree_scope(base, data, cfg.root) if "tree" in entry else None
    if scope and router.tree_root(base, str(cfg.root)) != cfg.root:
        raise Refused("tree project mismatch")
    router._enroll(cfg, Path(data["codex_home"]), owner, False, identity, verify_only=True, disabled=restore, tree=scope,
                   infer_personal=data.get("infer_personal", False) is True)
    state = cfg.path.parent
    path = engine._project_dir(cfg.engine_root, cfg.project) / "config.json"
    current, stamp = S._read_json(path)
    if not current or engine._personal(cfg.engine_root, cfg.project, current)[0] is None:
        raise Refused("missing owner membership")
    receipt = state / "disabled.json"
    router._optional(receipt)
    saved, previous = S._read_json(receipt)

    def proof() -> dict:
        return disable_receipt(cfg, binding, identity)

    if restore:
        if saved != proof():
            raise Refused("disabled settings or binding changed, or no matching disable receipt")
        # A pending edit or observation belongs to the previous period of access. Never replay it on restore.
        if pending_work(cfg):
            raise Refused("pending project work remains; review it before restoring")
    if not apply:
        return
    S._write(path, dict(current, enabled=restore), stamp)
    if not restore:
        # Written after the disable. An interrupted operation stays disabled without an applicable receipt.
        if S._read_json(path)[0] != dict(current, enabled=False):
            raise Refused("engine changed during disable; no restoration receipt issued")
        S._write(receipt, proof(), previous)


_METHOD_FILE = "method-sharing.json"
_METHOD_SCHEMA = "learning-method-sharing/1"


def _method_binding(state: Path, user_scope: str) -> str:
    import universal_router as router
    from mnemostack.learning import _universal as engine

    data, command, _ = router.workspace_binding(state)
    if data["user_scope"] != user_scope or not all(data.get(k) is True for k in (
            "outcomes_enabled", "trial_enabled", "infer_personal")):
        raise Refused("method sharing needs this owner's enabled router with outcomes, trials and personal inference")
    root = state / "engine"
    shared = engine._personal_dir(root, user_scope)
    for folder in (root, shared.parent, shared):
        router._private(folder, directory=True)
    router._private(root / S.ENROLLMENTS)
    registry, _ = S._registry(root)
    if not registry or registry["user_scope"] != user_scope or not registry["projects"]:
        raise Refused("no matching personal enrollment")
    # Include file identities so even an identical rebind or disable/enable cannot revive old grants.
    # The enrollment list can grow without changing owner consent.
    files = [(S._stamp(p), p.stat().st_ctime_ns) for p in (state / "router.json", state / "router-setup.json")]
    folders = [router._identity(p) for p in (shared, Path(data["workspace"]), Path(data["codex_home"]))]
    return hashlib.sha256(json.dumps([data, command, files, folders], sort_keys=True).encode()).hexdigest()


def _method_generation(path: Path, binding: str) -> str | None:
    row = _private_record(path)
    if (isinstance(row, dict) and set(row) == {"schema", "binding", "generation"}
            and row["schema"] == _METHOD_SCHEMA and row["binding"] == binding
            and isinstance(row["generation"], str) and re.fullmatch("[0-9a-f]{64}", row["generation"])):
        return row["generation"]
    return None


def method_grant(state: Path, user_scope: str) -> str | None:
    """Current owner consent under the caller's router.lock. Check each project's eligibility separately."""
    try:
        return _method_generation(state / _METHOD_FILE, _method_binding(state, user_scope))
    except (Refused, OSError, KeyError, ValueError, TypeError, AttributeError, IndexError, OverflowError,
            RecursionError, RuntimeError):
        return None


def _method_sharing(args: argparse.Namespace, state: Path) -> None:
    import universal_router as router

    lock, path = state / "router.lock", state / _METHOD_FILE
    directory(state, private=True)
    router._private(lock)
    enabled = args.mode == "on"
    with S.U._locked(lock, 3.0):
        binding = _method_binding(state, args.user_scope)
        stamp = S._stamp(path)
        current = _method_generation(path, binding) if stamp else None
        if args.apply and enabled != bool(current):
            S._write(path, dict(schema=_METHOD_SCHEMA, binding=binding,
                                generation=secrets.token_hex(32) if enabled else None), stamp)
    print(json.dumps(dict(action=args.action, apply=args.apply, user_scope=args.user_scope,
                          already_enabled=bool(current), enabled=enabled,
                          scope="reviewed methods across this owner's eligible current and future projects")))


def tree_receipt(state: Path, data: dict) -> dict | None:
    """Check consent metadata only, never open project paths from a report."""
    grant = state / "tree.json"
    if not os.path.lexists(grant):
        return None
    row = _private_record(grant)
    if (not isinstance(row, dict) or row.get("schema") != "learning-codex-trees/1"
            or row.get("binding") != dict(data, enabled=True) or data.get("enrolled_only") is not True
            or not isinstance(row.get("trees"), list)):
        raise Refused("unverified repository tree settings")
    seen: list[Path] = []
    identities = set()
    for scope in row["trees"]:
        if (not isinstance(scope, dict) or not isinstance(scope.get("root"), str)
                or not Path(scope["root"]).is_absolute() or ".." in Path(scope["root"]).parts
                or not isinstance(scope.get("identity"), list) or len(scope["identity"]) != 2
                or not all(type(v) is int for v in scope["identity"])):
            raise Refused("unverified tree scope")
        folded = Path(scope["root"].casefold())
        identity = tuple(scope["identity"])
        if identity in identities or any(S._overlap(folded, prior) for prior in seen):
            raise Refused("ambiguous repository trees")
        seen.append(folded)
        identities.add(identity)
    return row


def _tree(args: argparse.Namespace, state: Path) -> None:
    import universal_router as router

    lock = state / "router.lock"
    directory(state, private=True)
    router._private(lock)
    enabled = args.action == "tree-on"
    tree = canonical(args.tree, "tree")
    path = state / "tree.json"
    with S.U._locked(lock, 3.0):
        data, _, _ = router.workspace_binding(state)
        stamp = S._stamp(path)
        prior = tree_receipt(state, data)
        trees = list((prior or {}).get("trees", []))
        found = next((s for s in trees if s["root"] == str(tree)), None)
        active = found is not None
        if enabled:
            scope = router.tree_scope(state, tree)
            if active and found != scope:
                raise Refused("tree identity changed")
            if not active:
                for other in trees:
                    if (S._overlap(Path(other["root"].casefold()), Path(str(tree).casefold()))
                            or scope["identity"] == other["identity"]):
                        raise Refused("overlapping repository trees")
                trees.append(scope)
        elif active:
            trees.remove(found)
        if args.apply and enabled != active:
            S._write(path, dict(schema="learning-codex-trees/1", binding=data, trees=trees), stamp)
    print(json.dumps(dict(action=args.action, tree=str(tree), apply=args.apply, already_enabled=active, tree_count=len(trees),
                          enabled=enabled, outcomes=data.get("outcomes_enabled", False),
                          trials=data.get("trial_enabled", False), patch_excerpts=data.get("patch_excerpts", False),
                          infer_personal=data.get("infer_personal", False), learn_opening=data.get("learn_opening", False))))


def _manage_project(args: argparse.Namespace, state: Path) -> None:
    """Plan or apply one child binding, never edit the router or the client profile."""
    import universal_router as router

    # A case-only alias of the same directory resolves to the one recorded or on-disk spelling.
    given = str(canonical(args.project_root, "project-root"))
    root = Path(given)
    data = router.workspace_binding(state)[0]
    registry, _ = S._registry(state / "engine")
    entry = (registry or {}).get("projects", {}).get(router._child(state, root, data).project, {})
    tree = "tree" in entry
    if not tree:
        root = router.chosen_root(state, given)
    lock = state / "router.lock"
    router._private(lock)
    identity = router._identity(root)
    binding = router._binding(state, root, str(root), tree=tree)
    data = binding[0]
    cfg = router._child(state, root, data)
    home = Path(data["codex_home"])
    exists = os.path.lexists(cfg.path.parent)
    toggle = args.action in ("disable-project", "enable-project")
    if toggle:
        _toggle_project(cfg, binding, identity, restore=args.action == "enable-project", apply=False)
    elif exists:
        router.client_source(state, root, str(root), tree=tree)
    else:
        router._enroll(cfg, home, data["user_scope"], True, identity, verify_only=True,
                       infer_personal=data.get("infer_personal", False) is True)
    if args.apply:
        os.umask(0o077)
        with S.U._locked(lock, 3.0):
            if (router._identity(root) != identity or router._binding(state, root, str(root), tree=tree) != binding
                    or os.path.lexists(cfg.path.parent) != exists):
                raise Refused("binding changed while waiting for the lock; review the plan again")
            if toggle:
                _toggle_project(cfg, binding, identity, restore=args.action == "enable-project", apply=True)
            elif exists:
                router.client_source(state, root, str(root), tree=tree)
            else:
                router._enroll(cfg, home, data["user_scope"], True, identity,
                               infer_personal=data.get("infer_personal", False) is True)
    print(json.dumps(dict(action=args.action, apply=args.apply, project=cfg.project, project_root=str(root),
                          already_enrolled=exists, enrolled_only=data.get("enrolled_only", False),
                          infer_personal=data.get("infer_personal", False),
                          learn_opening=data.get("learn_opening", False),
                          engine_root=str(cfg.engine_root), outcomes=cfg.outcomes,
                          trials=cfg.trial_enabled, patch_excerpts=cfg.patch_excerpts)))


def _layout(args: argparse.Namespace, state: Path) -> None:
    """Separate opt-in for an existing local interactive project. No enrollment or hooks are changed."""
    import universal_router as router

    directory(state, private=True)
    root = canonical(args.project_root, "project-root")
    enable = args.action == "layout-on"
    if os.path.lexists(state / "router.json"):
        root = router.chosen_root(state, str(root))
        if enable:
            router.client_source(state, root, str(root))
        state = state / "projects" / ("auto-" + hashlib.sha256(str(root).encode()).hexdigest())
    directory(state, private=True)
    grant = state / S.U._LAYOUT
    stamp = S._stamp(grant)
    if enable:
        cfg = S.U._load(str(state / "bridge.json"), make_state=False)
        binding = S.U._layout_binding(cfg) if cfg and cfg.root == root else None
        if not binding:
            raise Refused("requires an enrolled interactive Codex project with outcomes and trials")
        if args.apply:
            S._write(grant, binding, stamp)
    else:
        bridge, _ = S._read_json(state / "bridge.json")
        if not isinstance(bridge, dict) or bridge.get("project_root") != str(root):
            raise Refused("not the enrolled project")
        if args.apply and stamp is not None:
            if S._stamp(grant) != stamp:
                raise Refused("layout consent changed")
            grant.unlink()
    print(json.dumps(dict(action=args.action, apply=args.apply, project_root=str(root),
                          access="local directory names and metadata for checked edits",
                          cloud="filtered request, correction, check names, templates, rules and counts for trial evaluation")))


_EXCERPT_FILE = "codex-excerpts.json"  # Prospective Codex patch-excerpt grant; absent means off.
_HEX64 = re.compile("[0-9a-f]{64}")


def _excerpt_receipt(path: Path) -> dict | None:
    """The owned regular grant receipt, or None when absent. Anything else is refused, never replaced or removed."""
    if not os.path.lexists(path):
        return None
    row = _private_record(path)
    if (not isinstance(row, dict) or not isinstance(row.get("generation"), str)
            or not _HEX64.fullmatch(row["generation"]) or type(row.get("since_ns")) is not int
            or row["since_ns"] <= 0):
        raise Refused("unverified Codex excerpt grant")
    return row


def _scoped_excerpts(state: Path) -> str:
    """Read-only. A detached summary runtime may not reconstruct the installed hook command."""
    path = state / _EXCERPT_FILE
    try:
        stamp = S._stamp(path)
        if stamp is None:
            return "off"
        receipt = _excerpt_receipt(path)
        if not receipt or stamp[2] > S.U._MAX_CONFIG or receipt["since_ns"] > time.time_ns():
            return "unverified"
        trees = [Path(t["root"]) for t in receipt["trees"]]
        projects = [Path(p["root"]) for p in receipt["projects"]]
        binding = S.U._excerpt_binding(state, trees, projects)
        if (binding == {k: v for k, v in receipt.items() if k not in ("generation", "since_ns")}
                and S._stamp(path) == stamp):
            return "current"
    except Exception:  # Optional consent must never break aggregate reporting or expose a root.
        pass
    return "unverified"


_METHOD_EXCERPTS = "method-excerpts.json"
_METHOD_EXCERPT_SCHEMA = "learning-method-excerpts/1"


def _review_receipt(path: Path) -> dict | None:
    if not os.path.lexists(path):
        return None
    row = _private_record(path)
    if (not isinstance(row, dict) or set(row) != {"schema", "binding", "generation"}
            or row["schema"] != _METHOD_EXCERPT_SCHEMA
            or not all(isinstance(row[k], str) and _HEX64.fullmatch(row[k]) for k in ("binding", "generation"))):
        raise Refused("unverified method excerpt receipt")
    return row


def _review_binding(state: Path, user_scope: str) -> str | None:
    grant = method_grant(state, user_scope)
    path = state / _EXCERPT_FILE
    if not grant or _scoped_excerpts(state) != "current":
        return None
    # Capture also binds the journal to receipt ctime. Replacing the file must invalidate this opt-in.
    receipt = _excerpt_receipt(path)
    if not receipt:
        return None
    parts = [_METHOD_EXCERPT_SCHEMA, user_scope, grant, receipt, path.lstat().st_ctime_ns]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def method_excerpt_grant(state: Path, user_scope: str, cfg: S.U._Config) -> tuple[str, str] | None:
    """Under router.lock, for one local source. Recheck both sources before dispatch and use."""
    try:
        row = _review_receipt(state / _METHOD_EXCERPTS)
        if not row or cfg.engine_root != state / "engine" or row["binding"] != _review_binding(state, user_scope):
            return None
        scope = S.U._excerpt_scope(cfg)
        if scope:
            return scope, row["generation"]
    except Exception:
        pass  # An unavailable optional grant cannot affect ordinary command reviews.
    return None


def _method_excerpts(args: argparse.Namespace, state: Path) -> None:
    import universal_router as router

    if args.mode == "status" and args.apply:
        raise Refused("status is read-only")
    lock, path = state / "router.lock", state / _METHOD_EXCERPTS
    directory(state, private=True)
    router._private(lock)
    with S.U._locked(lock, 3.0):
        data, _, _ = router.workspace_binding(state)
        if data["user_scope"] != args.user_scope:
            raise Refused("wrong router owner")
        stamp = S._stamp(path)
        prior = _review_receipt(path)
        binding = _review_binding(state, args.user_scope)
        current = bool(prior and prior["binding"] == binding)
        if args.mode == "on" and not binding:
            raise Refused("current method-sharing and named codex-excerpts grants required")
        enabled = current if args.mode == "status" else args.mode == "on"
        change = (enabled and not current) or (args.mode == "off" and prior is not None)
        if args.apply and change:
            if enabled:
                S._write(path, dict(schema=_METHOD_EXCERPT_SCHEMA, binding=binding,
                                    generation=secrets.token_hex(32)), stamp)
            elif S._stamp(path) == stamp:
                path.unlink()
            else:
                raise Refused("method excerpt receipt changed")
    print(json.dumps(dict(action=args.action, mode=args.mode, apply=args.apply, already_enabled=current,
                          enabled=enabled, changed=change,
                          scope="Allow separate Learning API reviews of existing and future screened Codex edits "
                                "in this named grant generation. Only a jointly approved abstraction may be shared "
                                "across this owner's eligible projects. No new capture or history import.")))


def _excerpt_profile_note(state: Path, current: bool) -> None:
    """Explain an environment-dependent receipt without changing its status or exposing paths."""
    try:
        record, _ = S._read_json(state / "router-setup.json")
        data, _ = S._read_json(state / "router.json")
        if (not isinstance(record, dict) or record.get("schema") != OWNER or record.get("default_profile") is not False
                or not isinstance(data, dict) or data.get("enabled") is not True or record.get("binding") != data):
            return
        selected = os.environ.get("CODEX_HOME")
        if selected and Path(selected).resolve() == Path(data["codex_home"]):
            note = "CODEX_HOME selects this profile. Its binding lacks selected-profile consent, blocking excerpts."
        elif current:
            note = ("Receipt current here. If native Codex sets CODEX_HOME to this profile, "
                    "its binding lacks selected-profile consent and excerpts will be blocked.")
        else:
            return
    except (Refused, OSError, ValueError, KeyError, TypeError, RuntimeError):
        return  # Optional diagnosis only. Never infer a matching profile from an unreadable manifest.
    print(note, "Check status in the launch environment. For a new selected-profile binding review "
          "--allow-default-profile and --acknowledge-cli-origin-not-human (see ROUTER.md).", file=sys.stderr)


def _codex_excerpts(args: argparse.Namespace, state: Path) -> None:
    """Status, grant or remove the prospective excerpt receipt. Touches no router binding, flag or hook."""
    import universal_router as router

    trees = [canonical(t, "tree") for t in args.tree or ()]
    projects = [canonical(p, "project-root") for p in args.project_root or ()]
    if args.mode == "status" and args.apply:
        raise Refused("status is read-only")
    if args.mode == "on" and not trees + projects:
        raise Refused("name at least one --tree or --project-root")
    path, lock = state / _EXCERPT_FILE, state / "router.lock"
    directory(state, private=True)
    if not os.path.lexists(lock):  # No router here: nothing granted, and a status or preview creates no lock.
        if args.mode == "on" and args.apply:
            raise Refused("no router binding in this state directory")
        print(json.dumps(dict(action=args.action, mode=args.mode, apply=args.apply, enabled=False, changed=False)))
        return
    router._private(lock)
    compute = getattr(S.U, "_excerpt_binding", None)
    if (trees or projects) and compute is None:
        raise Refused("this runtime cannot bind Codex excerpt grants; upgrade it first")
    with S.U._locked(lock, 3.0):
        stamp = S._stamp(path)
        prior = _excerpt_receipt(path)
        current = None
        if args.mode == "status" and not (trees or projects):
            current = prior is not None and _scoped_excerpts(state) == "current"
            if current:
                trees, projects = prior["trees"], prior["projects"]
        elif trees or projects:
            binding = json.loads(json.dumps(compute(state, trees, projects)))
            if not isinstance(binding, dict) or not binding or {"generation", "since_ns"} & set(binding):
                raise Refused("invalid excerpt binding")
            current = prior is not None and {
                k: v for k, v in prior.items() if k not in ("generation", "since_ns")} == binding
        if args.mode == "status" and prior is not None:
            _excerpt_profile_note(state, current is True)
        after = prior
        if args.apply and args.mode == "on" and not current:  # An identical grant keeps its generation and time.
            after = {**binding, "generation": secrets.token_hex(32), "since_ns": time.time_ns()}
            S._write(path, after, stamp)
        elif args.apply and args.mode == "off" and prior is not None:
            if S._stamp(path) != stamp:
                raise Refused("excerpt grant changed; nothing was removed")
            path.unlink()
            after = None
    print(json.dumps(dict(action=args.action, mode=args.mode, apply=args.apply, already_enabled=prior is not None,
                          current=current, changed=after is not prior, enabled=after is not None,
                          since_ns=after["since_ns"] if after else None,
                          tree_count=len(trees), project_count=len(projects),
                          scope="screened patch excerpts from new local interactive Codex sessions after the grant, "
                                "named trees and projects only")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    enable = actions.add_parser("enable", allow_abbrev=False)
    for key in ("codex-home", "workspace", "runner", "user-scope"):
        enable.add_argument("--" + key, required=True)
    enable.add_argument("--allow-default-profile", action="store_true")
    enable.add_argument("--acknowledge-cli-origin-not-human", action="store_true")
    enable.add_argument("--patch-excerpts", action="store_true",
                        help="allow bounded code excerpts in Learning API requests (requires --outcomes)")
    enable.add_argument("--outcomes", action="store_true", help="record and evaluate project outcomes in background")
    enable.add_argument("--trials", action="store_true", help="allow project trial guidance (requires --outcomes)")
    enable.add_argument("--learn-opening", action="store_true",
                        help="learn from interactive owner prompts across routed children (new bindings only)")
    enable.add_argument("--infer-personal", action="store_true",
                        help="infer across routed projects from matching projects or one independently "
                             "confirmed standing preference (new bindings only)")
    enable.add_argument("--enrolled-only", action="store_true",
                        help="route only children enrolled explicitly with 'enroll' (new bindings only)")
    reporting = actions.add_parser("report")
    reporting.add_argument("--state", required=True)
    reporting.add_argument("--summary", action="store_true",
                           help="print a short owner summary instead of JSON (router_summary.py)")
    reporting.add_argument("--remote-server", action="append",
                           help="with --summary: a remote learning server config bound to --state; only its "
                                "session marker files are counted (repeatable)")
    for name in ("layout-on", "layout-off", "enroll", "disable-project", "enable-project"):
        child = actions.add_parser(name, allow_abbrev=False)
        child.add_argument("--state", required=True)
        child.add_argument("--project-root", required=True)
        child.add_argument("--apply", action="store_true")
    for name in ("tree-on", "tree-off"):
        consent = actions.add_parser(name, allow_abbrev=False)
        consent.add_argument("--state", required=True)
        consent.add_argument("--tree", required=True)
        consent.add_argument("--apply", action="store_true")
    sharing = actions.add_parser("method-sharing", allow_abbrev=False,
                                 help="preview or change owner consent to share reviewed methods",
                                 description="Default off. Covers eligible current and future projects on this "
                                 "router. Off invalidates previous grants. Router disable or rebinding requires "
                                 "fresh consent. No change to shared corrections, session-only projects or trust.")
    sharing.add_argument("--state", required=True)
    sharing.add_argument("--user-scope", required=True, help="existing router owner")
    sharing.add_argument("--mode", required=True, choices=("on", "off"))
    sharing.add_argument("--apply", action="store_true", help="commit the change (default is preview only)")
    review = actions.add_parser("method-excerpts", allow_abbrev=False,
                                help="allow paired review of current named Codex edit evidence (default off)")
    review.add_argument("--state", required=True)
    review.add_argument("--user-scope", required=True)
    review.add_argument("--mode", required=True, choices=("status", "on", "off"))
    review.add_argument("--apply", action="store_true", help="commit on or off (default is preview only)")
    excerpts = actions.add_parser("codex-excerpts", allow_abbrev=False,
                                  help="read, grant or remove prospective Codex patch-excerpt consent",
                                  description="Default off. Covers only named trees and projects for Codex turns "
                                  "that start after the grant. Off removes the receipt. No router binding, flag or "
                                  "hook changes.")
    excerpts.add_argument("--state", required=True)
    excerpts.add_argument("--mode", required=True, choices=("status", "on", "off"))
    excerpts.add_argument("--tree", action="append", help="approved repository tree (repeatable)")
    excerpts.add_argument("--project-root", action="append", help="enrolled project (repeatable)")
    excerpts.add_argument("--apply", action="store_true", help="commit on or off (default is preview only)")
    status = actions.add_parser("status")
    for action in (enable, actions.add_parser("disable"), status):
        action.add_argument("--state", required=True)
        if action is not status:
            action.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.action == "report" and args.summary:
        import router_summary
        try:
            print(router_summary.render(report(canonical(args.state, "state"), summary_extra=True,
                                              remote_servers=tuple(args.remote_server or ()))))
            return 0
        except (Refused, ImportError, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            print(router_summary.render(None))
            return 2
    if args.action == "report":
        try:
            print(json.dumps(report(canonical(args.state, "state"))))
            return 0
        except (Refused, ImportError, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            print(json.dumps(dict(schema="learning-router-report/1", coverage="unavailable")))
            return 2
    try:
        state = canonical(args.state, "state")
        if args.action == "method-excerpts":
            _method_excerpts(args, state)
            return 0
        if args.action == "codex-excerpts":
            _codex_excerpts(args, state)
            return 0
        if args.action == "method-sharing":
            _method_sharing(args, state)
            return 0
        if args.action in ("tree-on", "tree-off"):
            _tree(args, state)
            return 0
        if args.action in ("layout-on", "layout-off"):
            _layout(args, state)
            return 0
        if args.action in ("enroll", "disable-project", "enable-project"):
            _manage_project(args, state)
            return 0
        if state.exists():
            directory(state, private=True)
        else:
            directory(state.parent)
        write = getattr(args, "apply", False)
        if not write or not state.exists():
            plan(args, state, False)
            if not write:
                return 0
            S._private_dir(state)
        fd = os.open(state / "router.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+b") as lock:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise Refused("unsafe router lock")
            fcntl.flock(lock, fcntl.LOCK_EX)
            plan(args, state, True)
        return 0
    except (Refused, OSError, KeyError, ValueError, TypeError, AttributeError, IndexError, S.U._Busy) as exc:
        print(f"setup refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
