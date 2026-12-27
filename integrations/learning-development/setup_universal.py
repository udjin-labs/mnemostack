#!/usr/bin/env python3
"""Explicit, reversible setup of the Codex universal learning bridge for one dedicated Codex profile (POSIX).

``plan`` (default) validates and prints what ``enable`` would change; it writes nothing. ``enable`` applies it,
``status`` reports it and ``disable`` removes only this setup's own registrations. ``report`` prints content-free
counts and measured judge costs of the recorded setup; it writes nothing and calls no model. See UNIVERSAL.md.
No secret is read, stored or passed. The hook command is ``<python> -IB <hook> --gate-root <project root> --runner
<secret-runner> --config <bridge>``: a scope gate without any secret starts the runner only for an admitted event.
A default or shell-selected profile is refused unless explicitly allowed; human attribution there needs interactive CLI
only plus an explicit acknowledgment, refuses competing Learning hooks and stays recorded for every later enable.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pwd
import re
import shlex
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import universal_hook as U  # noqa: E402  (schema and identifier rules are shared with the bridge)

HOOK = HERE / "universal_hook.py"
MANIFEST_SCHEMA = "learning-universal-setup/1"
ENROLL_SCHEMA = "learning-universal-enrollments/1"
ENROLLMENTS = "setups.json"  # Setup-owned record in a shared engine root; the engine never lists its root.
# hooks.json key, Codex trust-state key. SessionStart acts only on source "compact" (see universal_hook).
EVENTS = {"UserPromptSubmit": "user_prompt_submit", "Stop": "stop", "SessionStart": "session_start"}
# Codex group matcher per event: SessionStart matches its source, so other starts never start the hook. A build
# that ignored it would only reach the scope gate, which admits SessionStart with source "compact" alone.
MATCHERS = {"SessionStart": "compact"}
# Opt-in only (--pretool-observe: content-free rows, never delivery; --pretool-guidance: read-only engine guidance as
# additionalContext). The matcher is a tool-name regex: shell as in claude-smart codex-hooks.json, plus edit and MCP.
PRETOOL = {"PreToolUse": "pre_tool_use"}
PRETOOL_MATCHER = "^(Bash|apply_patch|Edit|Write|NotebookEdit|mcp__.*)$"
_BRIDGES = ("universal_hook.py", "client_hook.py")  # Another registration of these would double attribution.
_LEARNING = ("mnemostack.learning", "mnemostack-learning", "learning-development")  # Flag only, never touched.
_LEGACY = ("mnemostack-learning-codex-project/",)  # The per-project <digest>/run.py hook; named for clarity.
_MARKERS = _BRIDGES + _LEARNING + _LEGACY
_MAX = 4 * 1024 * 1024
_JOURNAL_MAX = 64 * 1024 * 1024
_FIELD = re.compile(r"[a-z]+(?:_[a-z]+){0,7}")  # Field names only; IDs, digests and paths never match.
_COUNTS = ("calls", "successes", "failures", "input_tokens", "output_tokens", "elapsed_ms")
_BACKGROUND_STEPS = ("method_check", "verify", "judge", "method_judge")
# Fixed vocabularies of the engine and the bridge; any other label folds to "other" and is never echoed.
_PHASES = ("adjudicate", "apply", "confirm", "delta", "learn", "learn_repair", "observe", "observe_confirm", "scope",
           "replace", "replace_check", "portable", "trial_screen", "repromote_screen",
           "trials", "outcomes_judge", "success_extract", "success_check", "measure", "change_only", "correspond",
           "learn_clarity", "learn_clarity_check", "opening", "opening_check", "posttool",
           "within_session_judge", "outcome_draft")
_REASONS = ("ambiguous", "change_mismatch", "conflict", "correction_too_long", "empty_correction", "invalid_input",
            "judge_unavailable", "judge_unparseable", "not_user_authored", "override_copies_personal",
            "override_unconfirmed", "override_ungrounded", "personal_unconfirmed", "private_detail",
            "scope_mismatch", "scope_unconfirmed", "secret", "stale", "store_busy", "trial_not_revisable",
            "turn_conflict", "unconfirmed_change", "ungrounded", "unsafe", "not_control")
_REASONS += ("repair_changed",) + tuple(f"repair_{reason}" for reason in _REASONS)  # Refusals of learn_repair.
_REASONS += ("ungrounded_repairing",)  # Intermediate: the first extraction was ungrounded and a repair was tried.
_REASONS += ("uncovered", "no_time", "same", "unclear", "distinct")  # Codes of repromote_screen.
_RESULTS = ("disabled", "no_signal", "recorded", "engine_error", "invalid", "unbound", "aborted", "not_complete")
# Final codes of one interactive stage (mnemostack.learning.openai); "ok" means a non-empty reply arrived.
_STAGE_REASONS = ("ok", "unusable_reply", "too_large", "no_key", "invalid_input", "connect_transient",
                  "http_retryable", "http_auth", "http_rate_limited", "http_client", "http_server", "http_status",
                  "timeout", "tls", "transport", "http_protocol", "malformed", "internal")
_SELECTION_NOTE = ("foreground_selection covers the prompt-time apply stage only; the other prompt-time stage, "
                   "change_only (a trusted opening's reading of practices not delivered in this project), is counted "
                   "in judge_costs under its own phase, also when no decision follows. A stage is one selection "
                   "request with up to two attempts; failed_attempts counts attempts that gave no reply, "
                   "failed_stages counts stages that ended without a reply (no decision for that prompt). A reply "
                   "(final reason ok) is not a selection: it can still be refused in validation (refusals, phase "
                   "apply) or select nothing. Rows written before stage metadata existed are counted as "
                   "uninstrumented, and nothing about their attempts or outcome is inferred. elapsed_ms_stage gives "
                   "nearest-rank p50, p90 and p95 of the actual per-stage elapsed time. diagnostics reads the "
                   "evaluator's optional reporting counters: cached input is shown only for covered stages (at least "
                   "one HTTP write, every write with usage and a cached-token field), so a covered zero is a reported "
                   "zero, while unreported, incomplete or invalid stages show none. covered_cached_input_tokens plus "
                   "covered_noncached_input_tokens equal covered_input_tokens, a part of input_tokens above, never "
                   "added to it. These are reporting counters, not billing measurements")
_REPEATS_NOTE = ("repeated_correction_* are repeats the engine detected in this project's own recorded sessions; "
                 "they are samples, not the prevalence of the practice in the field, and no count here is a "
                 "causal lift (arms compares sessions side by side; it is not a causal comparison either)")
_ARM_COUNTS = ("relevant_tasks", "checked_tasks", "unobserved_tasks", "unobserved_followed", "unobserved_terminal",
               "repeated_correction_tasks")
_ARM_RATES = ("rate_per_100", "rate_per_100_checked")
_ARMS_NOTE = ("arms copies the engine's summary()[\"arms\"] at known keys only: counts must be non-negative integers, "
              "rates non-negative numbers or null. A null rate is kept as null (rate_per_100 is null while any relevant "
              "task is unobserved; rate_per_100_checked is null without checked tasks); a key the engine did not "
              "report is listed in missing_keys, an unusable value in invalid_keys, and neither is shown as a number. "
              "Control repeats are classified only with control_repeats; without it control tasks stay unobserved. "
              "The arms are different sessions, so the counts compare, they do not show a causal lift")
_MEASURE_NOTE = ("judge_costs phase measure is the control-arm repeat classification (opt-in control_repeats): one "
                 "extraction call per classified control exchange; it learns nothing. A repair after an ungrounded "
                 "first extraction is journaled by the engine as learn_repair and cannot be split from treatment "
                 "repairs here; refusals with phase measure are its refused classifications")
_COVERAGE_NOTE = ("usage journals hold one row per actual model call made through the engine's own evaluator: "
                  "prompt-time and learning phases in the engine journal, outcome judging and method "
                  "extraction/checks in the outcome journal. Verification calls are not journaled there; they are "
                  "taken from the bridge's outcome job log. Steps skipped for lack of worker time made no call")
_PROMPTS_NOTE = ("foreground_prompts counts admitted Codex prompts whose bridge handler completed, one per new turn "
                 "(a re-sent event of a handled turn is not counted again), by the arm fixed at the prompt. "
                 "elapsed_ms is the handler inside the hook process (interpreter and secret-runner startup "
                 "excluded); pending_wait_ms is its wait for older pending learning, also part of elapsed_ms. "
                 "withheld prompts got no selection because older learning was still pending. offered counts "
                 "prompts for which the hook returned learned guidance to Codex (not proof that the model saw or "
                 "followed it) and offered_chars its size in characters, the host notice excluded; control is "
                 "never offered guidance. lost_after_reply counts prompts whose selection was dropped because "
                 "the engine was disabled or unavailable at the final check; rows written before that key are "
                 "lost_after_reply_unknown. Prompts before this log existed and "
                 "handlers that failed or timed out have no row and are not inferred; with present false nothing "
                 "is known. A missing or unusable value is counted as unknown, never as zero")
# Codes of the engine's bounded tie-break (_universal._adjudicate), logged in refusals.jsonl with phase "adjudicate".
# Outcomes are "<reply change>_<result>"; a reply was received and validated. Errors made no usable decision.
_ADJUDICATE_OUTCOMES = {"revoke_revoke": "agreed", "revise_revise": "agreed", "revoke_contested": "contested",
                        "revise_contested": "contested", "none_unresolved": "unresolved",
                        "ungrounded_unresolved": "unresolved"}
_ADJUDICATE_ERRORS = ("target_conflict", "no_time", "judge_unavailable", "judge_unparseable")
_ADJUDICATION_NOTE = ("adjudication is the engine's tie-break when the preflight and the extraction disagree about one "
                      "lasting change. Its rows are kept out of refusals: outcomes are decisions on a validated reply "
                      "(agreed: the reply corroborated the proposed change; contested: a change was confirmed but none "
                      "is recordable; unresolved: no change or an ungrounded quote); errors made no decision. An "
                      "unknown code is counted as other and never echoed. Calls are in judge_costs, phase adjudicate. "
                      "No journal records the model per call: models shows only the current engine configuration and "
                      "the model each outcome job recorded")
# Codes of the engine's replacement step (_universal._replacement), logged in refusals.jsonl with phase "replace".
# It runs only after an accepted withdrawal; any result other than accepted leaves the withdrawal standing alone.
_REPLACE_OUTCOMES = {"accepted": "accepted", "free_choice": "no_replacement", "one_off": "no_replacement",
                     "unrelated": "no_replacement", "none": "no_replacement", "unclear": "no_replacement",
                     "invalid": "rejected", "ungrounded": "rejected", "secret": "rejected", "unsafe": "rejected",
                     "unconfirmed": "rejected"}
_REPLACE_ERRORS = ("no_time", "judge_unavailable", "judge_unparseable")
_REPLACEMENT_NOTE = ("replacement looks, after an accepted withdrawal, for a new lasting obligation the same message "
                     "states. Its rows are kept out of refusals: accepted (a replacement was confirmed), "
                     "no_replacement (the message states none: free choice, one-off, unrelated, none or unclear) and "
                     "rejected (a candidate failed validation or the independent check) are decisions; errors made "
                     "none. An unknown code is counted as other and never echoed. Calls are in judge_costs, phases "
                     "replace (engine model) and replace_check (adjudicator model when configured)")
_REFUSALS_NOTE = ("a successful API call only means the model replied; the engine may still refuse the reply in "
                  "validation (for example ungrounded or judge_unparseable), so successes can exceed lessons; "
                  "refusals counts those decisions by phase and reason. ungrounded_repairing is intermediate, not a "
                  "final refusal: the first extraction was ungrounded and one repair call followed; that attempt "
                  "ends either in a lesson or in a final repair_* refusal, which is counted separately")


# Fixed vocabularies of list_practices(): scope project, personal or trial; status active, revoked (learned) or ended
# (trial). "suppressed" is an active practice whose latest version the engine suppressed. Others fold to "other".
_STATE_SCOPES = ("project", "personal", "trial")
_STATE_STATUSES = ("active", "suppressed", "revoked", "ended")
_HYPOTHESIS_STATUSES = ("proposed", "submitted", "gate_accepted", "gate_rejected")  # universal_outcomes.Hypothesis
_LEARNING_STATE_NOTE = ("learning_state counts the latest state of each practice replayed by the engine's "
                        "list_practices(), by scope and status; personal practices appear only for a bound project. "
                        "active means not revoked, ended or suppressed; it does not mean the practice is eligible for "
                        "any prompt, which the engine decides at selection time. history counts the recorded "
                        "versions of the current practices (each revision or restoration adds one) against the "
                        "practices themselves. A trial practice is a trial activation, not gate acceptance. hypotheses "
                        "counts outcome hypotheses by their latest gate status, replayed from the outcome store's "
                        "hypotheses.jsonl with the engine's event semantics; gate_accepted is a decision of the "
                        "separate gate, not a trial. Rows the engine would ignore or that are malformed are "
                        "invalid_rows; with present false nothing is known")


_PRESELECT_MODES = ("off", "shadow", "on")
_PRESELECT_REASONS = ("shortlist", "small", "no_signal", "pinned", "disabled")  # _preselect.plan reasons
_PRESELECT_COUNTS = ("decisions", "rows_total", "rows_pruned", "need_full", "calls", "full_chars", "judged_chars",
                     "index_chars", "compared", "decisions_with_miss", "missed_rows", "unverified", "repeat_misses")
_PRESELECT_NOTE = ("preselect shows the mode recorded by setup, the mode and limit the engine applies now (engine_mode "
                   "off when the project is not enabled or its setting is unusable) and the engine's "
                   "preselect_report() per mode at known count keys only; reasons are fixed codes, others fold to "
                   "other. compared decisions judged the left-out practices in full too (shadow, or need_full), "
                   "missed_rows are left-out practices that judgement did not reject, unverified decisions left "
                   "practices out without any check. Counts are proxies, not measured token savings")


class Refused(Exception):
    pass


class _NoToml(Refused):
    """This interpreter cannot read TOML; never folded into "unreadable" or "no trust recorded"."""


def _toml() -> Any:
    """The standard TOML parser, loaded only when needed, so the other helpers also import on Python 3.10."""
    try:
        import tomllib
    except ImportError:
        raise _NoToml(f"{sys.executable} is Python {sys.version_info[0]}.{sys.version_info[1]}, which cannot read "
                      "Codex config.toml; run this command with Python 3.11 or newer") from None
    return tomllib


def _share_value(value: Any) -> bool:
    """A usable control share: a real finite number in [0, 1]; bool and NaN are not shares."""
    return _number(value) is not None and math.isfinite(value) and 0.0 <= value <= 1.0


def _share(value: str) -> float:
    try:
        share = float(value)
    except ValueError:
        share = math.nan
    if not _share_value(share):
        raise argparse.ArgumentTypeError("must be a finite number from 0 to 1")
    return share


def _limit(value: str) -> int:
    try:
        limit = int(value)
    except ValueError:
        limit = 0
    if limit < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return limit


def _path(value: str, name: str) -> Path:
    if not value or not os.path.isabs(value) or os.path.realpath(value) != os.path.normpath(value):
        raise Refused(f"--{name} must be an absolute path without symlinks")
    return Path(os.path.normpath(value))


def _stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise Refused(f"{path}: not a regular file owned by you and writable only by you")
    return info.st_ino, info.st_mtime_ns, info.st_size


def _read_json(path: Path) -> tuple[Any, tuple[int, int, int] | None]:
    stamp = _stamp(path)
    if stamp is None:
        return None, None
    if stamp[2] > _MAX:
        raise Refused(f"{path}: too large")
    try:
        return json.loads(path.read_text(encoding="utf-8")), stamp
    except (ValueError, UnicodeError) as exc:
        raise Refused(f"{path}: malformed JSON ({exc.__class__.__name__})") from None


def _write(path: Path, value: Any, expect: tuple[int, int, int] | None, mode: int = 0o600) -> None:
    """Atomic replace in the same directory, refused if the file changed since it was read."""
    if _stamp(path) != expect:
        raise Refused(f"{path} changed during setup; nothing more was written, run again")
    if expect is not None:
        mode = path.stat().st_mode & 0o777
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(json.dumps(value, indent=2) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def _private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise Refused(f"{path}: must be a directory owned by you with mode 0700")


def _hooks(doc: Any, path: Path) -> dict[str, Any]:
    doc = {"hooks": {}} if doc is None else doc
    groups = doc.get("hooks") if isinstance(doc, dict) else None
    if not isinstance(groups, dict) or not all(
            isinstance(v, list) and all(isinstance(g, dict) and isinstance(g.get("hooks", []), list)
                                        and all(isinstance(h, dict) for h in g.get("hooks", [])) for g in v)
            for v in groups.values()):
        raise Refused(f"{path}: unexpected hooks.json shape; edit it by hand first")
    return doc


def _commands(doc: dict[str, Any]) -> list[tuple[str, int, int, str]]:
    return [(event, g, i, h.get("command") if isinstance(h.get("command"), str) else "")
            for event, groups in doc["hooks"].items() for g, group in enumerate(groups)
            for i, h in enumerate(group.get("hooks", []))]


def _unregister(doc: dict[str, Any], command: str, created: list[str]) -> None:
    for event in list(doc["hooks"]):
        kept = []
        for group in doc["hooks"][event]:
            hooks = [h for h in group.get("hooks", []) if h.get("command") != command]
            if hooks or not group.get("hooks"):
                kept.append({**group, "hooks": hooks} if "hooks" in group else group)
        doc["hooks"][event] = kept
        if not kept and event in created:
            del doc["hooks"][event]


def _trust(codex_home: Path, hooks_path: Path, doc: dict[str, Any], command: str) -> list[str]:
    """Slot metadata from config.toml hooks.state."<hooks.json>:<event>:<group>:<index>", read only.

    The slot key is positional and this tool cannot check a trusted_hash against the current command, so a hash is
    never reported as effective trust: Codex itself decides, in /hooks, whether the current command needs review.
    """
    states: Any = {}
    config = codex_home / "config.toml"
    try:
        if _stamp(config) is not None:
            toml = _toml()
            with contextlib.suppress(toml.TOMLDecodeError):
                states = toml.loads(config.read_text(encoding="utf-8")).get("hooks", {}).get("state", {})
    except _NoToml:
        raise
    except (OSError, Refused):
        pass
    out = []
    for event, g, i, cmd in _commands(doc):
        if cmd == command:
            # Native keys use snake_case for every event (PostToolUse -> post_tool_use), not only this tool's own.
            native = re.sub(r"(?<!^)(?=[A-Z])", "_", event).lower()
            entry = states.get(f"{hooks_path}:{native}:{g}:{i}") if isinstance(states, dict) else None
            entry = entry if isinstance(entry, dict) else {}
            trust = ("slot marked disabled in Codex config" if entry.get("enabled") is False else
                     "slot has a trust hash from an earlier review; it is not checked against the current command, "
                     "so native trust is unconfirmed: verify in /hooks" if entry.get("trusted_hash")
                     else "no trust recorded for this slot: review it in /hooks")
            out.append(f"registered {event}[{g}][{i}]: {trust}")
    return out or ["not registered"]


def _overlap(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def _peers(s: dict[str, Any], own: set[str | None]) -> dict[str, Path]:
    """Bridge registrations of this profile owned by another enabled managed setup: command -> its project root."""
    out: dict[str, Path] = {}
    for _, _, _, cmd in _commands(s["doc"]):
        if cmd in own or cmd in out or not any(name in cmd for name in _BRIDGES):
            continue
        try:
            argv = shlex.split(cmd)
            config = Path(argv[argv.index("--config") + 1])
            if config.name != "bridge.json" or not config.is_absolute() or config.parent == s["state"]:
                continue
            other, _ = _read_json(config.parent / "setup.json")
        except (ValueError, IndexError, Refused, OSError):
            continue
        if (isinstance(other, dict) and other.get("schema") == MANIFEST_SCHEMA and other.get("command") == cmd
                and other.get("codex_home") == str(s["home"]) and other.get("status") == "enabled"
                and isinstance(other.get("project_root"), str) and os.path.isabs(other["project_root"])):
            out[cmd] = Path(other["project_root"])
    return out


def _others(doc: dict[str, Any], command: str, previous: str | None,
            peers: set[str] | frozenset[str] = frozenset()) -> tuple[list[str], list[str]]:
    clash, flag = [], []
    for event, g, i, cmd in _commands(doc):
        if cmd in (command, previous) or cmd in peers:
            continue
        if any(name in cmd for name in _BRIDGES):
            clash.append(f"{event}[{g}][{i}]")
        elif any(name in cmd for name in _LEARNING):
            flag.append(f"{event}[{g}][{i}]")
    return clash, flag


def _setup(args: argparse.Namespace) -> dict[str, Any]:
    """Validated view of one setup; reads only."""
    home, root, state = (_path(args.codex_home, "codex-home"), _path(args.project_root, "project-root"),
                         _path(args.state, "state"))
    if not U._ID.fullmatch(args.project or ""):
        raise Refused("--project must match [A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
    # The ownership record is checked first, before any other file is read or written.
    manifest, manifest_stamp = _read_json(state / "setup.json")
    if manifest is not None and (not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA
                                 or [manifest.get(k) for k in ("codex_home", "project_root", "project")]
                                 != [str(home), str(root), args.project]):
        raise Refused(f"{state} belongs to another setup; refused")
    if args.action == "disable" and manifest is None:
        raise Refused(f"no setup recorded in {state}; nothing of this setup to disable")
    if args.action == "report" and manifest is None:
        raise Refused(f"no setup recorded in {state}; nothing to report")
    if args.action in ("plan", "enable"):  # status and a matching disable work from any shell, project or not.
        if not root.is_dir():
            raise Refused("--project-root must be an existing directory")
        homes = {Path.home()}
        with contextlib.suppress(KeyError):  # The account's home too, so a changed $HOME does not hide ~/.codex.
            homes.add(Path(pwd.getpwuid(os.geteuid()).pw_dir))
        protected = {Path(os.path.realpath(h / ".codex")) for h in homes}  # The true default, whatever CODEX_HOME says.
        if manifest is None and os.environ.get("CODEX_HOME"):  # Also the profile this shell selects, when new.
            protected.add(Path(os.path.realpath(os.environ["CODEX_HOME"])))
        # Sticky: once recorded, a later enable from any environment keeps the default-profile constraints.
        default = home in protected or (manifest or {}).get("default_profile") is True
        cli_human = args.human_attribution and args.interactive_cli_only and args.acknowledge_cli_origin_not_human
        if default and not args.allow_default_profile:
            raise Refused("--codex-home is your default or currently selected Codex profile (or was recorded as one); "
                          "use a dedicated profile, or --allow-default-profile")
        if default and args.human_attribution and not cli_human:
            raise Refused("human attribution in a default or selected profile needs --interactive-cli-only and "
                          "--acknowledge-cli-origin-not-human")
        if args.acknowledge_cli_origin_not_human and not (default and cli_human):
            raise Refused("--acknowledge-cli-origin-not-human applies only to a default or selected profile with "
                          "--allow-default-profile, --human-attribution and --interactive-cli-only")
        pairs = ((state, home), (home, state), (state, root), (home, root), (root, state), (root, home))
        if any(a == b or b in a.parents for a, b in pairs):
            raise Refused("--state, --codex-home and --project-root must not be nested in or equal to each other")
        if home.exists() and (not home.is_dir() or home.stat().st_uid != os.geteuid()
                              or home.stat().st_mode & 0o022):
            raise Refused("--codex-home must be a directory owned by you and writable only by you")
    else:
        default = False
    # The profile this shell selects now, whatever was recorded: a control experiment never runs there.
    selected = bool(os.environ.get("CODEX_HOME")) and Path(os.path.realpath(os.environ["CODEX_HOME"])) == home
    hooks_path = home / "hooks.json"
    doc, hooks_stamp = _read_json(hooks_path)
    return dict(home=home, root=root, state=state, manifest=manifest, manifest_stamp=manifest_stamp, default=default,
                selected=selected,
                hooks_path=hooks_path, doc=_hooks(doc, hooks_path), hooks_stamp=hooks_stamp,
                created_file=manifest.get("created_file", doc is None) if manifest else doc is None)


def _marked(value: Any, where: str) -> list[str]:
    """Locations, never values, of strings naming a learning bridge or Learning hook."""
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _marked(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _marked(v, f"{where}[{i}]")]
    return [where] if isinstance(value, str) and any(m in value for m in _MARKERS) else []


def _file_marker(path: Path) -> tuple[int, ...] | None:
    """Identity of a safe regular file (no symlink, owned by you, writable only by you) at path, else None."""
    try:
        info = path.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        return None
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _competing(s: dict[str, Any], own: set[str]) -> list[str]:
    """Fail-closed scan of the profile's and the project's Codex files; an unreadable file counts as a hit."""
    doc = json.loads(json.dumps(s["doc"]))
    for command in own:
        _unregister(doc, command, [])
    found = _marked(doc, str(s["hooks_path"]))
    project = s["root"] / ".codex"
    marker = _file_marker(project)  # A safe regular file there: no project Codex files can exist beneath it.
    for path in (s["home"] / "config.toml", project / "hooks.json", project / "config.toml"):
        if marker is not None and path.parent == project:
            continue
        try:
            stamp = _stamp(path)
            if stamp is None:
                continue
            if stamp[2] > _MAX:
                raise Refused(str(path))
            raw = path.read_text(encoding="utf-8")
            found += _marked(_toml().loads(raw) if path.suffix == ".toml" else json.loads(raw), str(path))
        except _NoToml:
            raise
        except (Refused, OSError, ValueError, UnicodeError):  # TOMLDecodeError is a ValueError.
            found.append(f"{path} (unsafe or unreadable, not checked)")
    if marker is not None and _file_marker(project) != marker:
        found.append(f"{project} (changed during the check, not checked)")
    return found


def _registry(root: Path) -> tuple[dict[str, Any] | None, tuple[int, int, int] | None]:
    """The enrollment record of a shared engine root, refused when unsafe or malformed."""
    registry, stamp = _read_json(root / ENROLLMENTS)
    if registry is not None and not (isinstance(registry, dict) and registry.get("schema") == ENROLL_SCHEMA
                                     and isinstance(registry.get("user_scope"), str)
                                     and isinstance(registry.get("projects"), dict)):
        raise Refused(f"{root / ENROLLMENTS}: not an enrollment record; review it by hand")
    return registry, stamp


def _adoptable(root: Path, user_scope: str) -> list[str]:
    """Member projects of an unregistered engine root that holds exactly one user's shared personal store; reads only.

    The remote engine path enables projects without setups.json. Such a root is adopted only when every entry is the
    owner's private engine state, every project is enabled and bound to this user scope, the store's members are
    exactly those projects (all bound), every recorded origin is one of them and no learning job is pending.
    Anything else (mixed, unbound, foreign, unknown, malformed or stale) is refused; nothing is guessed or written."""
    from mnemostack.learning import _universal as engine

    def refuse(why: str) -> Refused:
        return Refused(f"{root} holds engine state without an enrollment record ({why}); no migration is guessed")

    def private(path: Path) -> list[Path]:
        info = path.lstat()
        if (not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)) or info.st_uid != os.geteuid()
                or info.st_mode & 0o077):
            raise refuse(f"{path.name} is not private engine state of yours")
        return list(path.iterdir()) if stat.S_ISDIR(info.st_mode) else []

    shared, projects, outcomes = engine._personal_dir(root, user_scope), set(), set()
    for path in root.iterdir():
        children = private(path)
        nested = [grandchild for child in children for grandchild in private(child)]
        for grandchild in nested:  # Store files are read below; a symlinked or foreign one is not adopted.
            private(grandchild)
        if path.name == "personal":
            if [child.name for child in children] != [shared.name]:
                raise refuse("another or several user scopes")
        elif path.name == U._PENDING:
            if nested:
                raise refuse("learning pending, run again later")
        elif path.name == "universal_outcomes":
            outcomes = {child.name for child in children}
        elif re.fullmatch(r"[0-9a-f]{24}", path.name) and not nested:
            data, _ = _read_json(path / "config.json")
            if not (isinstance(data, dict) and data.get("enabled") is True and data.get("user_scope") == user_scope
                    and isinstance(data.get("project"), str) and U._ID.fullmatch(data["project"])
                    and engine._project_dir(root, data["project"]) == path):
                raise refuse(f"project {path.name} is not enabled and bound to this user scope")
            projects.add(path.name)
        else:
            raise refuse(f"unknown entry {path.name}")
    try:
        events = engine._events(shared)
        members = engine._members(events)
        origins = {event["origin"] for event in events if "origin" in event}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise refuse("malformed personal store") from None
    if not projects or members != dict.fromkeys(projects, True) or not origins <= projects or not outcomes <= projects:
        raise refuse("personal store members do not match the bound projects")
    return sorted(projects)


def _personal(args: argparse.Namespace, s: dict[str, Any]) -> dict[str, Any] | None:
    """Validated shared personal scope of plan/enable, or None for the default single-project engine."""
    recorded = (s["manifest"] or {}).get("personal")
    if args.infer_personal and not args.user_scope:
        raise Refused("--infer-personal needs --user-scope")
    if bool(args.user_scope) != bool(args.engine_root):
        raise Refused("--user-scope and --engine-root go together")
    if s["manifest"] is not None and bool(recorded) != bool(args.user_scope):
        raise Refused("this setup was recorded " + ("with" if recorded else "without") + " a shared personal scope; "
                      "re-enable never switches it (no migration): disable it, or use a new --state")
    if not args.user_scope:
        return None
    if not U._ID.fullmatch(args.user_scope):
        raise Refused("--user-scope must match [A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
    root = _path(args.engine_root, "engine-root")
    if recorded and [recorded.get("user_scope"), recorded.get("engine_root")] != [args.user_scope, str(root)]:
        raise Refused("--user-scope and --engine-root must equal the ones recorded for this setup")
    if any(_overlap(root, other) for other in (s["state"], s["home"], s["root"])):
        raise Refused("--engine-root must not be nested in or equal to --state, --codex-home or --project-root")
    if root.exists():
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise Refused("--engine-root must be a directory owned by you with mode 0700")
    registry, stamp = _registry(root)
    adopted: list[str] = []
    if registry is None:
        if root.exists() and any(root.iterdir()):
            adopted = _adoptable(root, args.user_scope)
        registry = {"schema": ENROLL_SCHEMA, "user_scope": args.user_scope, "projects": {}}
    if registry["user_scope"] != args.user_scope:
        raise Refused(f"{root} is enrolled for another user scope; one user scope per engine root")
    mine = {"state": str(s["state"]), "project_root": str(s["root"]), "codex_home": str(s["home"])}
    entry = registry["projects"].get(args.project)
    if entry is not None and entry != mine:
        raise Refused(f"project {args.project} is already enrolled in {root} by another setup; use another --project")
    if entry is None:
        from mnemostack.learning._universal import _project_dir
        if _project_dir(root, args.project).exists():
            raise Refused(f"{root} holds unenrolled engine state for project {args.project}; review it by hand")
    others = sorted(p for p in registry["projects"] if p != args.project)
    return dict(user_scope=args.user_scope, engine_root=root, infer_personal=args.infer_personal, others=others,
                adopted=adopted, identity=_identity(root) if adopted else None,
                registry=None if entry is not None else
                {**registry, "projects": {**registry["projects"], args.project: mine}}, stamp=stamp)


def _identity(root: Path) -> tuple[int, int]:
    info = root.lstat()
    return info.st_dev, info.st_ino


def _owned_engine(s: dict[str, Any]) -> Path | None:
    """Engine root of a recorded setup when its ownership is confirmed (own state, or own enrollment), else None."""
    manifest = s["manifest"]
    settings, personal = manifest.get("settings"), manifest.get("personal")
    recorded = settings.get("engine_root") if isinstance(settings, dict) else None
    if not personal:
        return s["state"] / "engine" if recorded == str(s["state"] / "engine") else None
    if (not isinstance(personal, dict) or not isinstance(recorded, str) or personal.get("engine_root") != recorded
            or not os.path.isabs(recorded)):
        return None
    root = Path(recorded)
    try:
        if not _safe_dir(root):
            return None
        registry, _ = _registry(root)
    except Refused:
        return None
    mine = {"state": str(s["state"]), "project_root": manifest.get("project_root"),
            "codex_home": manifest.get("codex_home")}
    ok = (registry is not None and registry["user_scope"] == personal.get("user_scope")
          and registry["projects"].get(manifest.get("project")) == mine)
    return root if ok else None


def _inherit(args: argparse.Namespace) -> list[str]:
    """Fill the personal scope of a new setup from an enabled, explicitly personal-enabled source setup; reads only.

    Inherited: user scope, engine root and inference from the source record, after its engine root's setups.json
    confirms the source enrollment and the engine confirms the binding; model, adjudicator model and secret runner
    when not given; the profile when --codex-home is omitted, and then its human attribution options. Nothing else.
    """
    if args.action not in ("plan", "enable"):
        raise Refused("--inherit-personal-from applies to plan and enable only")
    source = _path(args.inherit_personal_from, "inherit-personal-from")
    if not _safe_dir(source):
        raise Refused(f"{source}: no such source state directory")
    manifest, _ = _read_json(source / "setup.json")
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise Refused(f"{source}: no managed setup recorded there")
    if manifest.get("status") != "enabled" or manifest.get("engine_disabled") is True:
        raise Refused(f"{source}: the source setup is disabled; inherit only from an enabled one")
    personal, settings = manifest.get("personal"), manifest.get("settings")
    if not isinstance(personal, dict):
        raise Refused(f"{source}: the source setup has no explicit shared personal scope; nothing to inherit")
    if (not all(isinstance(manifest.get(k), str) and os.path.isabs(manifest[k])
                for k in ("codex_home", "project_root")) or not isinstance(settings, dict)
            or not isinstance(manifest.get("command"), str) or not U._ID.fullmatch(manifest.get("project") or "")
            or not U._ID.fullmatch(personal.get("user_scope") or "")
            or not isinstance(personal.get("infer_personal"), bool)):
        raise Refused(f"{source}/setup.json is malformed; review it by hand")
    engine_root = _owned_engine({"state": source, "manifest": manifest})
    if engine_root is None:
        raise Refused(f"{source}: the engine root's setups.json does not confirm this enrollment (unowned or "
                      "mismatched)")
    bridge, _ = _read_json(source / "bridge.json")
    if bridge != settings or settings.get("enabled") is not True or settings.get("project") != manifest["project"]:
        raise Refused(f"{source}: bridge.json is not enabled or disagrees with setup.json")
    try:
        argv = shlex.split(manifest["command"])
        runner, config = argv[argv.index("--runner") + 1], argv[argv.index("--config") + 1]
    except (ValueError, IndexError):
        raise Refused(f"{source}: the recorded hook command is malformed") from None
    if config != str(source / "bridge.json"):
        raise Refused(f"{source}: the recorded hook command belongs to another state directory")
    try:
        from mnemostack.learning import _universal as engine
    except ImportError:
        raise Refused(f"{sys.executable} cannot import mnemostack; run this with the hook's interpreter") from None
    project, user_scope = manifest["project"], personal["user_scope"]
    config_data = engine._config(engine_root, project)
    try:
        bound = config_data is not None and engine._personal(engine_root, project, config_data)[0] is not None
    except (OSError, ValueError, KeyError, TypeError):
        bound = False
    if (config_data is None or config_data.get("user_scope") != user_scope
            or (config_data.get("infer_personal") is True) != personal["infer_personal"] or not bound):
        raise Refused(f"{source}: the source project is not enabled and bound to its recorded personal scope "
                      "in the engine (unbound or mismatched)")
    if args.user_scope not in (None, user_scope) or args.engine_root not in (None, str(engine_root)):
        raise Refused("--user-scope and --engine-root, when given, must equal the source's")
    if args.project == project:
        raise Refused("--project must be a new project ID, not the source's")
    target = _path(args.project_root, "project-root")
    state = _path(args.state, "state")
    if _overlap(target, Path(manifest["project_root"])) or _overlap(state, source):
        raise Refused("--project-root and --state must not overlap the source's; inheritance adds a new project")
    notes = [f"user_scope={user_scope}", f"engine_root={engine_root}"]
    args.user_scope, args.engine_root = user_scope, str(engine_root)
    if personal["infer_personal"] and not args.infer_personal:
        args.infer_personal = True
        notes.append("infer_personal=True")
    for name, value in (("model", config_data.get("model")), ("adjudicator_model",
                                                            config_data.get("adjudicator_model")),
                        ("secret_runner", runner)):
        if getattr(args, name) is None and isinstance(value, str):
            setattr(args, name, value)
            notes.append(f"{name}={value}")
    if args.codex_home is None:
        args.codex_home = manifest["codex_home"]
        notes.append(f"codex_home={args.codex_home}")
        for name in ("human_attribution", "interactive_cli_only"):
            if settings.get(name) is True and not getattr(args, name):
                setattr(args, name, True)
                notes.append(f"{name}=True")
    return [f"inherited from {source} (project {project}): " + ", ".join(notes),
            "not inherited: project rules and evidence, bridge state, patch excerpts, outcomes, trials, outcome "
            "model, control settings, preselection, PreToolUse observation and guidance and default-profile acknowledgments; give them explicitly if wanted"]


def _preselect(args: argparse.Namespace, s: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """(setting for set_preselect or None for off, kept from the record) of plan/enable; off unless opted in."""
    recorded = (s["manifest"] or {}).get("preselect")
    if recorded is not None and not (isinstance(recorded, dict) and recorded.get("mode") in ("shadow", "on")
                                     and set(recorded) <= {"mode", "limit"}
                                     and (type(recorded.get("limit", 1)) is int and recorded.get("limit", 1) >= 1)):
        raise Refused("setup.json records an unusable preselect setting; review it by hand")
    if args.preselect is None:
        if args.preselect_limit is not None:
            raise Refused("--preselect-limit needs --preselect shadow or on")
        return recorded, recorded is not None  # Re-enable keeps the recorded setting; a new setup starts off.
    if args.preselect == "off":
        if args.preselect_limit is not None:
            raise Refused("--preselect-limit needs --preselect shadow or on")
        return None, False
    return {"mode": args.preselect, **({"limit": args.preselect_limit} if args.preselect_limit else {})}, False


def _enable_plan(args: argparse.Namespace, s: dict[str, Any]) -> list[tuple[str, Callable[[], None]]]:
    _toml()  # The hook is pinned to this interpreter, and status must be able to read the profile's config.toml.
    for name in ("model", "outcome_model", "adjudicator_model"):
        value = getattr(args, name)
        if (value is not None or name == "model") and not U._MODEL_ID.fullmatch(value or ""):
            raise Refused(f"--{name.replace('_', '-')} must be a short model identifier")
    if args.trials and not args.outcomes:
        raise Refused("--trials needs --outcomes")
    learn_opening = getattr(args, "learn_opening", False) is True
    if learn_opening and not (args.human_attribution and args.interactive_cli_only):
        raise Refused("--learn-opening needs --human-attribution and --interactive-cli-only")
    if args.interactive_cli_only and not args.human_attribution:
        raise Refused("--interactive-cli-only needs --human-attribution")
    control_share, control_repeats, kept = _control(args, s)
    preselect, preselect_kept = _preselect(args, s)
    runner = _path(args.secret_runner or "", "secret-runner")
    info = runner.lstat() if runner.exists() else None
    if (info is None or not stat.S_ISREG(info.st_mode) or not os.access(runner, os.X_OK)
            or info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022):
        raise Refused("--secret-runner must be an executable regular file owned by you or root, not writable "
                      "by others")
    try:
        from mnemostack.learning import universal as engine  # noqa: F401
    except ImportError:
        raise Refused(f"{sys.executable} cannot import mnemostack; run this with the hook's interpreter") from None
    state, manifest = s["state"], s["manifest"]
    personal = _personal(args, s)
    engine_root = personal["engine_root"] if personal else state / "engine"
    made: set[Path] = set()  # Setup creates only these, in this order; it never creates an ancestor.
    missing = []
    for d in (state, engine_root, state / "bridge", s["home"]):
        if d.parent not in made and not d.parent.is_dir() and str(d.parent) not in missing:
            missing.append(str(d.parent))
        made.add(d)
    if missing:
        raise Refused(f"missing parent directory {', '.join(missing)}; setup never creates ancestors: create it "
                      "yourself as a private directory (mkdir -m 700 PATH), then run plan again")
    if manifest is None and any((state / n).exists() for n in ("bridge.json", "engine", "bridge")):
        raise Refused(f"{state} holds state from an unmanaged setup; no migration is guessed, review it by hand")
    bridge = state / "bridge.json"
    command = shlex.join([sys.executable, "-IB", str(HOOK), "--gate-root", str(s["root"]), "--runner", str(runner),
                          "--config", str(bridge)] + (["--learn-opening"] if learn_opening else []))
    previous = manifest.get("command") if manifest else None
    peers = _peers(s, {command, previous})
    overlapping = sorted(str(root) for root in peers.values() if _overlap(root, s["root"]))
    if overlapping:
        raise Refused(f"another setup in {s['hooks_path']} covers an overlapping project root "
                      f"({', '.join(overlapping)}); one bridge per project root, refused")
    clash, flag = _others(s["doc"], command, previous, set(peers))
    if clash:
        raise Refused(f"another learning bridge is registered in {s['hooks_path']} at {', '.join(clash)}; "
                      "one bridge per profile, refused")
    shared_human = s["default"] and args.human_attribution
    if shared_human:
        competing = _competing(s, {command} | ({previous} if previous else set()) | set(peers))
        if competing:
            raise Refused("possible other Learning hooks: " + "; ".join(competing) + ". Human attribution in a "
                          "default profile never runs beside them and never disables them: remove them yourself")
    doc = json.loads(json.dumps(s["doc"]))
    created = list(manifest.get("created_events", [])) if manifest else []
    if previous and previous != command:
        _unregister(doc, previous, created)
    pretool = args.pretool_observe or args.pretool_guidance
    if not pretool and "PreToolUse" in doc["hooks"]:  # Off again: drop only this setup's slot.
        sub = {"hooks": {"PreToolUse": doc["hooks"]["PreToolUse"]}}
        _unregister(sub, command, created)
        doc["hooks"].pop("PreToolUse")
        doc["hooks"].update(sub["hooks"])
    registered = {event for event, _, _, cmd in _commands(doc) if cmd == command}
    matchers = {**MATCHERS, "PreToolUse": PRETOOL_MATCHER}
    for event in [*EVENTS, *(PRETOOL if pretool else ())]:
        if event not in registered:
            if event not in doc["hooks"]:
                created.append(event)
            doc["hooks"].setdefault(event, []).append(
                {**({"matcher": matchers[event]} if event in matchers else {}),
                 "hooks": [{"type": "command", "timeout": 30, "command": command}]})
    config = {"schema": U.SCHEMA, "enabled": True, "client": "codex", "project_root": str(s["root"]),
              "project": args.project, "engine_root": str(engine_root), "state_directory": str(state / "bridge"),
              "codex_home": str(s["home"]), "control_share": control_share, "patch_excerpts": args.patch_excerpts,
              "outcomes_enabled": args.outcomes, "trial_enabled": args.trials,
              "human_attribution": args.human_attribution,
              **({"learn_opening": True} if learn_opening else {}),
              **({"interactive_cli_only": True} if args.interactive_cli_only else {}),
              **({"outcome_model": args.outcome_model} if args.outcome_model else {}),
              **({"control_repeats": True} if control_repeats else {}),
              **({"pretool_observe": True} if args.pretool_observe else {}),
              **({"pretool_guidance": True} if args.pretool_guidance else {})}
    new_manifest = {"schema": MANIFEST_SCHEMA, "status": "enabled", "codex_home": str(s["home"]),
                    "project_root": str(s["root"]), "project": args.project, "command": command,
                    "hooks_json": str(s["hooks_path"]), "created_events": sorted(set(created)),
                    "created_file": s["created_file"], "settings": config,
                    **({"default_profile": True, "cli_origin_acknowledged": shared_human} if s["default"] else {}),
                    **({"personal": {"user_scope": personal["user_scope"], "engine_root": str(engine_root),
                                     "infer_personal": personal["infer_personal"]}} if personal else {}),
                    **({"preselect": preselect} if preselect else {})}
    old_bridge, old_stamp = _read_json(bridge)

    def dirs() -> None:
        for d in (state, engine_root, state / "bridge"):
            _private_dir(d)
        s["home"].mkdir(mode=0o700, exist_ok=True)

    def engine_on() -> None:
        from mnemostack.learning.universal import enable_project
        enable_project(engine_root, args.project, model=args.model, trials=args.trials,
                       adjudicator_model=args.adjudicator_model,
                       **({"user_scope": personal["user_scope"], "infer_personal": personal["infer_personal"]}
                          if personal else {}))

    steps = [(f"private directories {state}, {engine_root}, {state / 'bridge'} and profile {s['home']}", dirs)]
    if personal and personal["registry"] is not None:
        def enroll() -> None:
            if personal["adopted"] and (_identity(engine_root) != personal["identity"]
                                        or _adoptable(engine_root, personal["user_scope"]) != personal["adopted"]):
                raise Refused(f"{engine_root} changed during setup; nothing more was written, run again")
            _write(engine_root / ENROLLMENTS, personal["registry"], personal["stamp"])

        steps.append((f"enroll {args.project} in {engine_root / ENROLLMENTS} (0600; enrolled before: "
                      f"{', '.join(personal['others']) or 'none'}"
                      + (f"; adopts the unregistered shared root of {len(personal['adopted'])} bound remote "
                         "project(s), which stay unenrolled" if personal["adopted"] else "") + ")", enroll))
    if old_bridge != config:
        steps.append((f"write {bridge} (0600): {json.dumps(config)}", lambda: _write(bridge, config, old_stamp)))
    steps.append((f"engine: enable_project({engine_root}, {args.project}, model={args.model}, "
                  f"trials={args.trials}"
                  + (f", adjudicator_model={args.adjudicator_model}" if args.adjudicator_model else "")
                  + (f", user_scope={personal['user_scope']}, infer_personal={personal['infer_personal']}); personal "
                     f"practices shared with enrolled projects: {', '.join(personal['others']) or 'none yet'}"
                     if personal else "); no user scope, no cross-project inference")
                  + ("" if preselect else "; preselection off (enable_project leaves it off)"), engine_on))
    if preselect:
        def preselect_on() -> None:
            from mnemostack.learning.universal import set_preselect
            set_preselect(engine_root, args.project, mode=preselect["mode"], limit=preselect.get("limit"))

        steps.append((f"engine: set_preselect({engine_root}, {args.project}, mode={preselect['mode']}, "
                      f"limit={preselect.get('limit')}) (reapplied after enable_project, which resets it)",
                      preselect_on))
    if manifest != new_manifest:
        steps.append((f"write {state / 'setup.json'} (0600, ownership record)",
                      lambda: _write(state / "setup.json", new_manifest, s["manifest_stamp"])))
    if doc != s["doc"]:
        steps.append((f"update {s['hooks_path']}: add {sorted([*EVENTS, *(PRETOOL if args.pretool_observe or args.pretool_guidance else ())])} -> {command}"
                      + (" (replacing this setup's previous command)" if previous and previous != command else "")
                      + "; other hooks unchanged", lambda: _write(s["hooks_path"], doc, s["hooks_stamp"])))
    if preselect_kept:
        print(f"note: keeping the recorded preselect mode={preselect['mode']}, limit={preselect.get('limit')}; give "
              "--preselect off|shadow|on to change it")
    if kept:
        print(f"note: keeping the recorded control_share={control_share}"
              + (" and control_repeats" if control_repeats else "") + "; give --control-share to change it "
              "(a changed share reassigns arms of existing sessions)")
    if control_share > 0.0:
        print(f"warning: control experiment: about {control_share:.0%} of sessions get no guidance and never feed "
              "learning; their corrections, including revisions and revocations, are dropped. Isolated evaluation "
              "profile only, never for mixed users")
    if control_repeats:
        print("warning: control repeats: every human control prompt that follows a kept control turn is sent, with "
              "that turn's task, trace and outcome, to the extraction judge (one call, two with a repair) only to "
              "classify a repeat; nothing is learned. This adds model cost per control exchange (judge_costs "
              "phase measure)")
    if shared_human:
        print("note: default profile, human attribution: every interactive Codex CLI session under the project "
              "root is attributed to you; a CLI origin cannot distinguish automated terminal input from a human")
    if peers:
        print(f"note: {len(peers)} other managed setup(s) share {s['hooks_path']} for non-overlapping project roots; "
              "every hook event starts each registered bridge, and each ignores events outside its root")
    if flag:
        print(f"note: possible other Learning hooks at {', '.join(flag)} in {s['hooks_path']}; left unchanged, "
              "review them yourself to avoid double learning")
    return steps


def _control(args: argparse.Namespace, s: dict[str, Any]) -> tuple[float, bool, bool]:
    """(control_share, control_repeats, kept from the record) of plan/enable; refused outside an isolated profile."""
    settings = (s["manifest"] or {}).get("settings")
    settings = settings if isinstance(settings, dict) else {}
    old_share, old_repeats = settings.get("control_share", 0.0), settings.get("control_repeats", False)
    if not _share_value(old_share) or not isinstance(old_repeats, bool):
        raise Refused("setup.json records an unusable control setting; review it by hand")
    kept = args.control_share is None and (old_share > 0.0 or old_repeats)
    if args.control_share is None:  # Re-enable keeps a running experiment; only an explicit share changes it.
        share, repeats = float(old_share), old_repeats or args.control_repeats
    else:
        share, repeats = float(args.control_share), args.control_repeats
    if repeats and share == 0.0:
        raise Refused("--control-repeats needs a positive --control-share")
    if repeats and not args.human_attribution:
        raise Refused("--control-repeats needs --human-attribution (only human control prompts are classified)")
    if (share > 0.0 or repeats) and (s["default"] or s["selected"]):
        raise Refused("a control experiment runs only in an isolated, dedicated profile; --codex-home is your default "
                      "or currently selected Codex profile (or was recorded as one)")
    return share, repeats, kept


def _status(s: dict[str, Any]) -> None:
    manifest = s["manifest"]
    print(f"setup: {manifest.get('status') if manifest else 'none'} ({s['state']})")
    if manifest and manifest.get("status") == "disabled" and manifest.get("engine_disabled") is not True:
        print("engine: disable incomplete (hooks and bridge disconnected; the engine was left unchanged because its "
              "ownership was not confirmed, or this disable predates the record); run disable again")
    if manifest and manifest.get("default_profile") is True:
        print("profile: default or selected (recorded for every later enable); CLI origin acknowledged as not proof "
              f"of a human: {manifest.get('cli_origin_acknowledged') is True}")
    personal = (manifest or {}).get("personal")
    if isinstance(personal, dict):
        owned = _owned_engine(s)
        registry = _registry(owned)[0] if owned else None
        enrolled = (f"enrolled projects {', '.join(sorted(registry['projects']))}" if registry
                    else "ownership not confirmed")
        print(f"personal scope: user_scope={personal.get('user_scope')}, "
              f"infer_personal={personal.get('infer_personal')}, engine root {personal.get('engine_root')}: {enrolled}")
    if manifest:
        mode, limit = _engine_preselect(s)
        recorded = manifest.get("preselect") if isinstance(manifest.get("preselect"), dict) else {}
        print(f"preselect: recorded mode={recorded.get('mode', 'off')}, limit={recorded.get('limit')}; "
              f"engine applies mode={mode}, limit={limit}")
    bridge, _ = _read_json(s["state"] / "bridge.json")
    if isinstance(bridge, dict):
        keys = ("enabled", "human_attribution", "interactive_cli_only", "learn_opening", "patch_excerpts", "outcomes_enabled",
                "trial_enabled", "outcome_model", "control_share", "control_repeats", "pretool_observe",
                "pretool_guidance")
        print("bridge: " + ", ".join(f"{k}={bridge.get(k)}" for k in keys))
    command = manifest.get("command") if manifest else None
    for line in _trust(s["home"], s["hooks_path"], s["doc"], command) if command else ["not registered"]:
        print(f"hooks: {line}")
    peers = _peers(s, {command})
    if peers:
        print(f"same-profile setups: {len(peers)} other managed project root(s): "
              + ", ".join(sorted(str(p) for p in peers.values())))
    clash, flag = _others(s["doc"], command or "", None, set(peers))
    for label, items in (("other learning bridge", clash), ("possible other Learning hook", flag)):
        if items:
            print(f"{label}: {', '.join(items)} (not managed here)")


def _engine_preselect(s: dict[str, Any]) -> tuple[str, int | None]:
    """(mode, limit) the engine applies to this setup's project now; ("unknown", None) without confirmed ownership."""
    root = _owned_engine(s)
    if root is None:
        return "unknown", None
    try:
        from mnemostack.learning import _universal as engine
        config = engine._config(root, s["manifest"]["project"])
        return engine._preselect_config(config) if config is not None else ("off", None)
    except (ImportError, AttributeError, OSError, ValueError, TypeError):
        return "unknown", None


def _preselect_counts(raw: Any) -> dict[str, Any]:
    """preselect_report() per known mode at known count keys; reasons by fixed code, anything else is other."""
    out: dict[str, Any] = {"other_modes": 0}
    for mode, row in raw.items() if isinstance(raw, dict) else []:
        if mode not in _PRESELECT_MODES or not isinstance(row, dict):
            out["other_modes"] += 1
            continue
        counts = {k: row[k] for k in _PRESELECT_COUNTS
                  if isinstance(row.get(k), int) and not isinstance(row.get(k), bool) and row[k] >= 0}
        reasons: dict[str, int] = {}
        for reason, n in (row.get("by_reason") or {}).items() if isinstance(row.get("by_reason"), dict) else []:
            key = _label(reason, _PRESELECT_REASONS)
            reasons[key] = reasons.get(key, 0) + (n if isinstance(n, int) and not isinstance(n, bool) else 0)
        out[mode] = {**counts, "by_reason": dict(sorted(reasons.items()))}
    return out


def _safe_dir(path: Path) -> bool:
    """True for an existing directory owned by you and writable only by you; False if absent; else refused."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise Refused("a state directory is not a directory owned by you and writable only by you")
    return True


def _rows(path: Path) -> tuple[list[dict[str, Any]], int] | None:
    """(JSON object rows, unreadable line count) of a journal, None if absent; unsafe files are refused."""
    try:
        stamp = _stamp(path)
    except Refused:
        raise Refused("a journal is not a regular file owned by you and writable only by you") from None
    if stamp is None:
        return None
    if stamp[2] > _JOURNAL_MAX:
        raise Refused("a journal is too large to report on")
    rows, bad = [], 0
    with open(path, "rb") as handle:
        for line in handle.read().decode("utf-8", "replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if isinstance(row, dict):
                rows.append(row)
            else:
                bad += 1
    return rows, bad


def _number(value: Any) -> int | float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _counts(value: Any) -> tuple[Any, int]:
    """Numeric leaves of a summary, nested by field name; (tree, omitted keys). Strings and lists are dropped."""
    out: dict[str, Any] = {}
    omitted = 0
    for key, item in value.items():
        if not isinstance(key, str) or not _FIELD.fullmatch(key):
            omitted += 1
        elif isinstance(item, dict):
            sub, more = _counts(item)
            omitted += more
            if sub:
                out[key] = sub
        elif _number(item) is not None:
            out[key] = item
    return out, omitted


def _label(value: Any, known: tuple[str, ...]) -> str:
    return value if isinstance(value, str) and value in known else "other"


def _usage(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, int]], int]:
    phases: dict[str, dict[str, int]] = {}
    unnamed = 0
    for row in rows:
        phase = _label(row.get("phase"), _PHASES)
        unnamed += phase == "other"
        total = phases.setdefault(phase, dict.fromkeys(("rows",) + _COUNTS, 0))
        total["rows"] += 1
        for key in _COUNTS:
            total[key] += int(_number(row.get(key)) or 0)
    return dict(sorted(phases.items())), unnamed


_DIAGNOSTIC_KEYS = ("cached_input_tokens", "missing_usage_calls", "http_write_attempts", "http_writes_missing_usage",
                    "http_writes_with_cached_input_count")  # As _universal._DIAGNOSTIC_KEYS.
_DIAGNOSTIC_MAX = 10**9


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= _DIAGNOSTIC_MAX else None


def _apply_diagnostics(row: dict[str, Any]) -> tuple[str, dict[str, int]]:
    """Category of one apply stage's ``diagnostics`` and its counters; strict allowlist and cross checks.

    ``unreported``: no diagnostics (older rows or evaluators). ``invalid``: a known key missing or out of range, or
    counts that contradict each other or the stage's own calls, attempts and input tokens. ``no_write``: no HTTP
    write. ``incomplete``: a write without usage or without a cached-token field. ``covered``: every write
    reported usage and cached tokens, so cached input, zero included, is known for the whole stage.
    """
    raw = row.get("diagnostics")
    if raw is None:
        return "unreported", {}
    data = {key: _count(raw.get(key)) for key in _DIAGNOSTIC_KEYS} if isinstance(raw, dict) else {}
    calls, tokens, attempts = _count(row.get("calls")), _count(row.get("input_tokens")), row.get("attempts")
    if not data or None in data.values() or calls is None or tokens is None:
        return "invalid", {}
    writes, cached = data["http_write_attempts"], data["cached_input_tokens"]
    if (writes > calls or data["missing_usage_calls"] > calls
            or data["http_writes_missing_usage"] > min(writes, data["missing_usage_calls"])
            or data["http_writes_with_cached_input_count"] > writes or cached > tokens
            or (cached and not data["http_writes_with_cached_input_count"])
            or (_count(attempts) is not None and writes > attempts)):
        return "invalid", {}
    if not writes:
        return "no_write", data
    if data["http_writes_missing_usage"] or data["http_writes_with_cached_input_count"] != writes:
        return "incomplete", data
    return "covered", data


def _selection(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Prompt-time apply stages from the engine usage journal; fixed codes only, nothing inferred for old rows."""
    out = dict(stages=0, instrumented_stages=0, uninstrumented_stages=0, invalid_metadata_stages=0,
               attempted_requests=0, retried_stages=0, failed_attempts=0, stages_with_reply=0, failed_stages=0,
               elapsed_ms=0, input_tokens=0, output_tokens=0)
    reasons: dict[str, int] = {}
    diag = dict(unreported_stages=0, invalid_stages=0, no_write_stages=0, incomplete_stages=0, covered_stages=0,
                covered_zero_cached_stages=0, covered_input_tokens=0, covered_cached_input_tokens=0,
                covered_noncached_input_tokens=0, http_write_attempts=0, http_writes_missing_usage=0,
                missing_usage_calls=0)
    elapsed: list[int] = []
    for row in rows:
        if row.get("phase") != "apply":
            continue
        out["stages"] += 1
        for key in ("elapsed_ms", "input_tokens", "output_tokens"):
            out[key] += int(_number(row.get(key)) or 0)
        if _count(row.get("elapsed_ms")) is not None:
            elapsed.append(row["elapsed_ms"])
        kind, data = _apply_diagnostics(row)
        diag[kind + "_stages"] += 1
        for key in ("http_write_attempts", "http_writes_missing_usage", "missing_usage_calls"):
            diag[key] += data.get(key, 0)
        if kind == "covered":
            diag["covered_zero_cached_stages"] += data["cached_input_tokens"] == 0
            diag["covered_input_tokens"] += row["input_tokens"]
            diag["covered_cached_input_tokens"] += data["cached_input_tokens"]
            diag["covered_noncached_input_tokens"] += row["input_tokens"] - data["cached_input_tokens"]
        if "attempts" not in row and "reason" not in row:
            out["uninstrumented_stages"] += 1
            continue
        attempts, reason = row.get("attempts"), row.get("reason")
        if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 0 or not isinstance(reason, str):
            out["invalid_metadata_stages"] += 1
            continue
        reason = _label(reason, _STAGE_REASONS)
        replied = reason == "ok" and attempts > 0
        out["instrumented_stages"] += 1
        out["attempted_requests"] += attempts
        out["retried_stages"] += attempts >= 2
        out["failed_attempts"] += attempts - int(replied)
        out["stages_with_reply"] += replied
        out["failed_stages"] += not replied
        reasons[reason] = reasons.get(reason, 0) + 1
    out["final_reasons"] = dict(sorted(reasons.items()))
    spread = _spread(elapsed, out["stages"] - len(elapsed))
    ordered = sorted(elapsed)
    spread["p90"] = ordered[max(0, math.ceil(0.9 * len(ordered)) - 1)] if ordered else None
    out["elapsed_ms_stage"] = spread
    out["diagnostics"] = diag
    return out


def _spread(values: list[int | float], unknown: int) -> dict[str, Any]:
    """Rows with a usable value, rows without one, and total, max and nearest-rank p50/p95 (null without rows)."""
    ordered = sorted(values)
    rank = (lambda q: ordered[max(0, math.ceil(q * len(ordered)) - 1)]) if ordered else (lambda q: None)
    return {"rows": len(ordered), "unknown": unknown, "total": sum(ordered) if ordered else None,
            "max": ordered[-1] if ordered else None, "p50": rank(0.5), "p95": rank(0.95)}


def _prompts(found: tuple[list[dict[str, Any]], int] | None) -> dict[str, Any]:
    """Per-arm prompt accounting from the bridge's prompts.jsonl at known keys only; nothing is echoed."""
    out: dict[str, Any] = {"present": found is not None, "unreadable_lines": found[1] if found else 0,
                           "unknown_arm_rows": 0}
    times: dict[str, dict[str, tuple[list[int | float], list[int]]]] = {}
    for arm in ("treatment", "control"):
        out[arm] = dict(prompts=0, withheld=0, withheld_unknown=0, offered=0, offered_unknown=0,
                        offered_chars=0, offered_chars_unknown=0, lost_after_reply=0, lost_after_reply_unknown=0)
        times[arm] = {key: ([], [0]) for key in ("elapsed_ms", "pending_wait_ms")}
    for row in found[0] if found else []:
        arm = row.get("arm")
        if arm not in ("treatment", "control"):
            out["unknown_arm_rows"] += 1
            continue
        data = out[arm]
        data["prompts"] += 1
        for key in ("withheld", "offered", "lost_after_reply"):  # Rows before lost_after_reply: unknown.
            value = row.get(key)
            if isinstance(value, bool):
                data[key] += value
            else:
                data[key + "_unknown"] += 1
        chars = row.get("offered_chars")
        if isinstance(chars, int) and not isinstance(chars, bool) and chars >= 0:
            data["offered_chars"] += chars
        else:
            data["offered_chars_unknown"] += 1
        for key, (values, unknown) in times[arm].items():
            value = _number(row.get(key))
            if value is not None and math.isfinite(value) and value >= 0:
                values.append(value)
            else:
                unknown[0] += 1
    for arm in ("treatment", "control"):
        for key, (values, unknown) in times[arm].items():
            out[arm][key] = _spread(values, unknown[0])
    return out


def _refusals(found: tuple[list[dict[str, Any]], int] | None) -> dict[str, Any]:
    """Engine refusals (phase and reason codes only) counted by known category; anything else is "other"."""
    if found is None:
        return {"present": False, "total": 0}
    by_reason: dict[str, int] = {}
    by_phase: dict[str, dict[str, int]] = {}
    rows = [row for row in found[0] if row.get("phase") not in ("adjudicate", "replace")]  # Counted by _coded.
    for row in rows:
        phase, reason = _label(row.get("phase"), _PHASES), _label(row.get("reason"), _REASONS)
        by_reason[reason] = by_reason.get(reason, 0) + 1
        inner = by_phase.setdefault(phase, {})
        inner[reason] = inner.get(reason, 0) + 1
    return {"present": True, "total": len(rows), "unreadable_lines": found[1],
            "by_reason": dict(sorted(by_reason.items())),
            "by_phase": {k: dict(sorted(v.items())) for k, v in sorted(by_phase.items())}}


def _coded(found: tuple[list[dict[str, Any]], int] | None, phase: str, outcomes: dict[str, str],
           errors: tuple[str, ...]) -> dict[str, Any]:
    """Rows of one engine step in refusals.jsonl: outcomes by fixed code and class, errors by fixed code, else other."""
    out: dict[str, Any] = dict(present=found is not None, total=0, outcomes=0, errors=0, other=0,
                               by_class=dict.fromkeys(outcomes.values(), 0), by_outcome={}, by_error={})
    for row in found[0] if found else []:
        if row.get("phase") != phase:
            continue
        reason, out["total"] = row.get("reason"), out["total"] + 1
        if isinstance(reason, str) and reason in outcomes:
            out["outcomes"] += 1
            out["by_class"][outcomes[reason]] += 1
            out["by_outcome"][reason] = out["by_outcome"].get(reason, 0) + 1
        elif isinstance(reason, str) and reason in errors:
            out["errors"] += 1
            out["by_error"][reason] = out["by_error"].get(reason, 0) + 1
        else:
            out["other"] += 1
    out["by_outcome"], out["by_error"] = dict(sorted(out["by_outcome"].items())), dict(sorted(out["by_error"].items()))
    return out


def _learning_state(practices: Any) -> dict[str, Any]:
    """Latest practice states of list_practices() by fixed scope and status, and version history; counts only."""
    scopes = {scope: dict.fromkeys(_STATE_STATUSES + ("other",), 0) for scope in _STATE_SCOPES + ("other",)}
    history = dict(practices=0, versions=0, revised_practices=0, invalid_entries=0)
    for entry in practices if isinstance(practices, list) else []:
        versions = entry.get("versions") if isinstance(entry, dict) else None
        if not isinstance(versions, list) or not versions or not isinstance(versions[-1], dict):
            history["invalid_entries"] += 1
            continue
        status = entry.get("status")
        if status == "active" and versions[-1].get("suppressed") is True:
            status = "suppressed"
        scopes[_label(entry.get("scope"), _STATE_SCOPES)][_label(status, _STATE_STATUSES)] += 1
        history["practices"] += 1
        history["versions"] += len(versions)
        history["revised_practices"] += len(versions) > 1
    return {"by_scope": scopes, "history": history}


def _hypotheses(found: tuple[list[dict[str, Any]], int] | None) -> dict[str, Any]:
    """Latest status per hypothesis id as universal_outcomes.hypotheses() replays it; counts only, no id echoed."""
    current: dict[str, str] = {}
    invalid = 0
    for row in found[0] if found else []:
        event, hypothesis, hid = row.get("event"), row.get("hypothesis"), row.get("hypothesis_id")
        if event == "proposed" and isinstance(hypothesis, dict) and isinstance(hypothesis.get("hypothesis_id"), str):
            current[hypothesis["hypothesis_id"]] = _label(hypothesis.get("status"), _HYPOTHESIS_STATUSES)
        elif event != "proposed" and isinstance(event, str) and isinstance(hid, str) and hid in current:
            current[hid] = _label(event, _HYPOTHESIS_STATUSES)
        else:
            invalid += 1
    by_status = dict.fromkeys(_HYPOTHESIS_STATUSES + ("other",), 0)
    for status in current.values():
        by_status[status] += 1
    return {"present": found is not None, "hypotheses": len(current), "by_status": by_status,
            "invalid_rows": invalid, "unreadable_lines": found[1] if found else 0}


def _report(s: dict[str, Any]) -> dict[str, Any]:
    """Content-free counts of the recorded setup. Reads only; no model call; no ID, path or text in the result."""
    manifest, state = s["manifest"], s["state"]
    settings = manifest.get("settings")
    engine_root, bridge_root = _owned_engine(s), state / "bridge"
    if (not isinstance(settings, dict) or engine_root is None
            or settings.get("state_directory") != str(bridge_root) or settings.get("project") != manifest["project"]):
        raise Refused("setup.json does not describe this state directory; refused")
    project = manifest["project"]
    try:
        from mnemostack.learning import universal as engine
        from mnemostack.learning._universal import _project_dir
    except ImportError:
        raise Refused(f"{sys.executable} cannot import mnemostack; run this with the hook's interpreter") from None
    store = _project_dir(engine_root, project)
    outcome_dir = engine_root / "universal_outcomes" / store.name  # Same digest as universal_outcomes._store.
    bridge_dir = bridge_root / U._digest("project", str(s["root"]))
    for d in (state, engine_root, bridge_root, engine_root / "universal_outcomes", store, outcome_dir, bridge_dir):
        _safe_dir(d)
    for name in ("events.jsonl", "config.json"):
        _stamp(store / name)
    refusal_rows = _rows(store / "refusals.jsonl")
    refusals = _refusals(refusal_rows)
    adjudication = _coded(refusal_rows, "adjudicate", _ADJUDICATE_OUTCOMES, _ADJUDICATE_ERRORS)
    replacement = _coded(refusal_rows, "replace", _REPLACE_OUTCOMES, _REPLACE_ERRORS)
    engine_config, _ = _read_json(store / "config.json")
    engine_config = engine_config if isinstance(engine_config, dict) else {}
    engine_model, adjudicator = engine_config.get("model"), engine_config.get("adjudicator_model")
    outcome_model = settings.get("outcome_model")
    job_models: dict[str, int] = {}
    try:
        summary = engine.summary(engine_root, project)
    except (ValueError, KeyError, TypeError):
        raise Refused("the engine evidence log is unreadable; nothing reported") from None
    counts, omitted = _counts(summary if isinstance(summary, dict) else {})
    try:
        learning_state = dict(_learning_state(engine.list_practices(engine_root, project)),
                              hypotheses=_hypotheses(_rows(outcome_dir / "hypotheses.jsonl")))
    except (ValueError, KeyError, TypeError, StopIteration):
        raise Refused("the engine evidence log is unreadable; nothing reported") from None

    journals: dict[str, Any] = {}
    totals = dict.fromkeys(_COUNTS, 0)
    selection = _selection([])
    for label, path in (("engine", store / "usage.jsonl"), ("outcomes", outcome_dir / "usage.jsonl")):
        found = _rows(path)
        if found is None:
            journals[label] = {"present": False}
            continue
        if label == "engine":
            selection = _selection(found[0])
        phases, unnamed = _usage(found[0])
        for total in phases.values():
            for key in _COUNTS:
                totals[key] += total[key]
        journals[label] = {"present": True, "rows": len(found[0]), "unreadable_lines": found[1],
                           "unnamed_phase_rows": unnamed, "by_phase": phases}

    try:
        comparison = _preselect_counts(engine.preselect_report(engine_root, project))
    except (ValueError, KeyError, TypeError, AttributeError):
        comparison = {"unreadable": True}
    engine_mode, engine_limit = _engine_preselect(s)
    recorded_preselect = manifest.get("preselect") if isinstance(manifest.get("preselect"), dict) else {}
    preselect = {"recorded_mode": _label(recorded_preselect.get("mode", "off"), _PRESELECT_MODES),
                 "engine_mode": _label(engine_mode, _PRESELECT_MODES), "engine_limit": engine_limit,
                 "comparison": comparison}
    jobs = _rows(bridge_dir / "outcomes.jsonl")
    verify = dict(jobs=0, calls=0, input_tokens=0, output_tokens=0, elapsed_ms=0)
    skipped = dict.fromkeys(_BACKGROUND_STEPS + ("other",), 0)
    results: dict[str, int] = {}
    for row in jobs[0] if jobs else []:
        model = row.get("model")  # Roles only, never the identifier.
        role = ("unrecorded" if model is None else "outcome_model" if outcome_model and model == outcome_model
                else "engine_model" if isinstance(engine_model, str) and model == engine_model else "other")
        job_models[role] = job_models.get(role, 0) + 1
        result = row.get("result")
        key = _label(result, _RESULTS)
        results[key] = results.get(key, 0) + 1
        for step in row.get("skipped") or [] if isinstance(row.get("skipped"), list) else []:
            skipped[step if step in _BACKGROUND_STEPS else "other"] += 1
        if "verify_calls" in row:
            tokens = row.get("verify_tokens") if isinstance(row.get("verify_tokens"), list) else []
            verify["jobs"] += 1
            verify["calls"] += int(_number(row.get("verify_calls")) or 0)
            verify["input_tokens"] += int(_number(tokens[0] if tokens else 0) or 0)
            verify["output_tokens"] += int(_number(tokens[1] if len(tokens) > 1 else 0) or 0)
            verify["elapsed_ms"] += round((_number(row.get("verify_s")) or 0) * 1000)
    bridge = settings
    return {
        "schema": "learning-universal-report/1",
        "setup": {"status": manifest.get("status"),
                  **{k: bridge.get(k) is True for k in ("outcomes_enabled", "trial_enabled", "patch_excerpts",
                                                        "human_attribution", "interactive_cli_only", "learn_opening")},
                  "control_share": (float(bridge.get("control_share", 0.0))
                                    if _share_value(bridge.get("control_share", 0.0)) else None),
                  "control_repeats": bridge.get("control_repeats") is True,
                  "personal_scope": isinstance(manifest.get("personal"), dict),
                  "infer_personal": (manifest.get("personal") or {}).get("infer_personal") is True},
        "summary": counts,
        "summary_omitted_keys": omitted,
        "learning_state": learning_state,
        "arms": _arms(summary),
        "judge_costs": {"totals": totals, "journals": journals},
        "refusals": refusals,
        "adjudication": adjudication,
        "replacement": replacement,
        "models": {"engine_model_configured": isinstance(engine_model, str),
                   "adjudicator_model_configured": isinstance(adjudicator, str),
                   "adjudicator_differs_from_engine_model": (isinstance(adjudicator, str)
                                                             and adjudicator != engine_model),
                   "outcome_model_configured": isinstance(outcome_model, str),
                   "outcome_jobs_by_model": dict(sorted(job_models.items()))},
        "foreground_selection": selection,
        "preselect": preselect,
        "foreground_prompts": _prompts(_rows(bridge_dir / "prompts.jsonl")),
        "pretool_observation": _pretool(_rows(bridge_dir / "pretool.jsonl"), bridge.get("pretool_observe") is True,
                                        bridge.get("pretool_guidance") is True),
        "background_coverage": {
            "outcomes_enabled": bridge.get("outcomes_enabled") is True,
            "outcome_job_log_present": jobs is not None,
            "outcome_jobs": sum(results.values()),
            "outcome_job_results": dict(sorted(results.items())),
            "outcome_job_log_unreadable_lines": jobs[1] if jobs else 0,
            "not_in_usage_journals": {"verify": verify},
            "skipped_steps": skipped,
        },
        "notes": {"repeats": _REPEATS_NOTE, "coverage": _COVERAGE_NOTE, "refusals": _REFUSALS_NOTE,
                  "foreground_selection": _SELECTION_NOTE, "adjudication": _ADJUDICATION_NOTE,
                  "replacement": _REPLACEMENT_NOTE, "arms": _ARMS_NOTE, "measure": _MEASURE_NOTE,
                  "foreground_prompts": _PROMPTS_NOTE, "learning_state": _LEARNING_STATE_NOTE,
                  "preselect": _PRESELECT_NOTE, "pretool_observation": _PRETOOL_NOTE},
    }


_PRETOOL_REASONS = ("eligible", "control", "injected", "no_primary", "primary_delivered", "no_candidates",
                    "learning_pending", "disabled", "changed", "unknown", "delivered", "empty", "no_engine",
                    "unsupported_kind")
_PRETOOL_KINDS = ("shell", "edit", "mcp", "other")
_PRETOOL_NOTE = ("pretool_observation counts the bridge's opt-in PreToolUse rows by fixed reason and coarse tool kind, "
                 "apart from foreground_prompts: one row per open turn when denied or observe-only, one per new kind "
                 "with guidance until one delivery. eligible and empty mean the primary decision delivered nothing "
                 "while a deliverable practice existed and the practice state was unchanged; delivered means the "
                 "engine's read-only guidance was sent as additionalContext. That context arrives after the pending "
                 "tool call was chosen and does not stop or change it; it is not evidence that the call or the first "
                 "action changed, nor an outcome")


def _pretool(found: tuple[list[dict[str, Any]], int] | None, observe: bool, guidance: bool) -> dict[str, Any]:
    """PreToolUse rows at known keys and fixed codes only; nothing is echoed."""
    out: dict[str, Any] = {"observe": observe, "guidance": guidance, "present": found is not None,
                           "unreadable_lines": found[1] if found else 0, "rows": 0, "delivered": 0,
                           "delivered_chars": 0}
    reasons: dict[str, int] = {}
    kinds: dict[str, int] = {}
    for row in found[0] if found else []:
        out["rows"] += 1
        delivered = row.get("delivered") is True
        out["delivered"] += delivered
        chars = row.get("delivered_chars")
        if delivered and isinstance(chars, int) and not isinstance(chars, bool) and chars >= 0:
            out["delivered_chars"] += chars
        reason, kind = _label(row.get("reason"), _PRETOOL_REASONS), _label(row.get("kind"), _PRETOOL_KINDS)
        reasons[reason] = reasons.get(reason, 0) + 1
        kinds[kind] = kinds.get(kind, 0) + 1
    out.update(by_reason=dict(sorted(reasons.items())), by_kind=dict(sorted(kinds.items())))
    return out


def _arms(summary: Any) -> dict[str, Any]:
    """Both arms of summary()["arms"] at known keys only; null rates stay null, absent keys are listed, never 0."""
    arms = summary.get("arms") if isinstance(summary, dict) else None
    out: dict[str, Any] = {}
    for arm in ("treatment", "control"):
        data = arms.get(arm) if isinstance(arms, dict) else None
        if not isinstance(data, dict):
            out[arm] = {"present": False}
            continue
        row: dict[str, Any] = {"present": True}
        missing, invalid = [], []
        for key in _ARM_COUNTS + _ARM_RATES:
            if key not in data:
                missing.append(key)
                continue
            value = data[key]
            ok = (isinstance(value, int) and not isinstance(value, bool) and value >= 0 if key in _ARM_COUNTS
                  else value is None or (_number(value) is not None and math.isfinite(value) and value >= 0))
            if ok:
                row[key] = value
            else:
                invalid.append(key)
        row.update(missing_keys=missing, invalid_keys=invalid,
                   unknown_keys=sum(1 for key in data if key not in _ARM_COUNTS + _ARM_RATES))
        out[arm] = row
    return out


def _flat(value: Any, prefix: str = "") -> list[str]:
    if isinstance(value, dict):
        return [line for k, v in value.items() for line in _flat(v, f"{prefix}{k}.")]
    return [f"{prefix[:-1]}={value}"]


def _disable_plan(s: dict[str, Any]) -> list[tuple[str, Callable[[], None]]]:
    manifest = s["manifest"]
    if manifest is None:
        raise Refused(f"no setup recorded in {s['state']}; nothing of this setup to disable")
    doc = json.loads(json.dumps(s["doc"]))
    _unregister(doc, manifest["command"], manifest.get("created_events", []))
    state, bridge = s["state"], s["state"] / "bridge.json"
    old_bridge, old_stamp = _read_json(bridge)
    steps = []
    if doc != s["doc"]:
        steps.append((f"remove this setup's hooks from {s['hooks_path']}; other hooks unchanged",
                      lambda: _write(s["hooks_path"], doc, s["hooks_stamp"])))
    if isinstance(old_bridge, dict) and old_bridge.get("enabled") is not False:
        steps.append((f"set enabled=false in {bridge}", lambda: _write(bridge, {**old_bridge, "enabled": False},
                                                                         old_stamp)))

    engine_root = _owned_engine(s)

    def engine_off() -> None:
        from mnemostack.learning.universal import disable_project
        disable_project(engine_root, manifest["project"])

    # "disabled" keeps its local meaning (hooks removed, bridge off); engine_disabled records the engine side.
    done = manifest.get("engine_disabled") is True
    if engine_root is None and not done:  # Never write to an engine root this setup cannot prove it owns.
        s["engine_incomplete"] = True
        print("note: engine ownership not confirmed (enrollment or state changed); the engine is left unchanged. "
              "Hooks and bridge are disconnected; run disable again once ownership is restored (exit code 3)")
    elif engine_root is not None and not done:
        steps.append((f"engine: disable_project for this project only (evidence and enrollment kept in "
                      f"{engine_root})", engine_off))
    final = {**manifest, "status": "disabled", "engine_disabled": engine_root is not None or done}
    if manifest != final:
        steps.append((f"mark {state / 'setup.json'} disabled (engine_disabled={final['engine_disabled']})",
                      lambda: _write(state / "setup.json", final, s["manifest_stamp"])))
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", nargs="?", default="plan", choices=("plan", "enable", "status", "disable", "report"))
    parser.add_argument("--codex-home", help="absolute Codex profile; may be omitted with --inherit-personal-from "
                                             "to use the source's profile")
    for name in ("project-root", "state", "project"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--inherit-personal-from", help="plan, enable: absolute state directory of an enabled setup "
                        "with a shared personal scope; a new project joins that scope (see UNIVERSAL.md)")
    parser.add_argument("--model", help="engine judge model ID (plan, enable)")
    parser.add_argument("--outcome-model", help="optional stronger model for background outcome steps")
    parser.add_argument("--adjudicator-model", help="optional model for the engine's tie-break on disputed changes "
                                                    "(default: --model)")
    parser.add_argument("--user-scope", help="opt-in shared personal scope ID (needs --engine-root)")
    parser.add_argument("--engine-root", help="absolute private engine root shared by the enrolled projects")
    parser.add_argument("--control-share", type=_share, help="isolated evaluation only: share (0..1) of sessions "
                        "in the control arm (no guidance, never learns); omitted on re-enable keeps the recorded one")
    parser.add_argument("--control-repeats", action="store_true", help="with a positive --control-share and "
                        "--human-attribution: classify repeated corrections in control (extra judge calls)")
    parser.add_argument("--preselect", choices=_PRESELECT_MODES, help="plan, enable: opt-in bounded preselection "
                        "before the applicability call (default off; omitted on re-enable keeps the recorded one; "
                        "never inherited)")
    parser.add_argument("--preselect-limit", type=_limit, help="with --preselect shadow or on: practices judged in "
                        "full (engine default 12)")
    parser.add_argument("--secret-runner", help="absolute executable that runs its argv with the API key set")
    for name in ("human-attribution", "interactive-cli-only", "learn-opening", "patch-excerpts", "outcomes", "trials",
                 "allow-default-profile", "acknowledge-cli-origin-not-human",
                 "pretool-observe", "pretool-guidance"):
        parser.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--infer-personal", action="store_true",
                        help="infer across opted-in projects from matching projects or one independently "
                             "confirmed standing preference (requires --user-scope)")
    parser.add_argument("--dry-run", action="store_true", help="with enable or disable: print only")
    parser.add_argument("--format", choices=("json", "text"), default="json", help="report output (default json)")
    args = parser.parse_args(argv)
    if args.codex_home is None and not args.inherit_personal_from:
        parser.error("--codex-home is required")
    try:
        if os.name != "posix":
            raise Refused("POSIX only")
        if args.inherit_personal_from:
            for line in _inherit(args):
                print(f"note: {line}")
        s = _setup(args)
        if args.action == "status":
            _status(s)
            return 0
        if args.action == "report":
            report = _report(s)
            print(json.dumps(report, indent=2) if args.format == "json" else "\n".join(_flat(report)))
            return 0
        steps = _disable_plan(s) if args.action == "disable" else _enable_plan(args, s)
        apply = args.action in ("enable", "disable") and not args.dry_run
        for text, run in steps:
            print(("apply: " if apply else "would: ") + text)
            if apply:
                run()
        if apply and args.action == "enable":
            print(f"next: start Codex with CODEX_HOME set to the profile and review its {len(EVENTS)} hooks "
                  f"({', '.join(EVENTS)}) in its hook UI")
        return 3 if s.get("engine_incomplete") else 0
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"refused: {exc.__class__.__name__}: {exc.filename or ''}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
