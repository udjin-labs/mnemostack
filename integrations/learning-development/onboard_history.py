"""Owner CLI: bootstrap a fresh enrolled Codex project from its own earlier sessions in one command (POSIX).

Default: a local, read-only preview (discovery, candidate rows, fresh-profile check, model and call cap); no
writes, network or model calls. ``--interactive`` on a real terminal asks twice, default no: once before any
masked text is sent to the project's configured model (learning only into a new private sandbox), and once to
adopt the exact resulting plan into the live project. It composes ``rollout_history`` (discover, rows, write)
and ``history_bootstrap`` (apply, adopt); it adds no learning logic. See HISTORY_BOOTSTRAP.md, "One command".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import history_bootstrap as HB  # noqa: E402
import rollout_history as RH  # noqa: E402

STATEMENT_CHARS = 300


def _safe(value: Any, limit: int = STATEMENT_CHARS) -> str:
    """Plain one-line text for a terminal: every non-printable character (controls, escapes, bidi marks) blanked."""
    text = "".join(c if c.isprintable() else " " for c in str(value))
    return text if len(text) <= limit else text[:limit] + " [cut]"


def _fresh(config: Any, settings: dict[str, Any]) -> str:
    """Empty when the live profile has no experience and no unfinished learning, else the refusal (before spending)."""
    logs = HB._logs(config.engine_root, config.project, settings.get("user_scope"))
    try:
        HB._fresh(config, settings, {name: HB._bytes(path) for name, path in logs.items()})
    except (HB.Refused, ValueError) as error:
        return str(error) if isinstance(error, HB.Refused) else "unreadable live log"
    return ""


def _sandbox_root(config: Any) -> Path:
    """Private per-owner directory for kept sandboxes, outside the project, profile and engine."""
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "mnemostack-bootstrap"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = base.lstat()
    HB._require(info.st_uid == os.geteuid() and not info.st_mode & 0o077 and base.is_dir() and not base.is_symlink(),
                f"{base}: must be your private (0700) directory")
    for other in (config.root, config.engine_root, config.sessions):
        HB._require(not HB._inside(base.resolve(), Path(os.path.realpath(other))), "sandbox root overlaps live data")
    return base


def survey(bridge: str, since: str | None, limit: int, max_calls: int, newest: int | None = None,
           direct: str | None = None) -> dict[str, Any]:
    """Everything the owner decides on, read only. ``direct`` is ``tail`` with --direct-segments."""
    HB._require(1 <= max_calls <= HB.MAX_CALLS, f"--max-calls must be 1 to {HB.MAX_CALLS}")
    config, settings = HB.live(bridge)
    paths, digests, found, token = RH.discover(config, since, limit, direct)
    rows: dict[str, Any] = {}
    if paths:
        listed, rows = RH.rows(config, paths, digests, direct)
        rows["rows_selected"] = len(RH.window(listed, rows, newest))
    return dict(config=config, settings=settings, paths=paths, digests=digests, token=token, discovery=found,
                rows={k: v for k, v in rows.items() if k != "files"}, fresh=_fresh(config, settings))


def _explain(s: dict[str, Any], max_calls: int, out: TextIO, analysis_rows: int | None = None) -> None:
    d, r, cfg = s["discovery"], s["rows"], s["settings"]
    days = sorted({item["day"] for item in d["selected"]})
    if analysis_rows is None:
        print(f"Sessions: {len(s['paths'])} selected ({days[0]} to {days[-1]}), {r.get('turns', 0)} turns, "
              f"{r.get('rows_selected', 0)} rows to evaluate ({r.get('opening_rows', 0)} opening requests in all "
              f"{r.get('rows_total', 0)} rows).", file=out)
    else:
        print(f"Sessions: {len(s['paths'])} selected ({days[0]} to {days[-1]}), {r.get('turns', 0)} turns.",
              file=out)
    if r.get("rows_omitted_older"):
        print(f"Window (--newest-rows): {r['rows_omitted_older']} older rows not used, "
              f"{r['openings_omitted_older']} of them opening requests; the window starts {r['window_from']}.",
              file=out)
    print(f"Not used: {d['screened_out']} other or non-interactive sessions (not read), "
          f"{sum(d['body_rejected'].values())} rejected {d['body_rejected']}, "
          f"{d['eligible_not_selected']} older beyond --limit, scan capped: {d['scan_capped']}.", file=out)
    seg = r.get("direct_segments")
    if seg:
        print(f"Direct segments (--direct-segments): {d['origin_diagnostics']['mixed_sessions'] if d['origin_diagnostics'] else 0} "
              f"mixed sessions; excluded turns (never sent or learned from): {_safe(json.dumps(seg['excluded_turns'], sort_keys=True))}. "
              f"Last excluded turn: {seg['last_excluded_at']} ({seg['last_excluded_reason']}).", file=out)
    if seg and analysis_rows is None:
        print(f"Scope: only {seg['tail_rows']} pairs of adjacent direct turns after that point are used and can be "
              f"adopted. {seg['older_direct_rows']} older direct pairs are not used: {seg['excluded_after_older_pairs']} "
              "excluded turns follow them and could reverse what they teach. No opening request comes from a mixed "
              "session.", file=out)
    print(f"Model: {_safe(cfg['model'])} (your configured OpenAI judge), at most {max_calls} calls, "
          f"each at most {cfg['max_output_tokens']} output tokens.", file=out)
    print("Sent to the model, per row: your request text, the agent's previous final answer and the turn status, "
          "and your next message (or, for an opening request, only that text); secret-shaped values masked, each "
          "field cut to the engine's limits; also the practices learned so far in the sandbox. Never sent: tool "
          "output, commands, files, reasoning, raw logs.", file=out)
    print("Learning happens only in a new private sandbox; the live project changes only if you approve the "
          "adoption afterwards.", file=out)


# Planning estimates for a sandbox-only analysis, from known costs; not guarantees. One extraction call per pair,
# plus occasional repair, confirmation or scope calls (observed 1 to 2 per pair). The reserve keeps room for the
# declarations step: this many all-project declarations at ``_CALLS["personal"]`` each.
ANALYSIS_CALLS_PER_PAIR = 1.5
DECLARATION_RESERVE = 10


def _analysis_plan(pairs: int, newest: int | None, max_calls: int) -> dict[str, Any]:
    """The newest window of direct pairs to analyze within the row limit, ``--newest-rows`` (an upper bound) and
    the run's whole call cap, with a reserve for declarations. ``window`` 0 means fail closed before any call."""
    bound = min(pairs, HB.MAX_ROWS, newest or HB.MAX_ROWS)

    def cost(width: int) -> tuple[int, int]:
        return math.ceil(ANALYSIS_CALLS_PER_PAIR * width), _CALLS["personal"] * min(width, DECLARATION_RESERVE)

    window = next((w for w in range(bound, 0, -1) if sum(cost(w)) <= max_calls), 0)
    analysis_calls, reserved = cost(window)
    full = min(sum(cost(bound)), HB.MAX_CALLS)
    plan: dict[str, Any] = dict(direct_pairs=pairs, window=window, not_sent_older=pairs - window,
                                estimated_analysis_calls=analysis_calls, reserved_for_declarations=reserved,
                                max_calls=max_calls)
    if not window:
        plan["message"] = (f"--max-calls {max_calls} leaves no room to analyze even one pair (about {sum(cost(1))} "
                           f"calls with the declaration reserve). Use a higher --max-calls (at most {HB.MAX_CALLS}), "
                           f"for example {full}.")
        return plan
    limits = []
    if HB.MAX_ROWS < pairs:
        limits.append(f"the {HB.MAX_ROWS}-row limit")
    if newest and window == newest < pairs:
        limits.append("--newest-rows")
    if window < bound:
        limits.append(f"the call cap {max_calls}")
    plan["message"] = (
        f"the newest {window} of {pairs} direct pairs are selected for sending"
        + (f"; {pairs - window} older pairs are not sent ({', '.join(limits)})" if window < pairs else "")
        + f". Planned calls within the cap {max_calls}: about {analysis_calls} for the analysis (estimated "
        f"{ANALYSIS_CALLS_PER_PAIR} per pair) and {reserved} kept for about {min(window, DECLARATION_RESERVE)} "
        "declarations. These are estimates, not guarantees: if the analysis needs more calls, fewer remain for "
        "declarations, and the declaration step shows the real remainder and a resume command."
        + (f" To analyze the newest {bound} pairs instead, rerun with --max-calls {full}." if window < bound
           and full <= HB.MAX_CALLS else ""))
    return plan


def _ask(question: str, read: Callable[[], str], out: TextIO) -> bool:
    print(f"{question} [y/N] ", end="", file=out, flush=True)
    try:
        return read().strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _summary(root: Path, project: str, out: TextIO) -> int:
    active = [e for e in HB.engine.list_practices(root, project) if e["status"] == "active" and e["versions"]]
    print(f"Resulting active practices: {len(active)}", file=out)
    for number, entry in enumerate(active, start=1):
        print(f"  {number}. [{_safe(entry.get('scope', 'project'), 20)}] "
              f"{_safe(entry['versions'][-1]['statement'])}", file=out)
    return len(active)


def _offer(bridge: str, sandbox: Path, count: int, scope: str, read: Callable[[], str], out: TextIO) -> int:
    """Adopt the exact plan the owner approves. Live work in progress, or an opening marker recorded meanwhile, only
    asks again: every plan needs its own yes, and the finished sandbox is reused without another model call."""
    while True:
        try:
            plan = HB.adopt(bridge, str(sandbox), None)
            print(f"Adoption plan {plan['digest'][:16]}: append {_safe(json.dumps(plan['events'], sort_keys=True))} "
                  f"to the live project logs after {plan['live_opening_markers']} opening markers of ordinary "
                  f"sessions, which stay unchanged; nothing else changes. {scope}", file=out)
            if not _ask(f"Adopt these {count} practices into the live project?", read, out):
                print("Not adopted. Nothing live changed; the sandbox is kept.", file=out)
                return 0
            HB.adopt(bridge, str(sandbox), plan["digest"])
            break
        except HB.Retry as error:
            print(f"Not adopted yet: {error}. Nothing live changed.", file=out)
            if not _ask("Check again now? This sends nothing.", read, out):
                print("To adopt this result later without sending it again: history_bootstrap.py adopt --bridge "
                      f"{_safe(bridge, 500)} --sandbox {sandbox} (preview, then --approve DIGEST).", file=out)
                return 0
    print("Adopted. To undo while no later session has run: history_bootstrap.py restore --bridge BRIDGE "
          f"--sandbox {sandbox} (preview, then --approve DIGEST).", file=out)
    return 0


def interactive(bridge: str, since: str | None, limit: int, max_calls: int, *, judge: HB.Judge | None = None,
                read: Callable[[], str] = input, out: TextIO = sys.stdout, newest: int | None = None,
                direct: bool = False) -> int:
    mode = "tail" if direct else None
    s = survey(bridge, since, limit, max_calls, newest, mode)
    config, seg = s["config"], s["rows"].get("direct_segments")
    HB._require(bool(s["paths"]) and not s["rows"].get("rejected_files"),
                "nothing eligible to learn from; run without --interactive for the counts")
    HB._require(not s["fresh"], f"live project is not a fresh adoption target: {s['fresh']}")
    analysis = False
    if not s["rows"].get("candidate_rows"):
        HB._require(bool(seg) and seg["older_direct_rows"] > 0,
                    "nothing eligible to learn from; run without --interactive for the counts")
        plan = _analysis_plan(seg["older_direct_rows"] + seg["tail_rows"], newest, max_calls)
        window = plan["window"]
        if not window:
            print(f"Recovery: {plan['message']} Nothing was sent.", file=out)
            return 2
        _explain(s, max_calls, out, analysis_rows=window)
        print(f"Nothing can be adopted directly: {seg['tail_empty_reason']}.", file=out)
        print(f"Analysis (sandbox only, never adopted): {plan['message']} "
              f"{sum(seg['excluded_turns'].values())} excluded turns are never sent.", file=out)
        if not _ask(f"Send these {window} direct pairs to {_safe(s['settings']['model'])} for a sandbox-only "
                    "analysis?", read, out):
            print("Declined. Nothing was sent or written.", file=out)
            return 0
        analysis, newest = True, window
    else:
        HB._require(s["rows"]["rows_selected"] <= HB.MAX_ROWS, f"{s['rows']['rows_selected']} rows; at most "
                    f"{HB.MAX_ROWS}: narrow --since/--limit or add --newest-rows N")
        _explain(s, max_calls, out)
        scope = "these direct rows (scope above)" if seg else "these rows"
        if not _ask(f"Send {scope} to the model and learn in a sandbox?", read, out):
            print("Declined. Nothing was sent or written.", file=out)
            return 0
    run = "analysis" if analysis else mode
    paths, digests, _, token = RH.discover(config, since, limit, run)
    HB._require(paths == s["paths"] and digests == s["digests"] and (analysis or token == s["token"]),
                "the selection changed while you decided; run again")
    root = _sandbox_root(config)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    sandbox = root / f"{config.project}-{stamp}-{os.getpid()}"
    stage = Path(tempfile.mkdtemp(prefix=".rows-", dir=root))  # 0700, removed below by exact name
    rows_file = stage / "history.jsonl"
    try:
        found, report = RH.rows(config, paths, digests, run)
        HB._require(not report["rejected_files"] and bool(found), "the selection changed; run again")
        found = RH.window(found, report, newest)
        HB._require(len(found) <= HB.MAX_ROWS, f"{len(found)} rows; at most {HB.MAX_ROWS}: add --newest-rows N")
        HB._require(not analysis or len(found) == newest, "the selection changed; nothing was sent")
        RH.write(config, str(rows_file), RH._encode(found))
        result = HB.apply(bridge, str(rows_file), str(sandbox), max_calls, judge=judge)
    finally:
        rows_file.unlink(missing_ok=True)
        stage.rmdir()
    print(f"Sandbox (kept for review and restore): {sandbox}", file=out)
    print(f"Rows: {_safe(json.dumps(result['results'], sort_keys=True))}; refusals: "
          f"{_safe(json.dumps(result['refusal_reasons'], sort_keys=True))}; model calls: {result['judge_calls']}; "
          f"budget exhausted: {result['budget_exhausted']}.", file=out)
    count = _summary(sandbox / "engine", config.project, out)
    spent = result["judge_calls"]
    if not result["complete"]:
        if result["budget_exhausted"]:
            print(f"Recovery: the call cap ({max_calls}) ran out after {spent} calls, so this run is incomplete and "
                  f"cannot be adopted or reviewed. Rerun with --max-calls {2 * max_calls} or a smaller "
                  "--newest-rows. Nothing live changed.", file=out)
        else:
            print("Incomplete run (errors or unprocessed rows): not adoptable. Nothing live changed.", file=out)
        return 2
    if analysis:
        print("Sandbox-only analysis: excluded turns after these pairs may reverse them, so this result is never "
              "adopted (history_bootstrap.py adopt refuses it). Nothing live changed.", file=out)
        if not count:
            return 0
        if spent >= max_calls:
            print(f"The analysis used the whole call cap ({spent} of {max_calls}). To declare practices later: "
                  f"{_resume(bridge, sandbox, 60)}", file=out)
            return 0
        return review(bridge, str(sandbox), max_calls - spent, judge=judge, read=read, out=out, spent=spent)
    if not count:
        print("No practice to adopt. Nothing live changed.", file=out)
        return 0
    return _offer(bridge, sandbox, count, f"Scope: learned only from {seg['tail_rows']} direct pairs after the last "
                  f"excluded turn ({seg['last_excluded_at']}) of a mixed history." if seg else "", read, out)


# ---------------------------------------------------------------- owner review of a sandbox-only analysis

# Fixed and lesson-free. The owner sees the exact declaration text before anything is sent. The scope wording is
# part of the declaration: project candidates are only ever declared for this project, personal candidates only
# for all projects (the engine's own scope check must then confirm it).
DECLARATION = {"project": "From now on, in this project: {statement} Applies when: {applies_when}.",
               "personal": "From now on, in all my projects: {statement} Applies when: {applies_when}."}


def _declaration(kind: str, statement: str, applies_when: str) -> str:
    """The fixed declaration with exactly one closing mark per sentence (no doubled punctuation)."""
    body = statement.strip()
    body = body if body.endswith((".", "!", "?")) else body + "."
    return DECLARATION[kind].format(statement=body, applies_when=applies_when.strip().rstrip(".;:,!? "))


def _analysis(analysis: Path, config: Any, settings: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The receipt of an owner's own complete analysis sandbox of this project, after checking that its evidence
    logs are byte-identical to what the receipt recorded at the end of its run, under the current engine."""
    receipt = json.loads((analysis / HB.RECEIPT).read_bytes())
    HB._require(isinstance(receipt, dict) and receipt.get("schema") == HB.SCHEMA + "/receipt"
                and receipt["project"] == config.project and receipt["owner_uid"] == os.geteuid()
                and receipt["engine_root"] == str(config.engine_root), "not an analysis sandbox of this project")
    HB._require(receipt["complete"] is True and receipt["counts"].get("segments", {}).get("analysis", 0) > 0,
                "only a complete --direct-segments analysis sandbox can be reviewed")
    HB._require(receipt["engine"] == HB.impl.engine_fingerprint(),
                "engine changed since the analysis run; run a new analysis before reviewing (nothing was sent)")
    scope = settings.get("user_scope")
    HB._require(receipt["user_scope_sha256"] == (HB._sha(scope.encode()) if isinstance(scope, str) else None),
                "your user scope differs from the analysis run (its personal log cannot be verified); review refused")
    logs = HB._logs(analysis / "engine", config.project, scope)
    HB._require(set(logs) == set(receipt["result"]), "analysis sandbox log set differs from its receipt")
    digests = {}
    for name, path in logs.items():
        data = HB._bytes(path)
        HB._require(len(data) == receipt["result"][name]["size"] and HB._sha(data) == receipt["result"][name]["sha256"],
                    f"analysis sandbox {name} log changed after its run; review refused")
        digests[name] = HB._sha(data)
    return receipt, digests


def _candidates(analysis: Path, config: Any, settings: dict[str, Any], receipt: dict[str, Any]
                ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Reviewable practices by scope and exclusions by reason. Read only: the analysis logs are never imported."""
    scope = settings.get("user_scope")
    same_owner = isinstance(scope, str) and receipt["user_scope_sha256"] == HB._sha(scope.encode())
    found: dict[str, list[dict[str, Any]]] = {"project": [], "personal": []}
    excluded: dict[str, int] = {}
    for entry in HB.engine.list_practices(analysis / "engine", config.project):
        last = entry["versions"][-1] if entry["versions"] else {}
        kind = entry.get("scope", "project")
        fields = [last.get(k) for k in ("statement", "applies_when", "criterion")]
        if entry["status"] != "active":
            reason = "withdrawn_or_inactive"
        elif kind not in found:
            reason = "trial_or_other_scope"
        elif kind == "personal" and not same_owner:
            reason = "personal_other_or_no_user_scope"
        elif kind == "personal" and (entry.get("origin") != "declared" or entry.get("dependent")):
            reason = "personal_not_explicitly_declared"  # inferred or not distinguishable: never offered
        elif len(entry["versions"]) != 1 or any(k in last for k in ("refines", "replaces", "restored_from")):
            reason = "revised_or_contradicted"
        elif last.get("suppressed") or last.get("withheld") or entry.get("candidate"):
            reason = "suppressed_or_inferred"
        elif (not all(isinstance(v, str) and v.strip() and v.isprintable() for v in fields)
              or HB.impl._secret(*fields)):
            reason = "unsafe"
        else:
            reason = ""
        if reason:
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        found[kind].append(dict(id=entry["id"], version=last["version"], scope=kind, statement=fields[0],
                                applies_when=fields[1], criterion=fields[2], origin=entry.get("origin", ""),
                                declaration=_declaration(kind, fields[0], fields[1])))
    return found, dict(sorted(excluded.items()))


def _review_plan(config: Any, settings: dict[str, Any], analysis: Path
                 ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int], str]:
    """Candidates and a digest binding every displayed field and scope to the verified analysis evidence and the
    exact live baseline."""
    receipt, analysis_logs = _analysis(analysis, config, settings)
    found, excluded = _candidates(analysis, config, settings, receipt)
    logs = HB._logs(config.engine_root, config.project, settings.get("user_scope"))
    binding = dict(receipt=HB._sha(json.dumps(receipt, sort_keys=True).encode()), analysis_logs=analysis_logs,
                   files=HB._live_files(config), logs={name: HB._sha(HB._bytes(path)) for name, path in logs.items()},
                   candidates=found, excluded=excluded)
    return found, excluded, HB._sha(json.dumps(binding, sort_keys=True).encode())


def _labels(text: str, sizes: dict[str, int]) -> list[tuple[str, int]] | None:
    """Combined selection: ``P<n>`` or ``P<a>-<b>`` for this project, ``A<n>`` or ``A<a>-<b>`` for all projects,
    separated by commas or spaces. [] for an empty answer; None for anything else, so nothing is ever guessed."""
    picked: list[tuple[str, int]] = []
    for part in filter(None, re.split(r"[\s,]+", text.strip())):
        match = re.fullmatch(r"([PpAa])([0-9]+)(?:-([0-9]+))?", part)
        if not match:
            return None
        kind = "project" if match[1] in "Pp" else "personal"
        start, end = int(match[2]), int(match[3] or match[2])
        if not 1 <= start <= end <= sizes[kind]:
            return None
        picked += [(kind, n) for n in range(start, end + 1) if (kind, n) not in picked]
    return picked


# Calls one declaration may use: the opening extraction and its independent check; an all-project one also the
# engine's scope check. An estimate for the owner; the budget itself is enforced by history_bootstrap.
_CALLS = {"project": 2, "personal": 3}


def _resume(bridge: str | Path, analysis: Path, calls: int) -> str:
    return (f"onboard_history.py --bridge {_safe(bridge, 500)} --interactive --review-analysis "
            f"{_safe(analysis, 500)} --max-calls {max(calls, 1)}")


def review(bridge: str, analysis_path: str, max_calls: int, *, judge: HB.Judge | None = None,
           read: Callable[[], str] = input, out: TextIO = sys.stdout, spent: int = 0) -> int:
    """Owner review of a sandbox-only analysis: the owner declares chosen practices today, as new statements.

    Project (``P``) and all-project (``A``) candidates are listed with their exact declarations; one combined
    answer of labels both selects them and authorizes sending exactly those declarations. Each keeps its own scope
    and is learned through the engine's standard opening and scope gates into a NEW clean sandbox. Adoption is
    offered only when every learned practice has exactly the approved scope, through the normal digest-bound
    ``adopt``. The analysis sandbox is only read, after checking its logs against its receipt, and stays
    unadoptable. ``max_calls`` is what remains of the invocation's cap after ``spent`` earlier calls."""
    HB._require(1 <= max_calls <= HB.MAX_CALLS, f"--max-calls must be 1 to {HB.MAX_CALLS}")
    config, settings = HB.live(bridge)
    HB._require(config.learn_opening, "declarations use the opening path; enable learn_opening in the bridge first")
    fresh = _fresh(config, settings)
    HB._require(not fresh, f"live project is not a fresh adoption target: {fresh}")
    analysis = Path(os.path.realpath(analysis_path))
    found, excluded, digest = _review_plan(config, settings, analysis)
    print("Earlier practices from a sandbox-only analysis. Excluded turns after them could not be read and may "
          "have reversed them. Declare only what you still want today; nothing is selected by default.", file=out)
    print(f"Not offered: {_safe(json.dumps(excluded, sort_keys=True))}.", file=out)
    HB._require(bool(found["project"] or found["personal"]), "no practice can be reviewed")
    for prefix, kind, heading in (("P", "project", "This project only (P):"),
                                  ("A", "personal", "All your projects (A; explicitly declared that way before):")):
        if found[kind]:
            print(heading, file=out)
        for number, item in enumerate(found[kind], start=1):
            print(f"  {prefix}{number}. Statement: {_safe(item['statement'], 1000)}", file=out)
            print(f"      Applies when: {_safe(item['applies_when'], 1000)}", file=out)
            print(f"      Checked by: {_safe(item['criterion'], 1000)}", file=out)
            print("      Exceptions: only those written in the statement.", file=out)
            print(f"      Declaration sent if selected: {_safe(item['declaration'], 2200)}", file=out)
    print(f"Recipient: {_safe(settings['model'])}, your configured OpenAI judge. Remaining call cap: {max_calls} "
          f"(about {_CALLS['project']} calls per P declaration, {_CALLS['personal']} per A declaration).", file=out)
    print("Type labels (e.g. P1,P3-4,A1). Typing labels authorizes sending ONLY the declarations of those labels, "
          "exactly as shown, and starting their checks. Enter declines: ", end="", file=out, flush=True)
    try:
        picked = _labels(read(), {kind: len(items) for kind, items in found.items()})
    except EOFError:
        picked = []
    if not picked:
        print(("Invalid selection" if picked is None else "Nothing selected") + ". Nothing was sent or written. "
              f"To review later: {_resume(bridge, analysis, max_calls)}", file=out)
        return 2 if picked is None else 0
    chosen = [found[kind][number - 1] for kind, number in picked]
    needed = sum(_CALLS[item["scope"]] for item in chosen)
    if needed > max_calls:
        print(f"Recovery: these {len(chosen)} declarations need about {needed} calls, but only {max_calls} remain "
              f"in this run's cap. Nothing was sent. Select fewer, or: {_resume(bridge, analysis, needed)}", file=out)
        return 0
    HB._require(_review_plan(config, settings, analysis)[2] == digest,
                "the analysis sandbox or the live project changed while you decided; nothing was sent")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    rows, expected = [], {}
    for number, item in enumerate(chosen, start=1):
        session = f"owner-review-{digest[:16]}-{number}"
        expected[session] = item["scope"]
        rows.append(dict(kind="opening", project=config.project, ts=stamp, session_id=session,
                         turn_id="declaration", task=item["declaration"], author="user"))
    local = sum(item["scope"] == "project" for item in chosen)
    return _learn_and_adopt(bridge, config, rows, max_calls, judge, read, out,
                            scope=f"{local} project and {len(chosen) - local} all-project declarations you made today",
                            verify=lambda sandbox: _scope_check(sandbox, config, settings, expected), spent=spent,
                            resume=_resume(bridge, analysis, needed * 2))


def _scope_check(sandbox: Path, config: Any, settings: dict[str, Any], expected: dict[str, str]) -> str:
    """Empty when every change in the new sandbox is one approved declaration learned in exactly its approved
    scope (project log entries carry the declaration's session id; personal ones also need the engine's explicit
    ``origin``), else the reason adoption is refused."""
    events = HB.impl._events(HB.impl._project_dir(sandbox / "engine", config.project))
    learned: dict[str, str] = {}
    for event in events:
        kind = event.get("type")
        if kind == "practice_learned":
            scope = "project"
        elif kind == "personal_evidence" and event.get("change") == "practice_learned":
            scope = "personal"
        elif kind in ("practice_revised", "practice_revoked", "personal_evidence", "owner_revoked"):
            return "the run changed an existing practice"
        else:
            continue
        session = event.get("session_id")
        if session not in expected or session in learned:
            return "a practice was learned outside the approved declarations"
        if scope != expected[session]:
            return f"a {expected[session]} declaration was learned as {scope}; scope must match your approval"
        learned[session] = scope
    if isinstance(settings.get("user_scope"), str):
        shared = HB.impl._personal_dir(sandbox / "engine", settings["user_scope"])
        news = [e for e in HB.impl._events(shared) if e.get("type") != "member"]
        name = HB.impl._project_dir(sandbox / "engine", config.project).name
        if (len(news) != sum(v == "personal" for v in learned.values())
                or any(e.get("type") != "practice_learned" or e.get("origin") != name or "inferred" in e
                       for e in news)):
            return "the personal log does not match the approved all-project declarations"
    return ""


def _learn_and_adopt(bridge: str, config: Any, found: list[dict[str, str]], max_calls: int, judge: HB.Judge | None,
                     read: Callable[[], str], out: TextIO, *, scope: str,
                     verify: Callable[[Path], str] | None = None, spent: int = 0, resume: str = "") -> int:
    root = _sandbox_root(config)
    sandbox = root / f"{config.project}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}-review"
    stage = Path(tempfile.mkdtemp(prefix=".rows-", dir=root))
    rows_file = stage / "history.jsonl"
    try:
        RH.write(config, str(rows_file), RH._encode(found))
        result = HB.apply(bridge, str(rows_file), str(sandbox), max_calls, judge=judge)
    finally:
        rows_file.unlink(missing_ok=True)
        stage.rmdir()
    print(f"Sandbox (kept for review and restore): {sandbox}", file=out)
    print(f"Declarations: {_safe(json.dumps(result['results'], sort_keys=True))}; refusals: "
          f"{_safe(json.dumps(result['refusal_reasons'], sort_keys=True))}; model calls: {result['judge_calls']} "
          f"(this run: {spent + result['judge_calls']} of cap {spent + max_calls}).", file=out)
    count = _summary(sandbox / "engine", config.project, out)
    if not result["complete"] or not count:
        if result["budget_exhausted"]:
            print(f"Recovery: the call cap ran out, so nothing can be adopted. Nothing live changed. Retry: {resume}",
                  file=out)
            return 2
        print("Nothing to adopt (incomplete run or no accepted declaration). Nothing live changed.", file=out)
        return 0 if result["complete"] else 2
    problem = verify(sandbox) if verify else ""
    if problem:
        print(f"Not adoptable: {problem}. Nothing live changed; the sandbox is kept.", file=out)
        return 2
    return _offer(bridge, sandbox, count, f"Scope: {scope}.", read, out)

def main(argv: list[str] | None = None, *, judge: HB.Judge | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bridge", required=True, help="the enrolled project's absolute bridge.json")
    parser.add_argument("--since", help="only sessions in day folders on or after this ISO 8601 date")
    parser.add_argument("--limit", type=int, default=RH.MAX_FILES, help=f"newest eligible sessions (<= {RH.MAX_FILES})")
    parser.add_argument("--max-calls", type=int, default=200, help=f"model call cap (1 to {HB.MAX_CALLS})")
    parser.add_argument("--newest-rows", type=int, help=f"keep only the newest N rows (<= {HB.MAX_ROWS}); counted")
    parser.add_argument("--direct-segments", action="store_true",
                        help="opt-in for attributed mixed histories: only adjacent direct root user turns (see docs)")
    parser.add_argument("--review-analysis", metavar="SANDBOX",
                        help="with --interactive: review a --direct-segments analysis sandbox and declare practices")
    parser.add_argument("--interactive", action="store_true", help="ask on this terminal before sending and adopting")
    args = parser.parse_args(argv)
    try:
        HB._require(not args.review_analysis or args.interactive, "--review-analysis needs --interactive")
        if not args.interactive:
            s = survey(args.bridge, args.since, args.limit, args.max_calls, args.newest_rows,
                       "tail" if args.direct_segments else None)
            seg = s["rows"].get("direct_segments")
            plan = (_analysis_plan(seg["older_direct_rows"] + seg["tail_rows"], args.newest_rows, args.max_calls)
                    if seg and not s["rows"].get("candidate_rows") and seg["older_direct_rows"] else None)
            print(json.dumps(dict(mode="preview", discovery=s["discovery"], rows=s["rows"],
                                  fresh_target=not s["fresh"], fresh_refusal=s["fresh"] or None,
                                  model=s["settings"]["model"], max_calls=args.max_calls, analysis_plan=plan),
                             indent=1, sort_keys=True))
            return 0
        HB._require(sys.stdin.isatty() and sys.stdout.isatty(), "--interactive needs a terminal")
        if judge is None:
            HB._require(bool(os.environ.get("OPENAI_API_KEY")), "OPENAI_API_KEY is not set (use your secret runner)")
        if args.review_analysis:
            return review(args.bridge, args.review_analysis, args.max_calls, judge=judge)
        return interactive(args.bridge, args.since, args.limit, args.max_calls, judge=judge, newest=args.newest_rows,
                           direct=args.direct_segments)
    except (HB.Refused, OSError, ValueError, KeyError) as error:
        message = str(error) if isinstance(error, HB.Refused) else type(error).__name__
        print(json.dumps(dict(refused=message)), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
