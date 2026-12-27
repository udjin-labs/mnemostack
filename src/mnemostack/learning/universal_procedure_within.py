"""Checked procedures from separate tasks of ONE long, resumed session: the last proposal fallback.

The multi-session procedure route (``universal_outcomes._procedure_proposal``) needs three real sessions; a user
who keeps one session open never gets there. Here each real session is regrouped into task units by
``universal_outcomes._units`` (one unit per distinct task; duplicates, replays, partial or incomplete turns,
unobserved signals and turns exposed to a delivered practice never count), and the unchanged machinery of
``universal_procedure`` runs over those units: the same windows, independence, frozen shape, blind held-out unit,
contrary check (over every row of the project) and prose bounds. One judge call additionally names the
separately requested tasks; every judged unit must be both autonomous and independent.

The result is an inactive hypothesis that keeps its one real session (``provenance.sessions``) and
``within_session.pending == "independent_session"``: later verification is required before any trial, and
``universal_portable`` never carries it to another project. Episodes shown or claimed by any route are never
reused, technical failures consume their evidence, semantic refusals are final for the candidate. Unit keys exist
in memory only. No draft seed is required: drafts are only made for choice-carrying signals, and a procedure has
no literal choice; ``within_session.seed`` is the earliest judged episode, which locates the session.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from . import universal_outcomes as outcomes
from . import universal_positive as positive
from . import universal_procedure as procedure
from . import universal_success as success

PHASE = "within_session_procedure_judge"
KIND = "within_session:verified_procedure"
_ATTEMPTS = "procedure_attempts.jsonl"  # Shared with the multi-session route: one claim per episode.
_MARK = "INPUT (JSON):\n"
_TECHNICAL = ("judge_unavailable", "malformed_results", "stale_evidence")  # As the multi-session route.


def _technical(reason: str) -> bool:
    return reason in _TECHNICAL or reason.startswith("judge_unparseable:")


def _units(rows: list[dict[str, Any]], session: str, guided: set[str], excluded: set[str]) -> list[dict[str, Any]]:
    """Countable task units of one real session; a unit any of whose episodes was used elsewhere is dropped."""
    unit_rows, unit_of, _ = outcomes._units(rows, session, guided)
    used = {unit_of[e] for e in excluded if e in unit_of}
    return [r for r in unit_rows if r["session_id"] not in used and r["episode"] not in excluded]


def judge_within(directory: Path, project: str, operation: str, unit_rows: list[dict[str, Any]],
                 rows: list[dict[str, Any]], *, session: str, judge: outcomes.Judge | None
                 ) -> procedure.ProcedureResult:
    """At most one call. ``unit_rows`` from :func:`_units`; ``rows`` are all project episodes (contrary check)."""
    chosen = procedure._independent(procedure.windows(unit_rows, operation))
    if len(chosen) < procedure._MIN_SESSIONS:
        return procedure.ProcedureResult("nothing_eligible", "insufficient_evidence")
    held, train = chosen[-1], chosen[:-1][:procedure._MAX_TRAIN]
    cid = ""  # No candidate identity until the check is known.
    shape: tuple[str, ...] = ()
    evidence = procedure._digest(["within", session, [w.episode for w in train], held.episode])

    def result(status: str, reason: str, **found: Any) -> procedure.ProcedureResult:
        return procedure.ProcedureResult(status, reason, cid, evidence, held_out=held.episode, identity=shape,
                                         **found)

    try:
        pattern, bindings = procedure.derive(train, operation)
        shape = procedure.identity(pattern)
        cid = procedure.decision_keys(operation, shape)[0]
        found = procedure.match(pattern, held.steps,
                                anchors={pattern["operation"]: held.run, pattern["check"]: held.check})
        if found is None:
            raise outcomes._Refusal("held_out_mismatch")
        seen = {t.value.casefold() for b in bindings for t in b.values()}
        if any(found[0][n].value.casefold() in seen for n in pattern["links"]):
            raise outcomes._Refusal("held_out_not_fresh")
        if not procedure._linked(found[0], pattern["links"], held.targets):
            raise outcomes._Refusal("held_out_unlinked")
        contrary = procedure._contrary(rows, operation, pattern)
        if contrary:
            raise outcomes._Refusal("contrary" if contrary == "contrary" else "contrary_unresolved")
        ids = {hashlib.sha256(f"{cid}\0{w.episode}".encode()).hexdigest()[:10]: w for w in train}
        cores = {}
        for i, w in ids.items():
            core = procedure.match(pattern, w.steps, anchors={pattern["operation"]: w.run, pattern["check"]: w.check})
            if core is None:
                raise outcomes._Refusal("inconsistent_relations")
            cores[i] = core
    except outcomes._Refusal as refusal:
        return result("refused", refusal.reason, category=refusal.reason)
    fixed = set.intersection(*({t.key for s in w.steps for t in s} for w in train))
    order = {r["episode"]: n for n, r in enumerate(unit_rows, 1)}
    varied = procedure.varied_parts(unit_rows, train, operation, pattern, units=True)
    examples = [dict(id=i, order=order[w.episode],
                     **procedure._masked(w, pattern, cores[i][0], fixed, cores[i][1], varied))
                for i, w in ids.items()]
    payload = dict(id=cid, within_one_session=True, sessions=1, task_units=len(train),
                   procedure=procedure.render(pattern), operation_step=pattern["operation"] + 1,
                   check_step=pattern["check"] + 1, shared=[f"v{n}" for n in pattern["links"]],
                   parts=procedure.offered(pattern), uncertain=pattern["uncertain"], min_autonomous=len(train),
                   examples=examples)
    prompt = (procedure.PROMPT[:-len(_MARK)] + positive.WITHIN_NOTE + _MARK
              + json.dumps(dict(candidates=[payload]), ensure_ascii=False))
    if outcomes._secret(prompt):
        return result("refused", "safety_filter", category="safety_filter")
    shown = tuple(w.episode for w in train)
    if judge is None:
        return result("judge_unavailable", "no_judge", shown=shown)
    try:
        data, _ = success._call(directory, judge, prompt, PHASE)
    except outcomes._Refusal as refusal:
        status = "judge_unavailable" if refusal.reason == "judge_unavailable" else "refused"
        return result(status, refusal.reason, shown=shown)
    item: dict[str, Any] = {}
    autonomous = None
    reply = procedure._digest(data)
    try:
        results = data["results"]
        item = results[0] if len(results) == 1 and isinstance(results[0], dict) else {}
        if item.get("candidate") != cid or not isinstance(item.get("accept"), bool):
            raise outcomes._Refusal("malformed_results")
        sessions = {i: w.session for i, w in ids.items()}
        named = outcomes._grounded(item.get("autonomous"), sessions)
        independent = outcomes._grounded(item.get("independent_tasks"), sessions)
        # A dependent task is cached like a directed one: never evidence again.
        valid = None if named is None else sorted(set(named) & set(independent or ()))
        autonomous = None if valid is None else tuple(ids[i].episode for i in valid)
        if not item["accept"]:
            raise outcomes._Refusal("rejected_by_judge")
        if named is None or independent is None:
            raise outcomes._Refusal("ungrounded_independence")
        if set(valid or ()) != set(ids):
            raise outcomes._Refusal("not_independent")
        varying = {t.value.casefold() for w in (*train, held) for s in w.steps for t in s
                   if t.key not in fixed and len(t.value) >= 3}
        h = procedure._hypothesis(item, project, operation, cid, evidence, pattern, ids, list(valid or ()),
                                  varying, held, reply, varied)
    except outcomes._Refusal as refusal:
        return result("judged", refusal.reason, shown=shown, autonomous=autonomous,
                      category=procedure._category(item, refusal.reason), reply=reply,
                      diagnostic=procedure._diagnostic(item, pattern, ids, within=True)
                      if refusal.reason == "rejected_by_judge" else None)
    seed = min(train, key=lambda w: w.at).episode
    h = replace(h, provenance={**h.provenance, "sessions": [session], "counter_sessions": [],
                               "procedure_within": fingerprint(), "within_session": dict(
                                   seed=seed, task_units=len(train) + 1, held_out_unit=True,
                                   pending="independent_session")})
    return result("judged", "accepted", hypothesis=h, shown=shown, autonomous=autonomous, reply=reply)


def propose(root: str | Path, project: str, directory: Path, *, judge: outcomes.Judge | None, model: str | None,
            pending: outcomes.JudgeResult) -> outcomes.JudgeResult:
    """Last fallback of a pass, only after every other route found nothing eligible; returns ``pending`` then."""
    with outcomes._locked(directory):
        rows = outcomes._episodes(directory)
        log = outcomes._read(directory, "judgements.jsonl")
        attempts = outcomes._read(directory, _ATTEMPTS)
        autonomy = outcomes._read(directory, outcomes._AUTONOMY)
        owned = {h.provenance.get("candidate") for h in outcomes.hypotheses(root, project)}
        guided = positive.guided(root, project, rows)
    literal = positive.candidates(rows, guided)
    seen = owned | {c["id"] for c in literal}
    completed = set()
    for r in log:
        if r.get("procedure"):
            completed.add((r["candidate"], r["evidence_digest"]))
        if not _technical(str(r.get("result", ""))):
            seen.add(r["candidate"])  # Semantic decisions are final; technical ones consume only their evidence.
    excluded = set(guided) | {r["episode"] for r in autonomy if r["autonomous"] is not True}
    excluded.update(x["episode"] for c in literal for x in c["entries"])
    excluded.update(e for r in log for e in (*r.get("shown", ()), *r.get("held_out", ())))
    excluded.update(e for r in attempts for e in r["episodes"])
    multi = set(procedure.operations(rows, excluded))  # The multi-session route owns these.
    first: dict[str, float] = {}
    for r in rows:
        first[r["session_id"]] = min(first.get(r["session_id"], r["at"]), r["at"])
    for session in sorted(first, key=lambda s: (first[s], s)):
        unit_rows = _units(rows, session, guided, excluded)
        for operation in procedure.operations(unit_rows):
            legacy = procedure.decision_keys(operation)
            related = {*legacy, outcomes._candidate_key(positive.KIND, operation, ()),
                       outcomes._candidate_key("within_session:" + positive.KIND, operation, ())}
            if operation in multi or related & seen:
                continue
            plan = judge_within(directory, project, operation, unit_rows, rows, session=session, judge=None)
            if plan.reason != "no_judge" or seen.intersection(procedure.decision_keys(operation, plan.identity)):
                continue
            prior = outcomes._procedure_attempts(attempts, operation)
            if prior and (prior[-1]["candidate"], prior[-1]["evidence_digest"]) not in completed \
                    and time.time() - prior[-1]["ts"] <= outcomes._LOCK_STALE:
                continue  # An unfinished call may still be in flight.
            if any(r["evidence_digest"] == plan.evidence_digest for r in prior):
                continue
            if judge is None:
                if not model:
                    return outcomes.JudgeResult("judge_unavailable", "no_judge")
                from .openai import OpenAIResponsesEvaluator
                judge = OpenAIResponsesEvaluator(model, max_output_tokens=outcomes._MAX_OUTPUT_TOKENS, timeout=45.0,
                                                 track_usage=True)
            evidence = [*plan.shown, plan.held_out]  # Claim the blind unit too, without showing it.
            with outcomes._locked(directory):
                if (outcomes._read(directory, _ATTEMPTS) != attempts
                        or outcomes._read(directory, "judgements.jsonl") != log
                        or outcomes._read(directory, outcomes._AUTONOMY) != autonomy
                        or outcomes._episodes(directory) != rows):
                    return pending
                outcomes._append(directory, _ATTEMPTS, dict(candidate=plan.candidate,
                                                            evidence_digest=plan.evidence_digest,
                                                            episodes=evidence, operation_key=legacy[0],
                                                            within_session=True))
            result = judge_within(directory, project, operation, unit_rows, rows, session=session, judge=judge)
            h, reason = result.hypothesis, result.reason
            assisted = positive.guided(root, project, rows)
            with outcomes._locked(directory):
                if result.autonomous is not None:
                    outcomes._record_autonomy(directory, result.candidate, result.shown, result.autonomous)
                if h and (assisted.intersection(evidence) or outcomes._episodes(directory) != rows
                          or outcomes._read(directory, "judgements.jsonl") != log):
                    h, reason = None, "stale_evidence"
                if h:  # Ownership first: an interruption leaves only a recoverable claim.
                    outcomes._append(directory, "hypotheses.jsonl", dict(event="proposed", hypothesis=asdict(h)))
                outcomes._append(directory, "judgements.jsonl", dict(
                    candidate=result.candidate, evidence_digest=result.evidence_digest, sessions=1,
                    task_units=len(evidence), result=reason, reply=result.reply, category=result.category,
                    shown=list(result.shown), held_out=[result.held_out], procedure=True, within_session=True,
                    **({"diagnostic": result.diagnostic} if result.diagnostic else {})))
            if result.status == "judge_unavailable":
                return outcomes.JudgeResult("judge_unavailable", reason)
            if result.status != "judged" or reason in ("malformed_results", "stale_evidence"):
                return outcomes.JudgeResult("refused", reason)
            return outcomes.JudgeResult("judged", reason, (h,) if h else (), () if h else (result.candidate,))
    return pending


def fingerprint() -> str:
    """SHA-256 of this module, to prove the implementation was frozen before task selection."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


__all__ = ["KIND", "PHASE", "fingerprint", "judge_within", "propose"]
