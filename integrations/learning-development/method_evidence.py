"""Internal committed source snapshot for a local abstraction worker. No export authority."""
from __future__ import annotations

from contextvars import ContextVar
import hashlib
import json
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import setup_router as setup
import universal_hook as hook
import universal_router as router
from mnemostack.learning import _universal as engine
from mnemostack.learning import universal, universal_outcomes as outcomes
from mnemostack.learning import universal_portable as portable
from mnemostack.learning import universal_positive as positive
from mnemostack.learning import universal_success as success
from mnemostack.learning import universal_verification as verify


@dataclass(frozen=True, repr=False)
class MethodEvidence:
    practice_id: str
    version: int
    hypothesis: outcomes.Hypothesis
    verification: verify.Verification
    rows: tuple[dict, ...]
    snapshot: str
    units: int = 0  # Later task units of the one original session (paired route only); 0 on the session route.
    scoped: bool = False
    trial_started_at: float = 0.0
    grew: bool = False  # Strict multi-session edit extension only.
    # Edit methods (mode "method") are paired-only, rows per _edits: source, held_out, later.


@dataclass(frozen=True, repr=False)
class MethodSource:
    root: Path
    practice_id: str
    version: int
    tree: bool = False


_UNAVAILABLE = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError,
                RecursionError, setup.Refused, hook._Busy, engine._Refusal, outcomes._Refusal)


# Only the local drain installs this capability. Never inferred from a trial, a receipt or a client.
_native = ContextVar("native_method_review", default=None)


def _stored(state, owner, sources, pair):
    """Under the ledger's router lock. Only exact stored versions can be rechecked without a worker."""
    import method_ledger as ledger

    shared = engine._personal_dir(state / "engine", owner)
    grant = setup.method_grant(state, owner)
    binding = router.workspace_binding(state)[0]
    row = ledger._read(shared)[2].get(pair.family_id)
    return (grant and row and "withdrawn" not in row and pair.calls == 0 and len(sources) == 2
            and row["generation"] == hook._digest("method-grant-v1", shared.name, grant)
            and row["digest"] == pair.version_digest and row["method"] == json.loads(json.dumps(asdict(pair.method)))
            and row["sources"] == ledger._sources(state, binding, shared, *sources))


def _load_sources(stack: ExitStack, state: Path, sources: tuple[MethodSource, ...], user_scope: str,
                  extra: Path | None = None, units: bool = False, stored: ReviewedPair | None = None) -> list[MethodEvidence]:
    """Caller holds router.lock. Keep all projects locked in path order, then owner, then outcomes.

    units allows pair discovery and revalidation only. Review still requires two independent sources.
    """
    shared = engine._personal_dir(state / "engine", user_scope)
    bound = {}
    identities = set()
    for ref in sources:
        root = ref.root
        proof = router.client_source(state, root, str(root), tree=ref.tree)
        cfg = hook._load(str(proof["bridge_state"].parent / "bridge.json"), make_state=False)
        if (not cfg or not cfg.outcomes or not cfg.trial_enabled or type(ref.version) is not int or ref.version != 1
                or cfg.root != root or cfg.project != proof["project"] or cfg.engine_root != proof["engine_root"]
                or cfg.engine_root != state / "engine"):
            raise ValueError
        directory = engine._project_dir(cfg.engine_root, cfg.project)
        logs = cfg.engine_root / "universal_outcomes" / directory.name
        router._private(logs, directory=True)
        router._private(directory, directory=True)
        router._optional(directory / engine._SCREEN_FILE)
        config = engine._config(cfg.engine_root, cfg.project)
        if not config or config.get("user_scope") != user_scope or config.get("infer_personal") is not True:
            raise ValueError
        identities.add(tuple(router._identity(root)))
        bound[directory] = cfg, config, logs, ref.practice_id, proof["router_pin"]
    directories = set(bound)
    if len(bound) != len(sources) or len(identities) != len(sources):
        raise ValueError
    if extra is not None:
        if extra in bound or extra.parent != next(iter(bound)).parent or extra == shared:
            raise ValueError
        router._private(extra, directory=True)
        directories.add(extra)
    for directory in sorted(directories):
        stack.enter_context(engine._locked(directory))
    stack.enter_context(engine._locked(shared))
    for directory in sorted(bound):
        stack.enter_context(outcomes._locked(bound[directory][2]))
    grants = {}

    def access(cfg):
        generation = None
        if stored is not None and _native.get() is None:
            router._require(_stored(state, user_scope, sources, stored))
        else:
            trigger = _native.get()
            router._require(trigger is not None)
            generation = trigger(state, user_scope)
        grant = setup.method_excerpt_grant(state, user_scope, cfg)
        if (not grant or (generation is not None and grant[1] != generation)
                or any(value[1] != grant[1] for value in grants.values())
                or grants.setdefault(cfg.project, grant) != grant):
            raise ValueError
        return grant

    results = []
    for cfg, config, logs, pid, pin in bound.values():
        if _pending(cfg, shared) or engine._config(cfg.engine_root, cfg.project) != config:
            raise ValueError
        result = _current(cfg, config, shared, logs, pid, pin, units, access)
        if result is None:
            raise ValueError
        results.append(result)
    for cfg, config, *_ in bound.values():
        if cfg.project in grants:
            access(cfg)
        if _pending(cfg, shared) or engine._config(cfg.engine_root, cfg.project) != config:
            raise ValueError
    return results


def _router_lock(stack: ExitStack, state: Path) -> None:
    lock = state / "router.lock"
    router._private(lock)
    stack.enter_context(hook._locked(lock, 1.0))


def eligible_method(state: Path, root: Path, *, user_scope: str, practice_id: str,
                    version: int, tree: bool = False) -> MethodEvidence | None:
    """One enrolled source and explicit version. Recheck after asynchronous work, before any use."""
    try:
        with ExitStack() as stack:
            _router_lock(stack, state)
            return _load_sources(stack, state, (MethodSource(root, practice_id, version, tree),), user_scope)[0]
    except _UNAVAILABLE:
        return None


def _pending(cfg: hook._Config, shared: Path) -> bool:
    markers = cfg.engine_root / hook._PENDING / hook._digest("pending-personal", shared.name)
    return setup.pending_work(cfg) or (router._optional(markers, directory=True) and any(markers.iterdir()))


def _trial_basis(source: dict, v: verify.Verification, proof: dict, logged: list[dict], *,
                 edit_chain=None) -> bool:
    """Exact verification, a strict scoped edit extension, or a within-session basis.

    Trial provenance is frozen at start. A within-session trial may start on its own task units or a first later
    session; its basis stays valid only while the latest verification keeps every independent session it
    credited, so genuine later sessions can mature it without a rewritten trial or proposal.
    """
    basis = (source["evidence_digest"], tuple(source["supporting_episodes"]), tuple(source["supporting_sessions"]))
    if basis == (v.evidence_digest, v.supporting_episodes, v.supporting_sessions):
        return True
    if edit_chain is not None and "within_session" not in proof:
        return (v.evidence_digest == logged[-1]["evidence_digest"] and
                _edit_growth(source, logged, *edit_chain))
    if not isinstance(proof.get("within_session"), dict) or len(basis[1]) != len(basis[2]):
        return False
    earlier = [r for r in logged[:-1] if r["evidence_digest"] == basis[0] and r["status"] == "eligible_for_trial"
               and r["verifier"] == source["verifier"] and not r["contrary_episodes"]
               and (tuple(r["supporting_episodes"]), tuple(r["supporting_sessions"])) == basis[1:]]
    kept = set(zip(v.supporting_sessions, v.supporting_episodes, strict=True))
    return bool(earlier) and all(s in proof["sessions"] or (s, e) in kept for s, e in zip(basis[2], basis[1]))


def _edit_growth(source, logged, started, rules, rows, h, evidence) -> bool:
    """Require an unbroken chain from the exact trial start. Never reconstruct omitted or uncredited support."""
    origins = [i for i, r in enumerate(logged) if r["evidence_digest"] == source["evidence_digest"]]
    if len(origins) != 1 or origins[0] >= len(logged) - 1:
        return False
    original = logged[origins[0]]
    if (original["supporting_sessions"] != source["supporting_sessions"]
            or original["supporting_episodes"] != source["supporting_episodes"]
            or not 0 < original["at"] <= started):
        return False
    previous = set()
    since = 0
    for r in logged[origins[0]:]:
        sessions, episodes = r["supporting_sessions"], r["supporting_episodes"]
        pairs = set(zip(sessions, episodes, strict=True))
        if (r["hypothesis_id"] != h.hypothesis_id or r["schema"] != verify.SCHEMA
                or r["verifier"] != source["verifier"] or not r["judge_reply"]
                or r["status"] != "eligible_for_trial" or r["reason"] != "accepted" or r["contrary_episodes"]
                or sessions != sorted(set(sessions)) or len(set(episodes)) != len(episodes)
                or not previous < pairs
                or verify._digest(h.hypothesis_id, episodes, [], rules, source["verifier"]) != r["evidence_digest"]
                or any(not since < rows[e]["at"] <= r["at"] for _, e in pairs - previous)
                or any(v["before_edit"] == "conflict" for v in verify.source_grounding(r, h, evidence).values())):
            return False
        previous, since = pairs, max(started, r["at"])
    return True


def _current(cfg: hook._Config, config: dict, shared: Path, logs: Path, pid: str, pin: str,
             units: bool = False, access=None) -> MethodEvidence | None:
    root, project = cfg.engine_root, cfg.project
    directory = engine._project_dir(root, project)
    events = engine._events(directory)
    practices, _, owner, personal = engine._state(root, project, config, events)
    if (owner != shared or config.get("trials") is not True or not engine._deliverable(practices, pid, 1)
            or any(e["type"] == "opening_pending" for e in events + personal)):
        return None
    entry = practices[pid]
    version = entry["versions"][-1]
    if (entry.get("scope") != "trial" or version["violated"] or version["regressions"]
            or any(e.get("practice_id") == pid and e["type"] == "trial_ended" for e in events)):
        return None
    source = entry["provenance"]
    hid = source["hypothesis_id"]
    # Avoid _store(), which creates directories and chmods them. Only unchanged original proposals qualify.
    journal = [r for r in outcomes._read(logs, "hypotheses.jsonl")
               if r.get("hypothesis_id") == hid or r.get("hypothesis", {}).get("hypothesis_id") == hid]
    if len(journal) != 1 or journal[0]["event"] != "proposed":
        return None
    raw = journal[0]["hypothesis"]
    h = outcomes.Hypothesis(**dict(raw, limitations=tuple(raw["limitations"])))
    proof = h.provenance
    logged = [r for r in outcomes._read(logs, verify._LOG) if r["hypothesis_id"] == hid]
    latest = logged[-1]
    v = verify.Verification(**{k: tuple(latest[k]) if isinstance(latest[k], list) else latest[k]
                               for k in verify.Verification.__dataclass_fields__ if k != "judged_now"})
    unit = latest["reason"] == portable.UNITS_REASON
    if h.measure.get("mode") == "method":
        # Independently confirmed edit methods: paired route only, including confirmed task units.
        if not units or (not cfg.patch_excerpts and access is None):
            return None
        starts = [e for e in events if e["type"] == "trial_started" and e["practice_id"] == pid]
        if (len(starts) != 1 or starts[0]["seq"] != version["source_seq"] or starts[0]["version"] != 1
                or starts[0]["provenance"] != source or type(starts[0]["ts"]) not in (float, int)
                or not 0 < starts[0]["ts"] < float("inf")):
            return None
        withdrawn = _withdrawn(events, personal, directory, config, version)
        return None if withdrawn is None else _edits(cfg, config, logs, pid, pin, source, raw, h, logged, latest, v,
                                                     version, withdrawn, access, started=starts[0]["ts"])
    if unit and not units:
        return None  # One long session alone is never enough: only a paired review may admit it.
    if (h.status != "proposed" or h.measure != source["measure"] or h.measure["mode"] != positive.MODE
            or h.measure["signal"] != positive.KIND or not h.measure["choice"]
            or proof.get("counter_sessions")
            or engine._trial_block(h, v, project)
            or v.reason != (portable.UNITS_REASON if unit else "accepted") or not latest["judge_reply"]
            or latest["schema"] != verify.SCHEMA or proof["schema"] != outcomes.SCHEMA
            or proof["positive"] != positive.fingerprint() or proof["engine"] != outcomes.fingerprint()
            or source["outcomes_engine"] != proof["engine"] or source["verifier"] != verify.fingerprint()
            or latest["verifier"] != source["verifier"] or not _trial_basis(source, v, proof, logged)
            or source["hypothesis_scope"] != h.scope or tuple(source["limitations"]) != h.limitations
            or any(version[k] != getattr(h, k) for k in engine._FIELDS)):
        return None
    decisions = [r for r in outcomes._read(logs, "judgements.jsonl")
                 if r["candidate"] == proof["candidate"] and r["evidence_digest"] == proof["evidence_digest"]]
    if (len(decisions) != 1 or decisions[0]["result"] != "accepted" or not proof["judge_reply"]
            or decisions[0]["reply"] != proof["judge_reply"]
            or not set(proof["episodes"]) <= set(decisions[0]["shown"])):
        return None
    withdrawn = _withdrawn(events, personal, directory, config, version)
    if withdrawn is None:
        return None

    rows = outcomes._episodes(logs)
    by_id = {r["episode"]: r for r in rows}
    if len(rows) != len(by_id):
        return None
    attribution = verify._attribution(root, project)
    trials, turns, sessions = attribution
    if trials.get(hid) != {pid}:
        return None
    assisted = positive.guided(root, project, rows) | {
        r["episode"] for r in rows if verify._assisted({pid}, r, turns, sessions)}
    scopes, _, _ = verify._scopes(root, project, logs, [h], rows, None, None, latest["verifier"], attribution)
    support, contrary, _, deferred = verify._evidence(h, rows, scopes[hid], assisted)
    if deferred or contrary or "unknown" in scopes[hid].values():
        return None
    autonomy = outcomes._read(logs, outcomes._AUTONOMY)
    independent = outcomes._autonomy(autonomy, hid)
    support = {s: e for s, e in support.items() if independent.get(e) is not False}
    support = dict(list(support.items())[:verify._MAX_SHOWN])
    credited = tuple(support[k] for k in sorted(support))
    rules = hook._rules(universal, cfg)
    if (len(rules) > verify._MAX_RULES or any(len(r) > verify._RULE_LIMIT for r in rules)
            or verify._digest(hid, credited, [], verify._rules(rules), latest["verifier"]) != v.evidence_digest
            or (unit and not all(k.startswith(verify._UNIT) for k in support))
            # Same-session units are keyed by episode inside verification; the log keeps the real session id.
            or any(support.get(verify._UNIT + e if unit else s) != e or independent.get(e) is not True
                   for s, e in zip(v.supporting_sessions, v.supporting_episodes, strict=True))):
        return None
    training = tuple(proof["episodes"])
    autonomous = outcomes._autonomy(autonomy, proof["candidate"])
    evidence = tuple(by_id[e] for e in training + v.supporting_episodes)
    minimum = positive._MIN_SESSIONS
    if positive.is_procedure(h.measure):
        # _evidence rechecked the reserve locally. It earns no autonomy or portable review credit.
        if (decisions[0].get("procedure") is not True or decisions[0].get("held_out") != proof["held_out"]
                or set(training) != set(decisions[0]["shown"]) or len(evidence) < minimum
                or not support or not v.supporting_episodes):
            return None
    count = (portable.unit_source if unit else portable.source_sessions)(h, v, evidence)
    if unit:
        # Recheck that every row is still the first observed, unassisted task of the one original session.
        firsts, _, _ = outcomes._units(rows, h.provenance["sessions"][0], assisted)
        if not {r["episode"] for r in evidence} <= {r["episode"] for r in firsts}:
            return None
    if (any(autonomous.get(e) is not True for e in training)
            or not count
            or any(r["episode"] in assisted or not outcomes._task_complete(r)
                   or positive.measured(h.measure, outcomes._row_records(r), r["turn_status"]) != "followed"
                   for r in evidence)):
        return None
    stamp = verify._digest(pin, config, pid, source, raw, latest, evidence, withdrawn, rules)
    return MethodEvidence(pid, 1, h, v, evidence, stamp, count if unit else 0)


def _withdrawn(events: list, personal: list, directory: Path, config: dict, version: dict) -> list | None:
    """Every explicit withdrawal, or None unless each was screened distinct from this version."""
    withdrawn = engine._withdrawals(engine._replay(events)[0], engine._replay(personal)[0])
    screened = engine._screened(directory)
    content = {k: version[k] for k in engine._FIELDS}
    if any(screened.get(engine._pair_key(config, content, old)) != "distinct" for _, old in withdrawn):
        return None
    return withdrawn


_EDIT_MEASURE = {"signal", "operation", "change", "mode"}
_ROLES = ("source", "held_out", "later")


def _edits(cfg: hook._Config, config: dict, logs: Path, pid: str, pin: str, source: dict, raw: dict,
           h: outcomes.Hypothesis, logged: list[dict], latest: dict, v: verify.Verification, version: dict,
           withdrawn: list, access=None, *, started: float) -> MethodEvidence | None:
    """Recheck one verified_change method trial from its own journals. Read-only, no lock, no model call.

    The caller holds the project, owner and outcome locks. Rows carry each edit body (success._body) and the
    task for local checks only. Support is recomputed as verification computes it, then held to the stricter
    rule here: no applied edit of this method was ever followed by a failed check, and every source, the
    held-out reserve and every credited later edit is complete, unassisted and independently grounded.
    """
    root, project, proof, hid = cfg.engine_root, cfg.project, h.provenance, h.hypothesis_id
    measure, held = h.measure, proof.get("held_out")
    operation = measure.get("operation")
    within = verify._within(h)
    unit = v.reason == portable.UNITS_REASON
    if (set(measure) != _EDIT_MEASURE or measure["signal"] != "verified_change" or measure["change"] != ["edit"]
            or not isinstance(operation, str) or not operation or h.status != "proposed"
            or source["measure"] != measure or proof.get("counter_sessions")
            or (not within and ("within_session" in proof or unit))
            or proof["schema"] != success.SCHEMA or proof["success_engine"] != success.fingerprint()
            or proof["engine"] != outcomes.fingerprint() or source["outcomes_engine"] != proof["engine"]
            or source["verifier"] != verify.fingerprint() or latest["verifier"] != source["verifier"]
            or latest["schema"] != verify.SCHEMA or not latest["judge_reply"]
            or engine._trial_block(h, v, project) or (not unit and v.reason != "accepted") or v.contrary_episodes
            or source["hypothesis_scope"] != h.scope or tuple(source["limitations"]) != h.limitations
            or any(version[k] != getattr(h, k) for k in engine._FIELDS)
            or not isinstance(held, str) or not hid.startswith(proof["candidate"] + "-")):
        return None

    def named(r: dict) -> bool:  # The one accepted extraction round of this method, same reserve.
        if r.get("result") != "accepted":
            return False
        if "methods" not in r:
            return r.get("hypothesis") == hid and r.get("held_out") == held
        return any(m.get("key") == hid and m.get("result") == "accepted" and m.get("hypothesis") == hid
                   and m.get("held_out") == held for m in r["methods"])
    judged = [r for r in outcomes._read(logs, success._JUDGED) if r.get("candidate") == proof["candidate"] and named(r)]
    rows = outcomes._episodes(logs)
    by_id = {r["episode"]: r for r in rows}
    grant = None if cfg.patch_excerpts else access(cfg)
    evidence = success._evidence(logs) if cfg.patch_excerpts else success._scoped_edits(logs, grant[0])
    labels: dict[str, dict] = {}
    for r in outcomes._read(logs, success._LABELS):
        if r.get("key") == hid:
            # A blind label can outlive an interrupted proposal. Its cohort key does not bind the checker.
            if r.get("checker") != proof["success_engine"] or r["episode"] in labels:
                return None  # One current blind label per edit, including counterevidence and duplicate probes.
            labels[r["episode"]] = r
    if len(judged) != 1 or len(rows) != len(by_id):
        return None

    def kinds(e: str) -> set:
        return {c["kind"] for c in evidence[e]["checks"] if c["operation"] == operation} if e in evidence else set()
    if any(r["relevant"] and r["applies"] and "check_failed_after_edit" in kinds(e) for e, r in labels.items()):
        return None  # No contraries, recovered or not.
    trials, turns, sessions = verify._attribution(root, project)
    if trials.get(hid) != {pid}:
        return None
    own = {r["episode"] for r in rows if verify._assisted({pid}, r, turns, sessions)}
    assisted = own | positive.guided(root, project, rows)
    # Mirror method_evidence without reacquiring the outcome lock or reading outside this grant.
    later_units = success._later_units(rows, h, evidence) if within else set()
    later = {r["episode"] for r in success._later(h, evidence, later_units)}
    found, contrary = success._split({e: (r["relevant"], r["applies"]) for e, r in labels.items() if e in later},
                                     evidence, operation, success._prescribed(logs, hid),
                                     success._ungrounded(logs, hid))
    autonomy = outcomes._read(logs, outcomes._AUTONOMY)
    independent = outcomes._autonomy(autonomy, hid)
    support: dict[str, str] = {}
    for e in sorted((e for e in found if e not in own), key=lambda e: evidence[e]["at"]):
        support.setdefault(verify._UNIT + e if e in later_units else evidence[e]["session_id"], e)
    support = {s: e for s, e in support.items() if e in by_id and outcomes._task_complete(by_id[e])
               and independent.get(e) is not False}
    if within:
        # Verification never pools same-session units with later sessions.
        separate = {s: e for s, e in support.items() if not s.startswith(verify._UNIT)}
        if unit != (len(separate) < success._MIN_SESSIONS - 1):
            return None
        support = {s: e for s, e in support.items() if e in later_units} if unit else separate
    rules = hook._rules(universal, cfg)
    if (contrary or len(rules) > verify._MAX_RULES or any(len(r) > verify._RULE_LIMIT for r in rules)
            or verify._digest(hid, tuple(support[k] for k in sorted(support)), [], verify._rules(rules),
                              latest["verifier"]) != v.evidence_digest
            or not v.supporting_episodes or len(set(v.supporting_episodes)) != len(v.supporting_episodes)
            or (unit and len(v.supporting_episodes) < verify._MIN_UNITS)
            or any(support.get(verify._UNIT + e if unit else s) != e or independent.get(e) is not True
                   for s, e in zip(v.supporting_sessions, v.supporting_episodes, strict=True))):
        return None
    chain = (started, verify._rules(rules), by_id, h, evidence) if grant and not within else None
    if not _trial_basis(source, v, proof, logged, edit_chain=chain):
        return None
    grew = bool(chain and source["evidence_digest"] != v.evidence_digest)
    training = list(proof["episodes"])
    candidate = outcomes._autonomy(autonomy, proof["candidate"])
    reserve = labels.get(held, {})
    if (not training or len(set(training)) != len(training) or held in training or held in v.supporting_episodes
            or set(training) & set(v.supporting_episodes) or any(candidate.get(e) is not True for e in training)
            or reserve.get("relevant") is not True or reserve.get("applies") is not True
            or reserve.get("prescribed") is not False or reserve.get("grounded") is not True
            or proof["held_out_session"] != evidence.get(held, {}).get("session_id")):
        return None
    # Only the accepted verification row can supply retrospective context. Never add blind labels or votes.
    retrospective = verify.source_grounding(latest, h, evidence)
    if any(note["before_edit"] == "conflict" for note in retrospective.values()):
        return None
    ordered = ([(e, "source") for e in sorted(training, key=lambda e: evidence[e]["at"])] + [(held, "held_out")]
               + [(e, "later") for e in v.supporting_episodes])
    out = []
    for e, role in ordered:
        item, row = evidence[e], by_id[e]
        if (kinds(e) != {"verified_change"} or not success._task_complete(item) or not outcomes._task_complete(row)
                or e in assisted or item["session_id"] != row["session_id"] or not row["session_id"]
                or not row["turn_id"] or e != outcomes._episode_id(row["session_id"], row["turn_id"])):
            return None
        lines, _ = success._body(success._net_edits(item))
        if not any(x.startswith("+") and x[1:].strip() for x in lines) or any(outcomes._secret(x) for x in lines):
            return None
        verdict = "unknown"
        clauses = ()
        if role == "source":
            note = retrospective.get(e)
            if note and note.get("retrospective") is True and item["task"] == row["task"]:
                verdict, clauses = note["before_edit"], note["clauses"]
        else:
            label = labels.get(e, {})
            if label.get("clause_conflict"):
                return None
            if item["task"] == row["task"]:
                verdict = success.task_verdict(label, hid, item, h.applies_when)
                clauses = success.task_clauses(label, hid, item, h.applies_when)
        marks = portable.pre_edit_positions(item, lines)
        out.append(dict(episode=e, session_id=row["session_id"], turn_id=row["turn_id"], role=role, edit=lines,
                        **({"pre_edit": marks} if marks else {}),
                        **({"at": row["at"]} if within else {}),
                        before_edit=verdict, **({"clauses": clauses} if clauses else {}),
                        **({"retrospective": True} if role == "source" and verdict != "unknown" else {}),
                        task=item["task"], **({"attribution_turn_id": row["attribution_turn_id"]}
                                              if row.get("attribution_turn_id") else {})))
    origin = [r["session_id"] for r in out if r["role"] == "source"]
    reserved = evidence[held]["session_id"]
    credited = [r["session_id"] for r in out if r["role"] == "later"]
    proposal = set(proof["sessions"]) | set(proof.get("extraction_sessions") or ())
    if tuple(credited) != v.supporting_sessions:
        return None
    if within:
        # A later independent session does not make a repeated or assisted original task independent.
        info = proof["within_session"]
        firsts, _, _ = outcomes._units(rows, reserved, assisted)
        original = {*training, held}
        if (proof["sessions"] != [reserved] or proof["extraction_sessions"] != [reserved]
                or proof["candidate"] != outcomes._candidate_key(success._WITHIN + "verified_change", operation, ("edit",))
                or not 2 <= len(training) <= success._MAX_TRAIN or info.get("held_out_unit") is not True
                or info.get("task_units") != len(original) or info.get("seed") not in training
                or not original <= {r["episode"] for r in firsts}
                or any(by_id[e]["at"] > proof["created"] for e in original)
                or any(by_id[e]["at"] <= proof["created"] for e in v.supporting_episodes)
                or len({success._edit_body(evidence[e]) for e, _ in ordered}) != len(ordered)
                or len({" ".join(r["task"].casefold().split()) for r in out}) != len(out)
                or (set(credited) != {reserved} if unit else reserved in credited)):
            return None
    elif (len(origin) < 2 or len(set(origin)) != len(origin) or reserved in origin
            or not {*origin, reserved} <= set(proof["sessions"]) & set(proof.get("extraction_sessions") or ())
            or set(credited) & proposal):
        return None
    stamp = verify._digest(pin, config, pid, source, raw, latest, out, withdrawn, rules, judged[0],
                           sorted(labels.items()))
    if grant:
        stamp = _hash("scoped-edits-v1", stamp, *grant)
    # Keep exact snapshot pins unchanged. Refresh timing is local, never a model field.
    if not within:
        for row in out:
            if row["role"] == "later":
                row["at"] = by_id[row["episode"]]["at"]
    if grew:
        stamp = _hash("edit-growth-v1", stamp, started, logged, out)
    return MethodEvidence(pid, 1, h, v, tuple(out), stamp, len(credited) if unit else 0, bool(grant), started, grew)


@dataclass(frozen=True)
class ReviewedMethod:
    """Reviewed portable wording and a comparison digest only. No identifiers, rows or authority to share."""
    method: portable.PortableMethod | None
    status: str
    calls: int
    digest: str | None


def review_method(state: Path, root: Path, *, user_scope: str, practice_id: str, version: int,
                  judge: outcomes.Judge | None, tree: bool = False) -> ReviewedMethod:
    """Local worker: abstract one eligible method, then discard it unless the evidence is unchanged.

    Call outside other locks. judge must be a caller-built, stateless, budgeted source-local judge.
    Only reviewed returns a method and digest. judge_unavailable means no judge was supplied,
    evidence_ineligible means the initial snapshot failed, ineligible means abstraction could
    not start on that evidence, and invalidated means the final snapshot was missing or changed.
    review_dissent is a valid negative vote.

    Other statuses start with draft_ or review_. Suffixes are prompt_limit, safety_filter,
    provider_failure (exception or empty response), parse (invalid JSON or envelope), format
    (size or schema), unknown (unclassified preparation failure), or abstain_<reason>.
    Abstention reasons are insufficient_evidence, ambiguous_order, unclear_check,
    missing_prerequisite, local_dependency, unsafe_disclosure, unobservable, unknown,
    or unclassified for a legacy empty result without a reason.
    This worker does not persist, log or export the result.
    """
    if judge is None:
        return ReviewedMethod(None, "judge_unavailable", 0, None)
    query = dict(user_scope=user_scope, practice_id=practice_id, version=version, tree=tree)
    before = eligible_method(state, root, **query)
    if before is None:
        return ReviewedMethod(None, "evidence_ineligible", 0, None)
    result = portable.abstract_method(before.hypothesis, before.verification, before.rows, judge=judge)
    if result.method is None or result.reason != "reviewed":
        return ReviewedMethod(None, result.reason, result.calls, None)
    after = eligible_method(state, root, **query)
    if after is None or after.snapshot != before.snapshot:
        return ReviewedMethod(None, "invalidated", result.calls, None)
    return ReviewedMethod(result.method, "reviewed", result.calls, before.snapshot)


@dataclass(frozen=True, repr=False)
class ReviewedPair:
    """Local review result only. No publication authority or source references."""
    method: portable.PortableMethod | None
    status: str
    calls: int
    family_id: str = ""
    version_digest: str = ""


def _hash(*items: object) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def family_id(user_scope: str, method: portable.PortableMethod) -> str:
    """Owner-local identity for exact wording, independent of source projects and evidence versions."""
    return _hash("method-family-v1", user_scope, asdict(method))


def _edit_receipts(evidence: MethodEvidence, receipts: set[tuple]) -> set[tuple]:
    """Sessions, episodes, attribution turns and work of one edit source; the reserve counts like any edit."""
    receipts.update(("session", s) for s in evidence.hypothesis.provenance["extraction_sessions"])
    roles = [row["role"] for row in evidence.rows]
    if (evidence.units and (evidence.units < verify._MIN_UNITS or roles.count("later") != evidence.units
                            or {r["session_id"] for r in evidence.rows} != set(evidence.hypothesis.provenance["sessions"]))):
        raise ValueError
    if (not set(roles) <= set(_ROLES) or roles.count("held_out") != 1
            or roles.count("source") < 2 or "later" not in roles):
        raise ValueError
    for row in evidence.rows:
        if (not row["session_id"] or not row["turn_id"]
                or row["episode"] != outcomes._episode_id(row["session_id"], row["turn_id"])):
            raise ValueError
        lines = tuple(" ".join(x.split()) for x in row["edit"])
        added = tuple(x for x in lines if x.startswith("+") and x[1:].strip())
        if not added:
            raise ValueError
        receipts.update({("session", row["session_id"]), ("episode", row["episode"]),
                         ("work", " ".join(row["task"].casefold().split()), lines)})
        if row.get("attribution_turn_id"):
            receipts.add(("attribution", row["attribution_turn_id"]))
    return receipts


def _receipts(evidence: MethodEvidence) -> set[tuple]:
    h = evidence.hypothesis
    receipts = {("session", session) for session in h.provenance["sessions"]}
    if h.measure.get("mode") == "method":
        return _edit_receipts(evidence, receipts)
    for row in evidence.rows:
        if (not row["session_id"] or not row["turn_id"]
                or row["episode"] != outcomes._episode_id(row["session_id"], row["turn_id"])):
            raise ValueError
        records = outcomes._row_records(row)
        signal = positive.matched(h.measure, records, row["turn_status"])
        if not signal or signal.kind != positive.KIND:
            raise ValueError
        receipts.add(("session", row["session_id"]))
        receipts.add(("episode", row["episode"]))
        if row.get("attribution_turn_id"):
            receipts.add(("attribution", row["attribution_turn_id"]))
        task = " ".join(row["task"].casefold().split())
        receipts.add(("work", task, *(tuple(outcomes._arguments(records[i])) for i in signal.at)))
    return receipts


def _basis(stack: ExitStack, state: Path, first: MethodSource, second: MethodSource, user_scope: str,
           *, locked: bool = False, extra: Path | None = None, method: portable.PortableMethod | None = None,
           stored: ReviewedPair | None = None) -> tuple[MethodEvidence, MethodEvidence, str]:
    if not locked:
        _router_lock(stack, state)
    a, b = _load_sources(stack, state, (first, second), user_scope, extra, units=True, stored=stored)
    if (a.scoped != b.scoped or a.hypothesis.measure["signal"] != b.hypothesis.measure["signal"]
            or _receipts(a) & _receipts(b)):
        raise ValueError
    root = state / "engine"
    shared = engine._personal_dir(root, user_scope)
    events = engine._events(shared)
    stamps = {}
    for evidence in (a, b):
        h = evidence.hypothesis
        _, forbidden, source = portable._evidence(h, evidence.verification, evidence.rows, units=bool(evidence.units))
        if method is not None:
            item = dict(asdict(method), limitations=list(method.limitations))
            if portable._description(item, forbidden, source) != method:
                raise ValueError
        directory = engine._project_dir(root, h.project)
        token = engine._source(shared, directory)
        membership = [e for e in events if e["type"] == "member" and e["project"] == directory.name]
        if not membership or not membership[-1]["bound"] or token in stamps:
            raise ValueError
        stamps[token] = _hash(membership, evidence.practice_id, evidence.version, evidence.snapshot)
    return a, b, _hash("method-bases-v1", stamps)


@contextmanager
def _guard(state: Path, first: MethodSource, second: MethodSource, *, user_scope: str, pair: ReviewedPair,
           extra: Path | None, locked: bool) -> Iterator[bool]:
    """Revalidate a trusted local record. Caller separately checks grant, suppression and destination."""
    with ExitStack() as stack:
        valid = False
        try:
            if pair.status == "reviewed" and isinstance(pair.method, portable.PortableMethod):
                family = family_id(user_scope, pair.method)
                _, _, basis = _basis(stack, state, first, second, user_scope,
                                     locked=locked, extra=extra, method=pair.method, stored=pair if locked else None)
                valid = family == pair.family_id and _hash(family, basis) == pair.version_digest
        except (*_UNAVAILABLE, portable._Unsafe):
            pass
        yield valid


def _pair_guard_locked(state: Path, first: MethodSource, second: MethodSource, *, user_scope: str,
                       pair: ReviewedPair, extra: Path | None = None):
    """Caller holds only router.lock. Optional extra is an already authorized destination project directory."""
    return _guard(state, first, second, user_scope=user_scope, pair=pair, extra=extra, locked=True)


def pair_guard(state: Path, first: MethodSource, second: MethodSource, *, user_scope: str,
               pair: ReviewedPair, extra: Path | None = None):
    """Enter outside all locks. Hold joint locks through the caller's local decision."""
    return _guard(state, first, second, user_scope=user_scope, pair=pair, extra=extra, locked=False)


def pair_current(state: Path, first: MethodSource, second: MethodSource, *, user_scope: str,
                 pair: ReviewedPair) -> bool:
    """Point-in-time check only. Use pair_guard for a serialized decision."""
    with pair_guard(state, first, second, user_scope=user_scope, pair=pair) as valid:
        return valid


def review_pair(state: Path, first: MethodSource, second: MethodSource, *, user_scope: str,
                first_judge: outcomes.Judge | None, second_judge: outcomes.Judge | None) -> ReviewedPair:
    """After consent only. Use stateless budgeted judges. No source rows cross between reviews.

    Either source may be a long within-session source with separately judged later units; it then counts as
    one session and is reviewed with that explanation. Both still need independent projects and disjoint work.
    """
    if first_judge is None or second_judge is None or not callable(getattr(portable, "confirm_method", None)):
        return ReviewedPair(None, "judge_unavailable", 0)
    calls = 0
    try:
        with ExitStack() as stack:
            a, _, basis = _basis(stack, state, first, second, user_scope)
        draft = portable.abstract_method(a.hypothesis, a.verification, a.rows, judge=first_judge,
                                         units=bool(a.units))
        calls += draft.calls
        method = draft.method
        if method is None or draft.reason != "reviewed":
            return ReviewedPair(None, draft.reason, calls)
        with ExitStack() as stack:
            _, b, current = _basis(stack, state, first, second, user_scope, method=method)
            if basis != current:
                return ReviewedPair(None, "invalidated", calls)
        result = portable.confirm_method(b.hypothesis, b.verification, b.rows, method=method, judge=second_judge,
                                         units=bool(b.units))
        calls += result.calls
        if result.method != method or result.reason != "reviewed":
            reason = result.reason if result.reason != "reviewed" else "refused"
            return ReviewedPair(None, "confirmation_" + reason, calls)
        family = family_id(user_scope, method)
        pair = ReviewedPair(method, "reviewed", calls, family, _hash(family, basis))
        if pair_current(state, first, second, user_scope=user_scope, pair=pair):
            return pair
        return ReviewedPair(None, "invalidated", calls)
    except (*_UNAVAILABLE, portable._Unsafe):
        return ReviewedPair(None, "invalidated" if calls else "evidence_ineligible", calls)
