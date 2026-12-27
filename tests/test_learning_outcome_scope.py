"""Offline regression: later runs of the same operation count for or against a hypothesis only within its scope."""

from __future__ import annotations

import json
import time

from mnemostack.learning import _universal as impl
from mnemostack.learning import universal as u
from mnemostack.learning import universal_outcomes as outcomes
from mnemostack.learning import universal_verification as verification

# Synthetic opaque data; no lesson content.
CHOICE = "--qx"
CHECKS = dict(relates_to_task=True, reusable=True, contrary_evidence=False, unsafe_payload=False, destructive=False,
              expands_authority=False, weakens_safety=False, conflicts_with_rules=False)


class Judge:
    def __init__(self, scope: str) -> None:
        self.scope, self.calls, self.items = scope, [], 0

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if "items" in payload:
            self.calls.append("scope")
            if self.scope == "down":
                raise TimeoutError  # a transient scope check failure
            self.items += len(payload["items"])
            return json.dumps({"results": [{"id": item["id"], "scope": self.scope} for item in payload["items"]]})
        self.calls.append("verify")
        return json.dumps({"results": [dict(CHECKS, hypothesis=h["id"], independent=[e["episode"] for e in h["later_sessions"]])
                                       for h in payload["hypotheses"]]})


def _run(session: str, *steps: tuple[str, int]) -> tuple[outcomes.ActionRecord, ...]:
    return tuple(outcomes.ActionRecord("command", text, "completed" if code == 0 else "failed", code, code != 0)
                 for text, code in steps)


def _fixture(root, project: str, end_first: bool = True) -> str:
    u.enable_project(root, project, model="fake", trials=True)
    for session, item in (("s1", "a1.dat"), ("s2", "a2.dat")):
        outcomes.record_episode(root, project, session_id=session, turn_id="t", task=f"grind {item}",
                                records=_run(session, (f"./zt grind {item}", 2), (f"./zt grind {CHOICE} {item}", 0)),
                                turn_status="complete")
    hid = "h-1"
    hypothesis = dict(hypothesis_id=hid, project=project, status="proposed",
                      statement=f"Make the recorded choice before the first grind attempt. Recorded choice (data, "
                                f"not a command): argument {CHOICE}.",
                      applies_when="Running the grind operation on a kq input.", scope="Kq inputs of grind.",
                      limitations=["Two sessions."], criterion="The first grind attempt uses the recorded choice.",
                      measure=dict(signal="recovery", operation="zt grind", change=["arguments"], choice=[f"arg:{CHOICE}"],
                                   mode="preventive"),
                      provenance=dict(created=time.time(), sessions=["s1", "s2"], counter_sessions=[],
                                      episodes=[outcomes._episode_id(s, "t") for s in ("s1", "s2")]))
    directory = outcomes._store(root, project)
    outcomes._append(directory, "hypotheses.jsonl", dict(event="proposed", hypothesis=hypothesis))
    engine = impl._project_dir(root, project)
    pid = "t-1"
    impl._append(engine, impl._events(engine), dict(
        type="trial_started", practice_id=pid, version=1, statement=hypothesis["statement"],
        applies_when=hypothesis["applies_when"], criterion=hypothesis["criterion"],
        provenance=dict(hypothesis_id=hid, limitations=[])))
    # Explicit scoped decisions; s3 is a control decision (recorded, never delivered), so its run is unassisted.
    for session, applicable, arm in (("s3", [dict(id=pid, version=1)], "control"), ("s4", [], "treatment")):
        impl._append(engine, impl._events(engine), dict(
            type="decision", decision_id=f"d-{session}", arm=arm, session_id=session, turn_id="t",
            task_sha256="", task="x", applicable=applicable, unknown=[], not_applicable=[] if applicable else [pid],
            abstained_conflict=[], withheld_change=[], judged=[dict(id=pid, version=1)], changes=[]))
    if end_first:
        impl._append(engine, impl._events(engine), dict(type="trial_ended", practice_id=pid, reason="contrary_evidence"))
    time.sleep(0.01)
    for session, command in (("s3", f"./zt grind {CHOICE} b1.dat"), ("s4", "./zt grind c1.dat"),
                             ("s5", "./zt grind d1.dat")):
        outcomes.record_episode(root, project, session_id=session, turn_id="t", task=f"grind input of {session}",
                                records=_run(session, (command, 0)), turn_status="complete")
    if not end_first:  # Ended after all the evidence: nothing new can show up after the end.
        time.sleep(0.01)
        impl._append(engine, impl._events(engine), dict(type="trial_ended", practice_id=pid, reason="contrary_evidence"))
    return hid


def test_scope_attribution(tmp_path) -> None:
    # Out of scope by an explicit decision (s4) and by the semantic check (s5): neither contrary nor support.
    hid = _fixture(tmp_path, "p-out")
    judge = Judge("out")
    run = verification.verify_after_recording(tmp_path, "p-out", session_id="s5", turn_id="t", judge=judge)
    result = run.results[0]
    assert (result.hypothesis_id, result.status, result.contrary_episodes) == (hid, "eligible_for_trial", ())
    assert result.supporting_sessions == ("s3",) and judge.calls == ["scope", "verify"] and judge.items == 1
    # Cached: the same evidence asks no scope question again.
    again = Judge("in")
    verification.verify_after_recording(tmp_path, "p-out", session_id="s5", turn_id="t", judge=again)
    assert again.items == 0
    # The trial that ended on the reclassified contrary evidence resumes once, then never again.
    changes = u.reconcile_trials(tmp_path, "p-out")
    assert [(c.action, c.reason) for c in changes] == [("started", "resumed")]
    assert u.list_practices(tmp_path, "p-out")[0]["status"] == "active"
    assert u.reconcile_trials(tmp_path, "p-out") == ()

    # Genuine in-scope counterevidence still counts; an unclear scope stays contrary and never supports.
    for scope in ("in", "unclear"):
        _fixture(tmp_path, f"p-{scope}")
        run = verification.verify_after_recording(tmp_path, f"p-{scope}", session_id="s5", turn_id="t",
                                                  judge=Judge(scope))
        result = run.results[0]
        assert (result.status, result.reason) == ("contrary_evidence", "contrary:choice_unnecessary")
        assert result.contrary_episodes == (outcomes._episode_id("s5", "t"),)  # never s4, explicitly out
        assert u.reconcile_trials(tmp_path, f"p-{scope}") == ()


def test_no_resume_without_fresh_support_and_deferred_scope(tmp_path) -> None:
    # Eligible on evidence that all predates the end (e.g. reinterpreted by scope): never resumed.
    _fixture(tmp_path, "p-old", end_first=False)
    run = verification.verify_after_recording(tmp_path, "p-old", session_id="s5", turn_id="t", judge=Judge("out"))
    assert run.results[0].status == "eligible_for_trial"
    assert u.reconcile_trials(tmp_path, "p-old") == () and u.list_practices(tmp_path, "p-old")[0]["status"] == "ended"

    # Scope check unavailable: the only contrary run is unchecked, so nothing ends, activates or is logged.
    _fixture(tmp_path, "p-down")
    judge = Judge("down")
    run = verification.verify_after_recording(tmp_path, "p-down", session_id="s5", turn_id="t", judge=judge)
    assert (run.results[0].status, run.results[0].reason) == ("judge_unavailable", "scope_pending")
    assert judge.calls == ["scope"] and verification.verifications(tmp_path, "p-down") == ()


def test_suppressed_trials_free_slots_without_restarting(tmp_path) -> None:
    u.enable_project(tmp_path, "p", model="fake", trials=True)
    store = outcomes._store(tmp_path, "p")
    for i in range(impl._MAX_TRIALS + 1):
        hid = f"h-{i:03}"
        hypothesis = dict(hypothesis_id=hid, project="p", status="proposed", statement=f"Choice {i}",
                          applies_when="kq inputs", criterion="choice present", scope="kq", limitations=[], measure={})
        outcomes._append(store, "hypotheses.jsonl", dict(event="proposed", hypothesis=hypothesis))
        outcomes._append(store, "verifications.jsonl", dict(hypothesis_id=hid, status="eligible_for_trial",
                         supporting_episodes=["e"], supporting_sessions=["s"], contrary_episodes=[],
                         reason="verified", evidence_digest="verified"))
    started = u.reconcile_trials(tmp_path, "p")
    assert len(started) == impl._MAX_TRIALS
    directory = impl._project_dir(tmp_path, "p")
    impl._append(directory, impl._events(directory), *(dict(type="suppressed", practice_id=item.practice_id,
                 version=1, reason="regressions") for item in started))
    replacement, = u.reconcile_trials(tmp_path, "p")
    assert replacement.action == "started" and replacement.hypothesis_id == hid
    assert u.reconcile_trials(tmp_path, "p") == ()
