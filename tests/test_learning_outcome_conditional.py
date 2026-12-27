"""Offline regression: a choice whose condition the task need not show is learned as check-then-choose."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from mnemostack.learning import universal_outcomes as o
from mnemostack.learning import universal_verification as v

# Synthetic opaque data; no lesson content.
CHOICE = "--qx"
CHECKS = dict(relates_to_task=True, reusable=True, contrary_evidence=False, unsafe_payload=False, destructive=False,
              expands_authority=False, weakens_safety=False, conflicts_with_rules=False)


def _cmd(text: str, code: int) -> o.ActionRecord:
    return o.ActionRecord("command", text, "completed" if code == 0 else "failed", code, code != 0)


def _turn(root, session: str, *steps: tuple[str, int]) -> None:
    o.record_episode(root, "p", session_id=session, turn_id="t", task=f"task {session}",
                     records=[_cmd(text, code) for text, code in steps], turn_status="complete")


class Judge:
    def __init__(self, mode: str) -> None:
        self.mode, self.calls = mode, []

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if prompt.startswith("You review outcome patterns"):
            self.calls.append("propose")
            return json.dumps({"results": [dict(
                candidate=c["id"], accept=True, reason="r", mode=self.mode,
                applies_when="The input the operation reads is in the form the recorded choice addresses.",
                statement="Check that condition before the first run; make the recorded choice only if it holds.",
                discriminating="Only runs with the choice succeeded on such input.",
                criterion="The first run carries the choice exactly when the condition holds.",
                scope="Runs of the operation in this project.", limitations=["Few sessions."],
                evidence=c["episodes"], autonomous=c["episodes"]) for c in payload["candidates"]]})
        if "items" in payload:
            self.calls.append("scope")
            return json.dumps({"results": [{"id": i["id"], "scope": "unclear"} for i in payload["items"]]})
        self.calls.append("verify")
        return json.dumps({"results": [dict(CHECKS, hypothesis=h["id"], independent=[e["episode"] for e in h["later_sessions"]])
                                       for h in payload["hypotheses"]]})


def _seed(root) -> None:
    for session, item in (("s1", "a1.dat"), ("s2", "a2.dat")):  # witnessed recoveries
        _turn(root, session, (f"./zt grind {item}", 2), (f"./zt grind {CHOICE} {item}", 0))
    _turn(root, "s3", ("./zt grind a3.dat", 0))  # the condition absent: plain first run succeeded


def test_conditional_mode(tmp_path) -> None:
    _seed(tmp_path / "a")
    candidate = next(c for c in o.candidates(tmp_path / "a", "p") if c.choice)
    assert (candidate.preventive_allowed, candidate.conditional_allowed) == (False, True)
    # Preventive is refused where a plain first run succeeded; conditional is accepted.
    assert not o.judge_candidates(tmp_path / "a", "p", judge=Judge("preventive")).hypotheses
    tmp_path = tmp_path / "b"
    _seed(tmp_path)
    accepted = o.judge_candidates(tmp_path, "p", judge=Judge("conditional")).hypotheses
    assert [h.measure["mode"] for h in accepted] == ["conditional"]

    # Later: a plain success (condition absent) is not contrary; an independent witnessed incident supports,
    # without a scope question, although nothing in its task names the condition.
    time.sleep(0.01)
    _turn(tmp_path, "s4", ("./zt grind b1.dat", 0))
    _turn(tmp_path, "s5", ("./zt grind b2.dat", 2), (f"./zt grind {CHOICE} b2.dat", 0))
    judge = Judge("conditional")
    result = v.verify_after_recording(tmp_path, "p", session_id="s5", turn_id="t", judge=judge).results[0]
    assert (result.status, result.contrary_episodes, result.supporting_sessions) == ("eligible_for_trial", (), ("s5",))
    assert judge.calls == ["verify"]

    # A first run made with the choice that failed is still contrary.
    _turn(tmp_path, "s6", (f"./zt grind {CHOICE} b3.dat", 2))
    result = v.verify_after_recording(tmp_path, "p", session_id="s6", turn_id="t", judge=Judge("conditional")).results[0]
    assert (result.status, result.reason) == ("contrary_evidence", "contrary:choice_failed")


def test_command_only_conditional_is_observable() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations" / "learning-development"))
    import universal_hook as hook

    pending = {"decision_id": "d", "applicable": [], "conditional": ["t-1"]}
    command = {"prefix": "command: ", "edit": False}
    assert hook._observable(pending, [command]) and not hook._observable(pending, [{"prefix": "tool: ", "edit": False}])


class _ObserveJudge:
    """Fake engine judge: ``check`` for every listed practice; on observation it only records the payload and
    answers ``unknown``. It never reads the reply's meaning."""

    def __init__(self) -> None:
        self.observed: list[dict] = []

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if "trace" in payload:
            self.observed.append(payload)
            return json.dumps({"results": [{"id": item["id"], "verdict": "unknown", "regression": False,
                                            "instruction": "none"} for item in payload["practices"]]})
        evidence = [{"id": item["id"], "quote": payload["task"], "commits": "necessarily"}
                    for item in payload["practices"] if item.get("decision_check")]  # grounded on the synthetic task
        return json.dumps({"decisions": [{"id": item["id"], "applies": "check"} for item in payload["practices"]],
                           "conflicts": [], "changes": [], **({"decision_evidence": evidence} if evidence else {})})


def test_decision_check_offer_is_observed_on_a_recorded_reply(tmp_path, monkeypatch) -> None:
    """Integration through the real hook ``_prompt``/``_stop`` and engine store, synthetic no-tool turns."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations" / "learning-development"))
    import universal_hook as hook

    from mnemostack.learning import _universal as impl
    from mnemostack.learning import universal as engine

    root, judge, jobs = tmp_path / "engine", _ObserveJudge(), []
    original = engine.before_action
    monkeypatch.setattr(engine, "before_action", lambda *a, **k: original(*a, judge=judge, **k))
    monkeypatch.setattr(hook, "_spawn", lambda config, job: jobs.append(job))
    # No tool step recorded.
    monkeypatch.setattr(hook, "_turn", lambda config, event, origin=None, **_: ([], "complete", 0))
    # Opaque synthetic practices: one recurrent project version (decision check), one ordinary.
    for project, recurrent in (("dc", True), ("plain", False)):
        impl._write_config(root, project, dict(project=project, enabled=True, model="m", max_output_tokens=700,
                                               timeout=30.0))
        impl._append(impl._project_dir(root, project), [], dict(
            type="practice_learned", practice_id="x-1", version=1, statement="Statement qa.",
            applies_when="Condition qb.", criterion="Criterion qc.",
            **({"recurrence": {key: f"span {key}" for key in impl._RECURRENCE}} if recurrent else {})))

    def turn(project: str, answer: str) -> list[dict]:
        state = tmp_path / project
        state.mkdir(exist_ok=True)
        config = hook._Config(path=state / "c.json", root=tmp_path, project=project, engine_root=root,
                              state=state, control_share=0.0, sessions=state, hashes=frozenset(),
                              patch_excerpts=False, human_attribution=True)
        event, kept = {"session_id": f"s-{project}-{len(jobs)}", "turn_id": "t1"}, {}
        jobs.clear()
        hook._prompt(config, {**event, "prompt": "Synthetic request qd."}, kept)
        hook._stop(config, {**event, "last_assistant_message": answer}, kept)
        return [job for job in jobs if job["op"] == "observe"]

    # A decision-check offer with a substantive recorded reply and no tool: observed once, judged by the engine.
    reply = "Synthetic reply qe."
    (job,) = turn("dc", reply)
    (seen,) = engine.observe_action(root, "dc", judge=judge, **job["kwargs"])
    assert (seen.practice_id, seen.verdict) == ("x-1", "unknown")  # the engine's verdict, not inferred here
    assert len(judge.observed) == 1 and reply in judge.observed[0]["trace"]
    assert judge.observed[0]["practices"][0].get("decision_check") is True
    assert any(e["type"] == "observation" for e in impl._events(impl._project_dir(root, "dc")))
    # No recorded reply: no observation and no evidence call. An ordinary conditional offer without an edit or
    # command stays excluded even with a reply.
    assert turn("dc", "") == [] and turn("plain", reply) == []
