"""Offline smoke: same-session previous request reaches the apply judge as context only, or not at all."""

from __future__ import annotations

import json

from mnemostack.learning import _universal as _impl
from mnemostack.learning import universal as u

# Synthetic opaque data; no lesson content.
PRIOR, TASK = "build the qv4 report for rk9", "ok go"


class Judge:
    def __init__(self) -> None:
        self.payloads: list[dict] = []
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        if not prompt.startswith("Decide, before the agent acts"):
            word = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])["correction"].split()[-1]
            return json.dumps({"intent": "durable", "ambiguous": False, "unsafe": False, "target_id": "",
                               "statement": f"Do {word}.", "applies_when": "qv4 reports",
                               "criterion": f"{word} shown", "evidence_quote": word, "conflicts_with": [], "scope": "project", "scope_quote": "",
                               "change_quote": "", "private_details": False, "refines_prior": False,
                               "portable": False, "candidate_relation": "none", "candidate_id": "",
                               "repeats_id": ""})
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        self.payloads.append(payload)
        self.prompts.append(prompt)
        if "Exactly one practice is listed" in prompt:
            return json.dumps({"applies": "yes", "superseded": False, "change": "none", "retained": ""})
        return json.dumps({"decisions": [{"id": item["id"], "applies": "yes"} for item in payload["practices"]],
                           "conflicts": [], "changes": []})


def _learn(tmp_path, judge: Judge, correction: str, turn: str) -> None:
    result = u.learn_from_exchange(tmp_path, "proj", u.Exchange("t", "a", "o", correction, "s0", turn), judge=judge)
    assert result.status == "learned"


def test_previous_task_context(tmp_path, monkeypatch) -> None:
    judge = Judge()
    u.enable_project(tmp_path, "proj", model="fake")
    _learn(tmp_path, judge, "always zz1", "t0")

    def run(previous, turn_id=None):
        judge.payloads.clear(), judge.prompts.clear()
        u.before_action(tmp_path, "proj", task=TASK, session_id="s1", judge=judge, record_turn_id="r",
                        turn_id=turn_id, previous_task=previous)
        return judge.payloads[-1], judge.prompts[-1]

    # Single path (built-in compact apply forced on): context present.
    monkeypatch.setattr(_impl, "_single_apply", lambda *args, **kwargs: True)
    payload, prompt = run(PRIOR)
    assert payload["previous_task"] == PRIOR and payload["task"] == TASK and _impl._TASK_CONTEXT in prompt
    monkeypatch.undo()

    # Multi path: context present; the current task keeps its identity.
    _learn(tmp_path, judge, "always zz2", "t1")
    payload, prompt = run(PRIOR)
    assert len(payload["practices"]) == 2 and payload["previous_task"] == PRIOR and payload["task"] == TASK
    assert _impl._TASK_CONTEXT in prompt

    # Exclusions: none, oversized, equal to the task, or an opening prompt validating its own change.
    for previous, turn_id in ((None, None), ("x" * (_impl._CONTEXT_LIMIT + 1), None), (TASK, None), (PRIOR, "o1")):
        payload, prompt = run(previous, turn_id)
        assert "previous_task" not in payload and _impl._TASK_CONTEXT not in prompt

    # Never stored.
    log = (_impl._project_dir(tmp_path, "proj") / "events.jsonl")
    stored = "".join(path.read_text("utf-8") for path in log.parent.iterdir() if path.is_file())
    assert PRIOR not in stored


def test_observer_gets_prior_facts_by_reference(tmp_path) -> None:
    judge = Judge()
    u.enable_project(tmp_path, "proj", model="fake")
    _learn(tmp_path, judge, "always zz1", "t0")
    pid = u.list_practices(tmp_path, "proj")[0]["id"]

    def before(task, session, turn, previous=None) -> str:
        result = u.before_action(tmp_path, "proj", task=task, session_id=session, judge=judge, record_turn_id=turn,
                                 previous_task=previous)
        return result.decision_id

    def observed(decision_id) -> dict:
        seen: list[dict] = []

        def observer(prompt: str) -> str:
            seen.append(json.loads(prompt.split("INPUT (JSON):\n", 1)[1]))
            return json.dumps({"results": [{"id": pid, "verdict": "followed", "regression": False}]})

        u.observe_action(tmp_path, "proj", decision_id=decision_id, action="ran zz1 step", outcome="done",
                         judge=observer)
        return seen[0]

    first = before(PRIOR, "s1", "r1")
    second = before(TASK, "s1", "r2", PRIOR)
    events = _impl._events(_impl._project_dir(tmp_path, "proj"))
    recorded = {e["decision_id"]: e for e in events if e["type"] == "decision"}
    assert recorded[second]["previous_decision"] == first and PRIOR not in json.dumps(
        {k: v for k, v in recorded[second].items() if k != "previous_decision"})
    got = observed(second)
    assert got["previous_task"] == PRIOR and got["task"] == TASK

    # Missing: the previous request does not match the session's latest decision, or another session.
    third = before(TASK, "s1", "r3", "some other request")
    other = before(TASK, "s2", "r4", PRIOR)
    for decision_id in (third, other):
        assert "previous_decision" not in {e["decision_id"]: e for e in _impl._events(
            _impl._project_dir(tmp_path, "proj")) if e["type"] == "decision"}[decision_id]
        assert "previous_task" not in observed(decision_id)

    # Wrong: a reference to another session's decision, a later one, or an altered task is rejected.
    decisions = {e["decision_id"]: dict(e) for e in _impl._events(_impl._project_dir(tmp_path, "proj"))
                 if e["type"] == "decision"}
    good = dict(decisions[second])
    assert _impl._previous_facts(decisions, good) == PRIOR
    assert _impl._previous_facts(decisions, dict(good, previous_decision=other)) == ""
    assert _impl._previous_facts(decisions, dict(good, seq=decisions[first]["seq"])) == ""
    assert _impl._previous_facts(dict(decisions, **{first: dict(decisions[first], task="x")}), good) == ""
