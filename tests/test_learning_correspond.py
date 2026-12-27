"""Offline: differently worded portable one-offs from two projects meet one candidate only via correspondence."""

from __future__ import annotations

import json

from mnemostack.learning import _universal as _impl
from mnemostack.learning import universal as u

# Synthetic opaque data; no lesson content.
FIX_A, FIX_B = "no, zq-a because rv9 breaks", "redo, zq-b since rv9 breaks"
P_A = dict(statement="Do zq.", applies_when="kt-a tasks", criterion="zq shown", quote="rv9 breaks")
P_B = dict(statement="Always zq.", applies_when="kt-b work", criterion="zq visible", quote="rv9 breaks")
COMMON = dict(statement="Do zq.", applies_when="kt tasks", criterion="zq shown", quote="rv9 breaks")


class FakeJudge:
    def __init__(self, relation: str) -> None:
        self.relation, self.calls, self.shown = relation, [], []

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if prompt.startswith("You review one message"):
            self.calls.append("learn")
            return json.dumps({"intent": "one_off", "evidence_quote": payload["correction"][:6]})
        if prompt.startswith("A user corrected an AI coding agent's work"):
            self.calls.append("portable")
            principle = P_A if payload["correction"] == FIX_A else P_B
            return json.dumps(dict(portable=True, unsafe=False, private_details=False, **principle,
                                   candidate_relation="none", candidate_id=""))
        assert prompt.startswith("A user corrected an AI coding agent in one project"), "unexpected phase"
        self.calls.append("correspond")
        self.shown.append([item["id"] for item in payload["candidates"]])
        cid = payload["candidates"][0]["id"] if self.relation == "same" else ""
        return json.dumps(dict(relation=self.relation, candidate_id=cid,
                               principle=COMMON if self.relation == "same" else {}))


def _run(tmp_path, relation: str) -> tuple[FakeJudge, list[dict]]:
    judge = FakeJudge(relation)
    for name in ("proj-a", "proj-b"):
        u.enable_project(tmp_path, name, model="fake", user_scope="me", infer_personal=True)
    for project, fix in (("proj-a", FIX_A), ("proj-b", FIX_B)):
        result = u.learn_from_exchange(tmp_path, project, u.Exchange("tk", "act", "out", fix, "s1", "t1"),
                                       judge=judge)
        assert result.status == "one_off"
    shared = _impl._personal_dir(tmp_path, "me")
    return judge, _impl._events(shared)


def test_equivalent_evidence_corroborates(tmp_path) -> None:
    judge, events = _run(tmp_path, "same")
    assert judge.calls.count("correspond") == 1 and len(judge.shown[0]) == 1  # none on the first project
    kinds = [event["type"] for event in events if event["type"].startswith(("candidate", "practice"))]
    assert kinds == ["candidate", "candidate_support", "practice_learned"]
    learned = events[-1] if events[-1]["type"] == "practice_learned" else None
    assert learned and learned["inferred"] and len(learned["sources"]) == 2
    assert {key: learned[key] for key in _impl._PRINCIPLE} == {key: COMMON[key] for key in _impl._PRINCIPLE}


def test_unmatched_or_unclear_stays_separate(tmp_path) -> None:
    for relation in ("none", "unclear"):
        root = tmp_path / relation
        _, events = _run(root, relation)
        kinds = [event["type"] for event in events if event["type"].startswith(("candidate", "practice"))]
        assert kinds == ["candidate", "candidate"]


def test_explicit_condition_kept(tmp_path, monkeypatch) -> None:
    """A user-imposed condition in the common principle reaches the promoted practice verbatim."""
    explicit = dict(COMMON, applies_when="kt tasks, only before qv7 starts")
    monkeypatch.setitem(globals(), "COMMON", explicit)
    _, events = _run(tmp_path, "same")
    assert events[-1]["type"] == "practice_learned" and events[-1]["applies_when"] == explicit["applies_when"]


def _kinds(events) -> list[dict]:
    return [event for event in events if event["type"].startswith(("candidate", "practice"))]


def test_rationale_kept_on_candidate_only(tmp_path, monkeypatch) -> None:
    """A grounded generalised reason travels with the open candidate into the next comparison, never further."""
    reason = dict(rationale="Avoid breaking a dependent step.", rationale_quote="rv9 breaks")
    monkeypatch.setitem(globals(), "P_A", dict(P_A, **reason))
    compared, call = [], FakeJudge.__call__

    def recording(self, prompt: str) -> str:
        if prompt.startswith("A user corrected an AI coding agent in one project"):
            compared.append(json.loads(prompt.split("INPUT (JSON):\n", 1)[1]))
        return call(self, prompt)

    monkeypatch.setattr(FakeJudge, "__call__", recording)
    _, events = _run(tmp_path, "same")
    first = _kinds(events)[0]
    assert first["type"] == "candidate" and first["rationale"] == reason["rationale"]
    assert "rationale_quote" not in first and "rv9 breaks" not in json.dumps(first)
    assert compared[0]["candidates"][0]["rationale"] == reason["rationale"]
    learned = _kinds(events)[-1]
    assert learned["type"] == "practice_learned" and "rationale" not in learned  # durable schema unchanged


def test_unsafe_rationale_dropped_gates_unchanged(tmp_path, monkeypatch) -> None:
    for number, bad in enumerate((
            dict(rationale="Keeps src/app_7.py working.", rationale_quote="rv9 breaks"),
            dict(rationale="Avoid breaking a dependent step.", rationale_quote="not in the message"),
            dict(rationale="Avoid breaking a dependent step.", rationale_quote="RV9 breaks"),  # not an exact span
            dict(rationale="No, zq a because.", rationale_quote="rv9 breaks"))):  # verbatim copy, other quote
        root = tmp_path / str(number)
        monkeypatch.setitem(globals(), "P_A", dict(P_A, **bad))
        _, events = _run(root, "same")
        kinds = _kinds(events)
        assert [event["type"] for event in kinds] == ["candidate", "candidate_support", "practice_learned"]
        assert all("rationale" not in event for event in kinds)


def test_withdrawal_clears_rationale() -> None:
    body = dict(statement="Do zq.", applies_when="kt tasks", criterion="zq shown")
    events = [dict(type="candidate", candidate_id="c1", source="a", rationale="Avoid a broken step.", **body),
              dict(type="candidate_support", candidate_id="c1", source="b", **body)]
    assert _impl._candidates(events)["c1"]["rationale"] == "Avoid a broken step."
    found = _impl._candidates([*events, dict(type="candidate_withdrawn", candidate_id="c1", source="a")])["c1"]
    assert found["sources"] == {"b"} and found["rationale"] == ""
