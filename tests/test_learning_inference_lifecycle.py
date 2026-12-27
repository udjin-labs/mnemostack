"""Offline: an inferred personal practice is delivered only while two authorized project supports remain."""

from __future__ import annotations

import json

import pytest

from mnemostack.learning import _universal as _impl
from mnemostack.learning import universal as u

# Synthetic opaque data; no lesson content.
FIX, REVISE, EXPLICIT = "always zq because rv9 breaks", "from now on zq plus vv3", "in all my projects always kw4"
PRINCIPLE = dict(statement="Do zq.", applies_when="kt tasks", criterion="zq shown", quote="rv9 breaks")


class Judge:
    def __init__(self) -> None:
        self.targets: dict[str, str] = {}

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if prompt.startswith("Decide, before the agent acts"):
            return json.dumps({"decisions": [{"id": item["id"], "applies": "yes"} for item in payload["practices"]],
                               "conflicts": [], "changes": []})
        if prompt.startswith("Decide whether the user's message explicitly changes"):
            target = next(iter(self.targets.values()))
            return json.dumps({"changes": [{"id": target, "intent": "revise"}]})
        if prompt.startswith("Decide the scope a user gave"):
            return json.dumps({"all_projects": True, "personal_preference": True})
        assert prompt.startswith("You review one message"), prompt[:60]
        reply = {"intent": "durable", "ambiguous": False, "unsafe": False, "target_id": "", "statement": "Do zq here.",
                 "applies_when": "kt tasks", "criterion": "zq shown", "evidence_quote": "always zq",
                 "conflicts_with": [], "scope": "project", "scope_quote": "", "change_quote": "",
                 "private_details": False, "refines_prior": False, "portable": False, "candidate_relation": "none",
                 "candidate_id": "", "repeats_id": ""}
        correction = payload["correction"]
        if correction == FIX:
            open_ = payload.get("candidates") or []
            reply.update(portable=True, principle=PRINCIPLE, candidate_relation="same" if open_ else "none",
                         candidate_id=open_[0]["id"] if open_ else "")
        elif correction == REVISE:
            target = self.targets[payload["existing"][0]["id"]] = payload["existing"][0]["id"]
            reply.update(intent="revise", target_id=target, statement="Do zq plus vv3.", evidence_quote="zq plus vv3",
                         criterion="zq and vv3 shown")
        elif correction == EXPLICIT:
            reply.update(scope="personal", scope_quote="in all my projects", statement="Do kw4.",
                         evidence_quote="always kw4", criterion="kw4 shown")
        return json.dumps(reply)


def _setup(tmp_path) -> Judge:
    judge = Judge()
    for name in ("pa", "pb", "pc"):
        u.enable_project(tmp_path, name, model="fake", user_scope="me", infer_personal=True)
    for name in ("pa", "pb"):
        assert u.learn_from_exchange(tmp_path, name, u.Exchange("t", "a", "o", FIX, "s-" + name, "t1"),
                                     judge=judge).status == "learned"
    return judge


def _delivered(tmp_path, judge, project="pc") -> set[str]:
    result = u.before_action(tmp_path, project, task="kt task", session_id="sx", judge=judge, record_turn_id="r")
    return {item.statement for item in result.guidance}


def test_disable_during_correction_discards_result(tmp_path) -> None:
    u.enable_project(tmp_path, "pa", model="fake")

    def disabling_judge(prompt: str) -> str:
        u.disable_project(tmp_path, "pa")
        return Judge()(prompt)

    result = u.learn_from_exchange(tmp_path, "pa", u.Exchange("t", "a", "o", FIX, "s", "t1"), judge=disabling_judge)
    assert (result.status, result.reason) == ("refused", "stale")
    u.enable_project(tmp_path, "pa", model="fake")
    assert not u.list_practices(tmp_path, "pa")


def test_local_revision_withholds_promoted_inference(tmp_path) -> None:
    judge = _setup(tmp_path)
    assert "Do zq." in _delivered(tmp_path, judge)  # promoted from two projects, reaches a third
    # The local practice in one source project is revised: its support no longer holds.
    revised = u.learn_from_exchange(tmp_path, "pa", u.Exchange("t", "a", "o", REVISE, "s-pa", "t2"), judge=judge)
    assert revised.status == "revised"
    assert "Do zq." not in _delivered(tmp_path, judge)
    events = _impl._events(_impl._personal_dir(tmp_path, "me"))
    assert [e["type"] for e in events].count("candidate_withdrawn") == 1
    assert not any(e["type"] == "practice_revoked" for e in events)  # no synthesized user revocation


def test_opt_out_during_selection_discards_pending_guidance(tmp_path) -> None:
    judge = _setup(tmp_path)

    def opt_out(prompt: str) -> str:
        u.enable_project(tmp_path, "pc", model="fake", user_scope="me", infer_personal=False)
        return judge(prompt)

    result = u.before_action(tmp_path, "pc", task="kt task", session_id="sx", judge=opt_out, record_turn_id="r")
    assert result.status == "refused" and result.decision_id is None and not result.guidance
    assert not any(e["type"] == "decision" for e in _impl._events(_impl._project_dir(tmp_path, "pc")))


def test_authorization_is_live_and_reversible(tmp_path) -> None:
    judge = _setup(tmp_path)
    u.enable_project(tmp_path, "pb", model="fake", user_scope="me")  # opted out of inference
    assert "Do zq." not in _delivered(tmp_path, judge)
    u.enable_project(tmp_path, "pb", model="fake", user_scope="me", infer_personal=True)  # opted in again
    assert "Do zq." in _delivered(tmp_path, judge)


def test_explicit_personal_practice_unaffected(tmp_path) -> None:
    judge = _setup(tmp_path)
    explicit = u.learn_from_exchange(tmp_path, "pc", u.Exchange("t", "a", "o", EXPLICIT, "s-pc", "t1"), judge=judge)
    assert explicit.status == "learned" and explicit.reason == "personal"
    u.enable_project(tmp_path, "pb", model="fake", user_scope="me")  # inference basis lost
    shown = _delivered(tmp_path, judge)
    assert "Do kw4." in shown and "Do zq." not in shown


# ---------------------------------------------------------------- explicit revision of an inferred practice

REPLACE, REFINE = "in all my projects do qq instead", "in all my projects do zq plus vv3"


class Reviser(Judge):
    refines = False  # a full restatement may also strengthen the old rule

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        personal = [item["id"] for item in payload.get("existing", []) if item.get("scope") == "personal"]
        self.calls.append(prompt[:30])
        if prompt.startswith("Decide whether the user's message explicitly changes"):
            if "message" in payload and payload["message"] not in (REPLACE, REFINE):
                return json.dumps({"changes": []})
            self.target = payload["practices"][0]["id"] if "message" in payload else self.target
            return json.dumps({"changes": [{"id": self.target, "intent": "revise"}]})
        if prompt.startswith("You review one message") and payload["correction"] in (REPLACE, REFINE):
            self.target = personal[0]
            full = payload["correction"] == REPLACE
            return json.dumps({
                "intent": "revise", "ambiguous": False, "unsafe": False, "target_id": self.target,
                "statement": "Do qq." if full else "Do zq plus vv3.", "applies_when": "kt tasks",
                "criterion": "qq shown" if full else "zq and vv3 shown", "evidence_quote": "in all my projects",
                "conflicts_with": [], "scope": "personal", "scope_quote": "in all my projects", "change_quote": "",
                "private_details": False, "refines_prior": self.refines or not full, "portable": False,
                "candidate_relation": "none", "candidate_id": "", "repeats_id": "", "full_replacement": full})
        return super().__call__(prompt)


def _inferred(tmp_path, judge: Judge) -> None:
    for name in ("pa", "pb", "pc"):
        u.enable_project(tmp_path, name, model="fake", user_scope="me", infer_personal=True)
    u.enable_project(tmp_path, "pd", model="fake", user_scope="me")  # bound, inference off
    for name in ("pa", "pb"):
        u.learn_from_exchange(tmp_path, name, u.Exchange("t", "a", "o", FIX, "s-" + name, "t1"), judge=judge)


def _revise(tmp_path, correction: str, refines: bool = False) -> Reviser:
    judge = Reviser()
    judge.refines = refines
    _inferred(tmp_path, judge)
    revised = u.learn_from_exchange(tmp_path, "pd", u.Exchange("t", "a", "o", correction, "s-pd", "t1"),
                                    judge=judge)
    assert (revised.status, revised.reason) == ("revised", "personal")
    return judge


@pytest.mark.parametrize("refines", [False, True])
def test_full_user_replacement_is_the_users_everywhere(tmp_path, refines) -> None:
    judge = _revise(tmp_path, REPLACE, refines)
    assert "Do qq." in _delivered(tmp_path, judge, "pd")  # the revising project, inference off
    u.enable_project(tmp_path, "pb", model="fake", user_scope="me")  # inference basis lost
    assert "Do qq." in _delivered(tmp_path, judge, "pc") and "Do qq." in _delivered(tmp_path, judge, "pd")
    source = _delivered(tmp_path, judge, "pa")
    assert "Do qq." in source and "Do zq here." in source  # local agreement kept; ordinary precedence applies


def test_partial_revision_keeps_inferred_dependence(tmp_path) -> None:
    judge = _revise(tmp_path, REFINE)
    assert "Do zq plus vv3." in _delivered(tmp_path, judge, "pc")
    assert "Do zq plus vv3." not in _delivered(tmp_path, judge, "pd")  # inference off: still inference-gated
    u.enable_project(tmp_path, "pb", model="fake", user_scope="me")
    assert "Do zq plus vv3." not in _delivered(tmp_path, judge, "pc")  # withheld with its basis


def test_trusted_opening_can_change_hidden_practice(tmp_path) -> None:
    judge = Reviser()
    _inferred(tmp_path, judge)
    # Not an opening (no turn_id): hidden practices are not considered at all.
    judge.calls.clear()
    plain = u.before_action(tmp_path, "pd", task=REPLACE, session_id="s1", judge=judge, record_turn_id="t0")
    assert plain.status == "no_practices" and judge.calls == []
    # Unrelated trusted opening: one change-only reading, nothing recorded or delivered.
    other = u.before_action(tmp_path, "pd", task="kt task", session_id="s2", judge=judge, turn_id="o1",
                            defer_changes=True)
    assert other.status == "no_practices" and other.guidance == () and len(judge.calls) == 1
    # Explicit revision in the opening: deferred, nothing delivered, then applied bound to the decision.
    opening = u.before_action(tmp_path, "pd", task=REPLACE, session_id="s3", judge=judge, turn_id="o2",
                              defer_changes=True)
    assert opening.deferred and opening.guidance == () and opening.applicable == () and opening.conditional == ()
    decision = [e for e in _impl._events(_impl._project_dir(tmp_path, "pd")) if e["type"] == "decision"][-1]
    assert decision["judged"] == [] and decision["withheld_change"] == [] and decision["change_only"]
    result = u.apply_deferred_change(tmp_path, "pd", decision_id=opening.decision_id, session_id="s3",
                                     turn_id="o2", task=REPLACE, judge=judge)
    assert (result.status, result.reason) == ("revised", "personal")
    assert "Do qq." in _delivered(tmp_path, judge, "pd")
