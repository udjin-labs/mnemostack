"""Offline regression: a draft seed in one long, resumed session, corroborated by separate tasks of that session."""

from __future__ import annotations

import json

from mnemostack.learning import universal as u
from mnemostack.learning import universal_outcomes as outcomes
from mnemostack.learning import universal_verification as verification

# Synthetic opaque data; no lesson content.
CHOICE = "--qx"
CHECKS = dict(relates_to_task=True, reusable=True, contrary_evidence=False, unsafe_payload=False, destructive=False,
              expands_authority=False, weakens_safety=False, conflicts_with_rules=False)


class Judge:
    """Accepts every candidate; ``separate`` picks the shown ids it names as separately requested tasks."""

    def __init__(self, separate=lambda ids: ids) -> None:
        self.separate, self.payloads = separate, []

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        self.payloads.append(payload)
        if "items" in payload:
            return json.dumps({"results": [{"id": i["id"], "scope": "in"} for i in payload["items"]]})
        if "hypotheses" in payload:
            return json.dumps({"results": [dict(CHECKS, hypothesis=h["id"],
                                                independent=[e["episode"] for e in h["later_sessions"]])
                                           for h in payload["hypotheses"]]})
        results = []
        for c in payload["candidates"]:
            ids = c.get("episodes") or [e["episode"] for e in c["examples"]]
            chosen = self.separate(ids)
            extra = (dict(verifies_result=True, useful=True, reason_code="",
                          choice=[p["id"] for p in c["parts"] if p["part"] == f"arg:{CHOICE}"]) if "parts" in c else {})
            results.append(dict(candidate=c["id"], accept=True, mode="recovery_only", autonomous=ids, **extra,
                                independent_tasks=chosen, evidence=chosen, reason="ok",
                                statement="After this failure, retry with the recorded choice.",
                                applies_when="The operation failed on its first attempt.",
                                scope="This operation in this project.", criterion="The retry carries the choice.",
                                discriminating="Only the succeeding retries carried the choice.",
                                limitations=["Seen in one session only."], reversible=True, claims_necessity=False,
                                objective_preserved=True))
        return json.dumps({"results": results})


def _run(*steps: tuple[str, int]) -> tuple[outcomes.ActionRecord, ...]:
    return tuple(outcomes.ActionRecord("command", text, "completed" if code == 0 else "failed", code, code != 0)
                 for text, code in steps)


def _turn(root, project: str, session: str, turn: str, task: str, item: str) -> str:
    outcomes.record_episode(root, project, session_id=session, turn_id=turn, task=task,
                            records=_run((f"./zt grind {item}", 2), (f"./zt grind {CHOICE} {item}", 0)),
                            turn_status="complete")
    return outcomes._episode_id(session, turn)


def _seed(root, project: str, episode: str, kind: str = "recovery", operation: str = "zt grind") -> None:
    directory = outcomes._store(root, project)
    outcomes._write(directory, outcomes._DRAFTS, [dict(
        episode=episode, result="draft", operation=operation, kind=kind, condition="c", choice="c", test="t")])


def _store(root, project: str, tasks: list[tuple[str, str]]) -> list[str]:
    u.enable_project(root, project, model="fake", trials=True)
    return [_turn(root, project, "s1", f"t{i}", task, item) for i, (task, item) in enumerate(tasks, 1)]


def test_separate_tasks_make_a_pending_hypothesis_the_own_session_never_confirms(tmp_path) -> None:
    episodes = _store(tmp_path, "p", [("grind the kq input", "a1.dat"), ("prepare the zm report", "b2.dat"),
                                     ("rebuild the wv archive", "c3.dat")])
    _seed(tmp_path, "p", episodes[0])
    judge = Judge()
    result = outcomes.judge_candidates(tmp_path, "p", judge=judge)
    assert result.status == "judged" and len(result.hypotheses) == 1
    item = judge.payloads[0]["candidates"][0]
    assert item["within_one_session"] is True and item["supporting_sessions"] == 1 and item["task_units"] == 3
    # Three unassisted tasks each failed first without the exact kept choice: a conditional first action may be
    # offered, but never a preventive or provisional one from a single session.
    allowed = (item["preventive_allowed"], item["conditional_allowed"], item["provisional_allowed"])
    assert allowed == (False, True, False)
    assert "untrusted_question_not_evidence" not in item  # The draft is never shown as evidence.
    h = result.hypotheses[0]
    assert h.provenance["sessions"] == ["s1"] and h.provenance["counter_sessions"] == []
    assert h.provenance["within_session"]["task_units"] == 3 and h.measure["mode"] == "recovery_only"
    assert outcomes.within_session_status(tmp_path, "p")[episodes[0]]["reason"] == "accepted"
    journal = outcomes._read(outcomes._store(tmp_path, "p"), "judgements.jsonl")[-1]
    assert (journal["sessions"], journal["task_units"], journal["within_session"]) == (1, 3, True)
    # Later evidence of the same session never confirms its own hypothesis.
    _turn(tmp_path, "p", "s1", "t9", "convert the yd table", "d4.dat")
    run = verification.verify_after_recording(tmp_path, "p", session_id="s1", turn_id="t9", judge=Judge())
    assert all(r.status != "eligible_for_trial" for r in run.results)


def test_duplicates_and_incomplete_tasks_do_not_count(tmp_path) -> None:
    episodes = _store(tmp_path, "p", [("grind the kq input", "a1.dat"), ("grind the kq input", "a2.dat")])
    outcomes.record_episode(tmp_path, "p", session_id="s1", turn_id="t3", task="",
                            records=_run(("./zt grind a3.dat", 2), (f"./zt grind {CHOICE} a3.dat", 0)),
                            turn_status="complete")
    _seed(tmp_path, "p", episodes[0])
    judge = Judge()
    result = outcomes.judge_candidates(tmp_path, "p", judge=judge)
    assert (result.status, result.reason, judge.payloads) == ("nothing_eligible", "within_session_pending", [])
    status = outcomes.within_session_status(tmp_path, "p")[episodes[0]]
    assert status["reason"] == "single_task" and status["units"] == 1
    assert status["excluded"] == {"duplicate_task": 1, "incomplete_task": 1}


def test_continuation_stays_pending_and_is_not_paid_for_again(tmp_path) -> None:
    episodes = _store(tmp_path, "p", [("grind the kq input", "a1.dat"), ("now also do the next one", "a2.dat")])
    _seed(tmp_path, "p", episodes[0])
    judge = Judge(lambda ids: ids[:1])  # The second task continues the first.
    result = outcomes.judge_candidates(tmp_path, "p", judge=judge)
    assert result.status == "judged" and result.hypotheses == () and len(result.rejected) == 1
    assert outcomes.hypotheses(tmp_path, "p") == ()
    assert outcomes.within_session_status(tmp_path, "p")[episodes[0]]["reason"] == "not_independent"
    again = Judge()
    assert outcomes.judge_candidates(tmp_path, "p", judge=again).status == "nothing_eligible"
    assert again.payloads == []
    assert outcomes.within_session_status(tmp_path, "p")[episodes[0]]["reason"] == "judged_unchanged"


def test_success_only_pattern_of_separate_tasks(tmp_path) -> None:
    u.enable_project(tmp_path, "p", model="fake", trials=True)
    tasks = [("pack the kq input", "a1"), ("pack the zm report", "b2"), ("pack the wv archive", "c3"),
             ("pack the kq input", "a1")]  # The last one repeats the first task: never a unit.
    episodes = []
    for i, (task, item) in enumerate(tasks, 1):
        outcomes.record_episode(tmp_path, "p", session_id="s1", turn_id=f"t{i}", task=task,
                                records=_run((f"./zt pack {item}.dat {CHOICE}", 0), (f"./zt check {item}.dat", 0)),
                                turn_status="complete")
        episodes.append(outcomes._episode_id("s1", f"t{i}"))
    row = next(r for r in outcomes._episodes(outcomes._store(tmp_path, "p")) if r["episode"] == episodes[0])
    operation = next(s["operation"] for s in row["signals"] if s["kind"] == "verified_success")
    _seed(tmp_path, "p", episodes[0], kind="verified_success", operation=operation)
    judge = Judge()
    result = outcomes.judge_candidates(tmp_path, "p", judge=judge)
    item = judge.payloads[-1]["candidates"][0]
    assert item["within_one_session"] is True and (item["sessions"], item["task_units"]) == (1, 3)
    assert result.status == "judged" and len(result.hypotheses) == 1
    h = result.hypotheses[0]
    assert h.provenance["sessions"] == ["s1"] and h.measure["mode"] == "suggested"
    status = outcomes.within_session_status(tmp_path, "p")[episodes[0]]
    assert status["reason"] == "accepted" and status["excluded"] == {"duplicate_task": 1}
    journal = outcomes._read(outcomes._store(tmp_path, "p"), "judgements.jsonl")[-1]
    assert (journal["sessions"], journal["task_units"]) == (1, 3)


def test_without_a_draft_nothing_is_judged_and_sessions_keep_the_normal_path(tmp_path) -> None:
    _store(tmp_path, "p", [("grind the kq input", "a1.dat"), ("prepare the zm report", "b2.dat")])
    judge = Judge()
    assert outcomes.judge_candidates(tmp_path, "p", judge=judge).status == "nothing_eligible"
    assert judge.payloads == []
    u.enable_project(tmp_path, "q", model="fake", trials=True)
    first = _turn(tmp_path, "q", "s1", "t1", "grind the kq input", "a1.dat")
    _turn(tmp_path, "q", "s2", "t1", "prepare the zm report", "b2.dat")
    _seed(tmp_path, "q", first)
    judge = Judge()
    outcomes.judge_candidates(tmp_path, "q", judge=judge)
    assert "within_one_session" not in judge.payloads[0]["candidates"][0]
