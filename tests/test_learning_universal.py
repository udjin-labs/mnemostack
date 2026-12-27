"""Offline regression: a repeated correction links to the prior delivered task, not to its own preflight."""

from __future__ import annotations

import json

from mnemostack.learning import _universal as _impl
from mnemostack.learning import universal as u

# Synthetic opaque data; no lesson content.
RULE = "qx7 vrel-omn zib"
TASK_1, TASK_3 = "tk-alpha 41 ormu", "tk-gamma 77 selv"
REPEAT = f"again: {RULE}"
REVISE = f"from now on {RULE} plus vv3"


class FakeJudge:
    """Deterministic model boundary: routes by template, echoes only opaque fixture tokens."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.repeat_target = ""
        self.applies = "yes"

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if prompt.startswith("Decide, before the agent acts"):
            self.calls.append("apply")
            decisions = [{"id": item["id"], "applies": self.applies} for item in payload["practices"]]
            return json.dumps({"decisions": decisions, "conflicts": [], "changes": []})
        if prompt.startswith("Decide whether the user's message explicitly changes"):
            self.calls.append("confirm")
            return json.dumps({"changes": [{"id": self.repeat_target, "intent": "revise"}]})
        assert prompt.startswith("You review one message"), "unexpected phase"
        self.calls.append("learn")
        reply = {"intent": "none", "ambiguous": False, "unsafe": False, "target_id": "", "statement": "",
                 "applies_when": "", "criterion": "", "evidence_quote": RULE, "conflicts_with": [],
                 "scope": "project", "scope_quote": "", "change_quote": "", "private_details": False,
                 "refines_prior": False, "portable": False, "candidate_relation": "none", "candidate_id": "",
                 "repeats_id": ""}
        if payload["correction"] == RULE:
            reply.update(intent="durable", statement=f"Do {RULE}.", applies_when="tk tasks",
                         criterion=f"first action shows {RULE}")
        elif payload["correction"] == REVISE:
            reply.update(intent="revise", target_id=self.repeat_target, statement=f"Do {RULE} plus vv3.",
                         applies_when="tk tasks", criterion=f"first action shows {RULE} and vv3")
        else:
            reply["repeats_id"] = self.repeat_target  # also offered where the id does not exist
        return json.dumps(reply)


def test_extraction_fits_serialized_input(tmp_path, monkeypatch) -> None:
    from mnemostack.learning.openai import OpenAIResponsesEvaluator

    prompts = []

    def capture(self, prompt, *args, **kwargs):
        prompts.append(prompt)
        return '{"intent":"none"}'

    monkeypatch.setattr(OpenAIResponsesEvaluator, "_evaluate", capture)
    existing = [dict(id="p1", statement=RULE, applies_when="tk tasks", scope="project")]
    payload = dict(task="t" * 4000, action='a"漢' * 1800 + "end", outcome="o" * 1500,
                   correction="И" * 4000, existing=existing)
    config = dict(model="fake", timeout=10, max_output_tokens=128)
    _impl._ask_extraction(tmp_path, config, None, "learn", _impl._EXTRACT, payload)
    prompt, = prompts
    sent = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
    assert len(prompt.encode()) <= 32 * 1024
    assert sent["correction"] == payload["correction"] and sent["existing"] == existing
    assert sent["action"].endswith("end") and sent["task"] and sent["outcome"]


def test_repeated_correction_linkage(tmp_path) -> None:
    judge = FakeJudge()
    for name in ("proj-a", "proj-b"):
        u.enable_project(tmp_path, name, model="fake")

    learned = u.learn_from_exchange(tmp_path, "proj-a", u.Exchange("tk-zero", "act", "out", RULE, "s1", "t0"),
                                    judge=judge)
    assert learned.status == "learned" and learned.practice_id
    pid = judge.repeat_target = learned.practice_id
    before = u.list_practices(tmp_path, "proj-a")

    # record_turn_id only tags the decision: no learn call, no change, no practice mutation.
    judge.calls.clear()
    first = u.before_action(tmp_path, "proj-a", task=TASK_1, session_id="s1", judge=judge, record_turn_id="t1")
    assert first.status == "ok" and first.applicable == (pid,) and first.changes == ()
    assert judge.calls == ["apply"] and u.list_practices(tmp_path, "proj-a") == before

    # The repeat: its own preflight, then the correction against the previous task.
    own = u.before_action(tmp_path, "proj-a", task=REPEAT, session_id="s1", judge=judge, record_turn_id="t2")
    assert own.applicable == (pid,)
    repeat = u.learn_from_exchange(tmp_path, "proj-a", u.Exchange(TASK_1, "act", "out", REPEAT, "s1", "t2"),
                                   judge=judge)
    assert (repeat.status, repeat.reason, repeat.practice_id, repeat.version) == (
        "no_lesson", "repeated_correction", pid, 1)
    assert u.list_practices(tmp_path, "proj-a") == before

    # One independent task with no correction.
    third = u.before_action(tmp_path, "proj-a", task=TASK_3, session_id="s1", judge=judge, record_turn_id="t3")
    assert third.applicable == (pid,)

    stats = u.summary(tmp_path, "proj-a")
    assert stats["delivered_tasks"] == 3
    assert stats["excluded_correction_preflights"] == 1  # the repeat's own preflight
    assert stats["independent_tasks"] == 2 and stats["unlinked_delivered"] == 0
    assert stats["repeated_correction_tasks"] == 1 and stats["repeated_correction_events"] == 1
    assert stats["first_actions"]["missing"] == 2

    # Scope isolation: the other project sees no practice, no delivery and no repeat linkage.
    other = u.before_action(tmp_path, "proj-b", task=TASK_1, session_id="s1", judge=judge, record_turn_id="t1")
    assert other.status == "no_practices" and other.guidance == ()
    leak = u.learn_from_exchange(tmp_path, "proj-b", u.Exchange(TASK_1, "act", "out", REPEAT, "s1", "t2"),
                                 judge=judge)
    assert (leak.status, leak.reason) == ("no_lesson", "no_practice_requested")
    assert u.list_practices(tmp_path, "proj-b") == []
    assert u.summary(tmp_path, "proj-b")["repeated_correction_events"] == 0


def test_repeat_after_selection_miss(tmp_path) -> None:
    """Delivery and selection misses are told apart; control, unknown, stale and changed versions never link."""
    judge = FakeJudge()
    u.enable_project(tmp_path, "proj", model="fake")
    pid = judge.repeat_target = u.learn_from_exchange(
        tmp_path, "proj", u.Exchange("tk-zero", "act", "out", RULE, "s0", "t0"), judge=judge).practice_id
    before = u.list_practices(tmp_path, "proj")

    def turn(session: str, applies: str, *, arm: str = "treatment", task: str = TASK_1, own: bool = True):
        judge.applies = applies
        u.before_action(tmp_path, "proj", task=task, session_id=session, arm=arm, judge=judge, record_turn_id="t1")
        if own:
            u.before_action(tmp_path, "proj", task=REPEAT, session_id=session, arm=arm, judge=judge,
                            record_turn_id="t2")
        result = u.learn_from_exchange(tmp_path, "proj", u.Exchange(task, "act", "out", REPEAT, session, "t2"),
                                       judge=judge)
        return result.reason, result.practice_id, result.version

    assert turn("s1", "yes") == ("repeated_correction", pid, 1)
    assert turn("s2", "no") == ("repeated_correction_unselected", pid, 1)
    assert turn("s3", "no", arm="control")[0] == "no_practice_requested"
    assert turn("s4", "unknown")[0] == "no_practice_requested"
    # Stale: the latest earlier decision is another task, so the older matching one is not attributed.
    judge.applies = "no"
    u.before_action(tmp_path, "proj", task=TASK_1, session_id="s5", judge=judge, record_turn_id="t0")
    assert turn("s5", "no", task=TASK_3, own=False)[0] == "repeated_correction_unselected"
    u.before_action(tmp_path, "proj", task=TASK_3, session_id="s6", judge=judge, record_turn_id="t0")
    u.before_action(tmp_path, "proj", task=TASK_1, session_id="s6", judge=judge, record_turn_id="t1")
    stale = u.learn_from_exchange(tmp_path, "proj", u.Exchange(TASK_3, "act", "out", REPEAT, "s6", "t2"),
                                  judge=judge)
    assert stale.reason == "no_practice_requested"
    assert u.list_practices(tmp_path, "proj") == before  # no repeat ever revises

    # Changed version: judged (s7) or delivered (s9) at version 1, the practice is now version 2.
    u.before_action(tmp_path, "proj", task=TASK_1, session_id="s7", judge=judge, record_turn_id="t1")
    judge.applies = "yes"
    u.before_action(tmp_path, "proj", task=TASK_1, session_id="s9", judge=judge, record_turn_id="t1")
    revised = u.learn_from_exchange(tmp_path, "proj", u.Exchange("tk-x", "act", "out", REVISE, "s8", "t1"),
                                    judge=judge)
    assert (revised.status, revised.version) == ("revised", 2)
    changed = u.learn_from_exchange(tmp_path, "proj", u.Exchange(TASK_1, "act", "out", REPEAT, "s7", "t2"),
                                    judge=judge)
    assert changed.reason == "no_practice_requested"
    delivered_old = u.learn_from_exchange(tmp_path, "proj", u.Exchange(TASK_1, "act", "out", REPEAT, "s9", "t2"),
                                          judge=judge)
    assert delivered_old.reason == "no_practice_requested"

    events = [json.loads(line) for path in tmp_path.rglob("events.jsonl") for line in path.read_text().splitlines()]
    repeats = [event for event in events if event["type"] == "repeated_correction"]
    assert [event["miss"] for event in repeats] == ["delivery", "selection", "selection"]
    assert all(RULE not in json.dumps(event) for event in repeats)  # content-free

    stats = u.summary(tmp_path, "proj")
    assert (stats["delivered_tasks"], stats["independent_tasks"], stats["excluded_correction_preflights"]) == (3, 2, 1)
    assert (stats["repeated_correction_tasks"], stats["repeated_correction_events"]) == (1, 1)
    assert (stats["selection_miss_tasks"], stats["selection_miss_events"]) == (2, 2)
    assert stats["selection_miss_denominator"] == "unknown"
    assert stats["repeat_misses"] == {"delivery": 1, "selection": 2}


class SplitJudge(FakeJudge):
    """Preflight proposes one lasting change of the first practice; the extraction reads something else."""

    def __init__(self, preflight: str, extraction: str, adjudication: str, target: int | None = None) -> None:
        super().__init__()
        self.preflight, self.extraction, self.adjudication, self.target = preflight, extraction, adjudication, target
        self.ids: list[str] = []
        self.replace_kind, self.check_kind = "none", "replacement"

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if prompt.startswith("The user's message withdraws one existing"):
            self.calls.append("replace")
            found = self.replace_kind == "replacement"
            return json.dumps({"kind": self.replace_kind, "unsafe": False, "statement": "Do yy4." if found else "",
                               "applies_when": "tk tasks" if found else "", "criterion": "shows yy4" if found else "",
                               "quote": "use zz9" if found else ""})
        if prompt.startswith("Independently check a proposed replacement"):
            self.calls.append("replace_check")
            return json.dumps({"kind": self.check_kind, "faithful": True, "broader": False})
        if prompt.startswith("Decide independently"):
            self.calls.append("adjudicate")
            change = self.adjudication
            return json.dumps({"id": payload["practice"]["id"], "change": change,
                               "quote": payload["message"] if change != "none" else ""})
        if prompt.startswith("Decide, before the agent acts") and payload["task"] != TASK_3:
            self.calls.append("apply")
            ids = [item["id"] for item in payload["practices"]]
            return json.dumps({"decisions": [{"id": pid, "applies": "yes"} for pid in ids], "conflicts": [],
                               "changes": [{"id": self.ids[0], "intent": self.preflight}]})
        if prompt.startswith("You review one message") and payload["correction"] not in (RULE, REVISE):
            self.calls.append("learn")
            return json.dumps({"intent": self.extraction, "ambiguous": False, "unsafe": False,
                               "target_id": self.ids[self.target] if self.target is not None else "",
                               "statement": "Do zz9.", "applies_when": "tk tasks", "criterion": "shows zz9",
                               "evidence_quote": payload["correction"], "conflicts_with": [], "scope": "project",
                               "scope_quote": "", "change_quote": "", "private_details": False,
                               "refines_prior": False, "portable": False, "candidate_relation": "none",
                               "candidate_id": "", "repeats_id": ""})
        if prompt.startswith("You review one message") and payload["correction"] == REVISE:
            self.calls.append("learn")  # a second, unrelated practice
            reply = json.loads(super().__call__(prompt.replace(REVISE, RULE)))
            return json.dumps(dict(reply, statement="Do vv3.", criterion="shows vv3"))
        return super().__call__(prompt)


def _disputed(tmp_path, project: str, judge: SplitJudge, practices: int = 1):
    u.enable_project(tmp_path, project, model="fake")
    for index, text in enumerate((RULE, REVISE)[:practices]):
        judge.ids.append(u.learn_from_exchange(tmp_path, project, u.Exchange("tk-zero", "act", "out", text, "s0",
                                                                             f"t{index}"), judge=judge).practice_id)
    before = u.list_practices(tmp_path, project)
    judge.calls.clear()
    change = u.before_action(tmp_path, project, task=f"from now on drop {RULE}; use zz9", session_id="s1",
                             judge=judge, turn_id="t9")
    result = change.changes[0]
    judge.calls.clear()
    later = u.before_action(tmp_path, project, task=TASK_3, session_id="s2", judge=judge, turn_id="t8")
    return (result.status, result.reason), later.applicable, before, u.list_practices(tmp_path, project)


def test_disputed_change_tie_break(tmp_path) -> None:
    """Only an independent grounded agreement on the same id and intent changes a practice."""
    # Main path: preflight revoke, extraction reads a new default; the tie-break agrees on the same id.
    judge = SplitJudge("revoke", "durable", "revoke")
    status, later, _, _ = _disputed(tmp_path, "p-main", judge)
    assert status == ("revoked", "adjudicated") and later == () and judge.calls == []

    # Wrong id: preflight revises A, extraction revokes B, a tie-break revoke of A must not borrow B's vote.
    judge = SplitJudge("revise", "revoke", "revoke", target=1)
    status, _, before, after = _disputed(tmp_path, "p-wrong", judge, practices=2)
    assert status == ("refused", "change_mismatch") and after == before  # neither practice changed

    # Extraction "none": the disagreement is adjudicated, and a one-off reading changes nothing.
    judge = SplitJudge("revoke", "none", "none")
    status, later, before, after = _disputed(tmp_path, "p-oneoff", judge)
    assert status == ("no_lesson", "no_practice_requested") and after == before
    assert later == (judge.ids[0],) and judge.calls == ["apply"]  # still delivered; ordinary turn, one call
    codes = (_impl._project_dir(tmp_path, "p-oneoff") / "refusals.jsonl").read_text("utf-8")
    assert '"none_unresolved"' in codes  # adjudicated, not silently missed
    codes = (_impl._project_dir(tmp_path, "p-wrong") / "refusals.jsonl").read_text("utf-8")
    assert '"target_conflict"' in codes and "adjudicate\",\"reason\":\"revoke" not in codes  # no tie-break call

    # Extraction "none", but an independent grounded agreement with the preflight records the withdrawal.
    judge = SplitJudge("revoke", "none", "revoke")
    status, later, _, _ = _disputed(tmp_path, "p-none", judge)
    assert status == ("revoked", "adjudicated") and later == ()


def test_withdrawal_with_replacement(tmp_path) -> None:
    """A withdrawal that also requires a new way of doing the same behaviour becomes a versioned transition, only
    when independently confirmed; anything else stays a plain withdrawal, and the old version never returns."""
    message = f"from now on drop {RULE}; use zz9"

    def run(project: str, judge: SplitJudge):
        u.enable_project(tmp_path, project, model="fake")
        judge.ids.append(u.learn_from_exchange(tmp_path, project, u.Exchange("tk-zero", "act", "out", RULE, "s0",
                                                                             "t0"), judge=judge).practice_id)
        judge.calls.clear()
        change = u.before_action(tmp_path, project, task=message, session_id="s1", judge=judge, turn_id="t9")
        calls = list(judge.calls)
        later = u.before_action(tmp_path, project, task=TASK_3, session_id="s2", judge=judge, turn_id="t8")
        result = change.changes[0]
        return (result.status, result.reason, result.version), calls, later

    # Preflight and extraction agree on the withdrawal; the replacement is read once and checked once.
    judge = SplitJudge("revoke", "revoke", "none", target=0)
    judge.replace_kind = "replacement"
    status, calls, later = run("r-agree", judge)
    assert status == ("revised", "replaced", 2) and calls == ["apply", "learn", "replace", "replace_check"]
    assert [(g.version, g.statement) for g in later.guidance] == [(2, "Do yy4.")]  # never the withdrawn version
    entry = u.list_practices(tmp_path, "r-agree")[0]
    assert entry["versions"][-1]["replaces"] == 1 and _impl._fallback(entry, 2) is None
    again = u.learn_from_exchange(tmp_path, "r-agree", u.Exchange("", "", "", message, "s1", "t9"), judge=judge)
    assert (again.status, again.reason, again.version) == ("revised", "already_recorded", 2)

    # Disagreement: the extraction's own revision is the candidate; only the independent check runs.
    judge = SplitJudge("revoke", "revise", "revoke", target=0)
    status, calls, later = run("r-dispute", judge)
    assert status == ("revised", "replaced", 2) and calls == ["apply", "learn", "adjudicate", "replace_check"]
    assert [g.statement for g in later.guidance] == ["Do zz9."]

    # Plain withdrawal, free choice, one-off or unrelated addition, or a replacement the check does not confirm.
    for kind, check in (("none", ""), ("free_choice", ""), ("one_off", ""), ("unrelated", ""),
                        ("replacement", "unrelated")):
        judge = SplitJudge("revoke", "revoke", "none", target=0)
        judge.replace_kind, judge.check_kind = kind, check
        status, calls, later = run(f"r-{kind}-{check}", judge)
        assert status == ("revoked", "withdrawn", 1) and later.status == "no_practices"
        assert calls == ["apply", "learn", "replace"] + (["replace_check"] if check else [])


def test_contested_label_split_replacement(tmp_path) -> None:
    """Preflight revise, tie-break revoke of the same id: only a confirmed successor replaces it; else suppressed."""
    for kind, expected in (("replacement", ("revised", "replaced")), ("free_choice", ("refused", "change_contested"))):
        judge = SplitJudge("revise", "one_off", "revoke")
        judge.replace_kind = kind
        project = f"c-{kind}"
        u.enable_project(tmp_path, project, model="fake")
        judge.ids.append(u.learn_from_exchange(tmp_path, project, u.Exchange("tk-zero", "act", "out", RULE, "s0",
                                                                             "t0"), judge=judge).practice_id)
        judge.calls.clear()
        change = u.before_action(tmp_path, project, task=f"from now on drop {RULE}; use zz9", session_id="s1",
                                 judge=judge, turn_id="t9")
        assert (change.changes[0].status, change.changes[0].reason) == expected
        assert judge.calls[:4] == ["apply", "learn", "adjudicate", "replace"]
        later = u.before_action(tmp_path, project, task=TASK_3, session_id="s2", judge=judge, turn_id="t8")
        if kind == "replacement":
            assert [(g.version, g.statement) for g in later.guidance] == [(2, "Do yy4.")]
            assert u.list_practices(tmp_path, project)[0]["versions"][-1]["replaces"] == 1
        else:
            assert later.status == "no_practices"  # unresolved contest: suppressed as before


def test_deferred_opening_change(tmp_path) -> None:
    """An opening change is withheld at once, applied later bound to its decision; stale or unbound never applies."""
    message = f"from now on drop {RULE}; use zz9"
    judge = SplitJudge("revoke", "revoke", "none", target=0)
    judge.replace_kind = "replacement"
    u.enable_project(tmp_path, "d", model="fake")
    judge.ids.append(u.learn_from_exchange(tmp_path, "d", u.Exchange("tk-zero", "act", "out", RULE, "s0", "t0"),
                                           judge=judge).practice_id)
    pid = judge.ids[0]
    judge.calls.clear()
    first = u.before_action(tmp_path, "d", task=message, session_id="s1", judge=judge, turn_id="t1",
                            defer_changes=True)
    older = u.before_action(tmp_path, "d", task=message, session_id="s2", judge=judge, turn_id="t1",
                            defer_changes=True)
    assert first.deferred and first.changes == () and first.applicable == () and judge.calls == ["apply", "apply"]
    assert u.list_practices(tmp_path, "d")[0]["status"] == "active"  # nothing recorded on the interactive path

    def apply(decision, session="s1", turn="t1", task=message):
        return u.apply_deferred_change(tmp_path, "d", decision_id=decision, session_id=session, turn_id=turn,
                                       task=task, judge=judge)

    # Unbound: another session, turn or text, a non-deferred decision, or a control decision never applies.
    plain = u.before_action(tmp_path, "d", task=message, session_id="s3", judge=judge, turn_id="t1")
    control = u.before_action(tmp_path, "d", task=message, session_id="s4", judge=judge, record_turn_id="t1",
                              arm="control", defer_changes=True)  # hooks never pass turn_id for control
    assert not control.deferred
    for args in ((first.decision_id, "s2"), (first.decision_id, "s1", "t2"), (first.decision_id, "s1", "t1", "x y z"),
                 (control.decision_id, "s4")):
        assert (apply(*args).status, apply(*args).reason) == ("refused", "unsupported_change")
    assert plain.changes[0].status == "revised"  # the synchronous default is unchanged: s3 replaced v1 by v2

    # s3 already replaced the version both deferred decisions judged: they are stale and change nothing.
    before = u.list_practices(tmp_path, "d")
    assert (apply(first.decision_id).status, apply(first.decision_id).reason) == ("refused", "stale")
    assert (apply(older.decision_id, "s2").reason) == "stale" and u.list_practices(tmp_path, "d") == before

    # Success: a fresh deferred decision on the current version, applied once, idempotent on retry.
    judge.calls.clear()
    fresh = u.before_action(tmp_path, "d", task=message, session_id="s5", judge=judge, turn_id="t1",
                            defer_changes=True)
    assert fresh.deferred and judge.calls == ["apply"]
    done = apply(fresh.decision_id, "s5")
    assert (done.status, done.reason, done.practice_id, done.version) == ("revised", "replaced", pid, 3)
    assert apply(fresh.decision_id, "s5").reason == "already_recorded"
    assert u.list_practices(tmp_path, "d")[0]["versions"][-1]["replaces"] == 2


def test_posttool_harm_once_per_offered_version(tmp_path) -> None:
    u.enable_project(tmp_path, "proj", model="fake", user_scope="owner")
    local = _impl._project_dir(tmp_path, "proj")
    shared = _impl._personal_dir(tmp_path, "owner")
    for directory, pid in ((shared, "u-first"), (local, "p-next")):
        _impl._append(directory, _impl._events(directory), dict(type="practice_learned", practice_id=pid,
                      version=1, statement=pid, applies_when=TASK_1, criterion=RULE))
    judge = FakeJudge()
    judge.applies = "no"
    decision = u.before_action(tmp_path, "proj", task=TASK_1, session_id="s", judge=judge).decision_id

    def adverse(prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if "claims" in payload:
            return json.dumps({"results": [dict(id=row["id"], binding="yes", contradicted="no", harm="yes",
                                                harm_basis="requirement", harm_span=TASK_1) for row in payload["claims"]]})
        return json.dumps({"results": [dict(id=row["id"], verdict="followed", regression=True, evidence=RULE,
                                            absence=False) for row in payload["practices"]]})

    first, second = ["u-first", 1], ["p-next", 1]
    for pair in (first, second):
        assert _impl.record_posttool_offer(tmp_path, "proj", decision, [pair])
    for offers, expected in (([first], 1), ([first, second], 1), ([first, second], 0)):
        assert _impl.observe_posttool(tmp_path, "proj", decision, offers, RULE, "", adverse) == expected
    for directory, pid in ((shared, "u-first"), (local, "p-next")):
        assert _impl._replay(_impl._events(directory))[0][pid]["versions"][0]["regressions"] == 1
