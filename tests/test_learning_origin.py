"""Offline: delivered personal guidance states its true origin (declared, inferred, indistinguishable)."""

from __future__ import annotations

import json

from mnemostack.learning import _universal as _impl
from mnemostack.learning import universal as u

# Synthetic opaque data; no lesson content.
SET, INFERRED, OLD, GONE = "Do ka1.", "Do kb2.", "Do kc3.", "Do kd4."


def _apply(prompt: str) -> str:
    assert prompt.startswith("Decide, before the agent acts"), "unexpected phase"
    payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
    return json.dumps({"decisions": [{"id": item["id"], "applies": "yes"} for item in payload["practices"]],
                       "conflicts": [], "changes": []})


def _seed(tmp_path) -> None:
    u.enable_project(tmp_path, "proj-a", model="fake", user_scope="me", infer_personal=True)
    u.enable_project(tmp_path, "proj-b", model="fake", user_scope="me")  # bound, not opted in to inference
    u.enable_project(tmp_path, "proj-c", model="fake")  # not bound
    u.enable_project(tmp_path, "proj-d", model="fake", user_scope="me", infer_personal=True)  # second support
    shared = _impl._personal_dir(tmp_path, "me")
    s1, s2 = (_impl._source(shared, _impl._project_dir(tmp_path, name)) for name in ("proj-a", "proj-d"))
    events = _impl._events(shared)
    body = dict(applies_when="kz tasks", criterion="shown")
    _impl._append(shared, events,
                  dict(type="practice_learned", practice_id="u-set", version=1, origin="x", opening_offset=False,
                       statement=SET, **body),
                  dict(type="candidate", candidate_id="c-1", source=s1, statement=INFERRED, **body),
                  dict(type="candidate_support", candidate_id="c-1", source=s2, statement=INFERRED, **body),
                  dict(type="practice_learned", practice_id="u-inf", version=1, candidate="c-1", inferred=True,
                       sources=sorted([s1, s2]), statement=INFERRED, **body),
                  dict(type="practice_learned", practice_id="u-old", version=1, statement=OLD, **body),
                  dict(type="practice_learned", practice_id="u-gone", version=1, origin="x", opening_offset=False,
                       statement=GONE, **body),
                  dict(type="practice_revoked", practice_id="u-gone", origin="x"))


def _text(tmp_path, project: str) -> str:
    result = u.before_action(tmp_path, project, task="kz task", session_id="s1", judge=_apply,
                             record_turn_id="t1")
    return result.render()


def test_origin_rendering(tmp_path) -> None:
    _seed(tmp_path)
    text = _text(tmp_path, "proj-a")
    declared, neutral, inferred = (text.index(head) for _, head in _impl._SHARED_HEADS)
    assert declared < text.index(SET) < neutral < text.index(OLD) < inferred < text.index(INFERRED)
    assert GONE not in text  # withdrawn
    assert text.count("for all of their projects") == 1  # only the explicitly declared group claims it
    assert "defeasible" in text and "s1" not in text and "source" not in text  # no source metadata

    other = _text(tmp_path, "proj-b")  # no inference opt-in: inferred preference withheld, its head absent
    assert SET in other and OLD in other and INFERRED not in other and "defeasible" not in other
    assert _text(tmp_path, "proj-c") == ""  # unbound project: nothing personal


def test_conditional_and_revision_origin() -> None:
    def item(origin: str) -> u.Guidance:
        return u.Guidance("u-x", 1, "Do kx.", "kx", "c", "personal", conditional=True, origin=origin)
    assert "the user set for all of this user's projects" in _impl.render((item("declared"),))
    assert "inferred" in _impl.render((item("inferred"),)) and "set for" not in _impl.render((item("inferred"),))
    assert "set for" not in _impl.render((item(""),))
    events = [dict(type="practice_learned", practice_id="u-i", version=1, candidate="c", inferred=True),
              dict(type="practice_revised", practice_id="u-i", version=2, origin="x"),
              dict(type="practice_learned", practice_id="u-d", version=1, origin="x"),
              dict(type="practice_revised", practice_id="u-d", version=2, origin="x"),
              dict(type="practice_learned", practice_id="u-r", version=1, candidate="c", inferred=True),
              dict(type="practice_revised", practice_id="u-r", version=2, origin="x"),
              dict(type="practice_restored", practice_id="u-r", version=3, restored_from=1)]
    assert _impl._personal_origins(events) == {"u-i": "", "u-d": "declared", "u-r": "inferred"}


FREE = dict(successor="free", statement="", applies_when="", criterion="", successor_quote="")


def test_disputed_personal_withdrawal(tmp_path) -> None:
    """A second independent reading must identify the same practice and the user's global withdrawal."""
    _seed(tmp_path)
    message = "Retire ka1 permanently across all projects."
    confirmation = dict(kind="withdraw_all_projects", unconditional=True, id="u-set", identity_quote="ka1",
                        withdrawal_quote="Retire ka1 permanently", scope_quote="across all projects", **FREE)
    calls = []

    def judge(prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if "task" in payload and "practices" in payload:
            return json.dumps(dict(decisions=[dict(id=p["id"], applies="no") for p in payload["practices"]],
                                   conflicts=[], changes=[dict(id="u-set", intent="revoke")]))
        if "correction" in payload:
            return json.dumps(dict(intent="one_off", evidence_quote="Retire ka1"))
        calls.append(payload["message"])
        return json.dumps(reply)

    for turn, reply in enumerate(({"kind": "none"}, dict(confirmation, id="u-old"),
                                  dict(confirmation, unconditional=False),
                                  dict(confirmation, scope_quote="all workspaces"), confirmation)):
        args = dict(session_id=f"s{turn}", turn_id="t1", task=message, judge=judge)
        before = u.before_action(tmp_path, "proj-a", **args, defer_changes=True)
        assert before.deferred
        outcome = u.apply_deferred_change(tmp_path, "proj-a", decision_id=before.decision_id, **args)
        if reply != confirmation:
            assert outcome.status == "refused" and SET in _text(tmp_path, "proj-b")
        else:
            assert (outcome.status, outcome.version) == ("revoked", 1)
            assert SET not in _text(tmp_path, "proj-b") and OLD in _text(tmp_path, "proj-b")
            again = u.apply_deferred_change(tmp_path, "proj-a", decision_id=before.decision_id, **args)
            assert again.reason == "already_recorded"
    assert calls == [message] * 5


def test_disputed_personal_withdrawal_successor_scope(tmp_path) -> None:
    """A successor becomes a personal version only with all-projects scope that is its own or genuinely shared."""
    message = "Retire ka1 permanently across all projects; from now on write ke5 in every project instead."
    stated = dict(FREE, successor="replacement", statement="Write ke5.", applies_when="kz tasks", criterion="ke5",
                  successor_quote="write ke5 in every project instead")
    reading = dict(kind="replacement", unsafe=False, statement="Write ke5.", applies_when="kz tasks", criterion="ke5",
                   quote="write ke5")
    ok = dict(kind="replacement", faithful=True, broader=False, scope="all_projects", scope_basis="own",
              scope_quote="in every project")
    local = dict(ok, scope="local", scope_basis="", scope_quote="")
    cases = (  # withdrawal successor, check reply, expected judge calls, outcome
        (stated, ok, ["withdraw", "check"], ("revised", 2)),
        (stated, dict(ok, scope_basis="shared", scope_quote=message[:-1]), ["withdraw", "check"], ("revised", 2)),
        (stated, local, ["withdraw", "check"],
         ("revoked", 1, "check_scope_local")),  # no later vote
        (dict(stated, successor_quote="not in message"), local,
         ["withdraw", "replace", "check"], ("revoked", 1, "check_scope_local")),
        (stated, dict(ok, scope_quote="all workspaces"), ["withdraw", "check"],
         ("revoked", 1, "check_scope_ungrounded")),
        (stated, dict(ok, scope_quote="across all projects"), ["withdraw", "check"],
         ("revoked", 1, "check_scope_withdrawal_only")),
        (stated, dict(ok, scope_basis="shared", scope_quote="across all projects"), ["withdraw", "check"],
         ("revoked", 1, "check_scope_unshared")),
        (stated, dict(ok, broader=True), ["withdraw", "check"], ("revoked", 1, "check_broader")),
        (dict(FREE, successor="other_scope"), None, ["withdraw"], ("revoked", 1, "other_scope")),
        (dict(FREE, successor="unsafe"), None, ["withdraw"], None),
        (stated, dict(local, kind="unsafe"), ["withdraw", "check"], None),
        (stated, dict(local, kind="free_choice"), ["withdraw", "check"], ("revoked", 1)),  # no new duty
    )
    for turn, (successor, check, expected, result) in enumerate(cases):
        root = tmp_path / str(turn)
        _seed(root)
        calls = []

        def judge(prompt: str, *, calls=calls, check=check, successor=successor) -> str:
            payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
            if "task" in payload and "practices" in payload:
                return json.dumps(dict(decisions=[dict(id=p["id"], applies="no") for p in payload["practices"]],
                                       conflicts=[], changes=[dict(id="u-set", intent="revoke")]))
            if "correction" in payload:
                return json.dumps(dict(intent="one_off", evidence_quote="Retire ka1"))
            name = "check" if "proposed" in payload else "replace" if "withdrawn" in payload else "withdraw"
            calls.append(name)
            return json.dumps(check if name == "check" else reading if name == "replace" else dict(
                kind="withdraw_all_projects", unconditional=True, id="u-set", identity_quote="ka1",
                withdrawal_quote="Retire ka1 permanently", scope_quote="across all projects", **successor))

        args = dict(session_id="s1", turn_id="t1", task=message, judge=judge)
        before = u.before_action(root, "proj-a", **args, defer_changes=True)
        outcome = u.apply_deferred_change(root, "proj-a", decision_id=before.decision_id, **args)
        assert calls == expected
        if result is None:
            assert outcome.status == "refused" and SET in _text(root, "proj-b")
        else:
            assert (outcome.status, outcome.version) == result[:2]
            if len(result) == 3:
                assert outcome.reason == "personal_successor_pending"
                directory = _impl._project_dir(root, "proj-a")
                row = next(e for e in _impl._events(directory) if e["type"] == "personal_evidence")
                assert row["successor_pending"] == result[2]
                assert row["change"] == "practice_revoked" and row["correction"] == message
                assert row["scope_quote"] == "across all projects" and row["identity_quote"] == "ka1"
                diagnostics = [json.loads(line) for line in (directory / "refusals.jsonl").read_text().splitlines()]
                assert any(d["phase"] == "successor_pending" and d["reason"] == row["successor_pending"]
                           for d in diagnostics)
                shared = _impl._events(_impl._personal_dir(root, "me"))[-1]
                assert shared["type"] == "practice_revoked" and "successor_pending" not in shared
                assert "correction" not in shared and "scope_quote" not in shared
            text = _text(root, "proj-b")
            assert SET not in text and ("Write ke5." in text) == (result[0] == "revised") and OLD in text


def test_conditional_personal_withdrawal_is_held(tmp_path) -> None:
    _seed(tmp_path)
    message = "Retire ka1 across all projects only if ke5 becomes available."

    def judge(prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if "task" in payload and "practices" in payload:
            return json.dumps(dict(decisions=[dict(id=p["id"], applies="no") for p in payload["practices"]],
                                   conflicts=[], changes=[dict(id="u-set", intent="revoke")]))
        if "correction" in payload:
            return json.dumps(dict(intent="one_off", evidence_quote="Retire ka1"))
        return json.dumps(dict(kind="none", reason="conditional"))

    args = dict(session_id="s1", turn_id="t1", task=message, judge=judge)
    before = u.before_action(tmp_path, "proj-a", **args, defer_changes=True)
    result = u.apply_deferred_change(tmp_path, "proj-a", decision_id=before.decision_id, **args)
    assert result.status == "refused" and SET in _text(tmp_path, "proj-b")
    assert any(e["type"] == "change_unconfirmed" and e["practice_ids"] == ["u-set"]
               for e in _impl._events(_impl._project_dir(tmp_path, "proj-a")))
