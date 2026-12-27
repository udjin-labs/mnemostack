"""Offline tests for standing instructions with no preceding exchange."""
import json

from mnemostack.learning import universal as u

_PROMPTS = []


def _opening(root, responses, session="start", scope="project", quote=None, project="origin"):
    span = "Across all my projects" if scope == "personal" else "For all future changes here"
    quote = quote or f"{span}, group output by region."
    task = f"Generate the `Q72` extract using https://example.org. {quote}"
    replies = iter(responses)

    def judge(prompt):
        _PROMPTS.append(prompt)
        result = next(replies)
        if result == "extract":
            result = dict(intent="durable", scope=scope, statement="Group output by region.",
                          applies_when="Producing output.", criterion="Output is grouped by region.",
                          evidence_quote=quote, scope_quote=span)
        if result == "confirm":
            result = dict(direct=True, lasting=True, faithful=True, safe=True, distinct=True, scope=scope)
        return json.dumps(result)

    result = u.learn_from_opening(root, project, task=task, session_id=session, turn_id="t", judge=judge)
    assert not list(replies)
    return result


def test_opening_local_replay_and_withdrawal(tmp_path):
    u.enable_project(tmp_path, "origin", model="fake", user_scope="owner", infer_personal=True)
    result = _opening(tmp_path, ["extract", "confirm", _LOCAL])
    assert result.status == "learned"
    assert "Q72" not in "".join(f.read_text() for f in tmp_path.rglob("events.jsonl"))
    assert u.revoke_practice(tmp_path, "origin", practice_id=result.practice_id, scope="project", version=1)
    assert _opening(tmp_path, []).reason == "already_recorded"
    assert _opening(tmp_path, ["extract"], session="again").reason == "already_known"
    assert not [p for p in u.list_practices(tmp_path, "origin") if p["status"] == "active"]


def test_personal_opening_requires_confirmation(tmp_path):
    for project in ("origin", "other"):
        u.enable_project(tmp_path, project, model="fake", user_scope="owner")
    approved = dict(all_projects=True, personal_preference=True)
    assert _opening(tmp_path, ["extract", "confirm", approved], scope="personal").reason == "personal"
    practice, = u.list_practices(tmp_path, "other")
    assert practice["scope"] == "personal" and "Q72" not in str(practice)


def test_no_opening_inference(tmp_path):
    u.enable_project(tmp_path, "origin", model="fake")
    assert _opening(tmp_path, [{"intent": "none"}]).status == "no_lesson"
    assert _opening(tmp_path, []).reason == "already_checked"
    assert _opening(tmp_path, ["extract"], "quoted", quote='"For all future changes here, group output."').status == "refused"
    assert _opening(tmp_path, ["extract", {"distinct": False}], "ambiguous").status == "refused"
    assert not u.list_practices(tmp_path, "origin")


_LOCAL = dict(portable=False, unsafe=False, private_details=False, statement="", applies_when="", criterion="",
              quote="", rationale="", rationale_quote="", candidate_relation="none", candidate_id="")
_PORTABLE = dict(_LOCAL, portable=True, statement="Group output by region.", applies_when="Producing output.",
                 criterion="Output is grouped by region.", quote="group output by region")
_NO_MATCH = dict(relation="none", candidate_id="", principle={})


def _shared(root):
    return [json.loads(line) for f in root.rglob("events.jsonl") if f.parent.parent.name == "personal"
            for line in f.read_text().splitlines() if json.loads(line)["type"] != "member"]


def test_opening_preference_corroborated_across_projects(tmp_path):
    for project in ("origin", "other"):
        u.enable_project(tmp_path, project, model="fake", user_scope="owner", infer_personal=True)
    first = _opening(tmp_path, ["extract", "confirm", _PORTABLE])
    reading = _PROMPTS[-1]  # the opening reading sees the verified quote only, never asks for a reason
    assert '"instruction"' in reading and '"correction"' not in reading and "Q72" not in reading
    assert "A reason is not required" in reading
    assert first.status == "learned" and [e["type"] for e in _shared(tmp_path)] == ["candidate"]
    again = _opening(tmp_path, ["extract"], session="later",
                     quote="For all future changes here, always group output by region.")
    assert again.reason == "already_known" and [e["type"] for e in _shared(tmp_path)] == ["candidate"]  # one source
    assert _opening(tmp_path, ["extract", "confirm", _PORTABLE, _NO_MATCH], project="other").status == "learned"
    learned = [e for e in _shared(tmp_path) if e["type"] == "practice_learned"]
    assert len(learned) == 1 and learned[0]["inferred"] is True and len(learned[0]["sources"]) == 2
    assert "Q72" not in json.dumps(_shared(tmp_path))
    assert any(p["scope"] == "personal" for p in u.list_practices(tmp_path, "other"))
    assert u.revoke_practice(tmp_path, "other", practice_id=_opening_id(tmp_path, "other"), scope="project",
                             version=1)
    assert [e["type"] for e in _shared(tmp_path)][-1] == "candidate_withdrawn"


def _opening_id(root, project):
    return next(p["id"] for p in u.list_practices(root, project) if p["scope"] == "project")


def test_opening_project_only_or_off_infers_nothing(tmp_path):
    u.enable_project(tmp_path, "origin", model="fake", user_scope="owner", infer_personal=True)
    u.enable_project(tmp_path, "other", model="fake", user_scope="owner")
    assert _opening(tmp_path, ["extract", "confirm", _LOCAL]).status == "learned"  # a project convention
    assert _opening(tmp_path, ["extract", "confirm"], project="other").status == "learned"  # off: no extra call
    assert not _shared(tmp_path)


def _check_codes(root):
    return [json.loads(line)["reason"] for f in root.rglob("refusals.jsonl")
            for line in f.read_text().splitlines() if json.loads(line)["phase"] == "opening_check"]


def test_opening_check_scope_and_diagnostic_codes(tmp_path):
    u.enable_project(tmp_path, "origin", model="fake", user_scope="owner")
    confirm = dict(direct=True, lasting=True, faithful=True, safe=True, distinct=True)
    for session, reply in (("shape", dict(confirm, scope="project", note="Q72")),
                           ("unclear", dict(confirm, scope="unclear")),
                           ("mismatch", dict(confirm, scope="personal")),
                           ("loose", dict(confirm, faithful=False, lasting="Q72", scope="project")),
                           ("weak", dict(confirm, faithful=False, safe=False, scope="Q72"))):
        assert _opening(tmp_path, ["extract", reply], session).reason == "opening_unconfirmed"
    assert _check_codes(tmp_path) == ["malformed", "scope_unclear", "scope_mismatch", "malformed",
                                      "malformed"]
    assert "Q72" not in "".join(f.read_text() for f in tmp_path.rglob("refusals.jsonl"))
    assert _opening(tmp_path, ["extract", dict(confirm, faithful=False, safe=False, scope="project")],
                    "failed").reason == "opening_unconfirmed"
    assert _check_codes(tmp_path)[-1] == "not_faithful+safe"
    # A clear standing preference without all-project permission is kept locally once both agree on project.
    assert _opening(tmp_path, ["extract", "confirm"], "local").status == "learned"
    assert not u.list_practices(tmp_path, "origin")[0]["scope"] == "personal"
    assert "all of their projects" in _PROMPTS[-1] and "is \"project\"" in _PROMPTS[-1]


def _linked_match(root, joint):
    for project in ("origin", "other"):
        u.enable_project(root, project, model="fake", user_scope="owner", infer_personal=True)
    assert _opening(root, ["extract", "confirm", _PORTABLE]).status == "learned"
    cid = _shared(root)[0]["candidate_id"]
    stricter = dict(_PORTABLE, candidate_relation="same", candidate_id=cid,
                    statement="Group output by region and sort each group.",
                    criterion="Output is grouped by region and each group is sorted.")
    joint = dict(joint, candidate_id=cid) if joint["relation"] == "same" else joint
    result = _opening(root, ["extract", "confirm", stricter, joint], project="other")
    assert result.status == "learned" and cid in _PROMPTS[-1]  # the joint check saw the linked candidate
    return cid


def test_direct_match_promotes_only_the_common_principle(tmp_path):
    common = dict(statement="Group output by region.", applies_when="Producing output.",
                  criterion="Output is grouped by region.", quote="group output by region")
    _linked_match(tmp_path, dict(relation="same", candidate_id="", principle=common))
    learned = [e for e in _shared(tmp_path) if e["type"] == "practice_learned"]
    assert len(learned) == 1 and learned[0]["statement"] == "Group output by region."
    assert "sort" not in json.dumps(_shared(tmp_path))  # one side's extra obligation stays local


def test_unverified_direct_match_adds_no_support(tmp_path):
    _linked_match(tmp_path, dict(relation="unclear", candidate_id="", principle={}))
    assert [e["type"] for e in _shared(tmp_path)] == ["candidate"]
    assert all(p["scope"] == "project" for p in u.list_practices(tmp_path, "other"))  # local practice kept
