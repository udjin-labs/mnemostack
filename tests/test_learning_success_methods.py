"""Offline regression: several methods behind one check, no duplicates from repeats or paraphrase."""

from __future__ import annotations

import json
import time

import pytest

from mnemostack.learning import universal as u
from mnemostack.learning import universal_outcomes as o
from mnemostack.learning import universal_success as success
from mnemostack.learning import universal_verification as verification

# Synthetic opaque data; no lesson content. A method names a marker; an edit shows the marker or not.
MARKERS = {"alpha": "ka1", "beta": "kb2", "gamma": "kc3"}


def _session(root, session: str, marker: str, inspected=()) -> None:
    records = [o.ActionRecord("edit", "zq.py", "completed", paths=("zq.py",)),
               o.ActionRecord("command", "python3 zq.py", "completed", 0)]
    reads = [dict(prefix="command: ", text=f"inspect {p}", status="completed", exit=0,
                  parse=["read"], project_read=True) for p in inspected]
    records[:0] = o.records_from_bridge_steps(reads)
    o.record_episode(root, "p", session_id=session, turn_id="t", task=f"change {session}", records=records,
                     turn_status="complete")
    expression = marker if "(" in marker else f"{marker}({session[-1]})"
    steps = [dict(edit=True, failed=False, text="zq.py (update)",
                  detail=["| patch excerpt zq.py:", "| @@ -1,1 +1,2 @@", f"| +    {expression}"]),
             dict(edit=False, failed=False, text="python3 zq.py")]
    if inspected:
        steps[0]["detail"].append("| +bind prism::ka1")
    assert success.record_evidence(root, "p", session_id=session, turn_id="t", steps=reads + steps)
    time.sleep(0.01)


class Judge:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.next = "alpha"
        self.readings = 0

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if prompt.startswith("You review edits"):
            self.calls.append("extract")
            self.readings += 1
            ids = [s["episode"] for s in payload["sessions"]]
            name = self.next
            return json.dumps({"results": [dict(
                candidate=payload["candidate"], accept=True, generic=False, reason="r",
                method=f"Use the {name} marker in the change (reading {self.readings}).", invariant=f"The {name} marker is present.",
                incidental=[], applies_when="Changing the module.", discriminating=f"The {name} marker.",
                criterion=f"The edit adds the {name} marker.", scope="The module.", limitations=["Few sessions."],
                evidence=ids, autonomous=ids)]})
        self.calls.append("check")
        methods = payload.get("methods") or [dict(method_id=None, method=payload["method"])]
        results = []
        for m in methods:
            name = next(n for n in MARKERS if n in m["method"])
            for i in payload["items"]:
                # Cite the numbered added line that shows the marker; an edit without it cites nothing.
                lines = [int(x.split(":", 1)[0]) for e in i["edits"] for x in e["patch"]
                         if MARKERS[name] in x and x.split(": ", 1)[1].startswith("| +")]
                results.append(dict(item=i["item"], relevant=True, specifics_differ=False, prescribed=False,
                                    applies=bool(lines), required=[dict(part=f"{name} marker added", lines=lines)],
                                    **({"method": m["method_id"]} if m["method_id"] else {})))
        pairs = [dict(methods=[m["method_id"] for m in methods], same=False)] if len(methods) > 1 else []
        return json.dumps({"results": results, "pairs": pairs})


def _drain(root, judge) -> int:
    calls = 0
    while success.check_methods(root, "p", judge=judge)[0]:
        calls += 1
        assert calls < 20
    return calls


def _methods(root) -> list[str]:
    return [h.statement for h in o.hypotheses(root, "p") if h.measure.get("mode") == "method"]


def _file_check(root, session, file, *, command="runner -q {}", failed=False, turn="t"):
    records = [o.ActionRecord("edit", file, "completed", paths=(file,)),
               o.ActionRecord("command", command.format(file), "failed" if failed else "completed",
                              int(failed), failed=failed)]
    o.record_episode(root, "p", session_id=session, turn_id=turn, task=f"change {session}", records=records,
                     turn_status="complete")
    steps = [dict(edit=True, text=file, detail=[f"| patch excerpt {file}:", "| @@ -1,1 +1,2 @@", "| +    ka1(x)"]),
             dict(edit=False, text=records[-1].text)]
    assert success.record_evidence(root, "p", session_id=session, turn_id=turn, steps=steps)
    return records


def test_method_check_across_edited_paths(tmp_path):
    judge = Judge()
    _file_check(tmp_path, "a", "one.ext")
    _file_check(tmp_path, "a", "also.ext", turn="second")
    _file_check(tmp_path, "b", "lib/two.ext")
    _file_check(tmp_path, "x", "three.ext", command="runner -v {}")
    _file_check(tmp_path, "y", "four.ext", command="runner verify {}")
    _file_check(tmp_path, "z", "five.ext", command="runner -q other.ext {}")
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "nothing_eligible"
    _file_check(tmp_path, "c", "six.ext")
    directory = o._store(tmp_path, "p")
    raw = (directory / "episodes.jsonl").read_bytes()
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "judged"
    assert (directory / "episodes.jsonl").read_bytes() == raw
    h, = o.hypotheses(tmp_path, "p")
    assert set(h.provenance["sessions"]) == {"a", "b", "c"} and h.provenance["held_out_session"] == "c"
    assert not _drain(tmp_path, judge)
    later = _file_check(tmp_path, "d", "next.ext")
    assert o.measure(h, later) == "followed"
    assert _drain(tmp_path, judge) == 1
    assert success.method_evidence(tmp_path, "p", h) == ({"d": o._episode_id("d", "t")}, [])
    assert verification._labelled(h, o._episodes(directory)[-1])[1][1] == "verified_check"
    _file_check(tmp_path, "e", "failed.ext", failed=True)
    assert _drain(tmp_path, judge) == 1
    run = verification.verify_after_recording(tmp_path, "p", session_id="e", turn_id="t")
    assert run.results[0].status == "contrary_evidence" and run.calls == 0
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "nothing_eligible"


@pytest.mark.parametrize("later,position,expected", [
    ("ka1", 1, "ka1"), ("ka1_alt", 1, ""), ("# ka1", 1, ""), ('"ka1(x)"', 1, ""),
    ("curve = braid(samples, ka1)", 3, "ka1"), ("curve = braid(samples, ka1)", 2, ""),
    ("curve = braid(samples, ka1)", 4, ""), ("ka1", True, ""),
    ("ka1 = braid(ka1)", 2, ""), ("shape ka1(samples) {", 1, ""),
])
def test_prior_symbol_at_admission(tmp_path, later, position, expected):
    base = Judge()

    def judge(prompt):
        if prompt.startswith("Decide, before the agent acts"):
            assert "ka1" not in prompt
            payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
            return json.dumps(dict(decisions=[dict(id=p["id"], applies="yes") for p in payload["practices"]],
                                   conflicts=[], changes=[]))
        result = json.loads(base(prompt))
        if base.calls[-1] == "check":
            for item in result["results"]:
                item.update(method_source="open", project_symbol=position if len(base.calls) > 2 else 2)
        return json.dumps(result)

    u.enable_project(tmp_path, "p", model="fake", trials=True)
    _session(tmp_path, "s1", "ka1", ["prism.ext"])
    _session(tmp_path, "s2", "fit(ka1, knot)", ["prism.ext"])
    _session(tmp_path, "s3", "arc = weave(ka1, points)", ["prism.ext"])
    hypothesis, = success.judge_methods(tmp_path, "p", judge=judge).hypotheses
    _session(tmp_path, "s4", later, ["prism.ext"])
    assert _drain(tmp_path, judge) == 1
    store = o._store(tmp_path, "p")
    o._append(store, "verifications.jsonl", dict(hypothesis_id=hypothesis.hypothesis_id, status="eligible_for_trial",
              supporting_episodes=[o._episode_id("s4", "t")], supporting_sessions=["s4"], contrary_episodes=[],
              reason="verified", evidence_digest="test"))
    u.reconcile_trials(tmp_path, "p")
    result = u.before_action(tmp_path, "p", task="Change the module.", session_id="s5", judge=judge)
    trial, = result.guidance
    assert trial.prior_symbol == expected and ("ka1" in result.render()) == bool(expected)
    assert ("prism.ext" in result.render()) == bool(expected)
    assert "ka1" not in json.dumps(u.list_practices(tmp_path, "p"))


def test_unproven_file_omitted(tmp_path):
    _session(tmp_path, "s", "ka1", ["prism.ext", "prism.alt", "../prism.ext", "other.ext"])
    store = o._store(tmp_path, "p")
    row, = o._read(store, "success_evidence.jsonl")
    episode, = o._read(store, "episodes.jsonl")
    assert row.pop("prior_reads") == [0, 1, 2, 3]
    for indices in ([], [0, 1], [2], [3], [4]):
        assert not success._linked_file(dict(row, prior_reads=indices), episode, "ka1")
    assert not success._linked_file(row, episode, "ka1")


def test_exact_method_history_keeps_its_identity(tmp_path):
    for session in "abc":
        _file_check(tmp_path, session, "same.ext")
    directory = o._store(tmp_path, "p")
    exact, = o._group(o._episodes(directory), 3)  # Previously judged under the historical key.
    o._append(directory, success._JUDGED, dict(candidate=exact.candidate_id, evidence_digest=exact.evidence_digest,
                                               result="duplicate_of_known"))
    _file_check(tmp_path, "d", "different.ext")
    judge = Judge()
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "nothing_eligible"
    assert not judge.calls and exact in o.candidates(tmp_path, "p", min_sessions=3)


def test_edited_operand_requires_an_exact_verified_path():
    def identity(file, command):
        records = [o.ActionRecord("edit", file, "completed", paths=(file,)),
                   o.ActionRecord("command", command, "completed", 0)]
        return o._check_identity(records, (0, 1), "original")

    key = identity("a.ext", "run test -q ./a.ext")
    assert key != "original" and key == identity("dir/b.ext", "run test -q dir/b.ext")
    for command in ("run test -q x/a.ext", "run test -q A.ext", "run test -q a.ext.bak",
                    "run test -q a.ext a.ext", "run test -q a.ext && other"):
        assert identity("a.ext", command) == "original"
    for command in ("run lint -q a.ext", "run test -v a.ext", "run test -q a.ext another"):
        assert identity("a.ext", command) != key


def test_two_methods_on_one_check(tmp_path) -> None:
    judge = Judge()
    for k in range(3):
        _session(tmp_path, f"s{k}a", "ka1")
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "judged"
    assert len(_methods(tmp_path)) == 1

    # The same method repeated in new sessions is explained by it: no new proposal, no extraction call.
    for k in range(3):
        _session(tmp_path, f"s{k}b", "ka1")
    _drain(tmp_path, judge)
    judge.calls.clear()
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "nothing_eligible" and judge.calls == []

    # A different method in later independent edits under the same check becomes a second method.
    for k in range(3):
        _session(tmp_path, f"s{k}c", "kb2")
    _drain(tmp_path, judge)
    judge.next = "beta"
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "judged"
    assert len(_methods(tmp_path)) == 2
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "nothing_eligible"

    # A paraphrase of a known method from new unexplained edits is refused by the probe of its held-out edit.
    for k in range(3):
        _session(tmp_path, f"s{k}d", "kc3")
    _drain(tmp_path, judge)
    judge.next = "alpha"
    refused = success.judge_methods(tmp_path, "p", judge=judge)
    assert (refused.status, refused.reason) == ("refused", "duplicate_of_known") and len(_methods(tmp_path)) == 2

    # Later evidence for both methods is labelled: neither starves behind the other.
    _session(tmp_path, "s9a", "ka1")
    _session(tmp_path, "s9b", "kb2")
    _drain(tmp_path, judge)
    supported = [success.method_evidence(tmp_path, "p", h)[0] for h in o.hypotheses(tmp_path, "p")
                 if h.measure.get("mode") == "method"]
    assert all(supported) and len(supported) == 2


# ---------------------------------------------------------------- method provenance of the held-out edit

class Provenance(Judge):
    """Every edit is answered "open" except the held-out one, which gets ``answer`` (new contract fields)."""

    def __init__(self, answer: dict) -> None:
        super().__init__()
        self.answer = answer

    def __call__(self, prompt: str) -> str:
        reply = super().__call__(prompt)
        if not prompt.startswith("You check edits"):
            return reply
        data, items = json.loads(reply), json.loads(prompt.split("INPUT (JSON):\n", 1)[1])["items"]
        tasks = {i["item"]: i["task"] for i in items}
        for r in data["results"]:
            r.pop("prescribed")
            r.update(method_source="open", method_evidence="")
            if tasks[r["item"]] == "change s2a":
                r.pop("method_source"), r.pop("method_evidence")
                r.update(self.answer)
        return json.dumps(data)


@pytest.mark.parametrize("answer,code,excluded", [
    (dict(method_source="open", method_evidence=""), None, False),
    (dict(method_source="required", method_evidence="change s2a"), "prescribed", True),
    (dict(method_source="required", method_evidence="use the marker"), "method_uncertain", False),  # not in task
    (dict(method_source="required"), "method_uncertain", False),  # no evidence
    (dict(method_source="maybe", method_evidence="change s2a"), "method_uncertain", False),  # malformed
    ({}, "method_uncertain", False),  # nothing at all
])
def test_held_out_method_provenance(tmp_path, answer, code, excluded) -> None:
    judge = Provenance(answer)
    for k in range(3):
        _session(tmp_path, f"s{k}a", "ka1")
    result = success.judge_methods(tmp_path, "p", judge=judge)
    store = o._store(tmp_path, "p")
    row = o._read(store, success._JUDGED)[-1]
    if code is None:
        assert result.status == "judged" and row["result"] == "accepted"
    else:
        assert result.status == "refused" and row["result"] == f"held_out_not_supported:{code}"
    held_out = row["held_out"]
    labels = [r for r in o._read(store, success._LABELS) if r["episode"] == held_out]
    assert labels and all("method_evidence" not in r for r in labels)  # the task span is never stored
    assert "use the marker" not in (store / success._LABELS).read_text()
    directed = [r for r in o._read(store, o._AUTONOMY) if r["episode"] == held_out and r["autonomous"] is False]
    assert bool(directed) is excluded  # only a grounded requirement excludes the edit for the operation
    judge.calls.clear()
    assert success.judge_methods(tmp_path, "p", judge=judge).status == "nothing_eligible" and judge.calls == []


# ---------------------------------------------------------------- net visible additions within one episode

def _edit(file, *lines):
    return dict(files=file or "x", patch=([f"| patch excerpt {file}:"] if file else []) + [f"| {x}" for x in lines])


def _row(*edits, failed=False):
    kind = "check_failed_after_edit" if failed else "verified_change"
    return dict(task="t", edits=list(edits), checks=[dict(kind=kind, operation="op")])


def _added(row) -> list[str]:
    view, numbers = success._numbered(row)
    lines = [x for e in view["edits"] for x in e["patch"]]
    return [x.split(": ", 1)[1] for x in lines if int(x.split(":", 1)[0]) in numbers]


def test_superseded_additions_never_count() -> None:
    later_removed = _row(_edit("a.py", "+ ka1(x)"), _edit("a.py", "- ka1(x)", "+ kb2(x)"))
    assert _added(later_removed) == ["| + kb2(x)"]
    assert all("ka1" not in x for e in success._shown(later_removed)["edits"] for x in e["patch"])
    same_edit = _row(_edit("a.py", "- ka1(x)", "+ ka1(x)"), _edit("a.py", "+ kc3(x)"))
    assert _added(same_edit) == ["| + ka1(x)", "| + kc3(x)"]  # its own removal never cancels it
    re_added = _row(_edit("a.py", "+ ka1(x)"), _edit("a.py", "- ka1(x)"), _edit("a.py", "+ ka1(x)"))
    assert _added(re_added) == ["| + ka1(x)"]  # only the final addition
    other_file = _row(_edit("a.py", "+ ka1(x)"), _edit("b.py", "- ka1(x)"))
    assert _added(other_file) == ["| + ka1(x)"]
    unknown_file = _row(_edit(None, "+ ka1(x)"), _edit("b.py", "- ka1(x)"))
    assert _added(unknown_file) == []  # identity unknown: cancelled, never support
    truncated = _row(_edit("a.py", "+ ka1(x)"), _edit("a.py", "+ kb2(x)", "@@ evidence: 3 line(s) omitted here @@"))
    assert _added(truncated) == ["| + kb2(x)"]  # an omitted middle may have removed it: uncertain
    failed = _row(_edit("a.py", "+ ka1(x)"), _edit("a.py", "- ka1(x)"), failed=True)
    assert _added(failed) == ["| + ka1(x)"]  # contrary evidence keeps the raw edits


@pytest.mark.parametrize("item,code", [
    (dict(method_source="open", method_evidence=""), "open"),
    (dict(method_source="open", method_evidence="change it"), "uncertain"),  # contradictory evidence
    (dict(method_source="open", prescribed="no"), "uncertain"),  # malformed legacy field
    (dict(method_source="open", prescribed=True), "uncertain"),
    (dict(prescribed="false"), "uncertain"),
])
def test_open_only_when_uncontradicted(item, code) -> None:
    assert success._prescription(item, "change it") == code


# ---------------------------------------------------------------- same-chain recovery of a failed check

def _chain_turn(root, session, turn, detail, *, failed=False) -> str:
    records = [o.ActionRecord("edit", "zq.py", "completed", paths=("zq.py",)),
               o.ActionRecord("command", "python3 zq.py", "failed" if failed else "completed", int(failed),
                              failed=failed)]
    o.record_episode(root, "p", session_id=session, turn_id=turn, task=f"change {session}", records=records,
                     turn_status="complete")
    steps = [dict(edit=True, text="zq.py (update)", detail=["| patch excerpt zq.py:", *detail]),
             dict(edit=False, failed=failed, text="python3 zq.py")]
    assert success.record_evidence(root, "p", session_id=session, turn_id=turn, steps=steps)
    time.sleep(0.01)
    return o._episode_id(session, turn)


@pytest.mark.parametrize("fix,kept", [
    (["| @@ -1,3 +1,3 @@", "|      ka1(f)", "| -    kb2(f)", "| +    other(f)"], {"alpha"}),  # alpha kept, beta gone
    (["| @@ -9,1 +9,2 @@", "| +    note(f)"], set()),  # unrelated success in the same session: nothing shown
])
def test_same_chain_recovery_vs_unrelated_success(tmp_path, fix, kept) -> None:
    judge = Judge()
    for k in range(3):
        _session(tmp_path, f"s{k}a", "ka1")
    success.judge_methods(tmp_path, "p", judge=judge)
    for k in range(3):
        _session(tmp_path, f"s{k}c", "kb2")
    _drain(tmp_path, judge)
    judge.next = "beta"
    success.judge_methods(tmp_path, "p", judge=judge)
    failed = _chain_turn(tmp_path, "fx", "t1", ["| @@ -1,1 +1,3 @@", "| +    ka1(f)", "| +    kb2(f)"], failed=True)
    after = _chain_turn(tmp_path, "fx", "t2", fix)
    _drain(tmp_path, judge)
    for h in o.hypotheses(tmp_path, "p"):
        name = "alpha" if "alpha" in h.statement else "beta"
        support, contrary = success.method_evidence(tmp_path, "p", h)
        assert support == {} and contrary == ([] if name in kept else [failed])  # recovery never supports
        # A guidance-assisted fix never clears contrary evidence.
        assert success.method_evidence(tmp_path, "p", h, exclude={after})[1] == [failed]
