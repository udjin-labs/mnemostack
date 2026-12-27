"""Offline regression: one operation across equivalent bare and path-shaped operands, only on recorded evidence."""

from __future__ import annotations

from mnemostack.learning import universal_outcomes as o

# Synthetic opaque data; no lesson content.


def _cmd(text: str, code: int) -> o.ActionRecord:
    return o.ActionRecord("command", text, "completed" if code == 0 else "failed", code, code != 0)


def _recover(root, project: str, session: str, operand: str, *evidence: str) -> None:
    records = [_cmd(line, 0) for line in evidence]
    records += [_cmd(f"./zt grind {operand}", 2), _cmd(f"./zt grind --qx {operand}", 0)]
    o.record_episode(root, project, session_id=session, turn_id="t", task="x", records=records, turn_status="complete")


def test_operand_identity(tmp_path) -> None:
    # A bare operand recorded as a path elsewhere, and a trailing-slash operand: the same operation.
    _recover(tmp_path, "same", "s1", "ka", "wc ka/f1.dat")
    _recover(tmp_path, "same", "s2", "kb/")
    found = [(c.operation, c.choice, len(c.sessions), c.eligible) for c in o.candidates(tmp_path, "same")]
    assert found == [("zt grind", ("arg:--qx",), 2, True)]
    stored = o._read(o._store(tmp_path, "same"), "episodes.jsonl")
    assert all("key" not in r for row in stored for r in row["records"])  # derived, never stored

    # Without evidence that the bare word is a path, it stays a distinct sub-command.
    _recover(tmp_path, "nopath", "s1", "ka")
    _recover(tmp_path, "nopath", "s2", "kb/")
    assert {c.operation for c in o.candidates(tmp_path, "nopath")} == {"zt grind ka", "zt grind"}

    # A path name alone is not enough when the shorter key never took a path-shaped operand.
    _recover(tmp_path, "noprefix", "s1", "ka", "wc ka/f1.dat")
    _recover(tmp_path, "noprefix", "s2", "kb", "wc kb/f2.dat")
    found = {c.operation for c in o.candidates(tmp_path, "noprefix")}
    assert "zt grind" not in found and {"zt grind ka", "zt grind kb"} <= found  # the existing family may group them
