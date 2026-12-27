"""Offline regression: bounded edit evidence keeps both ends of a large update, with the omission marked in place."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from mnemostack.learning import universal_success as success

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations" / "learning-development"))
import universal_hook as hook  # noqa: E402

# Synthetic opaque lines; no lesson content.
HUNK = ["@@ -1,1 +1,50 @@", *(f"+    zq_step_{k:02d} = qv({k})" for k in range(50))]


def test_bounded_sampling_keeps_both_ends() -> None:
    lines, notes = hook._excerpt(types.SimpleNamespace(hashes=frozenset()), [HUNK], hook._EXCERPT_CHARS)
    assert lines[0] == HUNK[0] and lines[-1] == HUNK[-1] and HUNK[1] in lines
    assert any(line.startswith("@@ excerpt:") and "omitted here" in line for line in lines)
    assert len(lines) <= hook._EXCERPT_LINES and sum(len(x) + 6 for x in lines) <= hook._EXCERPT_CHARS
    assert any("excerpt bound" in note for note in notes)

    captured = [f"| {line}" for line in HUNK] + ["[3 patch line(s) not shown: excerpt bound]"]
    kept = success._kept(captured, success._MAX_CHARS)
    assert kept[0] == captured[0] and kept[-1] == captured[-1] and len(kept) <= success._MAX_LINES
    assert sum(len(x) for x in kept) <= success._MAX_CHARS and any("omitted here" in x for x in kept)

    body, partial = success._body([dict(files="f", patch=kept)])
    assert HUNK[1] in body and HUNK[-1] in body and "bounded at capture" in partial
    assert sum(len(x) + 1 for x in body if x != "...") <= success._OCCURRENCE_CHARS
