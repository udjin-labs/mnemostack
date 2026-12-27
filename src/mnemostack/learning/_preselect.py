"""Bounded local preselection of active practices before the applicability call (stdlib only, opt-in).

The model still makes every applicability judgement. This module only orders the active practices locally and,
for a large set, picks which ones the call sees in full; the rest go to the same call as a bounded index so the
model can ask for the full set (``need_full``). Nothing leaves the machine here and nothing is stored apart from
the decision record the engine already writes.

Provenance and modifications:

- ``_lexical`` is adapted from Mnemostack's own ``mnemostack.recall.bm25.BM25`` (this repository, Apache-2.0):
  Okapi BM25 with k1=1.5, b=0.75 and the same Unicode word tokenizer. Modified: one pass over a few dozen
  in-memory practices, no postings or payloads. Copied, not imported, because the isolated learning runtime
  (``integrations/learning-development/package_runtime.py``) ships only ``mnemostack.learning`` and
  ``mnemostack.recall`` pulls third-party dependencies.
- ``_fuse`` is adapted from ``mnemostack.recall.fusion.reciprocal_rank_fusion`` (k=60, rank positions only).
  Modified: plain ids, equal weights, no identity merge.
- ``limit_from``, ``cut_at_word`` and ``fit`` are adapted from Claude Smart,
  https://github.com/ReflexioAI/claude-smart at commit e7d5213d12cc0b9260ded4953a9aab82b6361a16, licensed under
  the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0); the upstream LICENSE has no
  copyright line and the repository has no NOTICE file at that commit. Sources:
  ``plugin/src/claude_smart/context_inject.py`` (``max_injected_items``: positive value sets the cap, 0 removes
  it, invalid or negative uses the default) and ``plugin/src/claude_smart/context_format.py`` (``_cut_at_word``,
  ``INDEX_LABEL_MAX_CHARS`` = 150, ``INLINE_CONTEXT_BUDGET_CHARS`` = 8000 and ``_fit_inline_budget``: admit
  entries by rank until the assembled block would exceed the budget). Modified: the cap comes from the project
  config instead of an environment variable, and 0 disables preselection; the budget bounds the full practice
  rows shown to the judge instead of injected context, pinned rows are admitted first and never dropped, and an
  over-budget pinned set falls back to the full selection; a second budget bounds the index of left-out entries; the label is the condition and statement of a
  practice. Not taken: the Reflexio search client, server-side session dedup, citation registry, URLs, the
  dashboard, host detection and telemetry. Mnemostack keeps identity, scope, versions and withdrawal.
  Upstream file SHA-256 at that commit: context_inject.py 80baf9d02ba0d03e85aba7c2af0fbaaad549e208bb64bc2bedcbad1c696e16e5,
  context_format.py 693d96bf095d68284a875d266f120968011c51eb40457f6474d48e3dbe05e836, LICENSE
  cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30. Both files import only the standard library
  and Claude Smart's own modules; the adapted parts use only ``re``, ``math``, ``json`` and ``collections``.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any

DEFAULT_LIMIT = 12  # practices judged in full when preselection prunes
LABEL_CHARS = 150  # Claude Smart INDEX_LABEL_MAX_CHARS
ROW_BUDGET_CHARS = 8_000  # Claude Smart INLINE_CONTEXT_BUDGET_CHARS, here for the full rows of the shortlist
INDEX_BUDGET_CHARS = 6_000  # Claude Smart CODEX_INLINE_CONTEXT_BUDGET_CHARS, here for the left-out index
MODES = ("off", "shadow", "on")
_TOKEN = re.compile(r"\w+", re.UNICODE)


def limit_from(raw: Any) -> int | None:
    """Positive int sets the cap; 0 disables preselection (None); anything else uses ``DEFAULT_LIMIT``."""
    if type(raw) is not int or raw < 0:
        return DEFAULT_LIMIT
    return raw or None


def cut_at_word(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    cut = head.rsplit(" ", 1)[0] if " " in head else text[:limit]
    return cut.rstrip(" ,;:.") + "…"


def label(applies_when: str, statement: str) -> str:
    """Bounded index text for a practice that is not judged in full."""
    return cut_at_word(" ".join(f"When: {applies_when} Do: {statement}".split()), LABEL_CHARS)


def _lexical(query: str, docs: Sequence[tuple[str, str]], k1: float = 1.5, b: float = 0.75) -> list[str]:
    """Ids with a positive BM25 score, best first; ties keep the given order."""
    tokens = [(pid, _TOKEN.findall(text.lower())) for pid, text in docs]
    wanted = _TOKEN.findall(query.lower())
    if not tokens or not wanted:
        return []
    avgdl = sum(len(t) for _, t in tokens) / len(tokens)
    df: Counter[str] = Counter(term for _, t in tokens for term in set(t))
    idf = {term: math.log(1 + (len(tokens) - n + 0.5) / (n + 0.5)) for term, n in df.items()}
    scored = []
    for index, (pid, terms) in enumerate(tokens):
        tf = Counter(terms)
        score = 0.0
        for term in wanted:
            freq = tf.get(term, 0)
            if freq:
                score += idf[term] * freq * (k1 + 1) / (freq + k1 * (1 - b + b * len(terms) / max(avgdl, 1)))
        if score > 0:
            scored.append((-score, index, pid))
    return [pid for _, _, pid in sorted(scored)]


def _fuse(lists: Iterable[Sequence[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    first: dict[str, int] = {}
    for ranked in lists:
        for rank, pid in enumerate(ranked, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
            first.setdefault(pid, len(first))
    return sorted(scores, key=lambda pid: (-scores[pid], first[pid]))


def fit(order: Sequence[str], pinned: Sequence[str], size: Callable[[list[str]], int], limit: int,
        budget: int) -> list[str] | None:
    """Pinned ids first, then the best-ranked others while the count and the assembled size fit.

    None when the pinned ids alone exceed the count or the budget (the caller then judges everything)."""
    kept = list(dict.fromkeys(pinned))
    if len(kept) > limit or size(kept) > budget:
        return None
    for pid in order:
        if len(kept) >= limit:
            break
        if pid in kept or size(kept + [pid]) > budget:
            continue
        kept.append(pid)
    return kept


def plan(task: str, rows: Sequence[dict[str, Any]], pinned: set[str], recent: Sequence[str],
         limit: int | None, budget: int = ROW_BUDGET_CHARS) -> dict[str, Any]:
    """Decide which listed rows (``id``, ``applies_when``, ``statement``) the judge sees in full.

    ``reason`` is ``shortlist`` when some rows are pruned; otherwise the full set is kept with the cause:
    ``disabled``, ``small``, ``pinned`` (pins alone do not fit) or ``no_signal`` (neither the task wording nor
    this session's recent decisions rank any row, so a lexical cut would be a guess)."""
    ids = [row["id"] for row in rows]
    full = dict(kept=ids, pruned=[], reason="")
    if limit is None:
        return dict(full, reason="disabled")
    if len(ids) <= limit:
        return dict(full, reason="small")
    lexical = _lexical(task, [(row["id"], f"{row['applies_when']} {row['statement']}") for row in rows])
    present = set(ids)
    session = [pid for pid in dict.fromkeys(recent) if pid in present]
    if not lexical and not session:
        return dict(full, reason="no_signal")
    fused = _fuse([lexical, session])
    # Unranked rows follow, newest listed first within the engine's own order (project, personal, trial).
    ranked = set(fused)
    order = fused + [pid for pid in reversed(ids) if pid not in ranked]
    by_id = {row["id"]: row for row in rows}

    def size(chosen: list[str]) -> int:
        return len(json.dumps([by_id[pid] for pid in chosen], ensure_ascii=False))

    kept = fit(order, [pid for pid in ids if pid in pinned], size, limit, budget)  # pins are bounded by limit
    if kept is None:
        return dict(full, reason="pinned")
    keep = set(kept)
    return dict(kept=[pid for pid in ids if pid in keep], pruned=[pid for pid in ids if pid not in keep],
                order=order, reason="shortlist", lexical=len(lexical), session=len(session),
                pinned=len(pinned & present))
