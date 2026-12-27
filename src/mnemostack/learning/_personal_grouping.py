"""Grouping of independent personal evidence across one user's projects (stdlib only).

Provenance: adapted from Reflexio, https://github.com/ReflexioAI/reflexio at commit
edeba1e87b15c7b16f914d69749156bf714b4cb1, Copyright 2026 MEMODB PTE. LTD., licensed under the
Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). The upstream repository has no
NOTICE file at that commit. This file was modified from the upstream source as listed below.

- ``select_relevant`` is adapted from ``_select_relevant_existing_playbooks`` in
  ``reflexio/server/services/playbook/components/aggregator.py`` (lexical branch, same cap of 20).
  Modified: no embedding branch; generic items and a text accessor in place of ``AgentPlaybook``; ties keep
  the newest item instead of the lowest id; the selection keeps the original log order.
- ``group_key`` is adapted from ``cluster_by_trigger_mock`` in
  ``reflexio/server/services/playbook/components/aggregator_clustering.py`` (exact grouping, empty keys
  skipped). Modified: the key is the exact generalised practice (statement, condition and criterion; only outer
  whitespace stripped, case and internal whitespace kept), not a trigger, and it only routes new evidence to one
  existing open candidate with live support; it never creates, merges or authorises a practice.

Not taken: embedding clustering (numpy, scikit-learn, hdbscan), LLM aggregation prompts, cluster fingerprints
and archive bookkeeping, storage, telemetry and the Reflexio schemas. Mnemostack keeps identity (``user_scope``),
scope, versions and withdrawal; a group is only a place where independent evidence can meet.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def _tokens(text: str) -> set[str]:
    return set(text.casefold().split())


def select_relevant(items: Sequence[T], probe: str, text: Callable[[T], str], limit: int) -> list[T]:
    """Bound the candidates shown to one judge call by lexical overlap with ``probe``; log order is kept."""
    if len(items) <= limit:
        return list(items)
    wanted = _tokens(probe)

    def score(index: int) -> tuple[float, int]:
        found = _tokens(text(items[index]))
        overlap = len(wanted & found) / max(1, min(len(wanted), len(found)))
        return -overlap, -index  # newest first among equals

    chosen = sorted(range(len(items)), key=score)[:limit]
    return [items[index] for index in sorted(chosen)]


def group_key(*fields: str) -> str:
    """Exact grouping key of one generalised practice; empty when any field is empty."""
    parts = [field.strip() for field in fields]
    return "\0".join(parts) if all(parts) else ""
