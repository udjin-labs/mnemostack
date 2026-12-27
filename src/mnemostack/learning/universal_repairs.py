"""Read-only structural candidates for project-local, user-assisted repairs.

Nothing here learns a rule, writes evidence or calls a judge. A one-off remains
a one-off. The caller must establish intent and applicability separately before
crediting any link. No raw transcript, patch or user text is returned.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import _universal as engine
from . import universal_outcomes as outcomes
from . import universal_positive as positive
from . import universal_verification as verification
from . import universal_workflow as workflow
from . import universal_workflow_trial as trial

_Row = dict[str, Any]


@dataclass(frozen=True)
class Pair:
    primary: str
    followup: str
    digest: str


@dataclass(frozen=True)
class Candidate:
    """Opaque episode references and screened role patterns, never an autonomous practice."""

    project_digest: str
    roles: tuple[str, ...]
    checks: tuple[str, ...]
    training: tuple[Pair, ...]
    later: tuple[Pair, ...]
    omissions: tuple[str, ...]
    failures: tuple[str, ...]


@dataclass(frozen=True)
class _Link:
    pair: Pair
    example: workflow._Example
    finished: float


def _links(rows: Sequence[_Row], events: Sequence[_Row], excluded: set[str]) -> list[_Link]:
    # Only a unique, directed prior-turn edge may join two records. Log order,
    # topic similarity and a shared session alone are never sufficient.
    keys = Counter(verification._turn_key(r) for r in rows)
    index = {verification._turn_key(r): r for r in rows}
    edges: dict[tuple[str, str], list[_Row]] = defaultdict(list)
    decisions: dict[tuple[str, str], list[_Row]] = defaultdict(list)
    parents: Counter[tuple[str, str]] = Counter()
    for event in events:
        if event.get("type") == "repeat_check":
            edges[event["session_id"], event["turn_id"]].append(event)
            parents[event["session_id"], event.get("prior_turn_id", "")] += 1
        elif event.get("type") == "one_off":
            decisions[event["session_id"], event["turn_id"]].append(event)

    linked = []
    for key, hits in edges.items():
        if len(hits) != 1 or len(decisions[key]) != 1 or keys[key] != 1:
            continue
        edge, decision = hits[0], decisions[key][0]
        prior = key[0], edge.get("prior_turn_id", "")
        if (edge.get("arm") != "treatment" or not prior[1] or keys[prior] != 1 or parents[prior] != 1
                or decisions[prior] or edge["seq"] >= decision["seq"]):
            continue
        a, b = index[prior], index[key]
        if (a["at"] >= b["at"] or {a["episode"], b["episode"]} & excluded
                or not trial._task(a) or not trial._task(b)
                or decision.get("correction_digest") != hashlib.sha256(b["task"].strip().encode()).hexdigest()):
            continue
        x, y = workflow._example(a), workflow._example(b)
        if (not x or not y or x.failed or y.failed or len(x.paths) != 1 or len(y.paths) != 1
                or x.paths == y.paths or x.checks != y.checks
                or workflow._anchor(x.task, x.paths + y.paths) != x.paths[0]):
            continue
        # A view for inferring path roles only. Never merge or alter recorded actions.
        view = workflow._Example(x.episode, x.session, x.paths + y.paths, x.checks, False, x.task, False)
        digest = hashlib.sha256(json.dumps([a, b, edge["seq"], decision["seq"]], sort_keys=True).encode()).hexdigest()
        linked.append(_Link(Pair(x.episode, y.episode, digest), view, b["at"]))
    return sorted(linked, key=lambda link: link.finished)


def _group(project_digest: str, rows: Sequence[_Row], links: list[_Link], after: float) -> list[Candidate]:
    first: dict[str, float] = {}
    for row in rows:
        sid = row["session_id"]
        at: float = row["at"]
        first[sid] = min(first.get(sid, at), at)
    windows: dict[tuple[str, ...], list[_Link]] = {}
    examples = [x for r in rows if (x := workflow._example(r)) is not None]
    found: dict[tuple[str, ...], Candidate] = {}
    for i, link in enumerate(links):
        x = link.example
        for shape in workflow._cohorts(x):
            window = windows.setdefault((x.operation, *shape), [])
            if any(x.session == y.example.session or set(x.paths).intersection(y.example.paths) for y in window):
                continue
            window.append(link)
            if len(window) < workflow._TRAIN:
                continue
            train = window[:]
            window.pop(0)
            if after and link.finished >= after:
                continue
            roles = workflow._infer([t.example for t in train])
            if not roles or (x.operation, *roles) in found or any(
                    workflow._label(roles, t.example, x.operation) != "support" for t in train):
                continue
            sessions = {t.example.session for t in train}
            paths = {path for t in train for path in t.example.paths}
            later = []
            for other in links[i + 1:]:
                y = other.example
                if (first[y.session] <= max(after, link.finished) or y.session in sessions
                        or paths.intersection(y.paths) or workflow._label(roles, y, x.operation) != "support"):
                    continue
                later.append(other.pair)
                sessions.add(y.session)
                paths.update(y.paths)
            # Preserve even guided contrary observations. Primary-only successes
            # remain omissions until the exact follow-up is independently adjudicated.
            omissions, failures = [], []
            for observed in examples:
                label = workflow._label(roles, observed, None)
                if label == "omitted":
                    omissions.append(observed.episode)
                elif label == "failed" or (observed.failed and len(observed.paths) == 1 and any(
                        workflow._bind(role, observed.paths[0]) for role in roles)):
                    failures.append(observed.episode)
            found[(x.operation, *roles)] = Candidate(project_digest, tuple(roles), x.checks,
                                                  tuple(t.pair for t in train), tuple(later),
                                                  tuple(omissions), tuple(failures))
    return list(found.values())


def candidates(root: str | Path, project: str, *, after: float = 0) -> list[Candidate]:
    """Read one enabled project's existing evidence. No later evidence may predate the proposal."""
    base = Path(root)
    if not engine._config(base, project) or not math.isfinite(after):
        return []
    directory = engine._project_dir(base, project)
    store = base / "universal_outcomes" / directory.name
    try:
        rows = outcomes._episodes(store)
        if (not rows or len(rows) > outcomes._MAX_EPISODES or len({r["episode"] for r in rows}) != len(rows)
                or any(not r["session_id"] or not r["turn_id"] or not math.isfinite(r["at"])
                       or outcomes._episode_id(r["session_id"], r["turn_id"]) != r["episode"] for r in rows)):
            return []
        events = engine._events(directory)
        links = _links(rows, events, positive.guided(base, project, rows))
        return _group(directory.name, rows, links, after)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        return []


def validate(root: str | Path, project: str, candidate: Candidate, *, proposed_at: float,
             confirmed: Collection[Pair], excluded_omissions: Collection[str] = ()) -> bool:
    """Rebind a proposed cohort to current evidence. Never an activation decision.

    Only pass pairs independently confirmed as same-intent missing work with
    meaningful validation. Never confirm an exception, additional request,
    ambiguous instruction or an implicitly prescribed initial combination.
    Exclude only individually adjudicated out-of-scope omissions. This cannot
    excuse a linked pair or failed check, or supply positive evidence.
    """
    if proposed_at <= 0 or not math.isfinite(proposed_at):
        return False
    for current in candidates(root, project, after=proposed_at):
        if (current.project_digest, current.roles, current.checks, current.training) != (
                candidate.project_digest, candidate.roles, candidate.checks, candidate.training):
            continue
        linked = current.training + current.later
        support = set(confirmed).intersection(linked)
        exempt = set(excluded_omissions) - {e for pair in linked for e in (pair.primary, pair.followup)}
        return (not current.failures and set(current.training) <= support
                and bool(support.intersection(current.later))
                and set(current.omissions) - exempt <= {p.primary for p in support})
    return False
