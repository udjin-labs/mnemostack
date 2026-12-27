"""Owner-local discovery hints only. Enter outside locks and recheck at use via method_ledger.lookup."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import method_evidence as evidence
import method_ledger as ledger
import universal_hook as hook
import universal_router as router
from mnemostack.learning import _universal as engine


def _projects(state, binding, shared):
    """Index registered router children without walking the workspace or the approved trees."""
    registry, _ = router.S._registry(state / "engine")
    router._require(registry["user_scope"] == binding["user_scope"])
    projects = {}
    for key, entry in registry["projects"].items():
        root = Path(entry["project_root"])
        cfg = router._child(state, root, binding)
        if cfg.project != key or entry["state"] != str(cfg.path.parent):
            continue
        directory = engine._project_dir(cfg.engine_root, key)
        token = engine._source(shared, directory)
        router._require(token not in projects)
        projects[token] = root, "tree" in entry, directory
    return projects


def _trials(state, token, project, *, skip_edits=False):
    root, tree, directory = project
    proof = router.client_source(state, root, str(root), tree=tree)
    router._require(engine._project_dir(proof["engine_root"], proof["project"]) == directory)
    router._private(directory, directory=True)
    router._optional(directory / "events.jsonl")
    with engine._locked(directory):
        practices, _ = engine._replay(engine._events(directory))
    trials = {}
    seen = set()
    for pid, entry in practices.items():
        if entry.get("scope") != "trial":
            continue
        if skip_edits and entry["provenance"]["measure"].get("mode") == "method":
            continue
        digest = hook._digest("method-source", token, pid)
        router._require(digest not in seen)
        seen.add(digest)
        if engine._deliverable(practices, pid, 1):
            trials[digest] = evidence.MethodSource(root, pid, 1, tree)
    return trials


def _candidate_locked(state: Path, source: evidence.MethodSource, user_scope: str) -> evidence.MethodEvidence:
    """Inside the owner grant. A possible partner only, never standalone review authority."""
    with ExitStack() as locks:
        return evidence._load_sources(locks, state, (source,), user_scope, units=True)[0]


def pair_candidate(state: Path, source: evidence.MethodSource, *, user_scope: str, authorized: bool,
                   generation: str) -> evidence.MethodEvidence | None:
    """Recheck under the same grant before ranking or checking an exact snapshot."""
    try:
        with ledger._owner(state, user_scope, authorized) as (_, _, current):
            return _candidate_locked(state, source, user_scope) if current == generation else None
    except evidence._UNAVAILABLE:
        return None


def discover(state: Path, *, user_scope: str, authorized: bool, project=None) -> tuple | None:
    """Candidates for paired review. Skip unavailable children. None means owner discovery unavailable.

    With project, return (source, view) pairs, view = project(this check's evidence) or None. A hint only.
    """
    try:
        with ledger._owner(state, user_scope, authorized) as (binding, shared, _):
            references = []
            for token, child in _projects(state, binding, shared).items():
                try:
                    trials = _trials(state, token, child, skip_edits=(
                        not binding.get("patch_excerpts") and evidence._native.get() is None))
                except evidence._UNAVAILABLE:
                    continue
                for source in trials.values():
                    try:
                        item = _candidate_locked(state, source, user_scope)
                    except evidence._UNAVAILABLE:
                        continue
                    if project is None:
                        references.append(source)
                        continue
                    try:
                        view = project(item)
                    except Exception:
                        view = None
                    references.append((source, view))
            return tuple(references)
    except Exception:
        return None


def resolve(state: Path, *, user_scope: str, authorized: bool, receipt: ledger.Receipt
            ) -> tuple[evidence.MethodSource, evidence.MethodSource] | None:
    """Resolve only this generation's exact live pair, in receipt order. No destination authority."""
    try:
        with ledger._owner(state, user_scope, authorized) as (binding, shared, generation):
            _, _, entries = ledger._read(shared)
            item = entries[receipt.family_id]
            if (not item or item["generation"] != generation
                    or ledger._reference(shared, receipt.family_id, item) != receipt):
                return None
            projects = _projects(state, binding, shared)
            sources = []
            for token, digest, version in receipt.sources:
                router._require(type(version) is int and version == 1)
                sources.append(_trials(state, token, projects[token])[digest])
            first, second = sources
            router._require(ledger._sources(state, binding, shared, first, second) == item["sources"])
            raw = item["method"]
            method = ledger.PortableMethod(**dict(raw, limitations=tuple(raw["limitations"])))
            pair = evidence.ReviewedPair(method, "reviewed", 0, receipt.family_id, item["digest"])
            with evidence._pair_guard_locked(state, first, second, user_scope=user_scope, pair=pair) as valid:
                return (first, second) if valid else None
    except Exception:
        return None
