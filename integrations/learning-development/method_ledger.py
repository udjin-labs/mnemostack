"""Private method receipts. All public calls require trusted local authorization and no locks held."""

from __future__ import annotations

import json
import re
import secrets
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import method_evidence as evidence
import setup_router as setup
import universal_hook as hook
import universal_router as router
from mnemostack.learning import _universal as engine
from mnemostack.learning.universal_portable import PortableMethod


@dataclass(frozen=True)
class Receipt:
    family_id: str
    version: str
    sources: tuple[tuple[str, str, int], ...]


@contextmanager
def _owner(state: Path, scope: str, authorized: bool, *, revoke: bool = False):
    router._require(authorized is True)
    lock = state / "router.lock"
    router._private(lock)
    with hook._locked(lock, 1.0):
        binding, _, _ = router.workspace_binding(state)
        router._require(binding["user_scope"] == scope and binding["enabled"] is True)
        shared = engine._personal_dir(state / "engine", scope)
        for path in (state / "engine", shared.parent, shared):
            router._private(path, directory=True)
        generation = ""
        if not revoke:
            grant = setup.method_grant(state, scope)
            router._require(isinstance(grant, str) and bool(re.fullmatch("[a-f0-9]{64}", grant)))
            generation = hook._digest("method-grant-v1", shared.name, grant)
        yield binding, shared, generation


def _seal(shared, entries):
    return hook._digest("method-ledger-v2", shared.name, json.dumps(entries, sort_keys=True))


def _read(shared):
    path = shared / "methods-v1.json"
    if not router._optional(path):
        return path, None, {}
    data, stamp = router.S._read_json(path)
    entries = data["entries"]
    router._require(isinstance(entries, dict) and data == dict(entries=entries, seal=_seal(shared, entries)))
    return path, stamp, entries


def _write(shared, path, stamp, entries):
    data = dict(entries=entries, seal=_seal(shared, entries))
    router._require(len(json.dumps(data, indent=2)) + 1 <= router.S._MAX)
    router.S._write(path, data, stamp)


def _reference(shared, family, item):
    return Receipt(family, _seal(shared, [family, item]), tuple(tuple(s) for s in item["sources"]))


def _sources(state, binding, shared, first, second):
    tokens = []
    for source in (first, second):
        cfg = router._child(state, source.root, binding)
        token = engine._source(shared, engine._project_dir(cfg.engine_root, cfg.project))
        tokens.append([token, hook._digest("method-source", token, source.practice_id), source.version])
    router._require(tokens[0][0] != tokens[1][0])
    return sorted(tokens)


def inventory(state: Path, *, user_scope: str, authorized: bool) -> tuple[str, tuple[Receipt, ...]] | None:
    """Sample generation before review. Receipts are discovery hints only, never proof of current support."""
    try:
        with _owner(state, user_scope, authorized) as (_, shared, generation):
            _, _, entries = _read(shared)
            return generation, tuple(_reference(shared, family, item) for family, item in entries.items()
                                     if "withdrawn" not in item and item["generation"] == generation)
    except Exception:
        return None


def _content(method):
    return dict(statement=method.action, applies_when=method.trigger,
                limitations=list(method.limitations), criterion=method.first_criterion)


def _distinct(directory, config, method, previous, work):
    if not previous:
        return True
    screen = directory / engine._SCREEN_FILE
    router._optional(screen)
    screened = engine._screened(directory)
    candidate = _content(method)
    pending = {}
    for old in previous:
        if (engine._squash(old["statement"]) == engine._squash(method.action)
                and engine._squash(old["applies_when"]) == engine._squash(method.trigger)):
            return False
        key = engine._pair_key(config, candidate, old)
        if key in screened:
            if screened[key] != "distinct":
                return False
        elif len(pending) < engine._SCREEN_BATCH:
            item = dict(key=key, candidate=candidate, withdrawn=old)
            # Reserve room for the template, per-pair ids and untrusted-input notice. Never clip a pair.
            if not pending or len(json.dumps([*pending.values(), item])) < evidence.outcomes._MAX_PROMPT - 2048:
                pending[key] = item
    if pending and work is not None:
        if not router._optional(screen):
            screen.touch(mode=0o600, exist_ok=False)
        work.append((directory, config, pending))
    return not pending


def _owner_clear(state, binding, shared, entries, first, second, method, work):
    prior = [item["withdrawn"] for item in entries.values() if "withdrawn" in item]
    if not prior:
        return True
    configs = [engine._config(state / "engine", router._child(state, ref.root, binding).project)
               for ref in (first, second)]
    if not configs[0]["model"] or configs[0]["model"] != configs[1]["model"]:
        return False
    return _distinct(shared, configs[0], method, prior, work)


def admit(state: Path, first: evidence.MethodSource, second: evidence.MethodSource, *,
          user_scope: str, authorized: bool, generation: str, pair: evidence.ReviewedPair) -> Receipt | None:
    """Only for the result of review_pair in this grant generation. Replace a family atomically."""
    return _admit(state, first, second, user_scope, authorized, generation, pair, None)


def _admit(state, first, second, user_scope, authorized, generation, pair, work):
    try:
        with _owner(state, user_scope, authorized) as (binding, shared, current):
            if generation != current or pair.status != "reviewed" or type(pair.method) is not PortableMethod:
                return None
            with evidence._pair_guard_locked(state, first, second, user_scope=user_scope, pair=pair) as valid:
                if not valid:
                    return None
                path, stamp, entries = _read(shared)
                family = pair.family_id
                if "withdrawn" in entries.get(family, {}):
                    return None
                clear = _owner_clear(state, binding, shared, entries, first, second, pair.method, work)
                if not clear or work is not None:
                    return None
                item = dict(generation=current, digest=pair.version_digest, method=asdict(pair.method),
                            sources=_sources(state, binding, shared, first, second))
                # Keep exact retries idempotent. A later return to the same basis must not revive an old receipt.
                previous = entries.get(family)
                if previous is not None:
                    basis = {k: v for k, v in previous.items() if k != "admission"}
                    if _seal(shared, basis) == _seal(shared, item):
                        return _reference(shared, family, previous)
                item["admission"] = secrets.token_hex(16)
                entries[family] = item
                _write(shared, path, stamp, entries)
                return _reference(shared, family, item)
    except Exception:
        return None


def _clear(cfg, shared, method, work):
    directory = engine._project_dir(cfg.engine_root, cfg.project)
    config = engine._config(cfg.engine_root, cfg.project)
    if (not config or not cfg.outcomes or not cfg.trial_enabled or config.get("infer_personal") is not True
            or config.get("trials") is not True or evidence._pending(cfg, shared)):
        return False
    local = engine._events(directory)
    owner, personal = engine._personal(cfg.engine_root, cfg.project, config, local)
    if owner != shared or any(e["type"] == "opening_pending" for e in local + personal):
        return False
    prior = engine._withdrawals(engine._replay(local)[0], engine._replay(personal)[0])
    return _distinct(directory, config, method, [old for _, old in prior], work)


def lookup(state: Path, first: evidence.MethodSource, second: evidence.MethodSource, target: Path, *,
           user_scope: str, authorized: bool, receipt: Receipt, tree: bool = False) -> PortableMethod | None:
    """One destination snapshot only. No delivery or cache authority."""
    with lookup_guard(state, first, second, target, user_scope=user_scope, authorized=authorized,
                      receipt=receipt, tree=tree) as method:
        return method


def lookup_guard(state: Path, first: evidence.MethodSource, second: evidence.MethodSource, target: Path, *,
                 user_scope: str, authorized: bool, receipt: Receipt, tree: bool = False
                 ) -> AbstractContextManager[PortableMethod | None]:
    """Hold the router, both sources, destination, owner and source outcomes through one local commit.

    Enter outside locks. Never call a judge or re-enter these locks inside the guard.
    """
    return _guard(state, first, second, target, user_scope, authorized, receipt, tree, None)


@contextmanager
def _guard(state, first, second, target, user_scope, authorized, receipt, tree, work):
    with ExitStack() as locks:
        try:
            method = _lookup(locks, state, first, second, target, user_scope, authorized, receipt, tree, work)
        except Exception:
            method = None
        if method is not None:
            yield method  # Outside the acquisition handler so caller exceptions propagate.
            return
    yield None


def _lookup(locks, state, first, second, target, user_scope, authorized, receipt, tree, work):
    binding, shared, generation = locks.enter_context(_owner(state, user_scope, authorized))
    _, _, entries = _read(shared)
    item = entries.get(receipt.family_id)
    if (not item or "withdrawn" in item or item["generation"] != generation
            or _reference(shared, receipt.family_id, item) != receipt
            or item["sources"] != _sources(state, binding, shared, first, second)
            or any(router._same_dir(target, s.root) or router.S._overlap(target, s.root)
                   for s in (first, second))):
        return None
    proof = router.client_source(state, target, str(target), tree=tree)
    cfg = router._child(state, target, binding)
    directory = engine._project_dir(cfg.engine_root, cfg.project)
    router._private(directory, directory=True)
    if (cfg.project != proof["project"] or cfg.engine_root != proof["engine_root"]
            or engine._source(shared, directory) in {s[0] for s in receipt.sources}):
        return None
    raw = item["method"]
    method = PortableMethod(**dict(raw, limitations=tuple(raw["limitations"])))
    pair = evidence.ReviewedPair(method, "reviewed", 0, receipt.family_id, item["digest"])
    valid = locks.enter_context(evidence._pair_guard_locked(
        state, first, second, user_scope=user_scope, pair=pair, extra=directory))
    if (valid and _owner_clear(state, binding, shared, entries, first, second, method, work)
            and _clear(cfg, shared, method, work)):
        return method
    return None


def screen(state: Path, first: evidence.MethodSource, second: evidence.MethodSource, *,
           user_scope: str, authorized: bool, judge: engine.Judge | None, generation: str | None = None,
           pair: evidence.ReviewedPair | None = None, target: Path | None = None,
           receipt: Receipt | None = None, tree: bool = False) -> bool:
    """Background only. True means cache updated, never clearance. Call admit or lookup afresh."""
    if not callable(judge):
        return False
    work = []
    if pair is not None and generation and target is None and receipt is None:
        _admit(state, first, second, user_scope, authorized, generation, pair, work)
    elif target is not None and receipt is not None and pair is None and generation is None:
        with _guard(state, first, second, target, user_scope, authorized, receipt, tree, work):
            pass  # Release all locks before asking the background judge.
    if not work:
        return False

    def bounded(prompt):
        # The engine normally compares two practices from one project. No project identity belongs here.
        prompt = prompt.replace("from later observed outcomes in the same project",
                                "from independently reviewed outcomes elsewhere", 1)
        if len(prompt.encode()) > evidence.outcomes._MAX_PROMPT or engine._secret(prompt):
            return ""
        return judge(prompt)

    directory, config, pending = work[0]
    return engine._screen_readmission(directory, config, bounded, pending)


def withdraw(state: Path, *, user_scope: str, authorized: bool, family_id: str) -> bool:
    """Keep only the reviewed meaning for subsequent comparisons under the same permanent family key."""
    return _withdraw(state, user_scope, authorized, family_id, None)


def withdraw_expected(state: Path, *, user_scope: str, authorized: bool, receipt: str, receipt_version: str) -> bool:
    """After a confirmed owner-wide removal only. Pass the selected decision's exact receipt outside all locks."""
    if not (isinstance(receipt, str) and isinstance(receipt_version, str) and receipt and receipt_version):
        return False
    return _withdraw(state, user_scope, authorized, receipt, receipt_version)


def _withdraw(state, user_scope, authorized, family_id, expected):
    try:
        with _owner(state, user_scope, authorized, revoke=expected is None) as (_, shared, generation):
            return _withdraw_locked(shared, generation, user_scope, family_id, expected)
    except Exception:
        return False


def _withdraw_locked(shared, generation, user_scope, family_id, expected):
    """Caller holds the verified owner binding under router.lock through the mutation."""
    path, stamp, entries = _read(shared)
    item = entries.get(family_id)
    if item is None:
        return False
    if "withdrawn" in item:
        return expected is None
    if expected is not None and (item["generation"] != generation
                                 or _reference(shared, family_id, item).version != expected):
        return False
    method = PortableMethod(**item["method"])
    router._require(evidence.family_id(user_scope, method) == family_id)
    entries[family_id] = dict(withdrawn=_content(method))
    _write(shared, path, stamp, entries)
    return True
