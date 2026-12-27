"""One automatic, private method pass after a new eligible source trial. No publication, activation or live state."""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import heapq
import time
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import method_evidence as evidence
import method_ledger as ledger
import universal_router as router

_DIR = "method-worker-v1"
_MAX_RECEIPTS = 256
_MAX_PARTNERS = 32
_MIN_OVERLAP = 0.5
_RETRY = frozenset({"judge_unavailable", "evidence_ineligible"})


@dataclass(frozen=True)
class PassResult:
    """Counts and status codes only. No identifiers, wording, rows or paths."""
    status: str
    discovered: int = 0
    eligible: int = 0
    compatible: int = 0
    calls: int = 0
    review: str = ""
    admitted: bool = False
    screen: str = ""


def _hash(*items: object) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


_EDIT = ("verified_change", "method")
_MIN_PHRASES = 2
_MIN_PART = 4


def _edit_features(hypothesis):
    """Local shortlist only. Never tokenize task or edit bytes, or shorten the actual review evidence."""
    def features(text):
        text = text[:600].casefold()
        head = re.split(r"[.!?]\s+", text, maxsplit=1)[0]
        words = re.findall(r"[^\W\d_]{3,}", head)
        return (frozenset(re.findall(r"[^\W\d_]{3,}", text)), frozenset(words),
                frozenset(zip(words, words[1:])))

    action = features(hypothesis.statement)
    effect = features(hypothesis.criterion.partition(" Not required:")[0])
    return action[0], effect[0], action[1], effect[1], action[2], effect[2]


def _edit_dice(left, right) -> float:
    actions, checks = left[0] & right[0], left[1] & right[1]
    if not actions or not checks or len(actions | checks) < 2:
        return 0.0
    return len(actions | checks) * 2 / (len(left[0] | left[1]) + len(right[0] | right[1]))


def _edit_overlap(left, right) -> float:
    """Keep full matches. Separate explanatory sentences can dilute both descriptions of the same choice."""
    score = _edit_dice(left, right)
    if score >= _MIN_OVERLAP:
        return score
    # Shortlist at the floor only if the opening sentences meet the same threshold and share
    # ordered phrases in each role. Both rankers use these features, including the transient hashed view.
    if (_edit_dice(left[2:4], right[2:4]) >= _MIN_OVERLAP
            and all(min(len(left[i]), len(right[i])) >= _MIN_PART
                    and len(left[i + 2] & right[i + 2]) >= _MIN_PHRASES for i in (2, 3))):
        return _MIN_OVERLAP
    return score


def _shape(item):
    """Ranking key, features and independence receipts. None for choice-bearing edits."""
    m = item.hypothesis.measure
    key = (m["signal"], m["mode"])
    if key == _EDIT:
        if m.get("choice"):
            return None
        features = _edit_features(item.hypothesis)
    else:
        key += (json.dumps(m["operation"], sort_keys=True),)
        features = frozenset(m["choice"])
    return key, features, evidence._receipts(item)


def _load(refs, candidate) -> list:
    """Original eligible snapshots with independence receipts. Each check takes and releases its own locks."""
    loaded = []
    for ref in refs:
        item = candidate(ref)
        if item is None:
            continue
        try:
            shape = _shape(item)
        except (KeyError, TypeError, ValueError):
            continue
        if shape is not None:
            loaded.append((ref, item, *shape))
    return loaded


def _versions(item) -> tuple:
    return item.hypothesis.project, item.hypothesis.hypothesis_id, item.practice_id, item.version


def _pair_keys(user_scope: str, generation: str, snapshots: list, versions: list | None):
    """Exact snapshot claim, and the stable trial-version claim when versions is given."""
    key = _hash(_DIR, user_scope, generation, sorted(snapshots))[:32]
    return key, (_hash("method-pair-v1", user_scope, generation, sorted(versions))[:32] if versions else None)


@dataclass(frozen=True, repr=False)
class _View:
    """Transient discovery projection. Digests and counts only, no wording, rows, receipts text or paths."""
    key: str
    edit: bool
    features: object
    receipts: frozenset
    rows: int
    snapshot: str
    versions: tuple
    within: bool
    trial_started_at: float = 0.0


def _digests(values) -> frozenset:
    return frozenset(hashlib.blake2b(json.dumps(value, sort_keys=True, default=repr).encode(), digest_size=8).digest()
                     for value in values)


def _project(item) -> _View | None:
    """View of a snapshot discovery already checked. Shortlist only, never authority. None when ineligible."""
    try:
        shape = _shape(item)
        if shape is None:
            return None
        key, features, receipts = shape
        edit = key == _EDIT
        return _View(_hash(key), edit, tuple(map(_digests, features)) if edit else _digests(features),
                     _digests(receipts), len(item.rows), item.snapshot, _versions(item),
                     bool(item.hypothesis.provenance.get("within_session")), item.trial_started_at if edit else 0.0)
    except Exception:
        return None


def _view_rank(mine: _View, other: _View):
    """_rank on views: same filters, overlap and rank tuple."""
    if mine.key != other.key or not mine.features or not other.features or mine.receipts & other.receipts:
        return None
    overlap = (_edit_overlap(mine.features, other.features) if mine.edit
               else len(mine.features & other.features) / len(mine.features | other.features))
    if overlap < _MIN_OVERLAP:
        return None
    return overlap, min(mine.rows, other.rows), _hash(mine.snapshot, other.snapshot)


def _select(own: list, views: list, taken) -> list:
    """Rank unclaimed partners in a bounded heap. Recheck a claimed hint only if none remain."""
    mine = [view for view in (_project(entry[1]) for entry in own) if view is not None]
    best = []
    claimed = None
    for index, (ref, view) in enumerate(views):
        rank = None
        for m in mine:
            current = _view_rank(m, view)
            if current is None:
                continue
            if taken(m, view):
                if claimed is None or current > claimed[0]:
                    claimed = current, ref
            elif rank is None or current > rank:
                rank = current
        if rank is None:
            continue
        (heapq.heappush if len(best) < _MAX_PARTNERS else heapq.heappushpop)(best, (rank, -index, ref))
    # Distinguish exhausted pairs from no match. Recheck a single hint through
    # _load, _rank and the atomic claim instead of trusting a path's existence.
    if not best and claimed is not None:
        return [claimed[1]]
    return [ref for _, _, ref in sorted(best, reverse=True)]


def _rank(own: list, others: list):
    """Disjoint evidence only. Edits compete only with edits. Commands retain exact operation and choice scoring."""
    choices = []
    for ref, item, key, choice, receipts in own:
        for other_ref, other, other_key, other_choice, other_receipts in others:
            if key != other_key or not choice or not other_choice or receipts & other_receipts:
                continue
            overlap = (_edit_overlap(choice, other_choice) if key == _EDIT
                       else len(choice & other_choice) / len(choice | other_choice))
            if overlap < _MIN_OVERLAP:
                continue
            rank = (overlap, min(len(item.rows), len(other.rows)), _hash(item.snapshot, other.snapshot))
            choices.append((rank, (ref, item), (other_ref, other)))
    return sorted(choices, key=lambda entry: entry[0], reverse=True)


def _folder(state: Path) -> Path:
    path = state / _DIR
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    router._private(path, directory=True)
    return path


_EDIT_INDEX = "edit-claims-v1.json"
_MAX_EDIT_KEYS = (1024 * 1024 - 1024) // 36  # _read_state limit, metadata reserve, quoted digest and separator.


def _edit_index(folder: Path, generation: str) -> tuple[float, set[str]]:
    """Read-only hint outside router.lock. Only the locked current generation may replace the index."""
    path = folder / _EDIT_INDEX
    if not router._optional(path):
        # Old claims encode no trial IDs. A trial begun after every existing claim cannot have been paid then.
        cutoff = 0.0
        for entry in folder.iterdir():
            if re.fullmatch("[0-9a-f]{32}", entry.name):
                router._private(entry)
                cutoff = max(cutoff, entry.stat().st_ctime)
        return cutoff, set()
    data = evidence.hook._read_state(path)
    epoch, cutoff, keys = data["generation"], data["cutoff"], data["keys"]
    router._require(isinstance(epoch, str) and re.fullmatch("[0-9a-f]{32}", epoch)
                    and type(cutoff) in (int, float) and 0 <= cutoff <= time.time()
                    and isinstance(keys, list) and len(keys) <= _MAX_EDIT_KEYS
                    and all(isinstance(k, str) and re.fullmatch("[0-9a-f]{32}", k) for k in keys)
                    and keys == sorted(set(keys)) and data["seal"] == _hash(epoch, cutoff, keys))
    return cutoff, set(keys) if epoch == generation else set()


def _save_edits(folder, generation, cutoff, claims):
    keys = sorted(claims)
    evidence.hook._write_private(folder / _EDIT_INDEX, dict(generation=generation, cutoff=cutoff, keys=keys,
                                                            seal=_hash(generation, cutoff, keys)))
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _after_legacy(cutoff, a, b):
    return not cutoff or any(type(t) in (int, float) and cutoff < t <= time.time()
                             for t in (a.trial_started_at, b.trial_started_at))


def _edit_claim(folder, generation, stable, key, a, b):
    """Under router.lock with the current grant. Never evict paid or in-flight edit pairs."""
    cutoff, claims = _edit_index(folder, generation)
    if not os.path.lexists(folder / _EDIT_INDEX):
        _save_edits(folder, generation, cutoff, claims)  # Freeze the legacy boundary before adding any claims.
    if (stable in claims or not _after_legacy(cutoff, a, b)
            or os.path.lexists(folder / stable) or os.path.lexists(folder / key)):
        return False
    router._require(len(claims) < _MAX_EDIT_KEYS)  # Capacity is receipts_unavailable, not already_claimed.
    if not _claim(folder, key):
        return False
    _save_edits(folder, generation, cutoff, claims | {stable})
    return True


def _claim(folder: Path, key: str) -> bool:
    """Atomic per-key claim, kept after any paid call. Oldest receipts beyond the bound are dropped."""
    try:
        os.close(os.open(folder / key, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600))
    except FileExistsError:
        return False
    stamps = []
    for path in folder.iterdir():
        if not re.fullmatch("[a-f0-9]{32}", path.name):
            continue
        try:
            router._private(path)
            info = path.lstat()
            if info.st_size == 0:
                stamps.append((info.st_mtime_ns, path.name, path, info))
        except (FileNotFoundError, ValueError):
            continue
    for _, name, path, info in sorted(stamps)[:max(0, len(stamps) - _MAX_RECEIPTS)]:
        try:
            if name != key and path.lstat() == info:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            continue
    return True


def _matured(item: evidence.MethodEvidence, refresh: frozenset) -> bool:
    # _load already revalidated the active v1 trial, independence, exact support and grant.
    # record_episode returns signals even on duplicate jobs. Require a row stored during this invocation.
    h, v = item.hypothesis, item.verification
    if h.measure.get("mode") == "method":
        # Scoped edit evidence read under this Stop's native grant. The credited later row must be the
        # triggering episode, recorded during this Stop. Original and older rows are never reauthorized.
        trigger = evidence._native.get()
        return bool(item.scoped and isinstance(trigger, _NativeStop) and trigger.refresh == refresh
                    and (h.provenance.get("within_session") or item.grew) and trigger.current() is True
                    and h.measure.get("signal") == _EDIT[0] and v.status == "eligible_for_trial"
                    and v.reason == "accepted" and not v.contrary_episodes and item.version == 1 and any(
                        hid == h.hypothesis_id and digest == v.evidence_digest and episode in v.supporting_episodes
                        and 0 < item.trial_started_at <= trigger.queued_at <= since
                        and any(r["role"] == "later" and r["episode"] == episode and r.get("at", 0) >= since
                                for r in item.rows)
                        for hid, digest, episode, since in refresh))
    return bool(h.provenance.get("within_session") and v.reason == "accepted" and any(
        hid == h.hypothesis_id and digest == v.evidence_digest and episode in v.supporting_episodes
        and any(r["episode"] == episode and r["at"] >= since for r in item.rows)
        for hid, digest, episode, since in refresh))


@dataclass(frozen=True, repr=False)
class _NativeStop:
    config: object
    queued_at: float
    stamp: str
    current: object
    refresh: frozenset | None = None

    def __call__(self, state, owner):
        config, queued_at, stamp = self.config, self.queued_at, self.stamp
        # The native script may be __main__. Load the same config in this module's type.
        cfg = evidence.hook._load(str(config.path), make_state=False)
        if (not cfg or cfg.root != config.root or cfg.project != config.project or cfg.engine_root != state / "engine"
                or type(queued_at) not in (int, float) or not 0 < queued_at <= time.time()
                or not isinstance(stamp, str) or not re.fullmatch("[0-9a-f]{64}", stamp)
                or (state / ledger.setup._METHOD_EXCERPTS).lstat().st_ctime > queued_at
                or self.current() is not True):
            raise ValueError
        grant = ledger.setup.method_excerpt_grant(state, owner, cfg)
        router._require(grant and grant[0] == stamp[:32])
        return grant[1]


def native_trigger(config, queued_at, stamp, current, *, refresh=None):
    """Keep the native recheck callback in this drain only. No serialized authority."""
    return _NativeStop(config, queued_at, stamp, current, refresh)


def run_pass(state: Path, source_root: Path, *, user_scope: str, authorized: bool, judge,
             refresh: frozenset | None = None, native=None) -> PassResult:
    trigger = (native if type(native) is _NativeStop and native.config.root == source_root
               and callable(native.current) and native.refresh == refresh else None)
    token = evidence._native.set(trigger)
    try:
        return _pass(state, source_root, user_scope=user_scope, authorized=authorized, judge=judge, refresh=refresh)
    finally:
        evidence._native.reset(token)


def _pass(state: Path, source_root: Path, *, user_scope: str, authorized: bool, judge,
          refresh: frozenset | None) -> PassResult:
    """Call from trusted local code outside all locks. judge is a caller-built, stateless, budgeted judge."""
    if authorized is not True:
        return PassResult("unauthorized")
    if not callable(judge):
        return PassResult("judge_unavailable")
    auth = dict(user_scope=user_scope, authorized=authorized)
    held = ledger.inventory(state, **auth)
    if held is None:
        return PassResult("no_grant")
    generation = held[0]
    try:
        import method_sources
        found = method_sources.discover(state, project=_project, **auth)
    except Exception:
        found = None
    if found is None:
        return PassResult("sources_unavailable")
    found = tuple(found)
    mine = [s for s, _ in found if router._same_dir(s.root, source_root)]
    views = [(s, v) for s, v in found if v is not None and not router._same_dir(s.root, source_root)]
    counts = dict(discovered=len(found))

    def candidate(ref):
        return method_sources.pair_candidate(state, ref, generation=generation, **auth)

    def taken(mine, other):
        # Existence hint only. _claim below stays the authority.
        key, stable = _pair_keys(user_scope, generation, [mine.snapshot, other.snapshot],
                                 [mine.versions, other.versions] if mine.edit or mine.within or other.within else None)
        if mine.edit and (reserved is None or stable in reserved or not _after_legacy(cutoff, mine, other)):
            return True
        return os.path.lexists(state / _DIR / key) or bool(stable and os.path.lexists(state / _DIR / stable))

    own = _load(mine, candidate)
    if refresh is not None:
        own = [entry for entry in own if _matured(entry[1], refresh)]
    if not own:
        return PassResult("source_ineligible", **counts)
    cutoff, reserved = 0.0, set()
    if any(entry[2] == _EDIT for entry in own) and any(view.edit for _, view in views):
        try:
            cutoff, reserved = _edit_index(_folder(state), generation)
        except evidence._UNAVAILABLE:
            reserved = None  # Do not displace command partners. The locked read below still decides.
    others = _load(_select(own, views, taken), candidate)
    ranked = _rank(own, others)
    counts.update(eligible=len(own) + len(others), compatible=len(ranked))
    if not ranked:
        return PassResult("no_candidate", **counts)
    try:
        folder = _folder(state)
        for _, (first, a), (second, b) in ranked:
            # A maturing source changes its snapshot. Keep refusals tied to the same two trial versions
            # across that change, in either order. The grant generation still bounds this owner's claims.
            edit = a.hypothesis.measure["mode"] == "method"
            within = any(item.hypothesis.provenance.get("within_session") for item in (a, b))
            key, stable = _pair_keys(user_scope, generation, [a.snapshot, b.snapshot],
                                     [_versions(item) for item in (a, b)] if within or edit else None)
            if edit:
                with ledger._owner(state, user_scope, authorized) as (_, _, current):
                    if current != generation:
                        return PassResult("grant_changed", **counts)
                    if _edit_claim(folder, generation, stable, key, a, b):
                        break
                continue
            if not _claim(folder, key):
                continue
            if stable and not _claim(folder, stable):
                (folder / key).unlink(missing_ok=True)
                continue
            break
        else:
            return PassResult("already_claimed", **counts)
    except evidence._UNAVAILABLE:
        return PassResult("receipts_unavailable", **counts)

    def release(status: str, review: str = "") -> PassResult:
        if edit:  # Only the existing confirmed zero-call exits reach release.
            try:
                with ExitStack() as stack:
                    evidence._router_lock(stack, state)
                    cutoff, claims = _edit_index(folder, generation)
                    if stable in claims:
                        (folder / key).unlink(missing_ok=True)
                        _save_edits(folder, generation, cutoff, claims - {stable})
            except evidence._UNAVAILABLE:
                return PassResult("receipts_unavailable", **counts)
            return PassResult(status, review=review, **counts)
        if stable:
            (folder / stable).unlink(missing_ok=True)
        (folder / key).unlink(missing_ok=True)
        return PassResult(status, review=review, **counts)

    held = ledger.inventory(state, **auth)
    if held is None or held[0] != generation:
        return release("grant_changed")
    for ref, item in ((first, a), (second, b)):
        now = candidate(ref)
        if now is None or now.snapshot != item.snapshot:
            return release("evidence_changed")
    if a.scoped or b.scoped:
        from mnemostack.learning.openai import _local_write_guard

        def basis_now():
            with ExitStack() as stack:
                left, right, digest = evidence._basis(stack, state, first, second, user_scope)
                router._require((left.snapshot, right.snapshot) == (a.snapshot, b.snapshot))
                return digest
        try:
            original = basis_now()
        except evidence._UNAVAILABLE:
            return release("evidence_changed")
        send = judge

        def judge(prompt):
            prior = _local_write_guard.get()

            def guard():
                if prior:
                    prior()
                if basis_now() != original:
                    raise PermissionError("source authority changed")

            guard()
            token = _local_write_guard.set(guard)
            try:
                return send(prompt)
            finally:
                _local_write_guard.reset(token)

    pair = evidence.review_pair(state, first, second, user_scope=user_scope, first_judge=judge, second_judge=judge)
    if pair.status != "reviewed":
        if pair.calls == 0 and pair.status in _RETRY:
            return release("review_negative", pair.status)
        return PassResult("review_negative", calls=pair.calls, review=pair.status, **counts)
    calls = pair.calls  # review_pair counts its own judge invocations, up to four.
    screen = "no_call"

    def once(prompt: str) -> str:
        nonlocal calls, screen
        if screen != "no_call" or calls >= 5:
            raise ValueError
        calls += 1
        screen = "unresolved"
        return judge(prompt)

    basis = dict(generation=generation, pair=pair, **auth)
    if ledger.screen(state, first, second, judge=once, **basis):
        screen = "cache_updated"
    # The screen grants nothing. Always re-read consent, source evidence and withdrawals.
    receipt = ledger.admit(state, first, second, **basis)
    if receipt and stable and not edit:
        (folder / stable).unlink(missing_ok=True)  # Exact snapshot remains claimed.
    return PassResult("admitted" if receipt else "admission_refused", calls=calls, review=pair.status,
                      admitted=receipt is not None, screen=screen, **counts)
