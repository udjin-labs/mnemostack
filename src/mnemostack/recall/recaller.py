"""High-level Recaller — orchestrates embedding + vector + BM25 + RRF fusion."""

from __future__ import annotations

import inspect
import logging
import re
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast

from ..embeddings.base import EmbeddingProvider
from ..embeddings.roles import EmbeddingSpaceError, SpaceGuard, embed_query_via
from ..observability import counter, histogram
from ..observability.recorder import get_recorder
from ..reranker_cache import RerankerCache
from ..vector.qdrant import Hit, VectorStore
from .bm25 import BM25, BM25Doc
from .deadline import (
    Deadline,
    abandoned_workers_full,
    get_deadline,
    isolate_results,
    start_deadline,
    submit_deadline_work,
    validate_deadline,
)
from .filters import payload_matches
from .fusion import reciprocal_rank_fusion
from .identity import memory_key
from .mca_prefilter import mca_prefilter as run_mca_prefilter
from .query_expansion import expand_query
from .tokens import TokenCounter, apply_token_budget
from .trace import RecallTrace, RetrieverTrace
from .validity import (
    filter_by_tenant,
    filter_by_validity,
    keep_payload,
    numeric_unit_for,
)

logger = logging.getLogger(__name__)


#: Fallback single-flight lock for recallers built without __init__; a
#: normally constructed recaller has its own, so a slow store behind one
#: recaller never delays another recaller's probe refresh.
_PROBE_LOCK = threading.Lock()

#: The "could not determine" warning is process-wide once: synthesis builds
#: short-lived recallers per call, and a per-instance flag would repeat it.
_PROBE_UNKNOWN_WARNED = False


class CrossTenantRecallError(RuntimeError):
    """A tenantless recall was refused over a multi-tenant collection.

    Raised by the fail-closed guard: the collection holds more than one
    ``tenant_id`` and neither the call nor the recaller names a tenant, so
    proceeding would search every tenant at once. Scope the recall
    (``tenant=...`` / ``Recaller(default_tenant=...)`` / ``MNEMOSTACK_TENANT``)
    or, for deliberate cross-tenant tooling operating inside the trust
    boundary, construct the recaller with ``allow_cross_tenant=True``.

    Contract: the guard describes a recaller AS CONFIGURED. What it probes —
    the arms, the own vector store and in-memory BM25 corpus, and the tenant
    sets of in-memory corpora, captured when they are built — is fixed at
    construction; replacing a recaller's internals afterwards (``bm25``,
    ``retrievers``, ``vector``, ``embedding``) or mutating a corpus in place
    is not covered. Build a new Recaller for a different configuration.
    A graph arm is probed like a collection, through the ``tenant`` values
    on the nodes it reads. A ``sources`` filter in ``synthesize`` does not
    narrow the probe of a recaller wrapped in a QueryExpander — it probes
    every wrapped arm (a refusal, never a leak); filter before wrapping.
    """

if TYPE_CHECKING:
    from ..llm.base import LLMProvider
    from .retrievers import Retriever


#: The built-in retriever names whose metric series predate configurable arm
#: names — these pass through verbatim so existing dashboards keep their
#: identifiers. A CLOSED set on purpose: it is what makes the encoded
#: namespace below provably disjoint from the passthrough one.
_LITERAL_METRIC_NAMES = frozenset(
    {"vector", "bm25", "sparse", "memgraph", "temporal", "hyde", "mca"}
)


def _metric_name(retriever_name: str) -> str:
    """Retriever name as a metric-identifier component. Arm names derive from
    operator-configured payload fields (and the public ``name=`` override
    accepts any non-empty string), so characters outside the Prometheus
    identifier grammar must not reach the metric name — a colon
    (for example, "bm25:title") is reserved for recording rules, a slash would be
    rejected by the scrape outright.

    The mapping is injective by construction, in two DISJOINT namespaces:
    the closed set of built-in names passes through verbatim (historical
    series keep their identifiers), and every other name — valid characters
    or not — is escape-encoded under an ``arm_`` prefix (``_`` doubles,
    other invalid characters become ``_xx`` per UTF-8 byte). No built-in
    name starts with ``arm_``, and the escape encoding is itself injective,
    so two distinct retriever names can never share a series — which plain
    substitution, truncated hashes, and verbatim-passthrough-of-anything-
    valid all failed to guarantee. Only the metric identifier changes;
    weights/traces/degraded keep the exact name."""
    if retriever_name in _LITERAL_METRIC_NAMES:
        return retriever_name
    out: list[str] = ["arm_"]
    for ch in retriever_name:
        if ch == "_":
            out.append("__")
        elif ch.isascii() and ch.isalnum():
            out.append(ch)
        else:
            out.extend(f"_{b:02x}" for b in ch.encode("utf-8"))
    return "".join(out)


def _validity_active(include_invalidated: bool, as_of: str | None) -> bool:
    """Whether recall will drop hits for validity (default-hide or point-in-time)."""
    return (not include_invalidated) or (as_of is not None)


def _push_hide_invalidated(include_invalidated: bool, as_of: str | None) -> bool:
    """Whether the default hide-invalidated view can be pushed into Qdrant.

    Only for the plain default view: hiding invalidated AND not point-in-time.
    ``as_of`` recall keeps its bare-date-safe filtering client-side (see
    ``qdrant._hide_invalidated_condition``). The client-side ``filter_by_validity``
    stays the backstop either way, so this is purely an efficiency push-down.
    """
    return (not include_invalidated) and (as_of is None)


def _fetch_limit(base: int, include_invalidated: bool, as_of: str | None) -> int:
    """Retriever search limit, over-fetched when a validity filter is active.

    The filter drops stale/out-of-window hits *after* each retriever's bounded
    search, so without over-fetching a top-N full of invalidated hits could
    hide current ones just past the window (rank N+1). Fetch a wider pool so
    enough valid candidates survive the filter.
    """
    if _validity_active(include_invalidated, as_of):
        return max(base * 3, base + 40)
    return base


# `memory_key` is imported above and re-exported by that import alone: the
# rule lives in a leaf module because `recaller` imports `fusion`, so a rule
# in either would make the other a cycle. Every existing
# `from .recaller import memory_key` keeps working.


def _takes_search_keyword(retriever: Any, keyword: str) -> bool:
    """Check both the capability marker and the search signature.

    The class marker alone is not enough: a subclass written before the
    marker existed inherits it, and its own ``search`` has the old signature.
    """
    if not getattr(retriever, f"accepts_{keyword}", False):
        return False
    try:
        parameters = inspect.signature(retriever.search).parameters.values()
    except (TypeError, ValueError):
        return keyword == "recall_scope"
    return any(
        p.kind is p.VAR_KEYWORD
        or (
            p.name == keyword
            and (keyword == "recall_scope" or p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
        )
        for p in parameters
    )


def is_floor_extra(result: Any) -> bool:
    """Whether this result is on the page only because the floor put it there.

    True while the score the floor stamped is still the score the result
    carries. Anything that rescores it — a pipeline stage, a reranker, a
    cross-query fusion — makes the two disagree, and the claim retires
    without anyone having to notice that a re-ranking happened. That was
    the unanswerable question (#169): a flag needs clearing, and the two
    available proxies for "was this re-ranked" both lie. "A pipeline
    object exists" lies because a pipeline can be composed entirely of
    non-scoring stages; "a reranker exists" lies because
    `apply_rerank_safe` is fail-open, so a reranker that raised leaves one
    configured and nothing reranked.

    Errs conservative: a stage that re-ranks without changing this result's
    score leaves the claim standing, which costs the result a vote in a
    weak-recall merge but never lets a guaranteed extra outrank a genuine
    hit.
    """
    stamped = getattr(result, "floor_score", None)
    return stamped is not None and stamped == getattr(result, "score", None)


@dataclass
class RecallResult:
    """Unified result from hybrid recall.

    Contains merged ranking + which sources contributed + fused score.

    The ``id`` field is a stable, citable identifier for the underlying chunk.
    For most retrievers it is derived from chunk content (e.g. a UUID-shaped
    content hash) and is therefore consistent across recall invocations and
    across processes as long as the chunk itself does not change. Callers may
    use it as a citation handle (``[id:<...>]``) and later resolve it back to
    the full record via storage-specific helpers.

    ``floor_score`` records what the vector floor stamped on a result it
    APPENDED — one that reaches the caller because the floor guarantees
    it, not because the ranking chose it. Ask ``is_floor_extra`` rather
    than reading the field: the answer is "the floor put it here AND
    nothing has rescored it since", which is a fact about the pair, not
    about a flag. Deliberately an attribute rather than payload: consumers
    that treat a result list as a ranking need it, clients do not.

    The ``sources`` list records which retrievers contributed this result
    (e.g. ``['bm25', 'vector']``) and is useful for observability and for
    rendering compact result indexes.
    """

    id: str | int
    text: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)  # ['bm25', 'vector']
    #: The score the vector floor stamped when it APPENDED this result,
    #: or None if the floor never did. Read it through `is_floor_extra`,
    #: never on its own: the pair (this, `score`) is what carries the
    #: meaning, because the moment anything rescores the result the two
    #: stop matching and the claim expires by itself. That is the whole
    #: point — a plain flag has to be cleared by someone who knows a
    #: re-ranking happened, and nothing on the recall path knows that.
    #:
    #: At the TAIL of this dataclass on purpose: positional construction
    #: of a RecallResult is common, so a field inserted above would
    #: silently land someone's `sources` in a float.
    floor_score: float | None = None
    #: What the ranking stages recorded about this result (freshness,
    #: dampened, q_value, ...). Kept apart from `payload`, which holds the
    #: client's stored metadata. Added after `floor_score` for the same
    #: positional-construction reason.
    annotations: dict[str, Any] = field(default_factory=dict)
    #: Payload keys the annotation helper wrote itself, so it may update
    #: them again without ever replacing a client value.
    _annotation_payload_keys: tuple[str, ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )

    def __post_init__(self) -> None:
        # dataclasses.replace must isolate mutable annotation state too.
        self.annotations = deepcopy(self.annotations)



_SCHEMA_FIELD_DEFAULTS = (
    ("text_key", "text"),
    ("timestamp_key", "timestamp"),
    ("timestamp_format", "iso"),
)


def derive_payload_schema(
    retrievers: list[Any] | None,
    fields: tuple[str, ...] = ("text_key", "timestamp_key", "timestamp_format"),
) -> dict[str, str]:
    """The payload-schema fields declared by ``retrievers`` (only ``fields``).

    Each field resolves INDEPENDENTLY: a retriever whose attribute equals the
    standard default has simply not declared that field (a BM25Retriever
    always carries ``timestamp_key="timestamp"``), so list order can never
    mask another retriever's foreign schema. Two retrievers declaring
    DIFFERENT non-default values for one field is ambiguous — that raises,
    directing the caller to pass the field explicitly. A field the caller
    already set explicitly should be omitted from ``fields`` — an explicit
    choice resolves any retriever disagreement.
    """
    out: dict[str, str] = {}
    for field_name, default in _SCHEMA_FIELD_DEFAULTS:
        if field_name not in fields:
            continue
        declared = {
            v
            for r in retrievers or []
            if (v := getattr(r, field_name, None)) is not None and v != default
        }
        if len(declared) > 1:
            raise ValueError(
                f"retrievers declare conflicting {field_name} values "
                f"{sorted(declared)}; pass {field_name}= explicitly on the Recaller"
            )
        out[field_name] = declared.pop() if declared else default
    return out


def tenant_probe_sources_of(vector: Any, retrievers: list[Any]) -> list[Any]:
    """Every distinct store a fail-closed tenant probe must ask for a search
    over ``vector`` and ``retrievers``: the vector store and each arm's
    (``vector_store``, or a ``tenant_probe_store`` the arm declares — an
    in-memory BM25 corpus declares its own documents). Exactly the data the
    search reads — no more (asking an unrelated collection would refuse a
    safe search), no less (any one holding several tenants, or two holding
    one different tenant each, makes a tenantless search cross-tenant)."""
    candidates = [vector]
    for r in retrievers:
        candidates.append(getattr(r, "vector_store", None))
        candidates.append(getattr(r, "tenant_probe_store", None))
    sources: list[Any] = []
    seen: set[int] = set()
    for store in candidates:
        if store is None or id(store) in seen:
            continue
        if hasattr(store, "tenant_sample") or hasattr(store, "distinct_tenant_count"):
            seen.add(id(store))
            sources.append(store)
    return sources


def _graph_component(source: Any) -> Any:
    """The graph component behind a graph tenant probe, else None."""
    from .retrievers import _GraphTenantProbe

    return source._component if isinstance(source, _GraphTenantProbe) else None


def probe_tenant_sources(sources: list[Any]) -> tuple[bool | str, frozenset[int]]:
    """The verdict :func:`classify_tenant_sources` gives, plus the ids of the
    graph components among ``sources`` that answered conclusively in this
    very probe — the graphs a tenantless read may touch under this verdict
    (see :func:`graph_read_ok`)."""
    if not sources:
        return "none", frozenset()
    union: set[tuple[type, Any]] = set()
    unknown = False
    verified: set[int] = set()
    for source in sources:
        sample = tenant_union([source])
        if sample is None:
            unknown = True
            continue
        component = _graph_component(source)
        if component is not None:
            verified.add(id(component))
        if sample is True:
            return True, frozenset(verified)
        union |= sample
        if len(union) >= 2:
            return True, frozenset(verified)
    return ("unknown" if unknown else False), frozenset(verified)


def graph_read_ok(retriever: Any, verdict: Any, verified: frozenset[int]) -> bool:
    """Whether ``retriever`` may be searched without a tenant under a probe's
    ``verdict``. Any arm but a graph arm is governed by the verdict alone. A
    graph arm is read only when the verdict proved everything the search
    reads single-tenant (False) AND its graph answered that same probe: a
    graph that was down when the verdict was taken, or a verdict left
    undetermined by any store, keeps the graph out, so it can never come
    back between the probe and the read and be searched across tenants."""
    component = _graph_component(getattr(retriever, "tenant_probe_store", None))
    if component is None:
        return True
    return verdict is False and id(component) in verified


def classify_tenant_sources(sources: list[Any]) -> bool | str:
    """True = two or more distinct tenants across ``sources``, False = at most
    one, "none" = nothing to probe, "unknown" = some source could not answer
    and the rest do not already prove several tenants. Neither "none" nor
    "unknown" fails closed: the guard exists for data it can inspect."""
    if not sources:
        return "none"
    union = tenant_union(sources)
    if union is True:
        return True
    return "unknown" if union is None else False


def tenant_union(sources: list[Any]) -> set[tuple[type, Any]] | Literal[True] | None:
    """The tenants ``sources`` hold, as typed values: True once two distinct
    ones are proven, None when some source could not answer and the rest do
    not prove two, else the (at most one-element) set of ``(type, value)``."""
    union: set[tuple[type, Any]] = set()
    unknown = False
    for store in sources:
        try:
            if hasattr(store, "tenant_sample"):
                sample = store.tenant_sample()
            else:
                n = store.distinct_tenant_count()
                if hasattr(n, "close"):  # an async store's coroutine
                    n.close()
                    n = None
                # A count cannot be unioned: each tenant of an unknown id
                # gets a unique marker, so two such stores count as two.
                sample = None if n is None else {object() for _ in range(min(n, 2))}
        except Exception:
            sample = None
        if hasattr(sample, "close"):  # an async store on the sync path
            sample.close()
            sample = None
        if sample is None:
            unknown = True
            continue
        # A source returning two values has already proven them distinct
        # (the server's typed equality, or the docs probe's own dedup) —
        # conclusive even if a value is unhashable here.
        if len(sample) >= 2:
            return True
        # Typed identity, as Qdrant compares tenant values: true != 1.
        try:
            union |= {(type(v), v) for v in sample}
        except TypeError:
            unknown = True
            continue
        if len(union) >= 2:
            return True
    return None if unknown else union


def refuse_tenantless(
    retrievers: list[Any], *, allow_cross_tenant: bool = False
) -> tuple[bool | str, frozenset[int]]:
    """The fail-closed guard for a tenantless search over ``retrievers`` that
    does not go through a Recaller (synthesis over directly supplied arms):
    same verdicts, same refusal, same once-per-process warning — without
    constructing a Recaller, whose schema derivation has nothing to do with
    tenancy and can fail on its own. Returns the verdict and the graphs it
    verified, for :func:`graph_read_ok`."""
    if allow_cross_tenant:
        return "allowed", frozenset()
    verdict, verified = probe_tenant_sources(tenant_probe_sources_of(None, retrievers))
    if verdict == "unknown":
        Recaller._warn_probe_unknown()
    if verdict is True:
        raise CrossTenantRecallError(
            "search without a tenant over multi-tenant data: the searched "
            "stores (collections, graph) hold several tenants. Scope the search "
            "(tenant=...) — or, for deliberate cross-tenant tooling, pass "
            "allow_cross_tenant=True."
        )
    return verdict, verified


class Recaller:
    """Hybrid recall: BM25 + semantic search + RRF fusion.

    Does not include reranker or answer layer — those are separate, optional stages.
    Use this directly for raw hybrid retrieval, or wrap it in higher-level pipelines.

    Usage:
        recaller = Recaller(
            embedding_provider=gemini_provider,
            vector_store=qdrant_store,
            bm25_docs=[BM25Doc(...), ...],
        )
        results = recaller.recall("query", limit=10)
    """

    #: Class-level defaults so instances built without __init__ (test fakes,
    #: __new__-style construction) still read the standard schema.
    text_key = "text"
    timestamp_key = "timestamp"
    timestamp_format = "iso"
    #: Space-guard defaults for the same construction style; the class-level
    #: lock only serializes lazy guard-list creation, which is idempotent.
    #: Entries are (retriever | None, guard) — None marks the recaller's own
    #: legacy pair; the retriever handle lets a request skip guards of arms
    #: ineligible for it (e.g. tenant-incapable arms under a tenant).
    _space_guards: list[tuple[Any, SpaceGuard]] | None = None
    _space_lock = threading.Lock()

    # Default weight profiles per detected query shape. Picked conservatively
    # so that switching `adaptive_weights=True` cannot lower recall@K by more
    # than 1-2 percentage points on mixed workloads in our measurements, while
    # materially improving the cases the profile targets.
    _WEIGHT_PROFILES: dict[str, dict[str, float]] = {
        # Queries mentioning specific IP / port / version / UUID / ID markers.
        # Exact-token retrievers (BM25, graph with structural matches) are
        # more reliable than pure vector similarity here.
        "exact_token": {"bm25": 1.4, "memgraph": 1.4, "vector": 1.0, "temporal": 0.9},
        # Queries with a when/date shape. The temporal retriever is date-aware
        # — let it lead, but don't zero out the others (dates often require
        # entity context too).
        "temporal": {"temporal": 1.4, "vector": 1.0, "bm25": 1.0, "memgraph": 1.0},
        # Queries asking about a person by name, handle, or numeric contact ID.
        # Graph lookups are authoritative in that case.
        "person": {"memgraph": 1.5, "vector": 1.0, "bm25": 1.0, "temporal": 0.9},
        # Fall-through — classical equal-weight RRF.
        "general": {},
    }

    # Heuristics for picking a profile. Intentionally light (regex + word-
    # boundary scan) so that wrapping the call in adaptive-weights mode costs
    # almost nothing. Markers are matched as whole words to avoid false-positives
    # like "pipeline" → "ip" or "important" → "port".
    _EXACT_TOKEN_RE = re.compile(
        r"\b\d{1,3}(?:\.\d{1,3}){3}\b|"  # IPv4
        # port / numeric code; a bare year is not one, a year inside a date is
        r"\b(?!(?:19|20)\d{2}\b(?![-./]\d))\d{4,5}\b|(?<=\d[-./])(?:19|20)\d{2}\b|"
        r"\b\d{4}\.\d+\.\d+\b|"  # version
        r"\b[A-Za-z]+[-_]\d+[A-Za-z0-9-]*\b"  # id/code
    )
    _EXACT_MARKERS = {"ip", "порт", "port", "версия", "version", "uuid", "api"}
    _PERSON_MARKERS = {
        "кто",
        "who",
        "telegram",
        "handle",
        "username",
        "contact",
        "контакт",
    }
    _TEMPORAL_MARKERS = {
        "когда",
        "when",
        "дата",
        "date",
        "вчера",
        "yesterday",
        "сегодня",
        "today",
        "завтра",
        "tomorrow",
    }

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        bm25_docs: list[BM25Doc] | None = None,
        rrf_k: int = 60,
        retrievers: list[Retriever] | None = None,
        retriever_weights: dict[str, float] | None = None,
        adaptive_weights: bool = False,
        query_expansion: bool = False,
        expansion_llm: LLMProvider | None = None,
        fallback_threshold: float = 0.35,
        mca_prefilter: bool = False,
        vector_floor: int = 0,
        text_key: str | None = None,
        timestamp_key: str | None = None,
        timestamp_format: str | None = None,
        default_tenant: str | None = None,
        allow_cross_tenant: bool = False,
        overall_deadline: float | None = None,
    ):
        """Two modes:

        1. Legacy constructor (backward compat): embedding_provider + vector_store
           (+ optional bm25_docs). Fuses Vector + BM25 via RRF.
        2. Retrievers mode: pass `retrievers=[...]` with any number of
           Retriever instances (Vector, BM25, Memgraph, Temporal, custom).
           All are fused via RRF. This matches the legacy enhanced-recall.py
           architecture where Memgraph and Temporal are first-class RRF
           sources, not post-stages.

        Three weight modes, in priority order:

        - **`retriever_weights=dict(...)`** — static override. Always applied.
        - **`adaptive_weights=True`** — per-query shape detection: if the
          query looks like an exact-token / person / temporal question, lift
          the retrievers that are authoritative for that shape (e.g. graph
          and BM25 for numeric IDs, temporal for "when did X happen").
          Falls back to classical equal-weight RRF on general queries.
        - **neither set** — classical equal-weight RRF.

        `vector_floor` protects the strongest raw-vector candidates from being
        lost in later ordering stages. When enabled, the top-N vector candidates
        are appended after the otherwise final result set if they are missing,
        preserving existing order and deduplicating by id. This can extend the
        returned list beyond the requested top-K instead of replacing reranked
        winners. The default `vector_floor=0` is a strict no-op.

        `overall_deadline` is an optional positive finite budget in seconds,
        shared across retrieval and subsequent stages through the request trace.
        None disables it. Expiry keeps completed results; synchronous work
        already running may finish in the background.

        Static weights win over adaptive when both are given: operators who
        have already tuned their workload shouldn't be overridden implicitly.
        """
        self.overall_deadline = validate_deadline(overall_deadline)
        self.embedding = embedding_provider
        self.vector = vector_store
        self.bm25 = BM25(bm25_docs) if bm25_docs else None
        # The own corpus is read by tenantless recalls (legacy BM25) and by the
        # MCA prefilter: it answers the tenant probe from its own documents.
        from .retrievers import _DocsTenantProbe

        self._bm25_probe = _DocsTenantProbe(bm25_docs) if bm25_docs else None
        self.rrf_k = rrf_k
        self.retrievers = retrievers or []
        self.retriever_weights = dict(retriever_weights) if retriever_weights else {}
        self.adaptive_weights = adaptive_weights
        self.query_expansion = query_expansion
        self.expansion_llm = expansion_llm
        # Retained for constructor/attribute compatibility. Fallback is
        # triggered by an empty vector arm, not this legacy threshold.
        self.fallback_threshold = fallback_threshold
        self.mca_prefilter_enabled = mca_prefilter
        self.vector_floor = max(0, int(vector_floor))
        # Tenant scope resolved at construction: every recall that does not
        # name a tenant explicitly runs under this one. Set it from
        # MNEMOSTACK_TENANT / recall.tenant via the config layer so a consumer
        # cannot "forget the argument" per call.
        # A blank tenant is no tenant — see normalize_tenant.
        from ..config import normalize_tenant

        self.default_tenant = normalize_tenant(default_tenant)
        # Deliberate cross-tenant tooling only. This is NOT a security control:
        # whoever constructs a Recaller holds the store credentials and can
        # query the store directly — the guard exists to turn an honest
        # misconfiguration into a loud error, not to stop an insider.
        self.allow_cross_tenant = allow_cross_tenant
        #: Multi-tenant probe cache. Every verdict expires after
        #: `_PROBE_TTL_S`: a long-lived process must notice a second tenant
        #: ingested after startup, a transient probe failure must not disable
        #: the guard for the process lifetime, and a tenant removed with
        #: tenant-rm must stop refusing recalls without a restart. A known
        #: multi-tenant verdict is cleared only by a conclusive probe.
        self._multi_tenant_probe: bool | str | None = None
        self._probe_at: float = 0.0
        self._probe_lock = threading.Lock()
        #: Arms already warned about being skipped under a tenant scope —
        #: one warning per (recaller, arm), not one per recall.
        self._tenant_skip_warned: set[str] = set()
        # Payload schema for the legacy vector paths, the in-memory filter
        # mirrors, and the post-pipeline backstop. When omitted, the schema
        # DECLARED by retrievers-mode sources applies, resolved per-field so
        # list order can't mask a foreign schema (see derive_payload_schema).
        # Explicit arguments always win.
        missing = tuple(
            name
            for name, val in (
                ("text_key", text_key),
                ("timestamp_key", timestamp_key),
                ("timestamp_format", timestamp_format),
            )
            if not val
        )
        derived = derive_payload_schema(retrievers, missing) if missing else {}
        self.text_key = text_key or derived.get("text_key", "text")
        self.timestamp_key = timestamp_key or derived.get("timestamp_key", "timestamp")
        self.timestamp_format = timestamp_format or derived.get("timestamp_format", "iso")
        self._query_expansion_cache = RerankerCache()
        # Recall-side embedding-space compatibility: one revalidating guard
        # per distinct (store, provider) pair, built lazily on the first
        # vector recall. A determined incompatibility is re-raised on EVERY
        # recall until it ages out and rechecks (silent degradation is the
        # failure mode this exists to prevent).
        self._space_guards: list[SpaceGuard] | None = None
        self._space_lock = threading.Lock()

    def _ensure_space_compat(self, tenant: str | None = None) -> None:
        """Fail loud when the query and stored vectors would come from
        different embedding spaces.

        A profile-transformed query against vectors from another space — or
        stamped with a different fingerprint — degrades retrieval with no
        error at all; that silent failure mode is exactly what the space
        fingerprints exist to prevent, so recall refuses instead. The
        verdict is cached and REVALIDATED after a bounded interval, so a
        collection recreated under a different configuration — or healed by
        a correct reindex — is noticed by a long-lived server without a
        restart.

        Deliberately guards only the recaller's OWN (vector, embedding)
        pair, and only on paths that actually USE it: retrievers-mode
        recall never touches the legacy pair (a CLI construction passes the
        same provider/store to both the Recaller and its arms, and the arm
        may legitimately return before any vector work), so there the arms
        enforce compatibility themselves inside ``search()`` — after their
        own early returns and request-eligibility skips — and their
        :class:`EmbeddingSpaceError` propagates out of the retrieval loop
        instead of being degraded away. ``search_many`` always queries the
        own pair directly, so it always guards.
        """
        del tenant  # eligibility is enforced where arms run, not here
        if self._space_guards is None:
            with self._space_lock:
                if self._space_guards is None:
                    entries: list[tuple[Any, SpaceGuard]] = []
                    # getattr: instances built without __init__ (documented
                    # test-fake pattern) may lack these attributes.
                    own_store = getattr(self, "vector", None)
                    own_emb = getattr(self, "embedding", None)
                    if own_store is not None and own_emb is not None:
                        entries.append((None, SpaceGuard(own_store, own_emb)))
                    self._space_guards = entries
        for _owner, guard in self._space_guards:
            guard.ensure()

    def _vector_filters(self, filters: dict[str, Any] | None) -> dict[str, Any] | None:
        """Caller filters with the timestamp condition converted into the
        collection's own domain (see ``convert_timestamp_filter``) — the
        legacy vector paths talk to Qdrant directly, so an ISO bound over a
        numeric field would otherwise silently match nothing."""
        from .retrievers import convert_timestamp_filter

        return convert_timestamp_filter(
            filters,
            timestamp_key=self.timestamp_key,
            timestamp_format=self.timestamp_format,
        )

    # --- adaptive weight helpers ---

    @classmethod
    def _detect_query_shape(cls, query: str) -> str:
        q_lower = query.lower()
        # Word-boundary tokens for marker matching
        tokens = set(re.findall(r"[\w@]+", q_lower))
        if cls._EXACT_TOKEN_RE.search(q_lower) or tokens & cls._EXACT_MARKERS:
            return "exact_token"
        # Telegram-style @handle is a person signal too
        if (tokens & cls._PERSON_MARKERS) or re.search(r"@\w+", q_lower):
            return "person"
        if tokens & cls._TEMPORAL_MARKERS:
            return "temporal"
        return "general"

    def _weight_for(self, retriever_name: str, query: str) -> float:
        # Static override wins — explicit is explicit.
        if retriever_name in self.retriever_weights:
            return float(self.retriever_weights[retriever_name])
        if not self.adaptive_weights:
            return 1.0
        shape = self._detect_query_shape(query)
        profile = self._WEIGHT_PROFILES.get(shape, {})
        return float(profile.get(retriever_name, 1.0))

    async def recall_async(
        self,
        query: str,
        limit: int = 10,
        vector_limit: int = 20,
        bm25_limit: int = 20,
        filters: dict[str, Any] | None = None,
        *,
        trace: RecallTrace | None = None,
        token_budget: int | None = None,
        token_counter: TokenCounter | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
    ) -> list[RecallResult]:
        """Async wrapper around `recall`.

        Default implementation runs the sync path in a worker thread so event
        loops (FastAPI / asyncio services) are not blocked by embedding calls,
        Qdrant HTTP, Memgraph Bolt, or CPU-bound BM25. When mnemostack grows
        native-async retrievers this can switch to real concurrent gathering;
        the public signature stays stable.
        """
        import asyncio

        return await asyncio.to_thread(
            self.recall,
            query,
            limit,
            vector_limit,
            bm25_limit,
            filters,
            trace=trace,
            token_budget=token_budget,
            token_counter=token_counter,
            include_invalidated=include_invalidated,
            as_of=as_of,
            tenant=tenant,
        )

    def tenant_probe_sources(self) -> list[Any]:
        """Every distinct store this recaller's fail-closed tenant probe must
        ask — see :func:`tenant_probe_sources_of`.

        The recaller's own ``vector`` store counts only when a recall can
        actually search it: in legacy mode (no arms), or in retrievers mode
        with an embedding provider — the low-confidence vector fallback then
        searches it directly. Without an embedding, retrievers mode never
        touches it, and probing it would refuse a safe recall."""
        retrievers = getattr(self, "retrievers", None) or []
        vector = getattr(self, "vector", None)
        if retrievers and getattr(self, "embedding", None) is None:
            vector = None
        sources = tenant_probe_sources_of(vector, retrievers)
        # The own BM25 corpus is searched in legacy mode (no arms) and by the
        # MCA prefilter; in retrievers mode without MCA nothing reads it.
        if self._bm25_probe is not None and (
            not retrievers or getattr(self, "mca_prefilter_enabled", False)
        ):
            sources.append(self._bm25_probe)
        return sources

    def _probe_multi_tenant(self, sources: list[Any] | None = None) -> bool | str:
        """Classify what a tenantless search would read — see
        :func:`classify_tenant_sources`."""
        return classify_tenant_sources(
            self.tenant_probe_sources() if sources is None else sources
        )

    _PROBE_TTL_S = 60.0
    # Class-level defaults so an instance built without __init__ (tests and
    # subclasses construct via Recaller.__new__) still has a complete tenant
    # state. The mutable skip-warn set is created lazily per instance.
    default_tenant: str | None = None
    allow_cross_tenant: bool = False
    _multi_tenant_probe: bool | str | None = None
    _probe_at: float = 0.0
    #: (verdict, ids of the graphs that verdict's probe heard from).
    _graph_gate: tuple[Any, frozenset[int]] = (None, frozenset())
    _probe_lock: threading.Lock = _PROBE_LOCK
    _bm25_probe: Any = None

    def _effective_tenant(self, tenant: str | None) -> str | None:
        """The tenant a search actually runs under: the explicit per-call one,
        else the construction-time default. Every public search surface
        resolves through here, so a default can never apply to one entry
        point and not another."""
        # A per-call tenant is an IDENTITY (under auth: the key's principal),
        # never rewritten: stripping "acme " to "acme" would read another
        # tenant's data, and turning " " into "no tenant" would fall back to
        # the configured default. A blank one is refused instead.
        if isinstance(tenant, str) and not tenant.strip():
            raise CrossTenantRecallError(
                "blank tenant: a recall scoped to an empty or whitespace-only "
                "tenant is refused rather than treated as unscoped or as the "
                "configured default"
            )
        return tenant if tenant is not None else self.default_tenant

    @staticmethod
    def _warn_probe_unknown() -> None:
        """Once per process: the tenant probe could not answer, so a
        tenantless search is not guarded."""
        global _PROBE_UNKNOWN_WARNED
        if _PROBE_UNKNOWN_WARNED:
            return
        _PROBE_UNKNOWN_WARNED = True
        logger.warning(
            "recall: could not determine whether the stores it reads "
            "(collections, graph) hold several tenants (the tenant probe "
            "failed); tenantless recall of the collections is NOT guarded, and "
            "a graph arm is left out until a probe succeeds. If the data is "
            "shared, scope recalls with a tenant "
            "(MNEMOSTACK_TENANT / recall.tenant) — after stamping existing "
            "points with `mnemostack tenant-migrate`, or the scope will hide them."
        )

    def _guard_tenantless_recall(self, sources: list[Any] | None = None) -> None:
        """Fail closed: refuse a tenantless recall over a collection that
        verifiably holds several tenants. See :class:`CrossTenantRecallError`
        for who this protects (misconfigured consumers) and who it does not
        (holders of the store credentials).

        ``sources`` narrows the probe to exactly the stores an operation
        reads (``search_many`` reads only the recaller's own vector store):
        probing a collection the operation never touches would refuse a safe
        search. A narrowed probe is not cached — it serves rare paths, and
        the cache belongs to the full-recall answer."""
        if self.allow_cross_tenant:
            return
        if sources is not None:
            verdict = self._probe_multi_tenant(sources)
            if verdict == "unknown":
                self._warn_probe_unknown()
            if verdict is True:
                raise CrossTenantRecallError(
                    "search without a tenant over a multi-tenant collection: "
                    "the collection holds several tenant_id values. Scope the "
                    "search (tenant=..., Recaller(default_tenant=...), "
                    "MNEMOSTACK_TENANT or recall.tenant) — or, for deliberate "
                    "cross-tenant tooling, construct with allow_cross_tenant=True."
                )
            return
        def _stale() -> bool:
            return (
                self._multi_tenant_probe is None
                or time.monotonic() - self._probe_at >= self._PROBE_TTL_S
            )

        def _refresh() -> None:
            if not _stale():  # another thread may have refreshed meanwhile
                return
            verdict, verified = probe_tenant_sources(self.tenant_probe_sources())
            # Only a CONCLUSIVE answer clears a known multi-tenant
            # verdict: a failed refresh (timeout, error) keeps the
            # refusal and is retried after the next TTL, instead of
            # reopening tenantless cross-tenant recall.
            if not (self._multi_tenant_probe is True and verdict == "unknown"):
                self._multi_tenant_probe = verdict
            # The graph gate reads verdict and verified graphs as ONE
            # object, so it never pairs a new set with an old verdict.
            self._graph_gate = (self._multi_tenant_probe, verified)
            # Publish the verdict BEFORE marking the cache fresh: a
            # reader that sees a fresh timestamp skips the lock, and
            # must never pair it with the previous verdict.
            self._probe_at = time.monotonic()
            if self._multi_tenant_probe == "unknown":
                self._warn_probe_unknown()

        if _stale():
            with self._probe_lock:
                _refresh()
        if self._multi_tenant_probe is True:
            raise CrossTenantRecallError(
                "recall without a tenant over multi-tenant data: the stores it "
                "reads (collections, graph) hold several tenants, and a tenantless "
                "recall would search all of them at once. Scope the recall "
                "(tenant=..., Recaller(default_tenant=...), MNEMOSTACK_TENANT "
                "or recall.tenant in the config) — or, for deliberate "
                "cross-tenant tooling, construct with allow_cross_tenant=True."
            )

    def recall(
        self,
        query: str,
        limit: int = 10,
        vector_limit: int = 20,
        bm25_limit: int = 20,
        filters: dict[str, Any] | None = None,
        *,
        trace: RecallTrace | None = None,
        token_budget: int | None = None,
        token_counter: TokenCounter | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
    ) -> list[RecallResult]:
        """Run hybrid recall and return fused top-K results.

        Pass a fresh `RecallTrace` to capture per-retriever ranked lists, the
        fused order, and degradation tags for this call. Results are identical
        with or without a trace.

        `token_budget` trims the fused list to the ranked prefix whose total
        text tokens fit the budget (see `apply_token_budget`); `token_counter`
        overrides the default dependency-free estimator. When post-processing
        reorders results afterwards (pipeline/reranker), pass the budget to
        `recall_flow` instead so it trims the final order, not this one.

        `include_invalidated` / `as_of` control validity: by default recall
        drops invalidated facts (those with an `invalidated_at` payload key).
        `include_invalidated=True` keeps them; `as_of="<iso>"` instead returns
        facts valid at that world-time instant (see `filter_by_validity`). The
        filter runs before `token_budget`, so the budget applies to the facts
        that actually survive. Because it drops hits after the fused top-K cut,
        heavy invalidation can shrink the result below `limit`; `recall_flow`'s
        candidate pool of max(3 * limit, 30), when a pipeline is supplied,
        absorbs this in practice.
        """
        trace = start_deadline(self, trace)
        counter("mnemostack.recall.calls", 1)
        # Construction-time scope applies whenever the call does not name a
        # tenant itself; an explicit per-call tenant always wins.
        tenant = self._effective_tenant(tenant)
        if tenant is None:
            deadline = get_deadline(trace)
            if deadline is None:
                self._guard_tenantless_recall()
            else:
                def guard():
                    self._guard_tenantless_recall()
                    return True

                if not deadline.run(guard, False):
                    cast(RecallTrace, trace).mark("recall:deadline")
                    return []
        # Mutable state scoped to THIS public recall, handed to retrievers
        # advertising `accepts_recall_scope`. Query expansion re-runs every
        # retriever once per variant — state that must span the whole recall
        # (the graph arm's probe budget/circuit breaker: one store failure
        # per recall, not per variant) lives here instead of per-search.
        if (
            trace is not None
            and get_deadline(trace) is not None
            and cast(Deadline, get_deadline(trace)).expired()
        ):
            trace.mark("recall:deadline")
            return []
        from .query_vectors import QueryVectors

        recall_scope: dict[Any, Any] = {
            QueryVectors: QueryVectors(wait_for_pending=get_deadline(trace) is None),
        }
        if self.query_expansion:
            results = self._recall_with_query_expansion(
                query=query,
                limit=limit,
                vector_limit=vector_limit,
                bm25_limit=bm25_limit,
                filters=filters,
                trace=trace,
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
                recall_scope=recall_scope,
            )
        else:
            results = self._recall_once(
                query,
                limit,
                vector_limit,
                bm25_limit,
                filters,
                trace=trace,
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
                recall_scope=recall_scope,
            )
        # Retriever hits are already validity-filtered before fusion (so stale
        # facts can't crowd out current ones in the top-K, and vector-floor
        # candidates stay clean). This is a cheap idempotent safety net for any
        # path that might inject records after fusion.
        results = filter_by_validity(results, include_invalidated=include_invalidated, as_of=as_of)
        # Tenant isolation backstop: when a tenant is scoped, keep only its own
        # records regardless of which retriever produced them. Guarantees no
        # cross-tenant leak even if a retriever path forgot the tenant filter,
        # and drops BM25/graph hits (no tenant_id) that can't be tenant-scoped.
        results = filter_by_tenant(results, tenant)
        # Scrub the (opt-in) trace to the surviving tenant ids so an include_trace
        # response can't expose another tenant's ids/scores even if a retriever's
        # tenant filter had a bug (defense-in-depth, matching the results backstop).
        if tenant is not None and trace is not None:
            trace.restrict_to_ids(r.id for r in results)
        if token_budget is not None:
            before_budget = results
            results, used = apply_token_budget(results, token_budget, token_counter)
            if trace is not None:
                trace.record_budget(
                    before_budget, results, token_budget, used,
                    recaller=self, tenant=tenant, filters=filters,
                )
        return results

    def _recall_once(
        self,
        query: str,
        limit: int,
        vector_limit: int,
        bm25_limit: int,
        filters: dict[str, Any] | None,
        *,
        apply_vector_floor: bool = True,
        vector_floor_candidates: list[RecallResult] | None = None,
        trace: RecallTrace | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        recall_scope: dict[Any, Any] | None = None,
    ) -> list[RecallResult]:
        # Legacy-pair guard only when the legacy path will actually run —
        # in retrievers mode the arms guard themselves at their boundaries.
        if not self.retrievers:
            deadline = get_deadline(trace)
            if deadline is None:
                self._ensure_space_compat(tenant=tenant)
            else:
                def check_space():
                    self._ensure_space_compat(tenant=tenant)
                    return True

                if not deadline.run(
                    check_space, False,
                    on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline")
                ):
                    return []
        # Retrievers mode: fuse N arbitrary ranked lists
        if self.retrievers:
            return self._recall_via_retrievers(
                query,
                limit,
                vector_limit,
                filters,
                apply_vector_floor=apply_vector_floor,
                vector_floor_candidates=vector_floor_candidates,
                trace=trace,
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
                recall_scope=recall_scope,
            )
        if self.embedding is None or self.vector is None:
            raise ValueError(
                "legacy recall path requires embedding_provider and vector_store "
                "(or pass retrievers=[...])"
            )

        # Drop stale hits at the source — before fusion's top-K cut and before
        # vector-floor candidates are built — so invalidated facts can neither
        # crowd out current ones nor be re-appended by the floor.
        def _keep(payload: dict[str, Any] | None) -> bool:
            return keep_payload(payload, include_invalidated=include_invalidated, as_of=as_of)

        # Over-fetch so validity filtering can't starve the fused pool.
        vector_fetch = _fetch_limit(vector_limit, include_invalidated, as_of)
        bm25_fetch = _fetch_limit(bm25_limit, include_invalidated, as_of)
        tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}

        with histogram("mnemostack.recall.latency_ms"):
            # Vector search
            vector_hits: list[Hit] = []
            with histogram("mnemostack.recall.embed_latency_ms"):
                deadline = get_deadline(trace)

                def embed():
                    from .query_vectors import query_vector

                    return query_vector(self.embedding, query, recall_scope, embed_query_via)

                query_vec: list[float] = embed() if deadline is None else deadline.run(
                    embed, [], on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline")
                )
            if query_vec:
                with histogram("mnemostack.recall.vector_latency_ms"):
                    def search():
                        return self.vector.search(
                            query_vec,
                            limit=vector_fetch,
                            filters=self._vector_filters(filters),
                            hide_invalidated=_push_hide_invalidated(include_invalidated, as_of),
                            **tkw,
                        )

                    vector_hits = search() if deadline is None else deadline.run(
                        search, [],
                        on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline")
                    )
                # Filter, then trim back to the original window: the over-fetch
                # only backfills dropped hits, so a clean index keeps exactly
                # its pre-invalidation candidate set (no ranking drift).
                vector_hits = [h for h in vector_hits if _keep(h.payload)][:vector_limit]
                counter("mnemostack.recall.vector_hits", len(vector_hits))
            raw_vector_candidates = self._vector_floor_candidates_from_hits(vector_hits)
            if vector_floor_candidates is not None:
                vector_floor_candidates.extend(raw_vector_candidates)

            # BM25 search — same filter semantics as the vector store, applied
            # in-process before the top-K cut (isolation: foreign docs must
            # not be fused into a filtered result set on this path either).
            # BM25 is an in-memory lexical index with no tenant metadata, so it
            # can't be tenant-scoped — skip it under a tenant to avoid fusing
            # cross-tenant lexical hits (the backstop would drop them anyway, but
            # skipping keeps the candidate pool tenant-clean).
            bm25_hits: list[tuple[BM25Doc, float]] = []
            if self.bm25 and tenant is None:
                predicate = None
                if filters:

                    def predicate(d: BM25Doc) -> bool:
                        return payload_matches(
                            d.payload,
                            filters,
                            timestamp_key=self.timestamp_key,
                            numeric_unit=numeric_unit_for(self.timestamp_format),
                        )

                with histogram("mnemostack.recall.bm25_latency_ms"):
                    bm25_hits = self.bm25.search(query, limit=bm25_fetch, predicate=predicate)
                bm25_hits = [(d, s) for d, s in bm25_hits if _keep(d.payload)][:bm25_limit]
                counter("mnemostack.recall.bm25_hits", len(bm25_hits))

            # Build id→source map and per-list tuples for RRF
            vector_list = [(hit, hit.score) for hit in vector_hits]
            bm25_list = [(doc, score) for doc, score in bm25_hits]
            if trace is not None:
                trace.retrievers.append(
                    RetrieverTrace(
                        name="vector",
                        ranked=[(str(h.id), h.score) for h in vector_hits],
                    )
                )
                if self.bm25:
                    trace.retrievers.append(
                        RetrieverTrace(
                            name="bm25",
                            ranked=[(str(d.id), s) for d, s in bm25_hits],
                        )
                    )
            # MCA prefilters over the BM25 index, which can't be tenant-scoped —
            # skip it under a tenant (same reasoning as BM25 above).
            mca_trace_kwargs = {"trace": trace} if trace is not None else {}
            mca_hits = (
                self._mca_hits(query, bm25_fetch, filters, **mca_trace_kwargs)
                if self.mca_prefilter_enabled and tenant is None
                else []
            )
            mca_hits = [h for h in mca_hits if _keep(h.payload)][:bm25_limit]
            ranked_lists: list[list[tuple[Any, float]]] = [vector_list, bm25_list]
            if mca_hits:
                ranked_lists.insert(0, [(hit, hit.score) for hit in mca_hits])

            # Two separate fusions — RRF by rank
            fused = reciprocal_rank_fusion(
                ranked_lists,
                k=self.rrf_k,
                limit=limit,
            )

            # Convert to unified RecallResult
            results = []
            for item, rrf_score in fused:
                if isinstance(item, Hit):
                    payload = dict(item.payload or {})
                    payload["raw_vector_score"] = item.score
                    results.append(
                        RecallResult(
                            id=item.id,
                            text=payload.get(self.text_key, ""),
                            score=rrf_score,
                            payload=payload,
                            sources=self._sources_for(item, vector_hits, bm25_hits),
                        )
                    )
                elif isinstance(item, BM25Doc):
                    payload = dict(item.payload or {})
                    raw_vector_score = self._raw_vector_score_for(item.id, vector_hits)
                    if raw_vector_score is not None:
                        payload["raw_vector_score"] = raw_vector_score
                    results.append(
                        RecallResult(
                            id=item.id,
                            text=item.text,
                            score=rrf_score,
                            payload=payload,
                            sources=self._sources_for(item, vector_hits, bm25_hits),
                        )
                    )
                elif isinstance(item, RecallResult):
                    for source in self._sources_for(item, vector_hits, bm25_hits):
                        if source not in item.sources:
                            item.sources.append(source)
                    raw_vector_score = self._raw_vector_score_for(item.id, vector_hits)
                    if raw_vector_score is not None:
                        item.payload["raw_vector_score"] = raw_vector_score
                    item.score = rrf_score
                    results.append(item)
            if not vector_hits:
                deadline = get_deadline(trace)
                if deadline is None:
                    results = self._maybe_apply_fallback(
                        query,
                        results,
                        limit=limit,
                        vector_limit=vector_limit,
                        filters=filters,
                        include_invalidated=include_invalidated,
                        as_of=as_of,
                        tenant=tenant,
                        recall_scope=recall_scope,
                    )
                else:
                    to_copy = results
                    candidates: list[RecallResult] = []

                    def fallback():
                        # The copy is part of the bounded work.
                        candidates.extend(isolate_results(to_copy))
                        return self._maybe_apply_fallback(
                            query,
                            candidates,
                            limit=limit,
                            vector_limit=vector_limit,
                            filters=filters,
                            include_invalidated=include_invalidated,
                            as_of=as_of,
                            tenant=tenant,
                            recall_scope=recall_scope,
                        )

                    completed = deadline.run(
                        fallback, None,
                        on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline")
                    )
                    if completed is not None:
                        originals = {memory_key(r.id): r for r in results}
                        for candidate in candidates:
                            original = originals[memory_key(candidate.id)]
                            original.__dict__.update(replace(candidate).__dict__)
                        results = [originals.get(memory_key(r.id), r) for r in completed]
            if apply_vector_floor:
                results = self._apply_vector_floor(results, raw_vector_candidates)
            self._attach_vector_floor_candidates(results, raw_vector_candidates)
            if trace is not None:
                trace.fused = [(str(r.id), r.score) for r in results]
            counter("mnemostack.recall.results", len(results))
            return results

    def search_many(
        self,
        vectors: list[list[float]],
        limit: int,
        filters: dict[str, Any] | None = None,
        *,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        vector_limit: int | None = None,
    ) -> list[RecallResult]:
        """Search Qdrant for multiple vectors and RRF-merge the ranked hits.

        Validity filtering happens **per vector, before fusion**: each vector's
        list is over-fetched, filtered, and trimmed back to `vector_limit`
        (defaults to `limit`) so a stale hit that recurs across expanded
        vectors can't be RRF-boosted ahead of a valid single-vector hit.
        """
        if vector_limit is not None and vector_limit < 1:
            raise ValueError("vector_limit must be >= 1")
        if not self.vector or not any(vectors):
            # Nothing to search: no guard, no probes, no space check.
            return []
        # A public search surface like recall(): same tenant resolution, same
        # fail-closed guard — the answer generator's expansion retry reaches
        # the collection through here.
        tenant = self._effective_tenant(tenant)
        if tenant is None:
            # Only the collection this surface actually searches.
            self._guard_tenantless_recall(
                sources=[self.vector]
                if hasattr(self.vector, "tenant_sample")
                or hasattr(self.vector, "distinct_tenant_count")
                else []
            )
        # Direct search surface (expansion retry, library callers) — must be
        # space-guarded like every other path that queries the collection.
        self._ensure_space_compat(tenant=tenant)

        depth = limit if vector_limit is None else vector_limit
        fetch = _fetch_limit(depth, include_invalidated, as_of)
        tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
        ranked_lists: list[list[tuple[Any, float]]] = []
        # Keyed — and RANKED — by the identity rule, not by the raw id.
        # These lists carry bare ids rather than objects, so the fusion's
        # own key falls through to the value itself: normalising the dict
        # alone would leave the two disagreeing again.
        id_to_hit: dict[str, Hit] = {}
        for vector in vectors:
            if not vector:
                continue
            try:
                hits = self.vector.search(
                    vector,
                    limit=fetch,
                    filters=self._vector_filters(filters),
                    hide_invalidated=_push_hide_invalidated(include_invalidated, as_of),
                    **tkw,
                )
            except Exception:
                logger.warning("vector search failed during query expansion", exc_info=True)
                counter("mnemostack.recall.vector_search_failed", 1)
                hits = []
            hits = [
                h
                for h in hits
                if keep_payload(h.payload, include_invalidated=include_invalidated, as_of=as_of)
            ][:depth]
            ranked: list[tuple[Any, float]] = []
            for hit in hits:
                id_to_hit.setdefault(memory_key(hit.id), hit)
                ranked.append((memory_key(hit.id), hit.score))
            ranked_lists.append(ranked)

        fused = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k, limit=limit)
        results: list[RecallResult] = []
        for key, rrf_score in fused:
            fused_hit = id_to_hit.get(key)
            if fused_hit is None:
                continue
            hit = fused_hit
            payload = dict(hit.payload or {})
            payload["raw_vector_score"] = hit.score
            results.append(
                RecallResult(
                    id=hit.id,
                    text=payload.get(self.text_key, ""),
                    score=rrf_score,
                    payload=payload,
                    sources=["vector"],
                )
            )
        counter("mnemostack.recall.results", len(results))
        return filter_by_tenant(results, tenant)

    def _expanded_queries(self, query: str, n_variants: int = 3) -> list[str]:
        if not self.expansion_llm:
            raise ValueError("query_expansion=True requires expansion_llm")
        cache_key = [str(n_variants)]
        variants = self._query_expansion_cache.get(query, cache_key)
        if variants is None:
            variants = expand_query(query, self.expansion_llm, n_variants=n_variants)
            # Do not turn a transient provider failure into a permanent miss.
            if variants:
                self._query_expansion_cache.put(query, cache_key, variants)
        seen = {query.strip()}
        queries = [query]
        for variant in variants:
            key = variant.strip()
            if key and key not in seen:
                queries.append(key)
                seen.add(key)
        return queries

    def _recall_with_query_expansion(
        self,
        query: str,
        limit: int,
        vector_limit: int,
        bm25_limit: int,
        filters: dict[str, Any] | None,
        *,
        trace: RecallTrace | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        recall_scope: dict[Any, Any] | None = None,
    ) -> list[RecallResult]:
        ranked_lists: list[list[tuple[Any, float]]] = []
        id_to_result: dict[Any, RecallResult] = {}
        vector_floor_candidates: list[RecallResult] = []
        deadline = get_deadline(trace)
        if deadline is None:
            queries = self._expanded_queries(query)
        else:
            queries = deadline.run(
                lambda: self._expanded_queries(query), [query],
                on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline"),
            )
        for expanded_query in queries:
            if deadline is not None and deadline.expired():
                cast(RecallTrace, trace).mark("recall:deadline")
                break
            trace_mark = len(trace.retrievers) if trace is not None else 0
            results = self._recall_once(
                expanded_query,
                limit=max(limit, vector_limit, bm25_limit),
                vector_limit=vector_limit,
                bm25_limit=bm25_limit,
                filters=filters,
                apply_vector_floor=False,
                vector_floor_candidates=vector_floor_candidates,
                trace=trace,
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
                recall_scope=recall_scope,
            )
            if trace is not None:
                # Disambiguate which expanded query produced these entries.
                for rt in trace.retrievers[trace_mark:]:
                    rt.query = expanded_query
            ranked: list[tuple[Any, float]] = []
            for result in results:
                key = memory_key(result.id)
                if key in id_to_result:
                    existing = id_to_result[key]
                    for source in result.sources:
                        if source not in existing.sources:
                            existing.sources.append(source)
                else:
                    id_to_result[key] = result
                ranked.append((key, result.score))
            ranked_lists.append(ranked)

        fused = reciprocal_rank_fusion(ranked_lists, k=self.rrf_k, limit=limit)
        merged: list[RecallResult] = []
        for key, rrf_score in fused:
            merged_hit = id_to_result.get(key)
            if merged_hit is None:
                continue
            merged_hit.score = rrf_score
            merged.append(merged_hit)
        merged = self._apply_vector_floor(
            merged,
            vector_floor_candidates,
        )
        self._attach_vector_floor_candidates(merged, vector_floor_candidates)
        if trace is not None:
            # Per-pass fused orders are intermediate; the merged list is the
            # one recall actually returns.
            trace.fused = [(str(r.id), r.score) for r in merged]
        counter("mnemostack.recall.results", len(merged))
        return merged

    @staticmethod
    def _raw_vector_score_for(item_id: Any, vector_hits: list[Hit]) -> float | None:
        # Through the rule: the item was fused from several arms and may
        # carry a different arm's representation of the same id.
        wanted = memory_key(item_id)
        for hit in vector_hits:
            if memory_key(hit.id) == wanted:
                return hit.score
        return None

    @staticmethod
    def _sources_for(
        item: Any,
        vector_hits: list[Hit],
        bm25_hits: list[tuple[BM25Doc, float]],
    ) -> list[str]:
        # Compared through the rule, ACROSS arms: this asks which arms
        # found one memory, and the arms are exactly what can disagree
        # about the type of its id. Raw comparison reported a memory both
        # arms found as found by one — a wrong answer in the response's
        # `sources`, and wrong evidence for the reinforcement that reads
        # it.
        item_id = memory_key(getattr(item, "id", item))
        sources = []
        if any(memory_key(h.id) == item_id for h in vector_hits):
            sources.append("vector")
        if any(memory_key(d.id) == item_id for d, _ in bm25_hits):
            sources.append("bm25")
        return sources

    def _recall_via_retrievers(
        self,
        query: str,
        limit: int,
        per_source_limit: int,
        filters: dict[str, Any] | None,
        *,
        apply_vector_floor: bool = True,
        vector_floor_candidates: list[RecallResult] | None = None,
        trace: RecallTrace | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        recall_scope: dict[Any, Any] | None = None,
    ) -> list[RecallResult]:
        """Fuse N retrievers' ranked lists via RRF. Preserves source tags.

        Retrievers run in a threadpool in parallel so a slow one (e.g. a
        Memgraph bolt roundtrip) doesn't serialise in front of a fast one
        (BM25). This is the pragmatic path to concurrency while Retriever
        instances are still synchronous. True per-retriever async support
        lands later via `Retriever.search_async`.
        """
        import concurrent.futures
        import time

        # Over-fetch so validity filtering doesn't starve the result (a top-N
        # of stale hits must not hide current ones just below the window).
        fetch_limit = _fetch_limit(per_source_limit, include_invalidated, as_of)

        def _run(retr):
            start = time.monotonic()
            err: str | None = None
            errors: list[Exception] = []
            # Under a tenant, only retrievers that can enforce the tenant filter
            # may contribute — a retriever that can't scope (file-backed BM25, or
            # graph until it's tenant-scoped) is skipped so its cross-tenant hits
            # never enter fusion. (The post-fusion filter_by_tenant backstop is
            # the final guarantee; this keeps the candidate pool tenant-clean.)
            if tenant is not None and not getattr(retr, "accepts_tenant", False):
                warned = self.__dict__.setdefault("_tenant_skip_warned", set())
                if retr.name not in warned:
                    warned.add(retr.name)
                    logger.warning(
                        "recall: arm '%s' cannot enforce a tenant filter and is "
                        "skipped under a tenant scope — its results would be "
                        "dropped by the isolation backstop anyway. Stamp the "
                        "corpus with tenant_id (BM25) or see the tenant-scoped "
                        "graph issue to regain the arm.",
                        retr.name,
                    )
                return retr, [], None, 0.0
            # Tenantless: a graph arm is read only under a verdict that
            # proved it (with every other store) single-tenant — see
            # graph_read_ok; otherwise it sits this recall out.
            if (
                tenant is None
                and not self.allow_cross_tenant
                and not graph_read_ok(retr, *self._graph_gate)
            ):
                return retr, [], None, 0.0
            try:
                # Graph facts carry no validity payload, so filter_by_validity
                # can't enforce validity on them — push the validity view into
                # the retriever that advertises it (MemgraphRetriever) so it
                # filters at query time. Each kwarg is passed only when the
                # retriever advertises the matching capability marker, so a
                # custom retriever whose `search` takes only `as_of` (or
                # neither) is never handed an unexpected argument that the
                # broad `except` below would silently turn into no hits.
                search_kwargs: dict[str, Any] = {"filters": filters}
                if getattr(retr, "accepts_as_of", False):
                    search_kwargs["as_of"] = as_of
                if getattr(retr, "accepts_include_invalidated", False):
                    search_kwargs["include_invalidated"] = include_invalidated
                if tenant is not None and getattr(retr, "accepts_tenant", False):
                    search_kwargs["tenant"] = tenant
                if recall_scope is not None and _takes_search_keyword(retr, "recall_scope"):
                    # Per-recall shared state (e.g. the graph arm's probe
                    # budget must span expanded-query variants, not reset
                    # per variant).
                    search_kwargs["recall_scope"] = recall_scope
                if _takes_search_keyword(retr, "on_error"):
                    search_kwargs["on_error"] = errors.append
                hits = retr.search(query, limit=fetch_limit, **search_kwargs)
                if errors:
                    first_error = errors[0]
                    err = f"{type(first_error).__name__}: {first_error}"
                # Drop stale hits before fusion/floor so invalidated facts
                # neither crowd out current ones nor get re-appended by the
                # vector floor. Graph hits (no bounds) already came filtered
                # from the `as_of` push-down above. Trim back to the original
                # window so the over-fetch only backfills dropped hits — a
                # clean index keeps exactly the pre-invalidation candidate set
                # (no ranking drift from the wider fetch).
                hits = [
                    h
                    for h in hits
                    if keep_payload(h.payload, include_invalidated=include_invalidated, as_of=as_of)
                ][:per_source_limit]
            except EmbeddingSpaceError:
                # An arm refusing to cross embedding spaces is not a broken
                # arm — degrading it away would silently serve results while
                # part of the configured surface is incompatible. Loud.
                raise
            except Exception as exc:  # noqa: BLE001 — fail-open: one broken retriever must not kill recall
                hits = []
                err = f"{type(exc).__name__}: {exc}"
            elapsed_ms = (time.monotonic() - start) * 1000.0
            # Per-retriever latency — exposed in /metrics as
            # mnemostack_recall_<name>_latency_ms{...}. Suffixed multi-field
            # suffixed arm names are sanitized: a colon inside a
            # Prometheus metric NAME collides with the recording-rule
            # convention (traces/weights keep the exact name — only the
            # metric identifier is normalized).
            try:
                get_recorder().record_histogram(
                    f"mnemostack.recall.{_metric_name(retr.name)}_latency_ms",
                    elapsed_ms,
                )
            except Exception:
                pass
            return retr, hits, err, elapsed_ms

        with histogram("mnemostack.recall.latency_ms"):
            all_lists: list[list[tuple[Any, float]]] = []
            per_list_weights: list[float] = []
            #: Keys whose representative came from an arm with no vote.
            muted_keys: set[str] = set()
            # One key shape for a mixed list: the MCA arm below appends
            # OBJECTS while the retriever arms append bare ids, so the
            # fusion keys the first through `memory_key` and the second
            # through its own fall-through. They only agree if the ids are
            # normalised here as well.
            id_to_result: dict[str, RecallResult] = {}
            has_vector_results = False
            # Skip MCA under a tenant — it prefilters the BM25 index, which
            # can't be tenant-scoped (same reasoning as the skipped BM25/graph
            # retrievers in _run).
            def add_mca_hits():
                if not self.mca_prefilter_enabled or tenant is not None:
                    return
                # MCA runs outside the per-retriever _run path, so apply the
                # same over-fetch + validity filter here — otherwise a stale
                # exact-token MCA hit could win RRF and only be dropped by the
                # final safety filter, starving the top-K of current memories.
                mca_trace_kwargs = {"trace": trace} if trace is not None else {}
                mca_hits = self._mca_hits(query, fetch_limit, filters, **mca_trace_kwargs)
                mca_hits = [
                    h
                    for h in mca_hits
                    if keep_payload(h.payload, include_invalidated=include_invalidated, as_of=as_of)
                ][:per_source_limit]
                if mca_hits:
                    mca_weight = self._weight_for("mca", query)
                    all_lists.append([(hit, hit.score) for hit in mca_hits])
                    per_list_weights.append(mca_weight)
                    if mca_weight > 0:
                        # A zero-weight arm casts no vote, so it must not
                        # claim the representative either. It used to be
                        # spared that by accident: keyed raw, its `7` and a
                        # vector arm's `"7"` were two entries and the fused
                        # key found the enabled arm's. Now they are one
                        # memory, and whoever registers first is what the
                        # caller receives — text, payload and all.
                        for hit in mca_hits:
                            id_to_result[memory_key(hit.id)] = hit
            deadline = get_deadline(trace)
            if deadline is not None and deadline.expired():
                add_mca_hits()
                cast(RecallTrace, trace).mark("recall:deadline")
                retriever_hits = []
            elif deadline is None or abandoned_workers_full():
                add_mca_hits()
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=max(len(self.retrievers), 1)
                ) as ex:
                    retriever_hits = list(ex.map(_run, self.retrievers))
            else:
                futures: list[Any] = []
                refused = []
                for retr in self.retrievers:
                    future = None if deadline.expired() else submit_deadline_work(
                        lambda retr=retr: _run(retr)
                    )
                    if future is None:
                        if deadline.expired():
                            cast(RecallTrace, trace).mark("recall:deadline")
                        else:
                            refused.append((len(futures), retr))
                            futures.append(None)
                    else:
                        futures.append(future)
                # Give the retriever arms the same budget as MCA validation.
                add_mca_hits()
                if refused:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(refused)) as ex:
                        for index, retr in refused:
                            futures[index] = ex.submit(_run, retr)
                if futures:
                    _, pending = concurrent.futures.wait(futures, timeout=deadline.remaining())
                    # Abandon every pending arm before reading results: a
                    # finished arm can raise, and the arms behind it must
                    # still be counted.
                    abandoned = {f for f in futures if f in pending and f.abandon()}
                    if abandoned:
                        cast(RecallTrace, trace).mark("recall:deadline")
                    retriever_hits = [f.result() for f in futures if f not in abandoned]
                else:
                    retriever_hits = []
            for retr, hits, err, elapsed_ms in retriever_hits:
                counter(f"mnemostack.recall.{_metric_name(retr.name)}_hits", len(hits))
                if trace is not None:
                    trace.retrievers.append(
                        RetrieverTrace(
                            name=retr.name,
                            ranked=[(str(r.id), r.score) for r in hits],
                            error=err,
                            latency_ms=elapsed_ms,
                        )
                    )
                    if err:
                        trace.mark(f"retriever:{retr.name}:failed")
                    elif not hits:
                        # Empty without an error may still be a meaningful
                        # degradation (e.g. temporal couldn't parse a date).
                        explain = getattr(retr, "explain_empty", None)
                        reason = explain(query) if callable(explain) else None
                        if reason:
                            trace.mark(reason)
                if retr.name == "vector" and hits:
                    has_vector_results = True
                # Needed BEFORE the loop below, not only when the list is
                # appended: a zero-weight arm casts no vote and must not
                # claim the representative for a memory either.
                weight = self._weight_for(retr.name, query)
                ranked: list[tuple[Any, float]] = []
                for r in hits:
                    if retr.name == "vector":
                        r.payload.setdefault("raw_vector_score", r.score)
                        if vector_floor_candidates is not None:
                            vector_floor_candidates.append(r)
                    key = memory_key(r.id)
                    if key in id_to_result:
                        existing = id_to_result[key]
                        for s in r.sources:
                            if s not in existing.sources:
                                existing.sources.append(s)
                        if "raw_vector_score" in r.payload:
                            try:
                                incoming_raw = float(r.payload["raw_vector_score"])
                                existing_raw = float(
                                    existing.payload.get("raw_vector_score", incoming_raw)
                                )
                            except (TypeError, ValueError):
                                existing.payload.setdefault(
                                    "raw_vector_score", r.payload["raw_vector_score"]
                                )
                            else:
                                existing.payload["raw_vector_score"] = max(
                                    existing_raw, incoming_raw
                                )
                        if weight > 0 and key in muted_keys:
                            # A voting arm takes the representative slot
                            # from a muted one, carrying what was pooled
                            # above: the caller must not be handed the text
                            # and payload of an arm that cast no vote.
                            r.sources = list(existing.sources)
                            if "raw_vector_score" in existing.payload:
                                r.payload["raw_vector_score"] = existing.payload["raw_vector_score"]
                            id_to_result[key] = r
                            muted_keys.discard(key)
                    else:
                        # Registered whatever its weight: this dict is also
                        # where the non-expansion path finds the vector
                        # floor's candidates, so skipping a muted arm here
                        # silently switched off a guarantee the operator
                        # configured. Muted entries are marked instead, and
                        # yield the slot to the first arm that votes.
                        id_to_result[key] = r
                        if weight <= 0:
                            muted_keys.add(key)
                    ranked.append((key, r.score))
                all_lists.append(ranked)
                per_list_weights.append(weight)
            fused = reciprocal_rank_fusion(
                all_lists, k=self.rrf_k, limit=limit, weights=per_list_weights
            )
            results: list[RecallResult] = []
            for item, rrf_score in fused:
                # An object from the MCA arm, or a bare id from a
                # retriever arm — either way the lookup key is the rule.
                r = id_to_result.get(memory_key(getattr(item, "id", item)))
                if not r:
                    continue
                r.score = rrf_score
                results.append(r)
            if not has_vector_results:
                deadline = get_deadline(trace)
                if deadline is None:
                    results = self._maybe_apply_fallback(
                        query,
                        results,
                        limit=limit,
                        vector_limit=per_source_limit,
                        filters=filters,
                        include_invalidated=include_invalidated,
                        as_of=as_of,
                        tenant=tenant,
                        recall_scope=recall_scope,
                    )
                else:
                    to_copy = results
                    candidates: list[RecallResult] = []

                    def fallback():
                        # The copy is part of the bounded work.
                        candidates.extend(isolate_results(to_copy))
                        return self._maybe_apply_fallback(
                            query,
                            candidates,
                            limit=limit,
                            vector_limit=per_source_limit,
                            filters=filters,
                            include_invalidated=include_invalidated,
                            as_of=as_of,
                            tenant=tenant,
                            recall_scope=recall_scope,
                        )

                    completed = deadline.run(
                        fallback, None,
                        on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline")
                    )
                    if completed is not None:
                        originals = {memory_key(r.id): r for r in results}
                        for candidate in candidates:
                            original = originals[memory_key(candidate.id)]
                            original.__dict__.update(replace(candidate).__dict__)
                        results = [originals.get(memory_key(r.id), r) for r in completed]
            if apply_vector_floor:
                results = self._apply_vector_floor(
                    results,
                    [result for result in id_to_result.values() if "vector" in result.sources],
                )
            self._attach_vector_floor_candidates(
                results,
                [result for result in id_to_result.values() if "vector" in result.sources],
            )
            if trace is not None:
                trace.fused = [(str(r.id), r.score) for r in results]
            counter("mnemostack.recall.results", len(results))
            return results

    def _vector_floor_candidates_from_hits(
        self,
        vector_hits: list[Hit],
    ) -> list[RecallResult]:
        candidates: list[RecallResult] = []
        for hit in vector_hits:
            payload = dict(hit.payload or {})
            payload["raw_vector_score"] = hit.score
            candidates.append(
                RecallResult(
                    id=hit.id,
                    text=payload.get(self.text_key, ""),
                    score=hit.score,
                    payload=payload,
                    sources=["vector"],
                )
            )
        return candidates

    def _apply_vector_floor(
        self,
        results: list[RecallResult],
        vector_candidates: list[RecallResult],
    ) -> list[RecallResult]:
        if self.vector_floor <= 0 or not vector_candidates:
            return results

        output: list[RecallResult] = []
        seen_ids: set[str] = set()
        for result in results:
            if memory_key(result.id) in seen_ids:
                continue
            output.append(result)
            seen_ids.add(memory_key(result.id))

        def _raw_score(result: RecallResult) -> float:
            try:
                return float(result.payload.get("raw_vector_score", result.score))
            except (TypeError, ValueError):
                return result.score

        best_by_id: dict[str, RecallResult] = {}
        for candidate in vector_candidates:
            key = memory_key(candidate.id)
            existing = best_by_id.get(key)
            if existing is None or _raw_score(candidate) > _raw_score(existing):
                best_by_id[key] = candidate

        strongest = sorted(best_by_id.values(), key=_raw_score, reverse=True)
        floor_score = min((result.score for result in output), default=None)
        for candidate in strongest[: self.vector_floor]:
            if memory_key(candidate.id) in seen_ids:
                continue
            if floor_score is not None:
                candidate.score = floor_score * 0.999
                floor_score = candidate.score
            # This one is here BECAUSE the ranking did not choose it, and
            # anything that later treats the list as a ranking needs to be
            # able to tell. Position cannot say it: when the ranked page is
            # short the appended items sit at ordinary indices. An object
            # marker rather than a payload key, so it stays out of the
            # client's metadata without another name in the response
            # serializer's exclusion list. Only SET here — clearing needs
            # to know whether anything re-ranked the page in between, which
            # `recall_flow` knows and this method cannot.
            # Remember the score we just stamped, not a bare flag. A flag
            # would have to be cleared by whoever re-ranks the page later,
            # and no one on this path can tell "a stage promoted this" from
            # "nothing touched it" — a pipeline can be all non-scoring
            # stages, and `apply_rerank_safe` is fail-open, so both proxies
            # for "was this re-ranked" are wrong (#169). A score does not
            # need clearing: rescoring the result IS the clearing.
            candidate.floor_score = candidate.score
            output.append(candidate)
            seen_ids.add(memory_key(candidate.id))
        return output

    def apply_vector_floor_after_rerank(
        self,
        results: list[RecallResult],
        recalled_results: list[RecallResult],
    ) -> list[RecallResult]:
        """Apply the vector floor to the final post-rerank result set.

        `recalled_results` should be the larger pre-rerank recall set returned
        by this Recaller. It carries the raw vector candidates gathered during
        recall. Missing floored candidates are appended after `results`, so the
        final list may extend beyond top-K instead of replacing reranked
        winners. With `vector_floor=0`, this is a strict no-op.
        """
        if self.vector_floor <= 0:
            return results
        vector_candidates = self._vector_floor_candidates_from_results(recalled_results)
        return self._apply_vector_floor(results, vector_candidates)

    def _attach_vector_floor_candidates(
        self,
        results: list[RecallResult],
        vector_candidates: list[RecallResult],
    ) -> None:
        if self.vector_floor <= 0 or not results or not vector_candidates:
            return
        serialized = [
            {
                "id": candidate.id,
                "text": candidate.text,
                "score": candidate.score,
                "payload": dict(candidate.payload or {}),
                "sources": list(candidate.sources),
                "annotations": deepcopy(candidate.annotations),
                "annotation_payload_keys": list(candidate._annotation_payload_keys),
            }
            for candidate in vector_candidates
        ]
        for result in results:
            result.payload["_vector_floor_candidates"] = serialized

    @staticmethod
    def _vector_floor_candidates_from_results(
        results: list[RecallResult],
    ) -> list[RecallResult]:
        for result in results:
            raw_candidates = result.payload.get("_vector_floor_candidates")
            if not isinstance(raw_candidates, list):
                continue
            candidates: list[RecallResult] = []
            for raw in raw_candidates:
                if not isinstance(raw, dict) or "id" not in raw:
                    continue
                payload = raw.get("payload")
                sources = raw.get("sources")
                annotations = raw.get("annotations")
                owned = raw.get("annotation_payload_keys")
                candidates.append(
                    RecallResult(
                        id=raw["id"],
                        text=str(raw.get("text", "")),
                        score=float(raw.get("score", 0.0)),
                        payload=dict(payload) if isinstance(payload, dict) else {},
                        sources=list(sources) if isinstance(sources, list) else ["vector"],
                        annotations=dict(annotations) if isinstance(annotations, dict) else {},
                        _annotation_payload_keys=tuple(owned) if isinstance(owned, list) else (),
                    )
                )
            return candidates
        return [
            result
            for result in results
            if "vector" in result.sources and "raw_vector_score" in result.payload
        ]

    def _mca_hits(
        self,
        query: str,
        limit: int,
        filters: dict[str, Any] | None = None,
        *,
        trace: RecallTrace | None = None,
    ) -> list[RecallResult]:
        from .retrievers import BM25Retriever

        bm25 = self.bm25
        source = None
        if bm25 is None:
            for retriever in self.retrievers:
                bm25 = getattr(retriever, "bm25", None)
                if bm25 is not None:
                    source = retriever
                    break
        if bm25 is None:
            return []
        hits = run_mca_prefilter(
            query,
            bm25,
            limit=limit,
            filters=filters,
            timestamp_key=self.timestamp_key,
            numeric_unit=numeric_unit_for(self.timestamp_format),
        )
        if isinstance(source, BM25Retriever) and getattr(source, "_qdrant_build", None) is not None:
            # Liveness, text, tenant and scope only: every caller applies
            # the validity view itself, now on the current payload.
            try:
                def validate() -> list[RecallResult]:
                    return source.validate_ranked_hits(
                        hits, filters=filters, include_invalidated=True
                    )

                deadline = get_deadline(trace)
                if deadline is None:
                    return validate()
                return deadline.run(
                    validate, [], on_timeout=lambda: cast(RecallTrace, trace).mark("recall:deadline")
                )
            except Exception as exc:  # noqa: BLE001 — fail open at the recall level
                logger.warning("recall: arm 'mca' failed during hit validation", exc_info=True)
                if trace is not None:
                    trace.retrievers.append(
                        RetrieverTrace(name="mca", error=f"{type(exc).__name__}: {exc}")
                    )
                    trace.mark("retriever:mca:failed")
                return []
        return hits

    def _vector_fallback_hits(
        self,
        query: str,
        *,
        limit: int,
        filters: dict[str, Any] | None,
        hide_invalidated: bool = False,
        tenant: str | None = None,
        recall_scope: dict[Any, Any] | None = None,
    ) -> list[RecallResult]:
        # Scope the fallback to the tenant at the source too (not just via the
        # post-fusion backstop) so a zero-direct-hit tenant doesn't fetch the
        # whole multi-tenant corpus. tkw only when set — custom stores unaffected.
        tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
        if self.embedding and self.vector:
            # The fallback performs DIRECT vector work with the legacy pair
            # even in retrievers mode (where _recall_once skips the own-pair
            # guard) — guard here, before embedding, and let
            # EmbeddingSpaceError propagate instead of being swallowed by
            # the fail-open except below.
            self._ensure_space_compat()
            try:
                from .query_vectors import query_vector

                query_vec = query_vector(self.embedding, query, recall_scope, embed_query_via)
            except Exception:
                return []
            if not query_vec:
                return []
            try:
                hits = self.vector.search(
                    query_vec,
                    limit=limit,
                    filters=self._vector_filters(filters),
                    hide_invalidated=hide_invalidated,
                    **tkw,
                )
            except Exception:
                return []
            results: list[RecallResult] = []
            for hit in hits:
                payload = dict(hit.payload or {})
                payload["raw_vector_score"] = hit.score
                results.append(
                    RecallResult(
                        id=hit.id,
                        text=payload.get(self.text_key, ""),
                        score=hit.score,
                        payload=payload,
                        sources=["vector"],
                    )
                )
            return results

        for retriever in self.retrievers:
            if getattr(retriever, "name", None) == "vector":
                try:
                    scope_kw = {}
                    if _takes_search_keyword(retriever, "recall_scope"):
                        scope_kw["recall_scope"] = recall_scope
                    return retriever.search(query, limit=limit, filters=filters, **tkw, **scope_kw)
                except Exception:
                    return []
        return []

    def _maybe_apply_fallback(
        self,
        query: str,
        results: list[RecallResult],
        *,
        limit: int,
        vector_limit: int,
        filters: dict[str, Any] | None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
        recall_scope: dict[Any, Any] | None = None,
    ) -> list[RecallResult]:
        # Over-fetch + filter under the caller's validity view before the
        # merge/truncate below, so stale/out-of-window fallback hits can't
        # crowd out a valid one just past the limit.
        fetch = _fetch_limit(max(limit, vector_limit), include_invalidated, as_of)
        fallback_hits = self._vector_fallback_hits(
            query,
            limit=fetch,
            filters=filters,
            hide_invalidated=_push_hide_invalidated(include_invalidated, as_of),
            tenant=tenant,
            **({"recall_scope": recall_scope} if recall_scope is not None else {}),
        )
        fallback_hits = [
            h
            for h in fallback_hits
            if keep_payload(h.payload, include_invalidated=include_invalidated, as_of=as_of)
        ][: max(limit, vector_limit)]
        if not fallback_hits:
            return results

        counter("mnemostack.recall.fallback_triggered", 1)
        logger.info(
            "Low-confidence fallback triggered after primary vector recall returned no hits"
        )
        pipeline_results = list(results)
        # Through the rule, like every other merge here: the fallback is a
        # SEPARATE vector call, so it is exactly the kind of second opinion
        # that can report one memory under the other id representation.
        by_id: dict[str, RecallResult] = {
            memory_key(result.id): result for result in pipeline_results
        }
        pipeline_scores = [result.score for result in pipeline_results]
        lowest_score = min(pipeline_scores) if pipeline_scores else None
        fallback_only_penalty_ceiling = (
            lowest_score - abs(lowest_score) * 0.5 if lowest_score is not None else None
        )
        fallback_only: list[RecallResult] = []

        for rank, fallback in enumerate(fallback_hits, start=1):
            existing = by_id.get(memory_key(fallback.id))
            if existing is None:
                # This merge precedes calibration: all scores must stay in
                # rank-sum units, never the fallback's cosine units.
                fallback.score = 1.0 / (self.rrf_k + rank)
                if fallback_only_penalty_ceiling is not None:
                    fallback.score = min(fallback.score, fallback_only_penalty_ceiling)
                by_id[memory_key(fallback.id)] = fallback
                fallback_only.append(fallback)
                continue

            merged_sources = list(existing.sources)
            for source in fallback.sources:
                if source not in merged_sources:
                    merged_sources.append(source)
            if "raw_vector_score" in (fallback.payload or {}):
                existing.payload = dict(existing.payload or {})
                existing.payload["raw_vector_score"] = fallback.payload["raw_vector_score"]
            existing.sources = merged_sources

        return (pipeline_results + fallback_only)[:limit]
