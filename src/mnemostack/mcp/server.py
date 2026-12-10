"""MCP server implementation — exposes mnemostack tools via MCP protocol.

Design notes:
- Components are lazy. Graph tools register only if Memgraph is configured.
- Tool names prefixed with `mnemostack_` to avoid collision with other MCP tools
- All tools accept JSON-serializable args and return JSON-serializable output
- Errors are returned as structured error objects, not exceptions
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Annotated, Any

try:
    from fastmcp import FastMCP
    from pydantic import Field, StrictInt

    _FASTMCP_AVAILABLE = True
except ImportError:  # pragma: no cover
    FastMCP = None  # type: ignore[assignment, misc]
    Field = None  # type: ignore[assignment]
    StrictInt = int  # type: ignore[assignment, misc]
    _FASTMCP_AVAILABLE = False

from ..config import (
    DEFAULT_DECISIONS_MODEL,
    Config,
    provider_kwargs,
    quantization_kwargs,
    validate_arm_depth,
    validate_on_retracted,
    validate_reranker_settings,
)
from ..embeddings import get_provider
from ..embeddings.roles import EmbeddingSpaceError
from ..feedback import apply_feedback
from ..ingest import (
    REMOTE_MAX_DOC_CHARS,
    REMOTE_MAX_OFFSET,
    REMOTE_MAX_TEXT_CHARS,
    IngestItem,
    RemoteRequestTooLarge,
    coerce_point_ids,
    ensure_remote_schema_keys,
    expand_remote_items,
    fact_memory_properties,
    ingest_remote_items,
    validate_remote_invalidate,
    validate_remote_item,
    validate_remote_triple,
    validate_remote_triple_invalidation,
)
from ..llm import get_llm
from ..quotas import QuotaExceededError
from ..recall import (
    DEFAULT_ACCESS_BONUS_MAX,
    RERANK_MODES,
    AnswerGenerator,
    BM25Retriever,
    CrossTenantRecallError,
    MemgraphRetriever,
    Recaller,
    RecallTrace,
    Reranker,
    TemporalRetriever,
    VectorRetriever,
    build_bm25_docs,
    build_full_pipeline,
    chunk_filter_probe_via,
    recall_flow,
    resolve_access_bonus_max,
    sum_tokens,
)
from ..recall.deadline import get_deadline
from ..recall.decisions import DecisionsConfigError, build_decisions_reranker
from ..recall.filters import validate_filters
from ..recall.pipeline import FileStateStore, default_state_path
from ..recall.reranker import RecallReranker
from ..remote_windows import member_retraction
from ..stats import HourlyStats, stats_file_from_env
from ..vector import VectorStore

log = logging.getLogger(__name__)


class _AuthError(Exception):
    """A fixed, client-safe authorization error raised inside a tool."""


def _error_text(error: object, transport: str) -> str | None:
    """Keep backend details local; preserve operator diagnostics over stdio."""
    if error is None:
        return None
    if transport == "http" and not isinstance(error, _AuthError):
        return "operation failed"
    return str(error)


def _public_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    # Internal recall mechanics stay internal: the vector-floor working set,
    # the graph filter-attribution proof marker, and the enrichment
    # ownership record are not user metadata.
    return {
        key: value
        for key, value in payload.items()
        if key not in ("_vector_floor_candidates", "_attributed_filters", "_enrich_keys")
    }


def build_server(
    collection: str = "mnemostack",
    embedding_provider: str = "gemini",
    embedding_model: str | None = None,
    llm_provider: str = "gemini",
    llm_model: str | None = None,
    qdrant_host: str = "http://localhost:6333",
    memgraph_uri: str | None = None,
    graph_timeout: float = 5.0,
    bm25_paths: list[str] | None = None,
    state_path: str | None = None,
    vector_floor: int = 0,
    rerank_mode: str = "relevant_only",
    token_budget: int | None = None,
    # graph auth appended at the tail to preserve positional back-compat.
    graph_user: str = "",
    graph_password: str = "",
    graph_database: str | None = None,
    # service-key auth (multi-tenant): the MCP process runs AS one principal.
    auth_enabled: bool = False,
    api_key: str | None = None,
    keys_file: str | None = None,
    # Payload schema of the collection recall reads (keyword-position tail;
    # a pre-existing collection keeps its own field names / numeric epochs).
    text_key: str = "text",
    timestamp_key: str = "timestamp",
    timestamp_format: str = "iso",
    text_search: str = "auto",
    resolve_roots: list[str] | None = None,
    # Provider knobs — appended at the TAIL to preserve positional
    # back-compat for existing library callers.
    ollama_host: str | None = None,
    embedding_timeout: int | None = None,
    # Extension hooks (tail-appended): a downstream deployment previously had
    # to monkeypatch module attributes to supply its own reranker or wrap the
    # recall flow — both fragile by construction.
    reranker: RecallReranker | None = None,
    recall_middleware: Callable[..., list[Any]] | None = None,
    # Quota store for the remember tool's per-tenant storage cap — the same
    # file `serve --quotas-file` reads. Tail-appended; None falls back to
    # MNEMOSTACK_QUOTAS_FILE, then the default path, so a deployment that
    # configures quotas anywhere non-default MUST pass this (or the env var)
    # to keep MCP writes under the same caps as HTTP writes.
    quotas_file: str | None = None,
    #: Ceiling on the freshness stage's access bonus; 0 removes the access
    #: signal from ranking. At the very TAIL, like every knob above it —
    #: this signature is positionally stable and a mid-insert would land a
    #: caller's `reranker` in someone else's parameter. This surface needs
    #: the knob for the same reason the HTTP one does: an MCP deployment
    #: whose CLIENTS stamp `last_accessed` cannot escape the term by
    #: leaving access recording off, because the stage reads those keys
    #: whoever wrote them.
    access_bonus_max: float = DEFAULT_ACCESS_BONUS_MAX,
    # LLM host/timeout, resolved through `llm_kwargs` (None host = inherit
    # `ollama_host` for the ollama provider). Appended at the tail — the
    # positional-tail pin in test_provider_plumbing guards exactly this.
    llm_host: str | None = None,
    llm_timeout: int | None = None,
    # Tenant every recall runs under (MNEMOSTACK_TENANT / recall.tenant via
    # the standalone main()); allow_cross_tenant silences the fail-closed
    # guard for deliberate cross-tenant tooling. Appended at the tail — the
    # positional-tail pin in test_provider_plumbing guards exactly this.
    default_tenant: str | None = None,
    allow_cross_tenant: bool = False,
    # Qdrant quantization search parameters for dense queries. Appended at
    # the tail — the positional-tail pin in test_provider_plumbing guards it.
    quantization_rescore: bool | None = None,
    quantization_oversampling: float | None = None,
    hnsw_ef: int | None = None,
    transport: str = "stdio",
    secret_policy: str = "off",
    overall_deadline: float | None = None,
    remote_window_size: int = 1,
    arm_depth: int | None = None,
    reranker_backend: str = "llm",
    decisions_model: str = DEFAULT_DECISIONS_MODEL,
    *,
    on_retracted: str = "reactivate",
) -> Any:
    """Build and return a configured FastMCP server.

    Args:
        collection: Qdrant collection name
        embedding_provider: embedding provider name (registered in mnemostack.embeddings)
        embedding_model: embedding model override (None uses provider default)
        ollama_host: Ollama endpoint for the embedding provider (None = the
            provider's own resolution: native OLLAMA_HOST env, then localhost)
        embedding_timeout: embedding request timeout in seconds (None =
            provider default)
        llm_provider: LLM provider name for answer generation
        llm_model: LLM model override (None uses provider default)
        qdrant_host: Qdrant URL
        memgraph_uri: if provided, register graph tools (e.g. bolt://localhost:7687)
        state_path: JSON state file for feedback / stateful recall stages
        vector_floor: protect top-N raw-vector candidates from later ranking stages
        rerank_mode: LLM reranker mode for service parity
        token_budget: default token budget applied to search/answer recall when
            the tool call does not pass one (None = no budget)
        transport: stdio binds one process key; http requires each request's Bearer key
        remote_window_size: sliding-window chunks for memories written by
            ``mnemostack_remember`` (``ingest.remote_window_size``); 1 = none
        arm_depth: candidates per retrieval arm; None keeps the default depth
        reranker_backend: built-in reranker to use, either "llm" or "decisions"
        decisions_model: model to use with the OpenAI Decisions API
        on_retracted: how writes handle matching retracted memories and closed graph facts
        reranker: a ready reranker instance used as-is (any object with
            ``rerank(query, results)``). When provided, the server does NOT
            resolve an answer LLM for reranking purposes, so a scoring
            reranker works with no generative LLM configured. None = use
            the configured backend.
        recall_middleware: optional policy wrapper around the recall flow,
            called as ``middleware(recall_flow, recaller, query, limit,
            **kwargs)`` and expected to return the result list. The real
            ``recall_flow`` arrives as the first argument, so a middleware
            forwards ``**kwargs`` unchanged instead of reproducing the flow's
            keyword contract (``pipeline``, ``reranker``, ``filters``,
            ``trace``, ``token_budget``, ``include_invalidated``, ``as_of``,
            ``tenant``). Applies to both search and the top-level answer
            recall (the answer generator's internal retry sub-recalls are
            not wrapped); runs inside the caller's request, so it must stay
            thread-safe and fail-open like the flow it wraps. TRUST
            BOUNDARY: this is build-time operator code — under auth, tenant
            confinement holds only when the middleware forwards ``tenant``
            and ``trace`` unchanged into the flow it was given; dropping
            them (or querying ``recaller`` directly) bypasses the tenant
            backstops and the trace scrub.

    Returns:
        FastMCP instance ready to .run()

    Raises:
        ImportError: if fastmcp not installed (install with mnemostack[mcp])
    """
    # One identity for every consumer: the BM25 corpus stamp, tool reads and
    # writes. A blank configured default is no tenant (see normalize_tenant).
    from ..config import normalize_tenant

    default_tenant = normalize_tenant(default_tenant)
    if not _FASTMCP_AVAILABLE:
        raise ImportError("fastmcp not installed. Install with: pip install 'mnemostack[mcp]'")
    # Fail a schema-key misconfiguration at BOOT (HTTP does the same) —
    # a bad text/timestamp key must not 500 every remember call instead.
    ensure_remote_schema_keys(text_key, timestamp_key)
    from ..ingest_policy import IngestPolicyError, SecretPolicy

    ingest_policy = SecretPolicy(secret_policy)
    validate_on_retracted(on_retracted)
    validate_arm_depth(arm_depth)
    if reranker is None:
        validate_reranker_settings(reranker_backend, decisions_model)
        if reranker_backend == "decisions":
            reranker = build_decisions_reranker(decisions_model, arm_depth)
    if remote_window_size < 1:
        raise ValueError("remote_window_size must be >= 1")
    if timestamp_format not in ("iso", "epoch", "epoch_ms"):
        # HTTP fails a typo'd format loud at boot (eager TemporalRetriever);
        # MCP builds retrievers lazily, so an unvalidated format could reach
        # the remember tool's domain conversion first — same eager check.
        raise ValueError(
            "timestamp_format must be one of ('iso', 'epoch', 'epoch_ms'), "
            f"got {timestamp_format!r}"
        )
    if rerank_mode not in RERANK_MODES:
        allowed = ", ".join(sorted(RERANK_MODES))
        raise ValueError(f"rerank_mode must be one of: {allowed}")
    from mnemostack.config import llm_kwargs, resolve_text_search_mode

    resolve_text_search_mode(text_search, bm25_paths)

    if transport not in {"stdio", "http"}:
        raise ValueError("MCP transport must be stdio or http")
    if transport == "http" and not auth_enabled:
        raise ValueError("HTTP MCP requires service-key authentication")
    if transport == "http" and api_key:
        raise ValueError("HTTP MCP uses each request's Bearer key, not a process API key")

    resolved_state_path = state_path or default_state_path()
    # The tool functions take a per-call `token_budget` parameter that
    # shadows the factory argument; keep the server-wide default reachable.
    # 0 or negative means "no budget" (apply_token_budget requires >= 1).
    default_token_budget = token_budget if token_budget is not None and token_budget > 0 else None

    # ----- Auth (multi-tenant). MCP's stdio transport is one client per process,
    # so (unlike HTTP) there is no per-request credential — the server is launched
    # WITH a service key that resolves the tenant + scopes for the whole process.
    # The key is re-verified on every tool call so a mid-session revocation takes
    # effect immediately (fail closed). HTTP instead verifies each request's key.
    key_store = None
    http_auth = None
    if auth_enabled:
        from ..auth import make_key_store

        # Backend selected by MNEMOSTACK_KEYSTORE (file default, openbao optional);
        # a selected-but-misconfigured backend raises here (boot fails loud).
        key_store = make_key_store(keys_file)
        if transport == "stdio" and not api_key:
            raise ValueError(
                "auth enabled but no service key provided (set --api-key or MNEMOSTACK_API_KEY)"
            )
        if transport == "stdio" and api_key and key_store.verify(api_key) is None:
            raise ValueError("auth enabled but the provided service key is invalid or revoked")
        if transport == "http":
            import asyncio

            from fastmcp.server.auth import AccessToken, TokenVerifier

            class ServiceKeyVerifier(TokenVerifier):
                async def verify_token(self, token: str) -> AccessToken | None:
                    assert key_store is not None
                    principal = await asyncio.to_thread(key_store.verify, token)
                    if principal is None:
                        return None
                    return AccessToken(
                        token=token,
                        client_id=principal.key_id or "service-key",
                        scopes=sorted(principal.scopes),
                    )

            http_auth = ServiceKeyVerifier()

    mcp = FastMCP("mnemostack", auth=http_auth) if http_auth is not None else FastMCP("mnemostack")

    def _authorize(scope: str):
        """Principal for an authenticated call, or None when auth is off. Re-verifies
        the request key or stdio-bound key each call; raises _AuthError
        on a revoked key or insufficient scope."""
        if not auth_enabled:
            return None
        presented_key = api_key
        if transport == "http":
            from fastmcp.server.dependencies import get_access_token

            token = get_access_token()
            presented_key = token.token if token is not None else None
        principal = key_store.verify(presented_key) if (key_store and presented_key) else None
        if principal is None:
            raise _AuthError("service key invalid or revoked")
        if not principal.can(scope):
            raise _AuthError(f"key lacks '{scope}' scope")
        return principal

    def _tenant_of(principal: Any) -> str | None:
        # Auth on: the key decides. Auth off: the configured scope — one
        # resolution point for every tool, reads and writes alike.
        if principal is not None:
            return principal.tenant
        return default_tenant

    # Lazy-initialize components so server boots even if e.g. GEMINI_API_KEY missing.
    # Tool calls can run concurrently; the lock makes each component initialize
    # exactly once instead of racing into duplicate providers/clients.
    rollup = HourlyStats(stats_file_from_env())
    _components: dict[str, Any] = {}
    _components_lock = threading.RLock()

    def _component(name: str, factory):
        with _components_lock:
            if name not in _components:
                _components[name] = factory()
            return _components[name]

    def _get_embedding():
        return _component(
            "embedding",
            lambda: get_provider(
                embedding_provider,
                **provider_kwargs(
                    embedding_provider,
                    model=embedding_model,
                    ollama_host=ollama_host,
                    timeout=embedding_timeout,
                ),
            ),
        )

    def _get_vector():
        def _make():
            from mnemostack.config import resolve_text_search_mode

            # The remember tool WRITES through this store: under
            # text_search=sparse it must maintain the named sparse vector on
            # every point, or remembered memories silently drop out of the
            # sparse lexical arm (and demand a backfill later).
            mode = resolve_text_search_mode(text_search, bm25_paths)
            try:
                configured = Config.load().timestamp_index
            except Exception:  # noqa: BLE001
                configured = None
            timestamp_kwargs = (
                {"timestamp_index": configured}
                if configured == (timestamp_key, timestamp_format) else {}
            )
            return VectorStore(
                collection=collection,
                dimension=_get_embedding().dimension,
                host=qdrant_host,
                sparse_text=mode == "sparse",
                text_key=text_key,
                **timestamp_kwargs,
                **quantization_kwargs(quantization_rescore, quantization_oversampling, hnsw_ef),
            )

        return _component("vector", _make)

    def _get_vector_payload_only():
        # Invalidation is a payload write (retrieve + set_payload) that never
        # touches vectors, so it must not require the embedding provider —
        # otherwise a missing/unconfigured provider would break a pure payload
        # op. The dimension is unused by those calls.
        return _component(
            "vector_payload_only",
            lambda: VectorStore(collection=collection, dimension=1, host=qdrant_host),
        )

    def _build_recaller():
        from mnemostack.config import AUTO_NATIVE_BM25, resolve_text_search_mode
        from mnemostack.recall import (
            QdrantNativeBM25Retriever,
            QdrantSparseRetriever,
        )

        emb = _get_embedding()
        vec = _get_vector()
        schema_kw = {
            "text_key": text_key,
            "timestamp_key": timestamp_key,
            "timestamp_format": timestamp_format,
        }
        mode = resolve_text_search_mode(text_search, bm25_paths)
        lexical_arms: list[Any] = []
        if mode == "bm25":
            bm25_docs = build_bm25_docs(bm25_paths)
            if bm25_docs:
                lexical_arms.append(
                    BM25Retriever(
                        docs=bm25_docs,
                        timestamp_key=timestamp_key,
                        timestamp_format=timestamp_format,
                        # Same rule as serve: stamp only a scoped,
                        # unauthenticated process's own corpus.
                        tenant=None if auth_enabled else default_tenant,
                    )
                )
        elif mode in ("native_bm25", AUTO_NATIVE_BM25):
            lexical_arms.append(
                QdrantNativeBM25Retriever(
                    vector_store=vec, require_index=mode == AUTO_NATIVE_BM25, **schema_kw
                )
            )
        elif mode == "sparse":
            sparse_store = VectorStore(
                collection=collection,
                dimension=1,  # sparse queries never touch the dense space
                host=qdrant_host,
                sparse_text=True,
                text_key=text_key,
            )
            lexical_arms.append(
                QdrantSparseRetriever(vector_store=sparse_store, text_key=schema_kw["text_key"], timestamp_key=schema_kw["timestamp_key"], timestamp_format=schema_kw["timestamp_format"])
            )
        retrievers = [
            VectorRetriever(
                embedding=emb,
                vector_store=vec,
                text_key=text_key,
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
            ),
            *lexical_arms,
            MemgraphRetriever(
                uri=memgraph_uri,
                user=graph_user,
                password=graph_password,
                database=graph_database,
                timeout=graph_timeout,
                chunk_filter_probe=chunk_filter_probe_via(
                    vec,
                    timestamp_key=timestamp_key,
                    timestamp_format=timestamp_format,
                ),
            )
            if memgraph_uri
            else None,
            TemporalRetriever(
                embedding=emb,
                vector_store=vec,
                text_key=text_key,
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
            ),
        ]
        return Recaller(
            retrievers=[r for r in retrievers if r is not None],
            vector_floor=max(0, int(vector_floor)),
            overall_deadline=overall_deadline,
            text_key=text_key,
            timestamp_key=timestamp_key,
            timestamp_format=timestamp_format,
            default_tenant=default_tenant,
            allow_cross_tenant=allow_cross_tenant,
        )

    def _get_recaller():
        return _component("recaller", _build_recaller)

    def _get_answer_gen():
        return _component(
            "answer",
            lambda: AnswerGenerator(
                llm=get_llm(
                    llm_provider,
                    **llm_kwargs(
                        llm_provider,
                        model=llm_model,
                        llm_host=llm_host,
                        embedding_ollama_host=ollama_host,
                        timeout=llm_timeout,
                    ),
                ),
                recaller=_get_recaller(),
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
                arm_depth=arm_depth,
            ),
        )

    def _get_pipeline():
        # The graph is tenant-scoped now: the GraphResurrection stage confines its
        # seed walk to the caller's tenant (threaded in via the recall's pipeline
        # context) and stamps `tenant_id` on what it injects, so it's safe to keep
        # in the pipeline under auth — a tenant only ever resurrects its own nodes.
        return _component(
            "pipeline",
            lambda: build_full_pipeline(
                state_store=FileStateStore(resolved_state_path),
                access_bonus_max=access_bonus_max,
                graph_uri=memgraph_uri,
                graph_user=graph_user,
                graph_password=graph_password,
                graph_database=graph_database,
                graph_timeout=graph_timeout,
                text_key=text_key,
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
            ),
        )

    def _get_reranker():
        if reranker is not None:
            # A ready instance wins over internal construction — and no
            # answer LLM is resolved for reranking purposes, so a scoring
            # reranker works without any generative LLM configured.
            return reranker
        return _component(
            "reranker",
            lambda: Reranker(
                llm=get_llm(
                    llm_provider,
                    **llm_kwargs(
                        llm_provider,
                        model=llm_model,
                        llm_host=llm_host,
                        embedding_ollama_host=ollama_host,
                        timeout=llm_timeout,
                    ),
                ),
                max_items=20,
                rerank_mode=rerank_mode,
            ),
        )

    def _run_recall(
        query: str,
        limit: int,
        filters: dict[str, Any] | None = None,
        token_budget_override: int | None = None,
        include_invalidated: bool = False,
        as_of: str | None = None,
        tenant: str | None = None,
    ) -> tuple[list[Any], RecallTrace]:
        started = time.perf_counter()
        trace = RecallTrace()
        try:
            recaller = _get_recaller()
            try:
                call_reranker = _get_reranker()
            except Exception:  # noqa: BLE001 — LLM not configured; recall still works
                call_reranker = None
                trace.mark("reranker:unavailable")
            flow_kwargs: dict[str, Any] = dict(
                pipeline=_get_pipeline(),
                reranker=call_reranker,
                filters=filters,
                trace=trace,
                # Per-call budget wins; unset falls back to the server-wide default.
                token_budget=(
                    token_budget_override
                    if token_budget_override is not None
                    else default_token_budget
                ),
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
            )
            if arm_depth is not None:
                flow_kwargs.update(vector_limit=arm_depth, bm25_limit=arm_depth)
            if recall_middleware is not None:
                # The middleware receives the REAL flow as its first argument, so
                # it can wrap policy around the call (widen pools, merge, re-rank)
                # and forward **kwargs unchanged — it never has to reproduce
                # recall_flow's keyword contract.
                results = recall_middleware(recall_flow, recaller, query, limit, **flow_kwargs)
            else:
                results = recall_flow(recaller, query, limit, **flow_kwargs)
        except CrossTenantRecallError:
            raise
        except Exception:
            if rollup.path is not None:
                rollup.record_recall(tenant, (time.perf_counter() - started) * 1000, ["recall:error"])
            raise
        if rollup.path is not None:
            rollup.record_recall(
                tenant, (time.perf_counter() - started) * 1000,
                set(trace.degraded).difference(trace.notes),
            )
        return results, trace

    def _get_feedback_pipeline():
        if "feedback_pipeline" not in _components:
            _components["feedback_pipeline"] = build_full_pipeline(
                state_store=FileStateStore(resolved_state_path),
                access_bonus_max=access_bonus_max,
                graph_uri=None,
                text_key=text_key,
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
            )
        return _components["feedback_pipeline"]

    # ---------- tools ----------

    @mcp.tool()
    def mnemostack_health() -> dict:
        """Check health of all mnemostack components.

        Read-only. Requires the read scope when authentication is enabled.
        Returns a JSON
        object with ok (bool) and per-component status for the embedding
        provider, Qdrant vector store, and optional Memgraph graph database.
        Use this to verify the memory backend is reachable before issuing recall
        queries.
        """
        try:
            tenant = _tenant_of(_authorize("read"))
        except Exception as e:
            return {"ok": False, "error": _error_text(e, transport)}
        result: dict[str, Any] = {"ok": True, "components": {}}
        try:
            emb = _get_embedding()
            ok, msg = emb.health_check()
            result["components"]["embedding"] = {
                "ok": ok,
                "provider": emb.name,
                "dimension": emb.dimension,
                "message": ("ok" if ok else "component unavailable") if transport == "http" else msg,
            }
            if not ok:
                result["ok"] = False
        except Exception as e:  # noqa: BLE001
            result["components"]["embedding"] = {"ok": False, "error": _error_text(e, transport)}
            result["ok"] = False

        try:
            vec = _get_vector()
            exists = vec.collection_exists()
            count = (vec.count(tenant=tenant) if tenant is not None else vec.count()) if exists else 0
            result["components"]["vector"] = {
                "ok": True,
                "collection": vec.collection,
                "exists": exists,
                "points": count,
            }
        except Exception as e:  # noqa: BLE001
            result["components"]["vector"] = {"ok": False, "error": _error_text(e, transport)}
            result["ok"] = False

        if memgraph_uri:
            gs = None
            try:
                from ..graph.factory import make_graph_store

                gs = make_graph_store(
                    memgraph_uri,
                    timeout=graph_timeout,
                    user=graph_user,
                    password=graph_password,
                    database=graph_database,
                )
                ok, msg = gs.health_check()
                result["components"]["graph"] = {
                    "ok": ok,
                    # Graph counts have no tenant-scoped API. Never return
                    # global totals to a scoped caller.
                    "nodes": gs.count_nodes() if ok and tenant is None else None,
                    "edges": gs.count_edges() if ok and tenant is None else None,
                    "message": ("ok" if ok else "component unavailable") if transport == "http" else msg,
                }
                if not ok:
                    result["ok"] = False
            except Exception as e:  # noqa: BLE001
                result["components"]["graph"] = {"ok": False, "error": _error_text(e, transport)}
                result["ok"] = False
            finally:
                if gs is not None:
                    try:
                        gs.close()
                    except Exception as e:
                        result["components"]["graph"] = {"ok": False, "error": _error_text(e, transport)}
                        result["ok"] = False

        return result

    @mcp.tool()
    def mnemostack_search(
        query: Annotated[
            str,
            Field(description="Natural language question or keyword to search memories for"),
        ],
        limit: Annotated[
            int,
            Field(description="Maximum number of results to return (default 10)", ge=1),
        ] = 10,
        include_trace: Annotated[
            bool,
            Field(description="Include the per-retriever recall trace (debug; verbose)"),
        ] = False,
        filters: Annotated[
            dict[str, Any] | None,
            Field(
                description=(
                    "Payload filters applied inside every retriever: exact match "
                    '({"tenant": "a"}) or gte/lte range ({"timestamp": '
                    '{"gte": "2026-01-01"}}). Results never include points '
                    "outside the filtered scope."
                )
            ),
        ] = None,
        token_budget: Annotated[
            int | None,
            Field(
                description=(
                    "Hard cap on the total (estimated) text tokens of the "
                    "returned results; the final ranking is cut to the prefix "
                    "that fits. Unset uses the server-wide default, if any."
                ),
                ge=1,
            ),
        ] = None,
        include_invalidated: Annotated[
            bool,
            Field(
                description=(
                    "Include facts marked stale. Default false: memories with "
                    "an invalidated_at marker are hidden from recall."
                )
            ),
        ] = False,
        as_of: Annotated[
            str | None,
            Field(
                description=(
                    "Point-in-time recall (ISO-8601): return facts valid at "
                    "this world-time instant, ignoring later invalidation."
                )
            ),
        ] = None,
    ) -> dict:
        """Search indexed memories with hybrid recall.

        Read-only. Requires the read scope when authentication is enabled. Use this when
        you need raw memory matches rather than a synthesized answer. Returns a
        JSON object with ok, query, count, results, tokens_estimate (estimated
        total text tokens of the results), notes (the AUTHORITATIVE list of
        routine signals for stages that did not apply — e.g.
        temporal:no_parse on any query without a date; NOT a fault), and
        degraded (components that actually fell back, plus a deprecated
        back-compat duplicate of the routine tags until the next major; an
        entry absent from notes is a real fault).
        Results are ranked by reciprocal rank fusion of BM25, semantic, graph,
        and temporal retrievers when configured; each result includes id, text,
        score, sources, payload, and annotations. Stale facts (invalidated_at set) are
        hidden by default; use include_invalidated or as_of to see them.
        """
        try:
            principal = _authorize("read")
            tenant = _tenant_of(principal)
            validate_filters(filters)
            results, trace = _run_recall(
                query, limit, filters, token_budget, include_invalidated, as_of,
                tenant=tenant,
            )
            response = {
                "ok": True,
                "query": query,
                "count": len(results),
                "degraded": trace.degraded,
                "notes": trace.notes,
                "tokens_estimate": sum_tokens(results),
                "results": [
                    {
                        "id": r.id,
                        "text": r.text,
                        "score": round(r.score, 4),
                        "sources": r.sources,
                        "payload": _public_payload(r.payload),
                        "annotations": getattr(r, "annotations", {}),
                    }
                    for r in results
                ],
            }
            if include_trace:
                response["trace"] = trace.to_dict()
            return response
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": _error_text(e, transport), "query": query}

    @mcp.tool()
    def mnemostack_answer(
        query: Annotated[
            str,
            Field(description="Natural language question or keyword to search memories for"),
        ],
        limit: Annotated[
            int,
            Field(description="Maximum number of results to return (default 10)", ge=1),
        ] = 10,
        filters: Annotated[
            dict[str, Any] | None,
            Field(
                description=(
                    "Payload filters applied inside every retriever (exact match "
                    "or gte/lte ranges); the answer is generated only from "
                    "memories inside the filtered scope."
                )
            ),
        ] = None,
        token_budget: Annotated[
            int | None,
            Field(
                description=(
                    "Hard cap on the total (estimated) text tokens of the "
                    "memories fed to the answer LLM (same contract as "
                    "mnemostack_search). Unset uses the server-wide default."
                ),
                ge=1,
            ),
        ] = None,
        include_invalidated: Annotated[
            bool,
            Field(
                description="Include facts marked stale (default false; same as mnemostack_search)."
            ),
        ] = False,
        as_of: Annotated[
            str | None,
            Field(
                description="Point-in-time recall (ISO-8601); same contract as mnemostack_search."
            ),
        ] = None,
    ) -> dict:
        """Answer a question using retrieved memories.

        Read-only. Requires the read scope when authentication is enabled. Use this when
        you want a concise factual answer synthesized from memory search results
        instead of the raw matches returned by mnemostack_search. Returns a JSON
        object with ok, query, answer text, confidence (0.0-1.0), sources,
        notes (the AUTHORITATIVE routine signals — e.g. temporal:no_parse on
        any query without a date; NOT a fault), degraded (components that
        actually fell back, plus a deprecated back-compat duplicate of the
        routine tags until the next major),
        fallback_recommended, tokens_estimate (estimated text tokens of the
        context memories), tokens_used (LLM-provider-reported usage for the
        answer call; null when unreported), and error. Stale facts are hidden
        by default; use include_invalidated or as_of to see them.
        """
        effective_budget = token_budget if token_budget is not None else default_token_budget
        try:
            principal = _authorize("read")
            tenant = _tenant_of(principal)
            validate_filters(filters)
            gen = _get_answer_gen()
            memories, trace = _run_recall(
                query, limit, filters, effective_budget, include_invalidated, as_of, tenant=tenant
            )
            # recall_filters keeps the generator's retry sub-recalls inside
            # the same filtered scope; the budget must reach the generator
            # too, or those sub-recalls would prompt unbudgeted. tenant scopes
            # those retry sub-recalls to the caller's tenant as well.
            answer = gen.generate(
                query,
                memories,
                recall_filters=filters,
                token_budget=effective_budget,
                include_invalidated=include_invalidated,
                as_of=as_of,
                tenant=tenant,
                **({"trace": trace} if get_deadline(trace) is not None else {}),
            )
            # Prefer the generator's own estimate: its retry paths can swap
            # in a freshly recalled context pool. getattr: custom/duck-typed
            # answer generators may return objects predating these fields.
            tokens_estimate = getattr(answer, "context_tokens_estimate", None)
            if tokens_estimate is None:
                tokens_estimate = sum_tokens(memories)
            return {
                "ok": answer.ok,
                "query": query,
                "answer": answer.text,
                "confidence": round(answer.confidence, 3),
                "sources": answer.sources,
                "degraded": trace.degraded,
                "notes": trace.notes,
                "fallback_recommended": gen.should_fallback(answer),
                "tokens_estimate": tokens_estimate,
                "tokens_used": getattr(answer, "tokens_used", None),
                "error": _error_text(answer.error, transport),
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": _error_text(e, transport), "query": query}

    @mcp.tool()
    def mnemostack_resolve(
        chunk_id: Annotated[
            str,
            Field(description="The [id:...] value from a recall result or answer citation"),
        ],
    ) -> dict:
        """Verify a citation: resolve a chunk id back to its source document.

        Re-reads the CURRENT source and returns an honest verdict: intact /
        source_changed / moved (citation still supported), changed / missing
        (not supported by the current source), or unresolvable (cannot be
        verified from this process). Includes the snapshot-hash comparison and
        the fragment when locatable. Read-only; never mutates stored memory;
        runs outside the recall path. Resolution is confined to the corpus
        root recorded at ingest — there is deliberately no way for a caller
        to point it at another directory.
        """
        try:
            from ..provenance import resolve_citation

            principal = _authorize("read")
            # Payload-only store: resolving never embeds, so a missing or
            # unconfigured embedding provider must not break verification.
            # allowed_roots: the stored index_root is payload data, not a
            # security boundary — empty (unset) keeps this tool fail-closed.
            res = resolve_citation(
                _get_vector_payload_only(),
                chunk_id,
                tenant=_tenant_of(principal),
                text_key=text_key,
                allowed_roots=list(resolve_roots or []),
            )
            return {"ok": True, **res.to_dict()}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": _error_text(e, transport), "chunk_id": chunk_id}

    @mcp.tool()
    def mnemostack_invalidate(
        ids: Annotated[
            # StrictInt: the lax union coerces JSON true/false to point ids
            # 1/0. No schema-level list caps — the shared validator enforces
            # them INSIDE the handler so violations return the documented
            # {ok: false, error_kind: "invalid_argument"} shape instead of a
            # protocol-level rejection.
            list[str | StrictInt],
            Field(description="Point id(s) to mark stale (string or integer)"),
        ],
        valid_until: Annotated[
            str | None,
            Field(
                description=(
                    "World-time the fact stopped being true (ISO-8601); "
                    "optional, separate from the system-time invalidation stamp. "
                    "Null preserves the stored value; clearing it is unsupported."
                )
            ),
        ] = None,
        invalidated_at: Annotated[
            str | None,
            Field(description="System-time stamp (ISO-8601); default: now (UTC)"),
        ] = None,
        index_root: Annotated[
            str | None,
            Field(
                description=(
                    "Owner guard: when set, points owned by a different "
                    "index_root are skipped, so one root cannot invalidate "
                    "another's chunks in a shared collection."
                )
            ),
        ] = None,
    ) -> dict:
        """Mark memories stale by id, non-destructively.

        A write tool (parallel to mnemostack_graph_add_triple). Sets
        invalidated_at (and optionally valid_until) on each point's payload
        without deleting or re-embedding it; invalidated facts drop out of
        default recall but stay reachable via include_invalidated / as_of.
        Points that do not exist are skipped. Pass index_root in multi-root
        collections to avoid marking another root's chunks stale. Returns ok,
        requested, and invalidated (the number of points actually updated).
        """
        try:
            try:
                tenant = _tenant_of(_authorize("write"))
            except _AuthError as e:
                return {
                    "ok": False,
                    "error": _error_text(e, transport),
                    "error_kind": "unauthorized",
                    "requested": len(ids),
                }
            # Shared with POST /invalidate so both surfaces enforce the
            # identical contract (ISO timestamps, id shapes, caps).
            problem = validate_remote_invalidate(
                ids, invalidated_at, valid_until, index_root
            )
            if problem:
                return {
                    "ok": False,
                    "error": problem,
                    "error_kind": "invalid_argument",
                    "requested": len(ids),
                }
            # tenant owner-guard: only pass it when set so a custom store without
            # the parameter (and the single-tenant path) is unaffected.
            tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
            payload_store = _get_vector_payload_only()
            # HTTP-parity pre-bootstrap short-circuit: before the first
            # write the collection doesn't exist (lazy bootstrap) — report
            # zero effect like unknown ids, not an opaque backend error.
            # getattr probe, not except: duck stores without the hook
            # proceed as before.
            exists_fn = getattr(payload_store, "collection_exists", None)
            if callable(exists_fn) and not exists_fn():
                return {"ok": True, "requested": len(ids), "invalidated": 0}
            # Dedup after coercion — duplicates would inflate `invalidated`.
            point_ids = list(dict.fromkeys(coerce_point_ids(ids)))
            # Retracted text must not stay readable through a window chunk.
            with member_retraction(
                payload_store, point_ids, tenant=tenant, active=remote_window_size > 1
            ):
                updated = payload_store.invalidate(
                    point_ids,
                    invalidated_at=invalidated_at,
                    valid_until=valid_until,
                    index_root=index_root,
                    **tkw,
                )
            return {
                "ok": True,
                "requested": len(ids),
                "invalidated": updated,
            }
        except Exception as e:  # noqa: BLE001
            # error_kind on every failure shape, mirroring mnemostack_remember.
            return {
                "ok": False,
                "error": _error_text(e, transport),
                "error_kind": "error",
                "requested": len(ids),
            }

    @mcp.tool()
    def mnemostack_remember(
        text: Annotated[
            str,
            Field(
                min_length=1,
                max_length=REMOTE_MAX_DOC_CHARS,
                description=(
                    "The memory content to store. Embedded server-side. Plain "
                    f"items are capped at {REMOTE_MAX_TEXT_CHARS} characters; "
                    "longer documents need chunk=true."
                ),
            ),
        ],
        source: Annotated[
            str,
            Field(
                description=(
                    "Logical origin (e.g. 'chat/2026-08-19'). With `offset` it "
                    "forms the deterministic id. Re-sending the same content "
                    "reuses the stored vector."
                )
            ),
        ] = "",
        offset: Annotated[
            int,
            Field(
                ge=0,
                le=REMOTE_MAX_OFFSET,
                description="Position within `source` for multi-part documents.",
            ),
        ] = 0,
        timestamp: Annotated[
            str | None,
            Field(
                description=(
                    "Event time of the content (ISO-8601); drives temporal recall."
                )
            ),
        ] = None,
        tags: Annotated[
            list[str] | None, Field(description="Optional tags stored in the payload.")
        ] = None,
        metadata: Annotated[
            dict[str, Any] | None,
            Field(
                description=(
                    "Free payload fields, filterable at recall. Server-reserved "
                    "keys (underscore-prefixed, structural ones like "
                    "tenant_id/source, tags/timestamp — use their dedicated "
                    "parameters — and the lifecycle marker invalidated_at, "
                    "settable only via mnemostack_invalidate) are rejected."
                )
            ),
        ] = None,
        chunk: Annotated[
            bool,
            Field(
                description=(
                    "Split a long document server-side into the same fixed "
                    "character windows `mnemostack index` uses (identical "
                    "chunk ids). Requires a non-empty source."
                )
            ),
        ] = False,
        restore: Annotated[
            bool, Field(description="Reactivate matching retracted memories in keep mode.")
        ] = False,
    ) -> dict:
        """Store a memory for the caller's tenant (the write counterpart of
        mnemostack_search).

        A write tool: requires the `write` scope, embeds server-side, and
        stamps the process key's tenant so the memory lands in — and is
        recallable from — exactly this tenant's scope. Ids are deterministic
        from (source, offset, text). Re-sent content reuses the stored vector.
        Long documents pass
        `chunk=true` and yield one result per chunk. Use
        mnemostack_invalidate to retract a stored memory.
        """
        try:
            try:
                tenant = _tenant_of(_authorize("write"))
            except _AuthError as e:
                return {"ok": False, "error": _error_text(e, transport), "error_kind": "unauthorized"}
            # The deployment's configured schema keys are reserved too —
            # metadata must not shadow what recall actually reads.
            schema_reserved = {text_key, timestamp_key} - {"text", "timestamp"}
            try:
                ingest_policy.check((text, source, timestamp, tags, metadata))
            except IngestPolicyError as e:
                return {"ok": False, "error": _error_text(e, transport), "error_kind": "ingest_policy"}
            problem = validate_remote_item(
                text,
                source,
                timestamp,
                list(tags or []),
                dict(metadata or {}),
                offset=offset,
                chunk=chunk,
                reserved_extra=schema_reserved or None,
            )
            if problem:
                # error_kind lets an agent distinguish "fix your input" from
                # backend conditions — MCP has no HTTP status codes to carry
                # the 400/507/503 split the HTTP surface uses.
                return {"ok": False, "error": problem, "error_kind": "invalid_argument"}
            item = IngestItem(
                text=text,
                source=source,
                offset=offset,
                metadata=dict(metadata or {}),
                tags=list(tags or []),
                timestamp=timestamp,
            )
            try:
                flat_items, _origins = expand_remote_items([(item, chunk)])
            except RemoteRequestTooLarge as e:
                # Same condition HTTP maps to 400: the caller must split the
                # document — an agent retrying a generic error would spin.
                return {"ok": False, "error": _error_text(e, transport), "error_kind": "invalid_argument"}
            max_points = None
            if tenant is not None:
                try:
                    from mnemostack.quotas import FileQuotaStore

                    resolved_quotas = (
                        quotas_file or os.environ.get("MNEMOSTACK_QUOTAS_FILE") or None
                    )
                    q = FileQuotaStore(resolved_quotas).get(tenant)
                    max_points = q.max_points if q is not None else None
                except Exception:  # noqa: BLE001 — quota store is fail-open by contract
                    # Fail-open is the quota contract (a guardrail, not a
                    # security boundary) — but never silently: this is the
                    # only signal that per-tenant caps stopped applying.
                    log.warning(
                        "quota store lookup failed; storage quota not enforced "
                        "for this remember call",
                        exc_info=True,
                    )
                    max_points = None
            try:
                results = ingest_remote_items(
                    _get_embedding(),
                    _get_vector(),
                    flat_items,
                    tenant=tenant,
                    max_points=max_points,
                    text_key=text_key,
                    timestamp_key=timestamp_key,
                    timestamp_format=timestamp_format,
                    secret_policy=secret_policy,
                    window_size=remote_window_size,
                    on_retracted=on_retracted,
                    restore=restore,
                    rollup=rollup,
                )
            except IngestPolicyError as e:
                return {"ok": False, "error": _error_text(e, transport), "error_kind": "ingest_policy"}
            except QuotaExceededError as e:
                return {"ok": False, "error": _error_text(e, transport), "error_kind": "quota_exceeded"}
            except EmbeddingSpaceError as e:
                return {"ok": False, "error": _error_text(e, transport), "error_kind": "embedding_space"}
            failed_n = sum(r.status == "failed" for r in results)
            if results and failed_n == len(results):
                # Same honesty rule as the HTTP 502: when EVERY item failed
                # to embed the write path is down — ok:true would hide it.
                return {
                    "ok": False,
                    "error": f"embedding failed for all {failed_n} item(s)",
                    "error_kind": "embedding_failed",
                }
            out: dict[str, Any] = {
                "ok": True,
                "results": [
                    {"id": r.id, "status": r.status, "offset": it.offset,
                     "retraction": r.retraction}
                    for r, it in zip(results, flat_items, strict=True)
                ],
                "stored": sum(r.status == "stored" for r in results),
                "duplicates": sum(r.status == "duplicate" for r in results),
                "failed": failed_n,
            }
            if results.windows is not None:
                # Same fields as the HTTP response's `windows`.
                out["windows"] = {
                    "created": results.windows.created,
                    "removed": results.windows.removed,
                    "ambiguous_offsets": results.windows.ambiguous_offsets,
                    "skipped_sources": results.windows.foreign_sources,
                    "blocked_by_secret_policy": results.windows.policy_blocked,
                    "complete": results.windows.complete,
                    "reason": results.windows.reason,
                }
            return out
        except Exception as e:  # noqa: BLE001
            # error_kind is present on EVERY failure shape of this tool;
            # "error" is the generic backend bucket (do not retry blindly).
            return {"ok": False, "error": _error_text(e, transport), "error_kind": "error"}

    @mcp.tool()
    def mnemostack_feedback(
        hit_id: str,
        signal: str,
        query: Annotated[
            str | None,
            Field(description="Natural language question or keyword associated with the feedback"),
        ] = None,
        query_type: str | None = None,
        source: str | None = None,
        sources: list[str] | None = None,
        reward: float | None = None,
    ) -> dict:
        """Record explicit feedback for stateful recall learning.

        Use signal='clicked' to also record inhibition-of-return exposure.
        Pass retriever labels from mnemostack_search results as sources so
        Q-learning can update source weights.
        """
        if signal not in {"useful", "irrelevant", "clicked"}:
            return {
                "ok": False,
                "error": "signal must be one of: useful, irrelevant, clicked",
            }
        if reward is not None and not 0.0 <= reward <= 1.0:
            return {"ok": False, "error": "reward must be in [0, 1]"}
        try:
            # write scope gates access; the learning state (Q-table + IoR) is
            # partitioned by the key's tenant, so feedback only ever moves this
            # tenant's own ranking state.
            tenant = _tenant_of(_authorize("write"))
            outcome = apply_feedback(
                _get_feedback_pipeline(),
                hit_id=hit_id,
                signal=signal,
                query=query,
                query_type=query_type,
                source=source,
                sources=sources or [],
                reward=reward,
                tenant=tenant,
            )
            return outcome.to_dict()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": _error_text(e, transport), "hit_id": hit_id}

    # ---------- graph tools (optional) ----------

    if memgraph_uri:
        # Conclusive tenant samples of the graph, re-checked every minute
        # (the recall guard's cadence); an undetermined answer is not kept.
        _graph_sample: dict[str, Any] = {"value": None, "at": float("-inf")}

        def _graph_multi_tenant(gs: Any) -> bool:
            import time as _time

            now = _time.monotonic()
            if _graph_sample["value"] is None or now - _graph_sample["at"] >= 60.0:
                sample = gs.tenant_sample()
                if sample is not None:
                    _graph_sample["value"] = sample
                    _graph_sample["at"] = now
            value = _graph_sample["value"]
            return value is not None and len(value) >= 2

        @mcp.tool()
        def mnemostack_graph_query(
            subject: str | None = None,
            predicate: str | None = None,
            obj: str | None = None,
            as_of: str | None = None,
            limit: Annotated[
                int,
                Field(description="Maximum number of graph triples to return (default 50)", ge=1),
            ] = 50,
        ) -> dict:
            """Query knowledge graph with optional SPO filters and point-in-time.

            All filter args are optional. If `as_of` is provided (ISO date),
            returns only facts valid at that date.
            """
            try:
                # Structured SPO query — the graph is tenant-scoped now, so under
                # auth we confine the query to the caller's tenant (both endpoints
                # pinned to `tenant`) rather than fail closed. With auth off: the
                # configured tenant scope, or unscoped when none is set.
                tenant = _tenant_of(_authorize("read"))
                from ..graph.factory import make_graph_store

                gs = make_graph_store(
                    memgraph_uri,
                    timeout=graph_timeout,
                    user=graph_user,
                    password=graph_password,
                    database=graph_database,
                )
                try:
                    # Fail closed like recall: an unscoped query over a
                    # graph holding several tenants would return all of
                    # them. A graph that cannot answer does not refuse.
                    if tenant is None and not allow_cross_tenant and _graph_multi_tenant(gs):
                        return {
                            "ok": False,
                            "error": (
                                "graph query without a tenant over a graph holding "
                                "several tenants. Scope the server (--tenant / "
                                "MNEMOSTACK_TENANT), enable auth, or set "
                                "MNEMOSTACK_ALLOW_CROSS_TENANT for deliberate "
                                "cross-tenant tooling."
                            ),
                        }
                    triples = gs.query_triples(
                        subject=subject,
                        predicate=predicate,
                        obj=obj,
                        as_of=as_of,
                        limit=limit,
                        tenant=tenant,
                    )
                finally:
                    gs.close()
                return {
                    "ok": True,
                    "count": len(triples),
                    "triples": [
                        {
                            "subject": t.subject,
                            "predicate": t.predicate,
                            "obj": t.obj,
                            "valid_from": t.valid_from,
                            "valid_until": t.valid_until,
                        }
                        for t in triples
                    ],
                }
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": _error_text(e, transport)}

        @mcp.tool()
        def mnemostack_graph_add_triple(
            subject: str,
            predicate: str,
            obj: str,
            valid_from: str | None = None,
            valid_until: str | None = None,
            restore: Annotated[
                bool, Field(description="Allow changing a closed graph fact in keep mode.")
            ] = False,
            memory_id: str | StrictInt | None = None,
        ) -> dict:
            """Add a temporal fact (subject, predicate, object) to the graph.

            Nodes are created on demand. valid_from/valid_until are optional
            ISO date strings for point-in-time validity. The optional memory_id
            references an existing memory in the caller's tenant.
            """
            try:
                # Structured write — stamp the caller's tenant so the triple lands
                # in that tenant's isolated subgraph (its nodes/edges carry
                # `tenant`), never a shared namespace. With auth off: the
                # configured tenant scope, or unscoped when none is set.
                try:
                    tenant = _tenant_of(_authorize("write"))
                except _AuthError as e:
                    return {"ok": False, "error": _error_text(e, transport), "error_kind": "unauthorized"}
                # Same contract as POST /triples (shared validator): predicate
                # shape (punctuation variants would silently collapse into one
                # relationship type), UTF-8 entities, ordered validity bounds.
                problem = validate_remote_triple(
                    subject, predicate, obj, valid_from, valid_until
                )
                if problem:
                    return {"ok": False, "error": problem, "error_kind": "invalid_argument"}
                try:
                    ingest_policy.check((subject, predicate, obj, valid_from, valid_until))
                except IngestPolicyError as e:
                    return {"ok": False, "error": _error_text(e, transport), "error_kind": "ingest_policy"}
                properties = {}
                if memory_id is not None:
                    try:
                        properties = fact_memory_properties(
                            _get_vector_payload_only(), memory_id, tenant=tenant,
                        )
                    except ValueError as e:
                        return {
                            "ok": False, "error": str(e), "error_kind": "invalid_argument",
                            "status_code": 422,
                        }
                from ..graph.factory import make_graph_store

                gs = make_graph_store(
                    memgraph_uri,
                    timeout=graph_timeout,
                    user=graph_user,
                    password=graph_password,
                    database=graph_database,
                )
                try:
                    kept_closed = gs.add_triple(
                        subject=subject,
                        predicate=predicate,
                        obj=obj,
                        valid_from=valid_from,
                        valid_until=valid_until,
                        tenant=tenant,
                        keep_closed=on_retracted == "keep" and not restore,
                        **({"properties": properties} if properties else {}),
                    )
                finally:
                    gs.close()
                return {
                    "ok": True, "subject": subject, "predicate": predicate, "obj": obj,
                    "kept_closed": bool(kept_closed),
                }
            except Exception as e:  # noqa: BLE001
                # error_kind on every failure shape, mirroring remember.
                return {"ok": False, "error": _error_text(e, transport), "error_kind": "error"}

        @mcp.tool()
        def mnemostack_graph_invalidate(
            subject: str,
            predicate: str,
            obj: str,
            valid_until: str | None = None,
        ) -> dict:
            """Retract one graph triple by closing matching open facts.

            valid_until is an ISO-8601 end time and defaults to now in UTC.
            Adding the same triple again without valid_until makes it current
            again. In keep mode, also set restore=true.
            """
            try:
                try:
                    tenant = _tenant_of(_authorize("write"))
                except _AuthError as e:
                    return {"ok": False, "error": _error_text(e, transport), "error_kind": "unauthorized"}
                problem = validate_remote_triple_invalidation(subject, predicate, obj, valid_until)
                if problem:
                    return {"ok": False, "error": problem, "error_kind": "invalid_argument"}
                ended = valid_until or datetime.now(timezone.utc).isoformat()
                from ..graph.factory import make_graph_store

                gs = make_graph_store(
                    memgraph_uri,
                    timeout=graph_timeout,
                    user=graph_user,
                    password=graph_password,
                    database=graph_database,
                )
                try:
                    closed = gs.invalidate(subject, predicate, obj, ended, tenant=tenant)
                finally:
                    try:
                        gs.close()
                    except Exception as e:  # noqa: BLE001
                        log.debug("Graph store close failed: %s", type(e).__name__)
                return {"ok": True, "closed": closed}
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "error": _error_text(e, transport), "error_kind": "error"}

    if secret_policy == "block":
        from fastmcp.server.middleware import Middleware
        from fastmcp.tools import ToolResult

        class _SecretIngressMiddleware(Middleware):
            async def on_call_tool(self, context: Any, call_next: Any) -> Any:
                name = context.message.name
                if name in (
                    "mnemostack_remember",
                    "mnemostack_graph_add_triple",
                    "mnemostack_graph_invalidate",
                ):
                    # Check before FastMCP validates arguments: validation errors
                    # otherwise echo raw values into framework logs/responses.
                    try:
                        _authorize("write")
                    except _AuthError as exc:
                        return ToolResult(structured_content={
                            "ok": False, "error": str(exc), "error_kind": "unauthorized",
                        })
                    arguments = context.message.arguments
                    if name == "mnemostack_graph_invalidate":
                        if (
                            not isinstance(arguments, Mapping)
                            or arguments.keys() - {"subject", "predicate", "obj", "valid_until"}
                            or any(not isinstance(arguments.get(key), str)
                                   for key in ("subject", "predicate", "obj"))
                            or not isinstance(arguments.get("valid_until"), (str, type(None)))
                        ):
                            return ToolResult(structured_content={
                                "ok": False,
                                "error": "invalid tool arguments",
                                "error_kind": "invalid_argument",
                            })
                    else:
                        try:
                            ingest_policy.check(arguments)
                        except IngestPolicyError as exc:
                            return ToolResult(structured_content={
                                "ok": False, "error": str(exc), "error_kind": "ingest_policy",
                            })
                return await call_next(context)

        mcp.add_middleware(_SecretIngressMiddleware())
    return mcp


def main() -> None:
    """Entry point for `python -m mnemostack.mcp.server`.

    Reads config from env vars:
        MNEMOSTACK_COLLECTION       (default: mnemostack)
        MNEMOSTACK_EMBEDDING        (default: gemini)
        MNEMOSTACK_EMBEDDING_MODEL  (default: provider default)
        MNEMOSTACK_LLM              (default: gemini)
        MNEMOSTACK_LLM_MODEL        (default: provider default)
        MNEMOSTACK_QDRANT_HOST      (default: http://localhost:6333)
        MNEMOSTACK_ON_RETRACTED     (default: reactivate)
        MNEMOSTACK_MEMGRAPH_URI     (default: none — graph tools disabled)
        MNEMOSTACK_GRAPH_TIMEOUT    (default: 5.0)
        MNEMOSTACK_BM25_PATHS       (default: none, os.pathsep-separated paths)
        MNEMOSTACK_STATE_PATH       (default: $XDG_STATE_HOME/mnemostack/server-state.json,
                                     falling back to ~/.local/state/mnemostack/server-state.json)
        MNEMOSTACK_RERANK_MODE      (default: relevant_only)
        MNEMOSTACK_RERANKER_BACKEND (llm | decisions)
        MNEMOSTACK_DECISIONS_MODEL  (default: gpt-6-luna)
        MNEMOSTACK_TOKEN_BUDGET     (default: none — no recall token budget)
        MNEMOSTACK_RECALL_ARM_DEPTH (candidates per retrieval arm; default: 20)
        MNEMOSTACK_ACCESS_BONUS_MAX (default: 0.25; 0 = no access bonus)
    """
    cfg = Config.load()
    auth_enabled = os.environ.get("MNEMOSTACK_AUTH_ENABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        mcp = build_server(
            collection=cfg.vector.collection,
            embedding_provider=cfg.embedding.provider,
            embedding_model=cfg.embedding.model,
            ollama_host=cfg.embedding.ollama_host,
            embedding_timeout=cfg.embedding.timeout,
            llm_provider=cfg.llm.provider,
            llm_model=cfg.llm.model,
            llm_host=cfg.llm.host,
            llm_timeout=cfg.llm.timeout,
            default_tenant=cfg.recall.tenant,
            allow_cross_tenant=os.environ.get("MNEMOSTACK_ALLOW_CROSS_TENANT", "").strip().lower()
            in {"1", "true", "yes", "on"},
            quantization_rescore=cfg.vector.quantization_rescore,
            quantization_oversampling=cfg.vector.quantization_oversampling,
            hnsw_ef=cfg.vector.hnsw_ef,
            qdrant_host=cfg.vector.host,
            memgraph_uri=cfg.graph.uri,
            graph_user=cfg.graph.user,
            graph_password=cfg.graph.password,
            graph_database=cfg.graph.database,
            graph_timeout=cfg.graph.timeout,
            bm25_paths=list(cfg.recall.bm25_paths) or None,
            state_path=os.environ.get("MNEMOSTACK_STATE_PATH"),
            vector_floor=max(0, int(cfg.recall.vector_floor)),
            overall_deadline=cfg.recall.overall_deadline,
            arm_depth=cfg.recall.arm_depth,
            rerank_mode=cfg.recall.rerank_mode,
            reranker_backend=cfg.recall.reranker_backend,
            decisions_model=cfg.recall.decisions_model,
            text_key=cfg.recall.text_key,
            timestamp_key=cfg.recall.timestamp_key,
            timestamp_format=cfg.recall.timestamp_format,
            secret_policy=cfg.ingest.secret_policy,
            remote_window_size=cfg.ingest.remote_window_size,
            on_retracted=cfg.ingest.on_retracted,
            text_search=cfg.recall.text_search,
            resolve_roots=[
                p for p in os.environ.get("MNEMOSTACK_RESOLVE_ROOTS", "").split(os.pathsep) if p
            ],
            token_budget=cfg.recall.token_budget,
            auth_enabled=auth_enabled,
            api_key=os.environ.get("MNEMOSTACK_API_KEY") or None,
            keys_file=os.environ.get("MNEMOSTACK_KEYS_FILE") or None,
            access_bonus_max=resolve_access_bonus_max(),
        )
    except DecisionsConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    mcp.run()


if __name__ == "__main__":
    main()
