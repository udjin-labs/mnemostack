"""Web inspector — a memory operations & tenant-administration console.

A small, dependency-light operator UI for a mnemostack deployment. It has two
modes:

- **Read-only browse (default, no auth).** ``mnemostack inspect`` — look at what's
  stored: tenants, per-tenant collection/graph size, records (with filters),
  stale/invalidated facts, dependency reachability, and a smoke query. It never
  writes to the data, so it's safe to point at production. Data reads are always
  tenant-scoped by the vector store's boundary, so one tenant's view can't show
  another's records.

- **Admin console (``--auth``).** ``mnemostack inspect --auth`` requires an
  **admin**-scoped service key for every ``/api`` call and unlocks tenant
  administration: issue/revoke service keys and set/remove per-tenant quotas
  (storage + rate), on top of the browse views. Auth is by header
  (``X-API-Key`` / ``Authorization: Bearer``) supplied by the page's JS after the
  operator enters the key — never a cookie, so there is no CSRF surface. A freshly
  issued key's plaintext is shown **once** and never stored. Revoking the last
  admin key is refused, so the console can't lock itself out.

Run it separately from the serving API (it is an operator tool, not the public
recall surface). Bind to a trusted interface; even under ``--auth`` an admin
console warrants a localhost bind or a TLS-terminating proxy:

    mnemostack inspect --host 127.0.0.1 --port 8100          # read-only
    mnemostack inspect --auth --port 8100                    # admin console

Install the server extra: ``pip install 'mnemostack[server]'``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from datetime import datetime, timezone
from heapq import nlargest
from itertools import islice, pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar, cast

try:
    from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, Request
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import AfterValidator, BaseModel, Field
    from starlette.datastructures import MutableHeaders
    from starlette.types import ASGIApp, Message, Receive, Scope, Send
except ImportError as e:  # pragma: no cover - import guard
    raise ImportError(
        "FastAPI is not installed. Install the optional server extra: "
        "`pip install 'mnemostack[server]'`."
    ) from e

from qdrant_client.models import Filter, IsEmptyCondition, PayloadField

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mnemostack.auth import FileKeyStore

from mnemostack import __version__, inspector_learning, reembed
from mnemostack.config import provider_kwargs, quantization_kwargs
from mnemostack.embeddings import get_provider
from mnemostack.embeddings.roles import (
    EmbeddingSpaceError,
    SpaceGuard,
    embed_query_via,
)
from mnemostack.graph.factory import make_graph_store
from mnemostack.graph.store import GraphStore, MapGraphNode, Triple
from mnemostack.ingest import coerce_point_ids, validate_remote_ids
from mnemostack.jobs import JobConflictError, JobLockError, JobRunner, default_jobs_path
from mnemostack.recall.filters import validate_filters
from mnemostack.recall.pipeline import FileStateStore, InhibitionOfReturn, QLearningReranker
from mnemostack.recall.validity import is_current, numeric_unit_for, parse_payload_instant
from mnemostack.server import (
    AnswerRequest,
    AnswerResponse,
    AsOf,
    DeleteMemoriesRequest,
    DeleteMemoriesResponse,
    FeedbackRequest,
    FeedbackResponse,
    InvalidateRequest,
    InvalidateResponse,
    RecallRequest,
    ServerConfig,
    _delete_memories,
    _feedback,
    _invalidate,
    _make_probe_client,
    build_app,
)
from mnemostack.stats import HourlyStats
from mnemostack.vector import VectorStore
from mnemostack.vector.qdrant import (
    TENANT_ID_KEY,
    Hit,
    _hide_invalidated_condition,
    _tenant_condition,
)

log = logging.getLogger(__name__)
_GraphRead = TypeVar("_GraphRead")
_STATIC = Path(__file__).with_name("inspector_static")
_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; style-src 'self'; "
        "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
        "base-uri 'none'; form-action 'self'"
    ),
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}
_DOCS_PATHS = frozenset({"/docs", "/redoc", "/docs/oauth2-redirect", "/openapi.json"})
_DOCS_SECURITY_HEADERS = {
    name: value
    for name, value in _SECURITY_HEADERS.items()
    if name not in {"Content-Security-Policy", "X-Frame-Options"}
}


class _InspectorApp(FastAPI):
    def build_middleware_stack(self) -> ASGIApp:
        # Wrap the error middleware too, so its 500 responses carry the headers.
        app = super().build_middleware_stack()

        async def with_headers(scope: Scope, receive: Receive, send: Send) -> None:
            async def send_with_headers(message: Message) -> None:
                if message["type"] == "http.response.start":
                    path = scope["path"]
                    headers = (
                        _DOCS_SECURITY_HEADERS
                        if path in _DOCS_PATHS
                        else _SECURITY_HEADERS
                    )
                    response_headers = MutableHeaders(scope=message)
                    response_headers.update(headers)
                    if path == "/" or path.startswith("/static/"):
                        response_headers["Cache-Control"] = "no-cache"
                await send(message)

            await app(scope, receive, send_with_headers)

        return with_headers


def _graph_reachable(cfg: ServerConfig) -> bool | None:
    """Ping the graph if configured. None = not configured (not an error)."""
    if not cfg.graph_uri:
        return None
    try:
        from neo4j import GraphDatabase
    except Exception:  # noqa: BLE001 — neo4j not installed
        return False
    driver = None
    try:
        driver = GraphDatabase.driver(
            cfg.graph_uri,
            auth=(cfg.graph_user, cfg.graph_password) if cfg.graph_user else None,
            connection_timeout=cfg.graph_health_timeout,
            connection_acquisition_timeout=cfg.graph_health_timeout,
        )
        with driver.session(database=cfg.graph_database) as s:
            s.run("RETURN 1").single()
        return True
    except Exception:  # noqa: BLE001
        return False
    finally:
        # /api/overview probes on every page load / tenant switch, so always close
        # the driver — a persistent graph failure must not leak driver pools.
        if driver is not None:
            driver.close()


def _legacy_only_filter(store: Any, parsed: dict[str, Any] | None) -> Filter:
    """Filter for legacy/unscoped points — those with NO ``tenant_id`` — AND-combined
    with any user filters. The inspector's unscoped mode uses this so it shows only
    untenanted points (a default single-tenant collection), never another tenant's
    data — upholding the never-cross-tenant contract on a mixed collection too.
    """
    must = list(store._build_filter(parsed).must or []) if parsed else []
    must.append(IsEmptyCondition(is_empty=PayloadField(key=TENANT_ID_KEY)))
    return Filter(must=must)


class _KeyCreate(BaseModel):
    tenant: str = Field(..., min_length=1, max_length=200)
    scopes: list[str] = Field(..., min_length=1)
    label: str = Field("", max_length=200)


class _TenantCreate(_KeyCreate):
    max_points: Any = None
    max_rps: Any = None
    burst: Any = None


class _JobCreate(BaseModel):
    kind: str
    options: dict[str, Any] = Field(default_factory=dict)


class _ReembedCompare(BaseModel):
    questions: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1, max_length=20)
    target: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str | None = Field(None, min_length=1)
    host: str | None = Field(None, min_length=1)


class _AliasSet(BaseModel):
    alias: str = Field(min_length=1)
    collection: str = Field(min_length=1)
    allow_dimension_change: bool = False
    allow_incomplete: bool = False


class _ConsoleQuery(BaseModel):
    query: str = Field(..., min_length=1)
    tenant: str | None = Field(None, min_length=1)
    limit: int = Field(10, ge=1, le=100)
    as_of: AsOf = None
    include_invalidated: bool = False
    filters: Annotated[dict[str, Any] | None, AfterValidator(validate_filters)] = None


class _ConsoleRecall(_ConsoleQuery):
    compare: bool = False


class _ConsoleFeedback(FeedbackRequest):
    tenant: str | None = Field(None, min_length=1)


class _ConsoleInvalidate(BaseModel):
    valid_until: str | None = Field(None, max_length=64)


class _LearningRevoke(BaseModel):
    """Only the practice, the version and scope the owner saw, and the typed id. No path or project."""

    model_config = {"extra": "forbid"}
    practice_id: str = Field(..., pattern=inspector_learning.PRACTICE_ID_PATTERN)
    version: int = Field(..., ge=1)
    scope: Literal["project", "personal", "trial"]
    confirm: str = Field(..., max_length=80)


_MAP_SCAN_LIMIT = 2000
_MAP_SCAN_BATCH = 250
_MAP_READ_BUDGET = 5000


@dataclass(frozen=True)
class _MapGroup:
    field: str
    value: str | int | bool | float

    @property
    def key(self) -> str:
        return f"{self.field}:{type(self.value).__name__}:{json.dumps(self.value)}"

    @property
    def label(self) -> str:
        return f"{self.field}:{self.value}"

    @property
    def tag_name(self) -> str | None:
        return self.value if self.field == "tags" and isinstance(self.value, str) else None

    def matches(self, payload: dict[str, Any]) -> bool:
        for value in _map_group_values(payload, self.field):
            if isinstance(self.value, float):
                # Qdrant's numeric range matches integers as well as floats.
                if type(value) in (int, float) and value == self.value:
                    return True
            elif type(value) is type(self.value) and value == self.value:
                return True
        return False

    @property
    def filters(self) -> dict[str, Any]:
        if isinstance(self.value, float):
            return {self.field: {"gte": self.value, "lte": self.value}}
        return {self.field: self.value}


@dataclass(frozen=True)
class _MapEntity:
    name: str


_MapItem = Hit | MapGraphNode | _MapGroup | _MapEntity


def _map_group_values(payload: dict[str, Any], field: str) -> Iterator[str | int | bool | float]:
    raw = payload.get(field)
    for value in raw if isinstance(raw, list) else [raw]:
        if isinstance(value, (str, int, bool, float)) and value != "":
            if isinstance(value, float) and not math.isfinite(value):
                continue
            if type(value) is int and not -(2**63) <= value < 2**63:
                continue
            yield value


def _map_group_focus(focus: str, fields: tuple[str, ...]) -> Iterator[_MapGroup]:
    typed = focus.removeprefix("g:")
    for field in fields:
        prefix = f"{field}:"
        if not typed.startswith(prefix):
            continue
        value_type, _, encoded = typed[len(prefix):].partition(":")
        if value_type not in ("str", "int", "bool", "float"):
            continue
        try:
            decoded = json.loads(encoded)
        except (ValueError, RecursionError):
            continue
        for value in _map_group_values({field: decoded}, field):
            group = _MapGroup(field, value)
            if group.key == typed:
                yield group
                return

    field, _, raw = focus.partition(":")
    if field in fields and raw:
        yield _MapGroup(field, raw)
        try:
            decoded = json.loads(raw)
        except (ValueError, RecursionError):
            return
        for value in _map_group_values({field: decoded}, field):
            if type(value) in (bool, int, float) and json.dumps(value) == raw:
                yield _MapGroup(field, value)


def build_inspector_app(config: ServerConfig | None = None) -> FastAPI:
    cfg = config or ServerConfig.from_env()
    group_fields = tuple(dict.fromkeys(
        field.strip()
        for field in os.getenv("MNEMOSTACK_MAP_GROUP_FIELDS", "session_id,project,host,tags").split(",")
        if field.strip()
    ))
    # Admin console (issue/revoke keys, manage quotas) is unlocked by `--auth`,
    # which then requires an admin key on every /api call. Without --auth the
    # management stores aren't even opened — the console is a read-only browser.
    key_store = None
    quota_store = None
    if cfg.auth_enabled:
        from mnemostack.auth import make_key_store
        from mnemostack.quotas import FileQuotaStore

        # Backend selected by MNEMOSTACK_KEYSTORE. An external (e.g. OpenBao)
        # store is verify-only: auth works, but key MANAGEMENT stays in the
        # store's own tooling — the /api/keys endpoints answer 501 and the UI
        # hides the Keys panel (quotas remain manageable either way).
        key_store = make_key_store(cfg.keys_file)
        quota_store = FileQuotaStore(cfg.quotas_file)
    jobs = None
    jobs_unavailable = (
        "Job storage unavailable. Set MNEMOSTACK_JOBS_FILE to a writable SQLite path."
    )
    if cfg.auth_enabled:
        try:
            jobs = JobRunner(
                default_jobs_path(), collection=cfg.collection, qdrant=cfg.qdrant_url,
                text_key=cfg.text_key, embedding_timeout=cfg.embedding_timeout,
                ollama_host=cfg.ollama_host,
                snapshot_timeout=int(os.environ.get("MNEMOSTACK_SNAPSHOT_TIMEOUT", "600")),
            )
        except JobLockError as e:
            jobs_unavailable = str(e)
            log.warning("%s", e)
        except (OSError, sqlite3.Error, RuntimeError, ValueError) as e:
            log.warning("job storage unavailable: %s", e)
    keys_manageable = all(
        hasattr(key_store, m) for m in ("issue", "revoke_guarded", "list_keys")
    )
    # Browse views (tenants / overview / records scroll) use count / scroll / facet
    # and need no embeddings, so don't construct the provider eagerly — that would
    # make `mnemostack inspect` require GEMINI_API_KEY (or the HF model/deps) just to
    # browse read-only Qdrant data. Build the provider lazily, only when a `?q=`
    # search must embed. The store's dimension is unused for browse/search here
    # (search is handed a precomputed vector), so a placeholder value is fine.
    store = VectorStore(
        collection=cfg.collection,
        dimension=1,
        host=cfg.qdrant_url,
        text_key=cfg.text_key,
        **quantization_kwargs(cfg.quantization_rescore, cfg.quantization_oversampling, cfg.hnsw_ef),
    )
    # A separate short-timeout client for reachability probes, so a slow or
    # blackholed Qdrant shows as "down" promptly instead of hanging the console for
    # the store's full (30s) client timeout.
    probe_client = _make_probe_client(cfg.qdrant_url, cfg.qdrant_health_timeout)
    _provider: dict[str, Any] = {}

    _provider_lock = threading.Lock()

    def _get_provider() -> Any:
        # Single-flight: concurrent first searches run in FastAPI worker
        # threads — without the lock both could construct the provider (for
        # HuggingFace that can load the model onto the GPU twice).
        with _provider_lock:
            if "p" not in _provider:
                _provider["p"] = get_provider(
                    cfg.provider_name,
                    **provider_kwargs(
                        cfg.provider_name,
                        model=cfg.embedding_model,
                        ollama_host=getattr(cfg, "ollama_host", None),
                        timeout=getattr(cfg, "embedding_timeout", None),
                    ),
                )
            return _provider["p"]

    def _embed(text: str) -> list[float]:
        # Operator-typed search text is a retrieval query.
        return embed_query_via(_get_provider(), text)

    _space_guard: dict[str, SpaceGuard] = {}

    def _space_error_cached() -> str | None:
        # The inspector searches the store directly (no Recaller), so it
        # needs its own embedding-space guard — silently misleading results
        # in an operator debugging tool are worse than an error. SpaceGuard
        # semantics: conclusive verdicts are cached and revalidated after a
        # bounded interval (a recreated collection is noticed without a
        # restart); an unresolvable fingerprint fails THIS search closed and
        # retries; a store hiccup lets the search proceed and retries.
        if "g" not in _space_guard:
            _space_guard["g"] = SpaceGuard(store, _get_provider())
        try:
            _space_guard["g"].ensure()
        except EmbeddingSpaceError as e:
            return str(e)
        return None

    graph: Any = None
    graph_lock = threading.Lock()

    def _get_graph(uri: str) -> Any:
        nonlocal graph
        with graph_lock:
            if graph is None:
                graph = make_graph_store(
                    uri,
                    timeout=cfg.graph_timeout,
                    user=cfg.graph_user,
                    password=cfg.graph_password,
                    database=cfg.graph_database,
                )
            return graph

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal graph
        try:
            yield
        finally:
            if graph is not None:
                graph.close()
                graph = None

    app = _InspectorApp(title="mnemostack inspector", version=__version__, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

    def _extract_key(authorization: str | None, x_api_key: str | None) -> str | None:
        if x_api_key:
            return x_api_key.strip()
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        return None

    def _key_actor(principal: Any) -> str:
        if getattr(principal, "key_id", None):
            return f"key:{principal.key_id}"
        return f"key:?(tenant={principal.tenant})"

    def _audit_evt(
        action: str,
        *,
        principal: Any = None,
        actor: str | None = None,
        tenant: str | None = None,
        outcome: str = "success",
        **details: Any,
    ) -> None:
        """Best-effort audit of a console action (no-op unless
        ``MNEMOSTACK_AUDIT_FILE`` is set; never raises — module contract).
        The actor is the admin key's public id — never key material."""
        from mnemostack.audit import audit_log_from_env

        if actor is None:
            actor = _key_actor(principal) if principal is not None else "anonymous"
        audit_log_from_env().record(
            action,
            tenant=tenant,
            actor=actor,
            surface="inspector",
            outcome=outcome,
            details=details or None,
        )

    def _require(*, manage: bool):
        """Dependency: admin key required. ``manage`` endpoints (keys/quotas) also
        require ``--auth`` to be on at all — they're never reachable unauthenticated.
        Browse endpoints are open in the default (no-auth) read-only mode."""

        def _dep(
            request: Request,
            authorization: str | None = Header(default=None),
            x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        ):
            if not cfg.auth_enabled:
                if manage:
                    raise HTTPException(
                        status_code=403,
                        detail="console management requires `mnemostack inspect --auth`",
                    )
                return None  # read-only browse is open without --auth (legacy)
            key = _extract_key(authorization, x_api_key)
            if not key:
                # NOT audited: a missing key is an anonymous probe (every page
                # load fires them) — that's access-log noise, not a security
                # signal. Presented-but-rejected credentials below ARE logged.
                raise HTTPException(status_code=401, detail="missing admin key")
            client_ip = request.client.host if request.client else "?"
            principal = key_store.verify(key) if key_store else None
            if principal is None:
                _audit_evt(
                    "auth.denied",
                    actor=f"ip:{client_ip}",
                    outcome="denied",
                    reason="invalid_key",
                    path=request.url.path,
                )
                raise HTTPException(status_code=401, detail="invalid admin key")
            if not principal.can("admin"):
                _audit_evt(
                    "auth.denied",
                    principal=principal,
                    tenant=principal.tenant,  # known here, unlike invalid_key
                    outcome="denied",
                    reason="not_admin",
                    path=request.url.path,
                )
                raise HTTPException(status_code=403, detail="admin scope required")
            return principal

        return _dep

    _browse = Depends(_require(manage=False))
    _admin = Depends(_require(manage=True))

    console: SimpleNamespace | None = None
    console_lock = threading.Lock()

    def _get_console() -> SimpleNamespace:
        nonlocal console
        with console_lock:
            if console is None:
                console = build_app(cfg).state.console
            return console

    def _console_tenant(tenant: str | None, *, mutation: bool = False) -> str | None:
        effective = tenant if tenant is not None else cfg.default_tenant
        if mutation and not effective:
            raise HTTPException(status_code=400, detail="tenant is required")
        return effective

    rollup = HourlyStats(cfg.stats_file)

    @app.get("/api/console/overview")
    def console_overview(
        tenant: str | None = None, hours: int = 24, _p=_admin
    ) -> dict[str, Any]:
        if hours not in (24, 168, 720):
            raise HTTPException(status_code=422, detail="hours must be 24, 168, or 720")
        overview = rollup.read_summary(tenant or None, hours)
        raw_price = os.environ.get("MNEMOSTACK_EMBED_PRICE_PER_MTOK")
        if raw_price and "history_error" not in overview:
            try:
                price = float(raw_price)
            except ValueError:
                return overview
            if math.isfinite(price) and price >= 0:
                cost = (overview["embedded_chars"] / 4_000_000) * price
                if math.isfinite(cost):
                    overview["embedding_cost_estimate"] = cost
        return overview

    @app.post("/api/console/recall")
    async def console_recall(body: _ConsoleRecall, _p=_admin) -> dict[str, Any]:
        backend = await run_in_threadpool(_get_console)
        tenant = _console_tenant(body.tenant)
        req = RecallRequest(
            **body.model_dump(exclude={"tenant", "compare"}), include_trace=True
        )
        response = await backend.recall(req, tenant, record=False, record_stats=False)
        result = response.model_dump()
        if body.compare:
            comparison = await backend.recall(
                req, tenant, record=False, record_stats=False, use_reranker=False,
            )
            result["without_reranker"] = comparison.model_dump()["results"]
            result["without_reranker_degraded"] = comparison.degraded
            result["without_reranker_notes"] = comparison.notes
        return result

    @app.post("/api/console/answer", response_model=AnswerResponse)
    async def console_answer(body: _ConsoleQuery, _p=_admin) -> AnswerResponse:
        if cfg.llm_name.lower() == "none":
            raise HTTPException(status_code=501, detail="answer generator unavailable")
        backend = await run_in_threadpool(_get_console)
        if not backend.answer_available:
            raise HTTPException(status_code=501, detail="answer generator unavailable")
        req = AnswerRequest(**body.model_dump(exclude={"tenant"}), include_trace=True)
        return await backend.answer(
            req, _console_tenant(body.tenant), record=False, record_stats=False,
        )

    @app.get("/api/console/memory/{id}")
    def console_memory(
        id: str, tenant: Annotated[str | None, Query(min_length=1)] = None, _p=_admin
    ) -> dict[str, Any]:
        scope = _console_tenant(tenant, mutation=True)
        problem = validate_remote_ids([id])
        if problem:
            raise HTTPException(status_code=400, detail=problem)
        point_id = coerce_point_ids([id])[0]
        payload = (
            store.retrieve_payload(point_id, tenant=scope)
            if store.collection_exists()
            else None
        )
        if payload is None:
            raise HTTPException(status_code=404, detail="memory not found")
        result = {
            "id": str(point_id),
            "text": payload.get(cfg.text_key or "text", payload.get("text", "")),
            "payload": payload,
            "valid_from": payload.get("valid_from"),
            "valid_until": payload.get("valid_until"),
            "invalidated_at": payload.get("invalidated_at"),
            "graph_facts": [],
            "graph_lookup_available": False,
        }
        if cfg.graph_uri:
            source = payload.get("source")
            index_root = payload.get("index_root")
            try:
                # Markdown uses the corpus-relative source as the graph file name.
                result["graph_facts"] = _get_graph(cfg.graph_uri).memory_file_facts(
                    str(point_id),
                    path=source if isinstance(source, str) else None,
                    index_root=index_root if isinstance(index_root, str) else None,
                    tenant=scope,
                )
                result["graph_lookup_available"] = True
            except Exception as exc:
                log.warning("memory graph lookup failed: %s", exc)
                result["graph_error"] = str(exc) or type(exc).__name__
        return result

    @app.get("/api/console/map")
    def console_map(
        focus_kind: Literal["memory", "file", "tag", "group", "entity"],
        focus: str,
        focus_root: str | None = None,
        tenant: Annotated[str | None, Query(min_length=1)] = None,
        depth: Annotated[int, Query(ge=1, le=2)] = 1,
        limit: Annotated[int, Query(ge=1, le=500)] = 200,
        group_limit: Annotated[int, Query(ge=1, le=200)] = 50,
        similar: bool = False,
        similar_k: Annotated[int, Query(ge=1, le=20)] = 5,
        include_retracted: bool = False,
        _p=_admin,
    ) -> dict[str, Any]:
        scope = cast(str, _console_tenant(tenant, mutation=True))
        uri = cfg.graph_uri
        graph_error: str | None = None
        if not uri and (focus_kind in ("file", "entity") or (focus_kind == "tag" and "tags" not in group_fields)):
            return {"nodes": [], "edges": [], "truncated": False, "graph_available": False}

        display_keys = (
            cfg.text_key or "text", "text", "source", "invalidated_at",
            cfg.timestamp_key, "session_id", "project", TENANT_ID_KEY,
        )
        expansion_keys = (*display_keys, "index_root", "indexed_at", *group_fields)

        def graph_read(read: Callable[[GraphStore], _GraphRead]) -> _GraphRead | None:
            nonlocal graph_error
            if uri and graph_error is None:
                try:
                    return read(_get_graph(uri))
                except Exception as exc:
                    log.warning("console map graph lookup failed: %s", exc)
                    graph_error = str(exc) or type(exc).__name__
            return None

        def memory_file(hit: Hit) -> MapGraphNode | None:
            source = hit.payload.get("source")
            root = hit.payload.get("index_root")
            return graph_read(lambda graph: graph.map_memory_file(
                str(hit.id),
                path=source if isinstance(source, str) else None,
                index_root=root if isinstance(root, str) else None,
                tenant=scope,
            ))

        def graph_neighbors(node: MapGraphNode) -> list[tuple[MapGraphNode, str, bool]]:
            return graph_read(lambda graph: graph.map_neighbors(
                node, tenant=scope, limit=limit + 1,
            )) or []

        def graph_tag(name: str) -> MapGraphNode | None:
            return graph_read(lambda graph: graph.map_focus("tag", name, tenant=scope))

        collection_exists = store.collection_exists()
        remaining_reads = _MAP_READ_BUDGET
        budget_exhausted = False
        truncated = False

        def record_reads(count: int) -> None:
            nonlocal remaining_reads
            remaining_reads -= count

        def scan(
            filters: dict[str, Any], payload_keys: tuple[str, ...], *,
            batch_size: int = _MAP_SCAN_BATCH, cap: int | None = None,
        ) -> Iterator[Hit]:
            max_points = remaining_reads if cap is None else min(cap, remaining_reads)
            return store.scroll(
                batch_size=batch_size, filters=filters, tenant=scope,
                hide_invalidated=not include_retracted,
                payload_keys=payload_keys, max_points=max_points, on_read=record_reads,
            )

        def count_memories(filters: dict[str, Any]) -> int:
            return store.count_filtered(filters, tenant=scope, hide_invalidated=not include_retracted)

        def file_memories(file: MapGraphNode) -> Iterator[Hit]:
            nonlocal budget_exhausted, truncated
            if not collection_exists or graph_error is not None:
                return
            sources = [file.path or file.name]
            if file.path and file.name and file.index_root is not None and file.name != file.path:
                sources.append(file.name)
            for source in sources:
                if source is None:
                    continue
                filters = {"source": source}
                if file.index_root is not None:
                    filters["index_root"] = file.index_root
                if not has_room():
                    return
                page_size = max(32, limit - len(nodes))
                read_allowance = remaining_reads
                hits = scan(
                    filters, expansion_keys if depth == 2 else (*display_keys, "index_root"),
                    batch_size=page_size,
                )
                while has_room():
                    page = list(islice(hits, page_size))
                    if not page:
                        break
                    candidates = [
                        hit for hit in page if hit.payload.get(TENANT_ID_KEY) == scope and all(
                            hit.payload.get(key) == value for key, value in filters.items()
                        )
                    ]
                    lookups = [
                        {"point_id": str(hit.id), "path": source, "index_root": hit.payload.get("index_root")}
                        for hit in candidates
                    ]
                    if lookups:
                        def match_page(
                            graph: GraphStore, page: list[dict[str, str | None]] = lookups,
                        ) -> dict[str, int]:
                            return graph.map_memory_file_keys(page, tenant=scope)

                        matches = graph_read(match_page)
                        if matches is None:
                            return
                        for hit in candidates:
                            if matches.get(str(hit.id)) == file.key:
                                yield hit
                if remaining_reads == 0 and count_memories(filters) > read_allowance:
                    budget_exhausted = truncated = True

        def similar_memories(hit: Hit) -> Iterator[Hit]:
            vector = store.retrieve_vector(hit.id, tenant=scope)
            if vector is None:
                return
            hits = store.search(
                vector, limit=similar_k + 1, min_score=-math.inf,
                tenant=scope, hide_invalidated=not include_retracted,
            )
            yield from islice((
                other for other in hits if str(other.id) != str(hit.id)
                and other.payload.get(TENANT_ID_KEY) == scope
                and (include_retracted or is_current(other.payload))
            ), similar_k)

        def get_memory(point_id: str | int) -> Hit | None:
            payload = store.retrieve_payload(point_id, tenant=scope) if collection_exists else None
            if payload is not None and payload.get(TENANT_ID_KEY) == scope:
                return Hit(id=point_id, score=1.0, payload=payload)
            return None

        earliest = datetime.min.replace(tzinfo=timezone.utc)
        timestamp_unit = numeric_unit_for(cfg.timestamp_format)

        def memory_order(hit: Hit) -> tuple[datetime, datetime, str]:
            indexed = parse_payload_instant(hit.payload.get("indexed_at")) or earliest
            timestamp = parse_payload_instant(hit.payload.get(cfg.timestamp_key), numeric_unit=timestamp_unit)
            return timestamp or indexed, indexed, str(hit.id)

        def exists(group: _MapGroup) -> bool:
            # a group of retracted memories still exists: it shows with an active count of 0
            return collection_exists and store.count_filtered(group.filters, tenant=scope) > 0

        def group_count(group: _MapGroup) -> int:
            cache_key = group.key
            if cache_key not in counts:
                counts[cache_key] = count_memories(group.filters) if collection_exists else 0
            return counts[cache_key]

        def group_memories(
            group: _MapGroup, payload_keys: tuple[str, ...], *, cap: int,
        ) -> Iterator[Hit]:
            for hit in scan(group.filters, (*payload_keys, group.field, TENANT_ID_KEY), cap=cap):
                if hit.payload.get(TENANT_ID_KEY) == scope and group.matches(hit.payload):
                    yield hit

        nodes: dict[str, dict[str, Any]] = {}
        edges: dict[tuple[Any, ...], dict[str, Any]] = {}
        memories: dict[str, Hit] = {}
        counts: dict[str, int] = {}
        session_orders: dict[str, list[str]] = {}
        queue: deque[tuple[str, _MapItem, int]] = deque()

        def has_room() -> bool:
            nonlocal truncated
            if len(nodes) < limit:
                return True
            truncated = True
            return False

        def add_node(item: _MapItem, hops: int) -> str | None:
            if isinstance(item, Hit):
                node_id = f"m:{item.id}"
            elif isinstance(item, _MapGroup):
                node_id = f"g:{item.key}" if item.tag_name is None else f"t:{item.tag_name}"
            elif isinstance(item, _MapEntity):
                node_id = f"e:{item.name}"
            elif item.kind == "file":
                node_id = f"f:{item.key}"
            else:
                node_id = f"t:{item.name}"
            if node_id in nodes:
                return node_id
            if not has_room():
                return None
            node: dict[str, Any]
            if isinstance(item, Hit):
                memories[node_id] = item
                raw_text = item.payload.get(cfg.text_key or "text", item.payload.get("text"))
                text = str(raw_text)[:200] if raw_text is not None else ""
                node = {
                    "kind": "memory", "label": text or str(item.id), "text": text,
                    "source": item.payload.get("source"),
                    "state": "active" if is_current(item.payload) else "retracted",
                }
                if not is_current(item.payload):
                    node["retracted_at"] = item.payload.get("invalidated_at")
                node.update({
                    key: item.payload[key] for key in ("session_id", "project")
                    if key in item.payload
                })
                if cfg.timestamp_key in item.payload:
                    node["timestamp"] = item.payload[cfg.timestamp_key]
            elif isinstance(item, _MapGroup):
                if item.tag_name is None:
                    node = {
                        "kind": "group", "label": item.label, "field": item.field,
                        "value": item.value, "count": group_count(item),
                    }
                else:
                    node = {"kind": "tag", "label": item.tag_name, "count": group_count(item)}
            elif isinstance(item, _MapEntity):
                node = {"kind": "entity", "label": item.name, "name": item.name}
            else:
                node = {"kind": item.kind, "label": item.name or item.path}
                if item.kind == "file":
                    node.update(name=item.name, path=item.path)
                    if item.index_root is not None:
                        node["index_root"] = item.index_root
                elif item.name is not None and "tags" in group_fields and hops < depth:
                    node.update(label=item.name, count=group_count(_MapGroup("tags", item.name)))
            nodes[node_id] = {"id": node_id, **node}
            if hops == 0:
                nodes[node_id]["focus"] = True
            if hops < depth:
                queue.append((node_id, item, hops))
            return node_id

        def add_edge(source: str, target: str, kind: str, **details: Any) -> None:
            directed = kind != "similar"
            if not directed and source > target:
                source, target = target, source
            key: tuple[Any, ...] = (source, target, kind)
            if kind == "fact":
                key += (details["predicate"], details["valid_from"], details["valid_until"])
            edges.setdefault(key, {
                "source": source, "target": target, "kind": kind, "directed": directed, **details,
            })

        def connect(
            node_id: str, neighbor: _MapItem, hops: int, kind: str,
            *, outgoing: bool = True, score: float | None = None,
        ) -> bool:
            other_id = add_node(neighbor, hops + 1)
            if other_id is None:
                return False
            source, target = (node_id, other_id) if outgoing else (other_id, node_id)
            add_edge(source, target, kind, **({"score": round(score, 3)} if score is not None else {}))
            return True

        def query_facts(
            *, entity: str | None = None, memory_id: str | None = None,
        ) -> list[Triple]:
            return graph_read(lambda graph: graph.query_triples(
                entity=entity, memory_id=memory_id, tenant=scope, limit=limit + 1,
            )) or []

        def expand_graph(node_id: str, node: MapGraphNode, hops: int) -> None:
            for neighbor, kind, outgoing in graph_neighbors(node):
                connect(node_id, neighbor, hops, kind, outgoing=outgoing)
                if not has_room():
                    break

        def expand_group(node_id: str, group: _MapGroup, hops: int) -> None:
            nonlocal budget_exhausted, truncated
            count = nodes[node_id]["count"]
            if count == 0:
                return
            if not has_room():
                nodes[node_id]["shown"] = 0
                return
            keys = expansion_keys if hops + 1 < depth else (*display_keys, "indexed_at")
            cap = min(_MAP_SCAN_LIMIT, remaining_reads)
            if count > remaining_reads and cap == remaining_reads:
                budget_exhausted = True
            hits = list(group_memories(group, keys, cap=cap))
            if count > cap:
                nodes[node_id]["sampled"] = True
            elif group.field == "session_id" and isinstance(group.value, str) and len(hits) == count:
                session_orders[group.value] = [f"m:{hit.id}" for hit in sorted(hits, key=memory_order)]
            kind = "in_group" if group.tag_name is None else "tag"
            shown = 0
            for hit in nlargest(group_limit, hits, key=memory_order):
                if connect(node_id, hit, hops, kind, outgoing=False):
                    shown += 1
                if len(nodes) >= limit:
                    break
            if shown < count:
                nodes[node_id]["shown"] = shown
                truncated = True

        def expand_facts(facts: list[Triple], hops: int, *, from_memory: bool = False) -> None:
            nonlocal truncated
            if len(facts) > limit:
                truncated = True
            for fact in facts[:limit]:
                if not has_room():
                    break
                source = add_node(_MapEntity(fact.subject), hops + 1)
                target = add_node(_MapEntity(fact.obj), hops + 1)
                if source is not None and target is not None:
                    add_edge(
                        source, target, "fact", predicate=fact.predicate,
                        valid_from=fact.valid_from, valid_until=fact.valid_until,
                    )
                memory_id = fact.properties.get("memory_id")
                if memory_id is None or validate_remote_ids([memory_id]):
                    continue
                point_id = coerce_point_ids([memory_id])[0]
                memory_node = f"m:{point_id}"
                if memory_node not in nodes and not from_memory and has_room():
                    hit = get_memory(point_id)
                    if hit is not None and (include_retracted or is_current(hit.payload)):
                        add_node(hit, hops + 1)
                if memory_node in nodes:
                    for endpoint in (source, target):
                        if endpoint is not None:
                            add_edge(memory_node, endpoint, "mentions")


        focused: _MapItem | None = None
        entity_facts: list[Triple] = []
        if focus_kind == "memory":
            if not validate_remote_ids([focus]):
                focused = get_memory(coerce_point_ids([focus])[0])
        elif focus_kind == "group":
            candidates = list(_map_group_focus(focus, group_fields))
            for group in candidates:
                if group.tag_name is not None:
                    focused = graph_tag(group.tag_name)
                    if focused is not None:
                        break
                if group_count(group):
                    focused = group
                    break
            else:
                # no candidate with active memories: one with only retracted memories still exists
                focused = next((group for group in candidates if exists(group)), None)
        elif focus_kind == "entity":
            entity_facts = query_facts(entity=focus)
            if entity_facts:
                focused = _MapEntity(focus)
        elif focus_kind == "tag":
            focused = graph_tag(focus)
            if focused is None and "tags" in group_fields:
                group = _MapGroup("tags", focus)
                if exists(group):
                    focused = group
        else:
            focused = graph_read(
                lambda graph: graph.map_focus("file", focus, tenant=scope, index_root=focus_root)
            )
        if focused is not None:
            focus_id = add_node(focused, 0)
            tag_group = (
                _MapGroup("tags", focused.name)
                if isinstance(focused, MapGraphNode) and focused.kind == "tag" and focused.name
                and "tags" in group_fields else None
            )
            if focus_id and nodes[focus_id].get("count") == 0 and (
                isinstance(focused, _MapGroup) or (tag_group is not None and exists(tag_group))
            ):
                nodes[focus_id]["only_retracted"] = True   # it exists (see exists()), but no active member
        elif graph_error is None:
            raise HTTPException(status_code=404, detail=f"{focus_kind} not found")

        while queue and has_room():
            node_id, item, hops = queue.popleft()
            if isinstance(item, Hit):
                file = memory_file(item)
                if file is not None:
                    connect(node_id, file, hops, "from_file")
                if similar and has_room():
                    for other in similar_memories(item):
                        connect(node_id, other, hops, "similar", score=other.score)
                        if not has_room():
                            break
                if has_room():
                    groups = (
                        _MapGroup(field, member)
                        for field in group_fields
                        for member in islice(_map_group_values(item.payload, field), 10)
                    )
                    for group in groups:
                        connect(node_id, group, hops, "in_group" if group.tag_name is None else "tag")
                        if not has_room():
                            break
                if has_room():
                    expand_facts(query_facts(memory_id=str(item.id)), hops, from_memory=True)
            elif isinstance(item, _MapGroup):
                # tagged memories first: graph files of a large tag must not fill the cap before them
                expand_group(node_id, item, hops)
                if hops > 0 and item.tag_name is not None and (tag := graph_tag(item.tag_name)) is not None:
                    expand_graph(node_id, tag, hops)
            elif isinstance(item, _MapEntity):
                facts = entity_facts if hops == 0 else query_facts(entity=item.name)
                expand_facts(facts, hops)
            else:
                if item.kind == "tag" and item.name is not None and "tags" in group_fields:
                    expand_group(node_id, _MapGroup("tags", item.name), hops)
                expand_graph(node_id, item, hops)
                if item.kind == "file" and has_room():
                    for hit in file_memories(item):
                        connect(node_id, hit, hops, "from_file", outgoing=False)
                        if not has_room():
                            break

        if "session_id" in group_fields:
            sessions: dict[str, set[str]] = {}
            for node_id, hit in memories.items():
                session = hit.payload.get("session_id")
                if isinstance(session, str) and session:
                    sessions.setdefault(session, set()).add(node_id)
            for session, visible in sessions.items():
                if len(visible) < 2:
                    continue
                ordered = session_orders.get(session)
                if ordered is None:
                    group = _MapGroup("session_id", session)
                    count = group_count(group)
                    if count > remaining_reads:
                        # An omitted point could sort anywhere within this session.
                        budget_exhausted = truncated = True
                        continue
                    hits = list(group_memories(group, (cfg.timestamp_key, "indexed_at"), cap=count))
                    if len(hits) != count:
                        truncated = True
                        continue
                    ordered = [f"m:{hit.id}" for hit in sorted(hits, key=memory_order)]
                for source, target in pairwise(ordered):
                    if source in visible and target in visible:
                        add_edge(source, target, "next")

        result = {
            "nodes": list(nodes.values()), "edges": list(edges.values()),
            "truncated": truncated,
            "graph_available": bool(uri) and graph_error is None,
        }
        if budget_exhausted:
            result["budget_exhausted"] = True
        if graph_error is not None:
            result["graph_error"] = graph_error
        return result

    @app.post("/api/console/memory/{id}/invalidate", response_model=InvalidateResponse)
    def console_invalidate(
        id: str,
        body: _ConsoleInvalidate | None = None,
        tenant: Annotated[str | None, Query(min_length=1)] = None,
        _p=_admin,
    ) -> InvalidateResponse:
        point_id = coerce_point_ids([id])[0]
        scope = None
        try:
            scope = _console_tenant(tenant, mutation=True)
            req = InvalidateRequest(
                ids=[point_id], source=None, invalidated_at=None, index_root=None,
                valid_until=body.valid_until if body else None,
            )
            result = _invalidate(
                req, scope, store=store, windows_on=cfg.remote_window_size > 1
            )
        except Exception:
            _audit_evt(
                "memory.invalidate", principal=_p, tenant=scope, id=point_id, outcome="error",
            )
            raise
        _audit_evt(
            "memory.invalidate", principal=_p, tenant=scope, id=point_id,
            invalidated=result.invalidated,
        )
        return result

    @app.delete("/api/console/memory/{id}", response_model=DeleteMemoriesResponse)
    def console_delete(
        id: str, tenant: Annotated[str | None, Query(min_length=1)] = None, _p=_admin
    ) -> DeleteMemoriesResponse:
        point_id = coerce_point_ids([id])[0]
        scope = None
        try:
            scope = _console_tenant(tenant, mutation=True)
            req = DeleteMemoriesRequest(ids=[point_id], source=None, index_root=None)
            result = _delete_memories(
                req, scope, store=store, windows_on=cfg.remote_window_size > 1
            )
        except Exception:
            _audit_evt("memory.delete", principal=_p, tenant=scope, id=point_id, outcome="error")
            raise
        _audit_evt("memory.delete", principal=_p, tenant=scope, id=point_id, deleted=result.deleted)
        return result

    @app.post("/api/console/feedback", response_model=FeedbackResponse)
    def console_feedback(body: _ConsoleFeedback, _p=_admin) -> FeedbackResponse:
        point_id = coerce_point_ids([body.hit_id])[0]
        scope = None
        try:
            scope = _console_tenant(body.tenant, mutation=True)
            req = FeedbackRequest(
                hit_id=str(point_id), **body.model_dump(exclude={"tenant", "hit_id"})
            )
            state_store = FileStateStore(cfg.state_path)
            stages = (
                QLearningReranker(state_store=state_store),
                InhibitionOfReturn(state_store=state_store),
            )
            result = _feedback(req, scope, stages=stages)
        except Exception:
            _audit_evt(
                "memory.feedback", principal=_p, tenant=scope, hit_id=point_id,
                signal=body.signal, outcome="error",
            )
            raise
        _audit_evt(
            "memory.feedback", principal=_p, tenant=scope, hit_id=point_id, signal=body.signal,
        )
        return result

    def _qdrant_ok() -> bool:
        try:
            probe_client.get_collections()
            return True
        except Exception:  # noqa: BLE001
            return False

    def _tenants_via_scroll(cap: int = 50000) -> list[dict[str, Any]]:
        """Distinct tenant_id values by scrolling payloads — the fallback for a
        Qdrant server older than the Facet API (1.12). Bounded scan (approximate
        for a very large corpus)."""
        counts: dict[Any, int] = {}
        offset: Any = None
        scanned = 0
        while scanned < cap:
            points, offset = store.client.scroll(
                collection_name=cfg.collection,
                with_payload=[TENANT_ID_KEY],
                with_vectors=False,
                limit=1000,
                offset=offset,
            )
            for p in points:
                tid = (p.payload or {}).get(TENANT_ID_KEY)
                if tid is not None:
                    counts[tid] = counts.get(tid, 0) + 1
            scanned += len(points)
            if offset is None or not points:
                break
        return [{"id": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))]

    @app.get("/", response_class=FileResponse, include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(_STATIC / "index.html", media_type="text/html")

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    def _admin_tenants() -> set[str]:
        """Tenants known to the operator's config (key store ∪ quota store), so a
        tenant that has a key or a quota but no data yet still appears in the list.
        Empty (and silent) in read-only mode or if a store is unreadable."""
        names: set[str] = set()
        if key_store is not None and keys_manageable:
            # A verify-only external store can't enumerate keys — quota tenants
            # (below) and the data facet still populate the list.
            try:
                lister = cast("FileKeyStore", key_store)  # duck-checked above
                names.update(k["tenant"] for k in lister.list_keys())
            except Exception as e:  # noqa: BLE001 — never fail the tenant list on this
                log.info("key store tenant merge failed: %s", e)
        if quota_store is not None:
            try:
                names.update(q["tenant"] for q in quota_store.list_quotas())
            except Exception as e:  # noqa: BLE001
                log.info("quota store tenant merge failed: %s", e)
        return names

    def _merge_config_tenants(data_tenants: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Union the data-derived tenants with config tenants (count 0 for the latter)."""
        extra = _admin_tenants() - {str(t["id"]) for t in data_tenants}
        merged = list(data_tenants) + [{"id": t, "count": 0} for t in extra]
        return sorted(merged, key=lambda t: str(t["id"]))

    @app.get("/api/tenants")
    def tenants(limit: int = Query(200, ge=1, le=1000), _p=_browse) -> dict[str, Any]:
        """Distinct tenants with per-tenant point counts.

        Under ``--auth`` the list is the union of tenants seen in the data and
        tenants known to the key/quota stores (the latter with count 0), so a
        provisioned-but-empty tenant is visible. Facet-based for the data side —
        cheap and approximate for very large corpora.
        """
        # Short-timeout reachability first: the data client (facet below) has a 30s
        # timeout, so a blackholed Qdrant would otherwise hang the initial load.
        if not _qdrant_ok():
            # Qdrant down, but config tenants (keys/quotas) are still worth showing.
            cfg_only = [{"id": t, "count": 0} for t in sorted(_admin_tenants())]
            return {
                "tenants": cfg_only,
                "ok": bool(cfg_only),
                "error": "Qdrant unreachable",
                "version": __version__,
            }
        try:
            resp = store.client.facet(
                collection_name=cfg.collection, key=TENANT_ID_KEY, limit=limit
            )
            out = [{"id": h.value, "count": h.count} for h in resp.hits]
            return {"tenants": _merge_config_tenants(out), "ok": True, "version": __version__}
        except Exception as e:  # noqa: BLE001
            # Facet failed. If Qdrant is unreachable, surface that (don't render as
            # "no tenants"). If it's reachable, the Facet API is likely just missing
            # (server < 1.12) — fall back to a bounded scroll scan so operators on
            # older Qdrant can still browse.
            if not _qdrant_ok():
                log.info("tenant facet failed, qdrant unreachable: %s", e)
                return {"tenants": [], "ok": False, "error": "Qdrant unreachable", "version": __version__}
            log.info("tenant facet unavailable, falling back to scroll: %s", e)
            try:
                return {
                    "tenants": _merge_config_tenants(_tenants_via_scroll()),
                    "ok": True,
                    "scanned": True,
                    "version": __version__,
                }
            except Exception as e2:  # noqa: BLE001
                log.info("tenant scroll discovery failed: %s", e2)
                return {
                    "tenants": [],
                    "ok": False,
                    "error": f"tenant discovery failed: {e2}",
                    "version": __version__,
                }

    @app.get("/api/overview")
    def overview(
        tenant: str = Query(""), all_tenants: bool = False, _p=_browse,
    ) -> dict[str, Any]:
        if all_tenants and _p is None:
            raise HTTPException(status_code=403, detail="all-tenant counts require an admin key")
        scoped = tenant or None
        ok = _qdrant_ok()  # short-timeout probe up front so a down Qdrant is prompt
        points = 0
        invalidated = 0
        if ok:
            try:
                if all_tenants:
                    points = store.client.count(collection_name=cfg.collection, exact=True).count
                    inv_must: list[Any] = []
                elif scoped:
                    points = store.count(tenant=scoped)
                    inv_must = [_tenant_condition(scoped)]
                else:
                    # unscoped = legacy points only (no tenant_id), never cross-tenant
                    points = store.client.count(
                        collection_name=cfg.collection,
                        count_filter=_legacy_only_filter(store, None),
                    ).count
                    inv_must = [IsEmptyCondition(is_empty=PayloadField(key=TENANT_ID_KEY))]
                # points that DO carry an invalidated_at marker (must_not
                # "is-current" == has invalidated_at), within the same scope.
                invalidated = store.client.count(
                    collection_name=cfg.collection,
                    count_filter=Filter(must=inv_must, must_not=[_hide_invalidated_condition()]),
                ).count
            except Exception as e:  # noqa: BLE001
                log.warning("overview count failed for tenant=%r: %s", tenant, e)
        return {
            "tenant": "" if all_tenants else tenant,
            "collection": cfg.collection,
            "points": points,
            "invalidated": invalidated,
            "qdrant": ok,
            "memgraph": _graph_reachable(cfg),
            "version": __version__,
        }

    @app.get("/api/records")
    def records(
        tenant: str = Query(""),
        q: str | None = Query(None),
        filters: str | None = Query(None),
        limit: int = Query(50, ge=1, le=200),
        _p=_browse,
    ) -> dict[str, Any]:
        """Records for a tenant. `tenant=""` browses unscoped (all points, incl. a
        legacy single-tenant collection with no tenant_id); a named tenant scopes
        the read. With `q`, a vector smoke search; otherwise a browse (scroll)."""
        import json

        # Short-timeout reachability first so a blackholed Qdrant fails promptly
        # instead of hanging on the data client's 30s timeout.
        if not _qdrant_ok():
            return {"records": [], "error": "Qdrant unreachable", "tenant": tenant}

        scoped = tenant or None
        parsed: dict[str, Any] | None = None
        if filters:
            try:
                parsed = json.loads(filters)
                if not isinstance(parsed, dict):
                    return {"records": [], "error": "filters must be a JSON object"}
            except json.JSONDecodeError as e:
                return {"records": [], "error": f"invalid filters JSON: {e}"}
            # An operator's timestamp condition must reach Qdrant in the
            # collection's own domain (an ISO range over a numeric field
            # matches nothing) — one conversion covers every branch below,
            # including the legacy-only filter.
            from mnemostack.recall.retrievers import convert_timestamp_filter

            parsed = convert_timestamp_filter(
                parsed,
                timestamp_key=cfg.timestamp_key,
                timestamp_format=cfg.timestamp_format,
            )

        rows: list[dict[str, Any]] = []
        try:
            if q:
                space_err = _space_error_cached()
                if space_err:
                    return {"records": [], "error": space_err, "tenant": tenant}
                vec = _embed(q)
                if scoped:
                    for hit in store.search(vec, limit=limit, filters=parsed, tenant=scoped):
                        rows.append(_row(hit.id, hit.payload, score=hit.score, text_key=cfg.text_key))
                else:  # unscoped = legacy points only (no tenant_id)
                    res = store.client.query_points(
                        collection_name=cfg.collection,
                        query=vec,
                        limit=limit,
                        query_filter=_legacy_only_filter(store, parsed),
                        with_payload=True,
                        **({"search_params": store.search_params} if store.search_params else {}),
                    )
                    for pt in res.points:
                        rows.append(_row(pt.id, pt.payload or {}, score=pt.score, text_key=cfg.text_key))
                mode = "vector search"
            else:
                if scoped:
                    for hit in store.scroll(filters=parsed, tenant=scoped):
                        rows.append(_row(hit.id, hit.payload, text_key=cfg.text_key))
                        if len(rows) >= limit:
                            break
                else:  # unscoped browse: legacy points only
                    points, _ = store.client.scroll(
                        collection_name=cfg.collection,
                        scroll_filter=_legacy_only_filter(store, parsed),
                        with_payload=True,
                        limit=limit,
                    )
                    for rec in points:
                        rows.append(_row(rec.id, rec.payload or {}, text_key=cfg.text_key))
                mode = "browse"
        except Exception as e:  # noqa: BLE001 — a malformed filter/embed error is a
            # user/runtime problem, not a server bug: return a clean message like
            # the JSON-parse path, never a raw 500 (mirrors /api/overview).
            log.info("records query failed for tenant=%r: %s", tenant, e)
            return {"records": [], "error": f"query failed: {e}", "tenant": tenant}
        return {"records": rows, "mode": mode, "tenant": tenant}

    # ----- Admin console: service keys + quotas (--auth only, admin scope) -----

    def _require_manageable_keys() -> FileKeyStore:
        """The manageable key store, or 501 when the selected backend is
        verify-only (e.g. OpenBao): the console must not pretend to manage keys
        the servers don't verify against — lifecycle belongs to the external
        store's own tooling. Returns the store typed with the management surface
        (duck-checked at app build via ``keys_manageable``)."""
        if key_store is None or not keys_manageable:
            raise HTTPException(
                status_code=501,
                detail=(
                    "service keys are managed externally "
                    "(MNEMOSTACK_KEYSTORE selects a verify-only backend); "
                    "use the key store's own tooling"
                ),
            )
        return cast("FileKeyStore", key_store)

    @app.get("/api/keys")
    def list_keys(_p=_admin) -> dict[str, Any]:
        """Service keys (redacted — id/tenant/scopes/label/created; never a plaintext
        or hash). The key store fails closed, so a broken store surfaces as an error."""
        from mnemostack.auth import KeyStoreError

        ks = _require_manageable_keys()
        try:
            return {"keys": ks.list_keys()}
        except KeyStoreError as e:
            raise HTTPException(status_code=503, detail=f"key store unreadable: {e}") from e

    def _issue_key(
        body: _KeyCreate,
        principal: Any,
        *,
        new_tenant: bool = False,
        save_with: Callable[[Callable[[], None]], None] | None = None,
    ) -> dict[str, Any]:
        """Issue a service key. The plaintext is returned ONCE (never stored) — the
        caller must copy it now."""
        from mnemostack.auth import SCOPES, KeyStoreError, TenantHasKeysError

        ks = _require_manageable_keys()
        bad = [s for s in body.scopes if s not in SCOPES]
        if bad:
            raise HTTPException(
                status_code=400,
                detail=f"unknown scope(s) {bad}; valid: {sorted(SCOPES)}",
            )
        try:
            key_id, plaintext = ks.issue(
                body.tenant.strip(), body.scopes, label=body.label,
                new_tenant=new_tenant, save_with=save_with,
            )
        except TenantHasKeysError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except ValueError as e:  # bad tenant/scope input → client error
            raise HTTPException(status_code=400, detail=str(e)) from e
        except KeyStoreError as e:  # unreadable/corrupt store → server error (like the rest)
            _audit_evt(
                "keys.issue",
                principal=principal,
                tenant=body.tenant.strip(),
                outcome="error",
                error=str(e),
            )
            raise HTTPException(status_code=503, detail=f"key store error: {e}") from e
        # key_id only — never the plaintext or its hash (audit module contract).
        _audit_evt(
            "keys.issue",
            principal=principal,
            tenant=body.tenant.strip(),
            key_id=key_id,
            scopes=body.scopes,
            label=body.label,
        )
        return {"id": key_id, "key": plaintext, "tenant": body.tenant.strip(),
                "scopes": body.scopes, "label": body.label}

    @app.post("/api/keys", status_code=201)
    def create_key(body: _KeyCreate, _p=_admin) -> dict[str, Any]:
        return _issue_key(body, _p)

    @app.delete("/api/keys/{key_id}")
    def revoke_key(key_id: str, _p=_admin) -> dict[str, Any]:
        """Revoke a key. Refuses to revoke the LAST admin key (atomically) so the
        console can't lock itself (and every other admin) out."""
        from mnemostack.auth import KeyStoreError

        ks = _require_manageable_keys()
        # Attribution lookup BEFORE deletion (best-effort — a lookup failure
        # must never block the revocation), so the event says whose credential
        # was removed without joining to a possibly-rotated-out issue event.
        key_tenant: str | None = None
        try:
            key_tenant = next(
                (k.get("tenant") for k in ks.list_keys() if k.get("id") == key_id), None
            )
        except Exception:  # noqa: BLE001 — attribution only; revoke proceeds
            pass
        try:
            status = ks.revoke_guarded(key_id, protect_last_admin=True)
        except KeyStoreError as e:
            _audit_evt(
                "keys.revoke",
                principal=_p,
                tenant=key_tenant,
                outcome="error",
                key_id=key_id,
                error=str(e),
            )
            raise HTTPException(status_code=503, detail=f"key store error: {e}") from e
        if status == "not_found":
            _audit_evt(
                "keys.revoke",
                principal=_p,
                tenant=key_tenant,
                outcome="error",
                key_id=key_id,
                reason="not_found",
            )
            raise HTTPException(status_code=404, detail="key not found")
        if status == "last_admin":
            # The guard refused — a distinct outcome from an error: the store is
            # fine, the operation was denied to prevent an admin lockout.
            _audit_evt(
                "keys.revoke",
                principal=_p,
                tenant=key_tenant,
                outcome="denied",
                key_id=key_id,
                reason="last_admin",
            )
            raise HTTPException(
                status_code=409,
                detail="refusing to revoke the last admin key (would lock out admin)",
            )
        _audit_evt("keys.revoke", principal=_p, tenant=key_tenant, key_id=key_id)
        return {"revoked": True, "id": key_id}

    @app.get("/api/quotas")
    def list_quotas(_p=_admin) -> dict[str, Any]:
        from mnemostack.quotas import QuotaStoreError

        assert quota_store is not None  # guaranteed by _admin (auth on)
        try:
            return {"quotas": quota_store.list_quotas()}
        except QuotaStoreError as e:
            raise HTTPException(status_code=503, detail=f"quota store unreadable: {e}") from e

    def _set_quota(
        tenant: str,
        body: dict[str, Any],
        principal: Any,
        *,
        after_save: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Set a tenant's quota (partial update). A field PRESENT in the body is
        applied (``null`` clears it); an ABSENT field is left unchanged."""
        from mnemostack.quotas import _UNSET, QuotaStoreError

        assert quota_store is not None  # guaranteed by _admin (auth on)
        if not tenant.strip():
            raise HTTPException(status_code=400, detail="tenant is required")
        fields = ("max_points", "max_rps", "burst")
        if not any(f in body for f in fields):
            # An empty body would provision an all-unset ({}) record for a new
            # tenant — a no-op PUT shouldn't create one. Require at least one field.
            raise HTTPException(
                status_code=400, detail=f"provide at least one of: {', '.join(fields)}"
            )
        kw = {field: body[field] if field in body else _UNSET for field in fields}
        try:
            quota = quota_store.set(tenant.strip(), after_save=after_save, **kw)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except QuotaStoreError as e:
            _audit_evt(
                "quota.set", principal=principal, tenant=tenant.strip(), outcome="error", error=str(e)
            )
            raise HTTPException(status_code=503, detail=f"quota store error: {e}") from e
        # The RESULTING quota (partial update), so the trail shows what now applies.
        _audit_evt(
            "quota.set",
            principal=principal,
            tenant=tenant.strip(),
            max_points=quota.max_points,
            max_rps=quota.max_rps,
            burst=quota.effective_burst(),
        )
        return {
            "tenant": tenant.strip(),
            "max_points": quota.max_points,
            "max_rps": quota.max_rps,
            "burst": quota.effective_burst(),
        }

    @app.put("/api/quotas/{tenant:path}")
    def set_quota(
        tenant: str,
        body: dict[str, Any] = Body(default_factory=dict),  # noqa: B008 — FastAPI DI
        _p=_admin,
    ) -> dict[str, Any]:
        return _set_quota(tenant, body, _p)

    @app.post("/api/console/tenants", status_code=201)
    def create_tenant(body: _TenantCreate, _p=_admin) -> dict[str, Any]:
        fields = body.model_dump(exclude_unset=True, include={"max_points", "max_rps", "burst"})
        quota = None

        def save_with_quota(save_key: Callable[[], None]) -> None:
            nonlocal quota
            quota = _set_quota(body.tenant, fields, _p, after_save=save_key)

        key = _issue_key(
            body, _p, new_tenant=True, save_with=save_with_quota if fields else None,
        )
        return {**key, "quota": quota}

    @app.get("/api/console/reembed/estimate")
    def reembed_estimate(
        price_per_mtok: Annotated[float | None, Query(ge=0, allow_inf_nan=False)] = None,
        tokens_per_minute: Annotated[float | None, Query(gt=0, allow_inf_nan=False)] = None,
        _p=_admin,
    ) -> dict[str, Any]:
        return reembed.estimate(store, cfg.text_key, price_per_mtok, tokens_per_minute)

    @app.post("/api/console/reembed/compare")
    def reembed_compare(body: _ReembedCompare, _p=_admin) -> dict[str, Any]:
        if not body.target.strip():
            raise HTTPException(status_code=400, detail="target must be non-empty")
        if body.host is not None and not body.host.strip():
            raise HTTPException(status_code=400, detail="host must be non-empty")
        try:
            target_provider = get_provider(body.provider, **provider_kwargs(
                body.provider, model=body.model, ollama_host=body.host or cfg.ollama_host,
                timeout=cfg.embedding_timeout,
            ))
            target = VectorStore(
                collection=body.target.strip(), dimension=1,
                host=cfg.qdrant_url, text_key=cfg.text_key,
            )
            with closing(target.client):
                results = reembed.compare(
                    body.questions, (store, _get_provider()), (target, target_provider),
                )
        except (ValueError, EmbeddingSpaceError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"results": results}

    @app.get("/api/console/aliases")
    def list_aliases(_p=_admin) -> dict[str, Any]:
        return {"aliases": reembed.aliases(store.client)}

    @app.post("/api/console/aliases")
    def set_alias(body: _AliasSet, _p=_admin) -> dict[str, Any]:
        alias, collection = body.alias.strip(), body.collection.strip()
        overrides = {
            "allow_dimension_change": body.allow_dimension_change,
            "allow_incomplete": body.allow_incomplete,
        }
        details: dict[str, Any] = {"alias": alias, "collection": collection, **overrides}
        try:
            reembed.switch_alias(
                store.client, alias, collection, jobs_path=jobs.path if jobs else None, **overrides,
            )
        except (ValueError, reembed.ReembedBusyError) as e:
            _audit_evt(
                "collection.alias", principal=_p, outcome="error",
                error=type(e).__name__, **details,
            )
            status = 409 if isinstance(e, reembed.ReembedBusyError) else 400
            raise HTTPException(status_code=status, detail=str(e)) from e
        except Exception as e:  # noqa: BLE001 — audit backend failures
            _audit_evt(
                "collection.alias", principal=_p, outcome="error",
                error=type(e).__name__, **details,
            )
            raise HTTPException(status_code=502, detail="Qdrant alias update failed") from e
        _audit_evt("collection.alias", principal=_p, **details)
        return {"alias": alias, "collection": collection}

    def _job_runner() -> JobRunner:
        if jobs is None:
            raise HTTPException(
                status_code=503,
                detail=jobs_unavailable,
            )
        return jobs

    @app.get("/api/console/jobs")
    def list_jobs(_p=_admin) -> dict[str, Any]:
        return {"jobs": _job_runner().list_jobs()}

    @app.post("/api/console/jobs", status_code=202)
    def start_job(body: _JobCreate, _p=_admin) -> dict[str, Any]:
        try:
            return _job_runner().start(body.kind, body.options, actor=_key_actor(_p))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except JobConflictError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @app.post("/api/console/jobs/{job_id}/cancel", status_code=202)
    def cancel_job(job_id: str, _p=_admin) -> dict[str, Any]:
        try:
            return _job_runner().cancel(job_id, actor=_key_actor(_p))
        except KeyError as e:
            raise HTTPException(status_code=404, detail="job not found") from e
        except JobConflictError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @app.delete("/api/quotas/{tenant:path}")
    def remove_quota(tenant: str, _p=_admin) -> dict[str, Any]:
        from mnemostack.quotas import QuotaStoreError

        assert quota_store is not None  # guaranteed by _admin (auth on)
        tenant = tenant.strip()
        if not tenant:
            raise HTTPException(status_code=400, detail="tenant is required")
        try:
            removed = quota_store.remove(tenant)
        except QuotaStoreError as e:
            _audit_evt("quota.remove", principal=_p, tenant=tenant, outcome="error", error=str(e))
            raise HTTPException(status_code=503, detail=f"quota store error: {e}") from e
        if removed:
            _audit_evt("quota.remove", principal=_p, tenant=tenant)
        else:
            _audit_evt(
                "quota.remove", principal=_p, tenant=tenant, outcome="error", reason="not_found"
            )
        return {"removed": bool(removed), "tenant": tenant}

    @app.get("/api/audit")
    def audit_trail(limit: int = Query(200, ge=1, le=1000), _p=_admin) -> dict[str, Any]:
        """The tail of the audit trail (admin-gated). ``enabled=False`` when no
        ``MNEMOSTACK_AUDIT_FILE`` is configured — the UI says how to turn it on.
        ``skipped`` counts corrupt lines in the tail read; ``complete`` says
        whether that count covers the whole file.
        Reading the trail is itself a read, not a mutation — not audited."""
        from mnemostack.audit import AuditLogError, FileAuditLog, audit_log_from_env

        sink = audit_log_from_env()
        if not isinstance(sink, FileAuditLog):
            return {"enabled": False, "events": [], "skipped": 0, "complete": True}
        try:
            events, skipped, complete = sink.tail_with_status(limit)
        except AuditLogError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return {"enabled": True, "events": events, "skipped": skipped, "complete": complete}

    # Learning tab: only under --auth with one fixed local engine root and project from
    # the server environment (see inspector_learning). Otherwise the routes do not exist.
    learning_target = inspector_learning.target_from_env(auth_enabled=cfg.auth_enabled)
    if learning_target is not None:

        @app.get("/api/learning")
        def learning_overview(_p=_admin) -> dict[str, Any]:
            try:
                return inspector_learning.overview(learning_target)
            except inspector_learning.LearningError as e:
                raise HTTPException(status_code=e.status, detail=e.detail) from None

        @app.post("/api/learning/revoke")
        def learning_revoke(body: _LearningRevoke, _p=_admin) -> dict[str, Any]:
            if body.confirm.strip() != body.practice_id:
                raise HTTPException(status_code=400, detail="type the practice id to confirm")
            try:
                return inspector_learning.revoke(
                    learning_target, practice_id=body.practice_id, version=body.version, scope=body.scope,
                )
            except inspector_learning.LearningError as e:
                raise HTTPException(status_code=e.status, detail=e.detail) from None

    return app


def _row(
    pid: Any,
    payload: dict[str, Any],
    *,
    score: float | None = None,
    text_key: str = "text",
) -> dict[str, Any]:
    p = payload or {}
    row: dict[str, Any] = {
        "id": str(pid),
        # The collection's own text key (a foreign-schema mount) — otherwise
        # the browse table shows every record with an empty text column.
        "text": p.get(text_key, ""),
        "source": p.get("source", ""),
        "invalidated": "invalidated_at" in p,
        "payload": p,
    }
    if score is not None:
        row["score"] = round(score, 4)
    return row
