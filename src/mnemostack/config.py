"""Configuration loader for mnemostack.

Priority order (later overrides earlier):
    1. Built-in defaults
    2. Config file (~/.config/mnemostack/config.yaml or explicit path)
    3. Environment variables (MNEMOSTACK_*)
    4. Explicit arguments

Example config file:

    embedding:
      provider: gemini
      model: gemini-embedding-001

    vector:
      host: http://localhost:6333
      collection: my-memory
      chunk_size: 800

    llm:
      provider: gemini
      model: gemini-2.5-flash

    graph:
      uri: bolt://localhost:7687

    recall:
      confidence_threshold: 0.5
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATHS = [
    Path.home() / ".config" / "mnemostack" / "config.yaml",
    Path.home() / ".config" / "mnemostack" / "config.yml",
    Path.home() / ".mnemostack.yaml",
]


def model_kwargs(model: str | None) -> dict[str, str]:
    """Return provider kwargs for an optional model override."""
    return {"model": model} if model else {}


def provider_kwargs(
    provider: str,
    *,
    model: str | None = None,
    ollama_host: str | None = None,
    timeout: int | None = None,
) -> dict[str, Any]:
    """Constructor kwargs for ``get_provider()`` incl. provider-specific knobs.

    The shared resolution point for every surface (CLI, HTTP server, MCP,
    inspector) so a configured host/timeout can never be accepted by the
    config schema yet silently dropped before reaching the provider. Only
    known built-in providers receive host/timeout — a custom registered
    provider keeps the historical model-only construction contract, so an
    unexpected keyword can't break it.
    """
    kw: dict[str, Any] = dict(model_kwargs(model))
    name = (provider or "").lower()
    if name == "ollama":
        if ollama_host:
            kw["host"] = ollama_host
        if timeout is not None:
            kw["timeout"] = timeout
    elif name == "gemini" and timeout is not None:
        kw["timeout"] = timeout
    elif name == "openai" and timeout is not None and _builtin_openai_registered():
        kw["timeout"] = timeout
    return kw


def _builtin_openai_registered() -> bool:
    """Whether ``openai`` names the built-in provider. A deployment may have
    registered its own class under that name before the built-in existed;
    such a class keeps the model-only construction contract."""
    from mnemostack.embeddings import registry
    from mnemostack.embeddings.openai import OpenAIProvider

    return registry._REGISTRY.get("openai") is OpenAIProvider


def quantization_kwargs(
    rescore: Any = None, oversampling: Any = None, hnsw_ef: Any = None
) -> dict[str, Any]:
    """VectorStore keyword arguments for dense search tuning — the
    ONE place every dense-searching surface (HTTP server, MCP, CLI search /
    answer / synthesize, inspector) takes them from, so a configured value
    cannot reach one surface and silently miss another. Empty when unset."""
    kw: dict[str, Any] = {}
    if rescore is not None:
        kw["quantization_rescore"] = rescore
    if oversampling is not None:
        kw["quantization_oversampling"] = oversampling
    if hnsw_ef is not None:
        kw["hnsw_ef"] = hnsw_ef
    return kw


def llm_kwargs(
    provider: str,
    *,
    model: str | None = None,
    llm_host: str | None = None,
    embedding_ollama_host: str | None = None,
    timeout: int | None = None,
) -> dict[str, Any]:
    """Constructor kwargs for ``get_llm()`` incl. provider-specific knobs.

    Sibling of ``provider_kwargs`` with the same contract: ONE resolution
    point for every surface (CLI, HTTP server, MCP, doctor), so a configured
    host can never be accepted by the config schema yet silently dropped
    before reaching the LLM. The embedding path kept that promise while the
    LLM path was built through ``model_kwargs`` — model only — on every
    surface, so ``--ollama-host`` pointed embeddings at the GPU box while the
    LLM silently dialed localhost (#180).

    For the ollama provider the host falls back to the embedding provider's
    ``ollama_host``; ``llm.host`` / ``MNEMOSTACK_LLM_HOST`` overrides the
    inheritance for split deployments. The fallback lives here rather than at
    the call sites — an inheritance rule copied per surface is a rule that
    drifts. Only known built-in providers receive host/timeout, same gating
    as ``provider_kwargs``: a custom registered provider keeps the historical
    model-only construction contract, so an unexpected keyword can't break it.
    """
    kw: dict[str, Any] = dict(model_kwargs(model))
    name = (provider or "").lower()
    if name == "ollama":
        host = llm_host or embedding_ollama_host
        if host:
            kw["host"] = host
        if timeout is not None:
            kw["timeout"] = timeout
    elif name == "openai":
        # No embedding-host inheritance here: the openai provider speaks a
        # different protocol on a different port, so the Ollama embedding
        # endpoint is never a valid chat/completions base URL. The provider
        # itself rejects a missing host with an actionable error.
        if llm_host:
            kw["host"] = llm_host
        if timeout is not None:
            kw["timeout"] = timeout
    elif name in ("gemini", "gemini-flash") and timeout is not None:
        kw["timeout"] = timeout
    return kw


class _StrictYamlLoader(yaml.SafeLoader):
    """SafeLoader that REJECTS duplicate mapping keys.

    PyYAML's default silently keeps the last duplicate — so a config file
    repeating a key (for example, two ``collection:`` lines) would drop one
    value with no signal, before
    any downstream validation could see it. Duplicates are always an operator
    error; failing the load matches how every other malformed config value
    already behaves."""


def _reject_duplicate_keys(
    loader: _StrictYamlLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    # Scan BEFORE merge-key flattening and skip `<<` entries: an anchor-based
    # config (`<<: *defaults` plus an explicit override of one inherited key)
    # is valid YAML whose override must win — only keys repeated EXPLICITLY
    # in the same mapping are operator errors. construct_mapping below then
    # applies the normal merge semantics itself.
    seen: set[Any] = set()
    for key_node, _value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            continue
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ValueError(
                f"duplicate key {key!r} in config file (PyYAML would silently "
                "keep only the last value)"
            )
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_StrictYamlLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _reject_duplicate_keys
)


def _load_yaml_strict(stream: Any) -> Any:
    return yaml.load(stream, Loader=_StrictYamlLoader)  # noqa: S506 - SafeLoader subclass


@dataclass
class EmbeddingConfig:
    provider: str = "gemini"
    model: str | None = None  # uses provider default if None
    api_key_env: str = "GEMINI_API_KEY"
    # None = do not override the provider's own resolution (which honors the
    # native OLLAMA_HOST env var before falling back to localhost).
    ollama_host: str | None = None
    # Embedding request timeout in seconds; None = provider default. Local
    # model cold starts legitimately exceed short liveness timeouts, so this
    # is configurable independently of vector.health_timeout.
    timeout: int | None = None
    # Ingestion batch size: how many chunks the index commands embed per
    # provider batch call (and per fingerprint-sandwich commit group).
    # Bounds memory during large ingests — vectors are held per group,
    # never for the whole corpus.
    batch_size: int = 64


@dataclass
class VectorConfig:
    host: str = "http://localhost:6333"
    collection: str = "mnemostack"
    chunk_size: int = 800
    overlap: int = 100  # Legacy config field; built-in index does not apply it.
    window_size: int = 1
    # Short timeout (whole seconds) for the HTTP server's liveness/readiness
    # Qdrant ping — kept separate from recall so a slow Qdrant fails a probe
    # promptly instead of hanging a worker for the recall client's full timeout.
    health_timeout: int = 2
    # Qdrant quantization search parameters for dense queries — appended at
    # the tail. None (default) sends no search_params at all, exactly as
    # before; a collection without quantization ignores them, so they can be
    # set ahead of enabling quantization on it.
    quantization_rescore: bool | None = None
    quantization_oversampling: float | None = None
    # Query-time HNSW candidate depth, independent of quantization.
    hnsw_ef: int | None = None


@dataclass
class LLMConfig:
    provider: str = "gemini"
    model: str | None = None
    # None = inherit: for the ollama provider the LLM host falls back to
    # embedding.ollama_host (one GPU box serving both models is the common
    # deployment); set this only when the LLM lives on a different host.
    # For the openai provider this is the REQUIRED base URL of the
    # OpenAI-compatible endpoint (no inheritance — different protocol).
    host: str | None = None
    # LLM request timeout in seconds; None = provider default. NOT inherited
    # from embedding.timeout on purpose — generation is a different workload,
    # and inheriting a short embedding timeout would cut off long answers.
    timeout: int | None = None


@dataclass
class GraphConfig:
    uri: str | None = None  # None = graph disabled
    user: str = ""
    password: str = ""
    database: str | None = None
    timeout: float = 5.0
    health_timeout: float = 1.0


#: Valid values for ``recall.text_search`` (see the field's docstring).
TEXT_SEARCH_MODES = ("auto", "off", "bm25", "native_bm25", "sparse")


#: What ``auto`` resolves to without ``bm25_paths``: the native BM25 arm,
#: active only while the collection carries the scored full-text index.
#: A resolved value, not a configurable mode.
AUTO_NATIVE_BM25 = "auto_native_bm25"


def resolve_text_search_mode(mode: str, bm25_paths: list[str] | None) -> str:
    """Concrete lexical-arm choice: ``auto`` is file-corpus BM25 when
    ``bm25_paths`` is configured, else :data:`AUTO_NATIVE_BM25` (native BM25
    when the collection has the scored index, no lexical arm otherwise);
    anything else passes through. Unknown modes fail loud at build time."""
    if mode not in TEXT_SEARCH_MODES:
        raise ValueError(
            f"text_search must be one of {TEXT_SEARCH_MODES}, got {mode!r}"
        )
    if mode == "auto":
        return "bm25" if bm25_paths else AUTO_NATIVE_BM25
    return mode


def normalize_tenant(value: Any) -> Any:
    """A CONFIGURED tenant that is blank or whitespace-only is no tenant, so
    a stray "" in a config file or flag can never become a scope that
    matches nothing and slips past the fail-closed guard. Any other value
    is returned VERBATIM — never stripped: a tenant id is an identity,
    and "acme " rewritten to "acme" would make reads and writes disagree
    (writes stamp the raw value). Explicit per-call tenants are not
    normalized at all; a blank one is refused where it is used."""
    if value is None:
        return None
    if not isinstance(value, str):
        # A YAML `tenant: 123` / `tenant: false` parses as int/bool; a tenant
        # id is a string, and a non-string scope would let retrieval and the
        # pipeline's isolation backstop resolve different tenants.
        raise ValueError(f"tenant must be a string, got {type(value).__name__}: {value!r}")
    if not value.strip():
        return None
    return value


def validate_arm_depth(value: object) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 500
    ):
        raise ValueError(f"recall.arm_depth must be an integer from 1 to 500 or null, got {value!r}")


DEFAULT_DECISIONS_MODEL = "gpt-6-luna"


def validate_reranker_settings(backend: object, decisions_model: object) -> None:
    if backend not in ("llm", "decisions"):
        raise ValueError("recall.reranker_backend must be one of: llm, decisions")
    if not isinstance(decisions_model, str) or not decisions_model.strip():
        raise ValueError("recall.decisions_model must be a non-empty string")


@dataclass
class RecallConfig:
    rrf_k: int = 60  # Legacy config field; pass rrf_k directly to the SDK Recaller.
    top_k: int = 10
    confidence_threshold: float = 0.5
    bm25_paths: list[str] = field(default_factory=list)
    vector_floor: int = 0
    rerank_mode: str = "relevant_only"
    #: Default token budget applied to recall results on the HTTP/MCP/CLI
    #: surfaces when the caller does not pass one. None = no budget.
    token_budget: int | None = None
    #: Payload schema of the (possibly pre-existing) collection: which payload
    #: keys hold the chunk text and its timestamp, and how timestamps are
    #: stored — "iso" (RFC3339 strings, the mnemostack-written default),
    #: "epoch" (numeric seconds), or "epoch_ms" (numeric milliseconds). Lets
    #: recall mount a foreign collection without rewriting its payloads.
    text_key: str = "text"
    timestamp_key: str = "timestamp"
    timestamp_format: str = "iso"
    #: Which lexical arm joins the recall fleet. "auto" (default): in-process
    #: BM25 over bm25_paths when set; else native BM25 when the collection
    #: has the BM25-scored full-text index (new collections get it), and no
    #: lexical arm without it. "bm25" = markdown-file corpus;
    #: "native_bm25" = Qdrant 1.20+ BM25 scoring directly over a full-text
    #: payload index (any size, no extra vectors or client-side corpus);
    #: "sparse" = server-side sparse tf·idf scoring (any
    #: size, needs the sparse space at ingest); "off" = none.
    text_search: str = "auto"
    #: Appended at the tail: RecallConfig may be built positionally.
    #: Tenant every recall runs under when the call itself does not name one.
    #: Resolved here, in the config layer (MNEMOSTACK_TENANT env / this field),
    #: and threaded to Recaller(default_tenant=...) on every construction
    #: surface — set once, not per call. None = unscoped; over a collection
    #: that holds several tenants an unscoped recall FAILS instead of
    #: searching all of them (CrossTenantRecallError).
    tenant: str | None = None
    overall_deadline: float | None = None
    arm_depth: int | None = None
    reranker_backend: str = "llm"
    decisions_model: str = DEFAULT_DECISIONS_MODEL


@dataclass
class IngestConfig:
    secret_policy: str = "off"
    # Sliding-window chunks for memories written through POST /memories and
    # mnemostack_remember. 1 = none. Separate from vector.window_size (file
    # indexing) so that enabling windows there does not multiply the storage
    # of API writes.
    remote_window_size: int = 1
    on_retracted: str = "reactivate"


def validate_on_retracted(value: str) -> None:
    allowed = ("reactivate", "keep")
    if value not in allowed:
        raise ValueError(f"ingest.on_retracted must be one of {allowed}, got {value!r}")


@dataclass
class Config:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector: VectorConfig = field(default_factory=VectorConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    recall: RecallConfig = field(default_factory=RecallConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)

    #: Explicit payload schema provenance, excluded from saved configuration.
    timestamp_index: tuple[str, str] | None = field(default=None, init=False, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("timestamp_index")
        return data

    def embedding_provider_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for the configured embedding provider.

        Delegates to :func:`provider_kwargs` so the SDK path
        (``get_provider(cfg.embedding.provider, **cfg.embedding_provider_kwargs())``)
        carries the same host/timeout knobs as every built-in entry point —
        a config-accepted value must never be dropped on one surface.
        """
        return provider_kwargs(
            self.embedding.provider,
            model=self.embedding.model,
            ollama_host=self.embedding.ollama_host,
            timeout=self.embedding.timeout,
        )

    def llm_provider_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for the configured LLM provider.

        Delegates to :func:`llm_kwargs` so the SDK path
        (``get_llm(cfg.llm.provider, **cfg.llm_provider_kwargs())``) carries
        the same host/timeout knobs as every built-in entry point — the exact
        contract :meth:`embedding_provider_kwargs` documents. This helper was
        the ninth construction surface, and the one an enumeration by
        ``get_llm(`` call sites cannot find: it builds kwargs, not the LLM.
        """
        return llm_kwargs(
            self.llm.provider,
            model=self.llm.model,
            llm_host=self.llm.host,
            embedding_ollama_host=self.embedding.ollama_host,
            timeout=self.llm.timeout,
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        """Load config from file + env vars. If path=None, search default locations."""
        cfg = cls()

        data: dict[str, Any] = {}
        # 1. File
        file_path = _resolve_config_path(path)
        if file_path and file_path.exists():
            with open(file_path) as f:
                try:
                    data = _load_yaml_strict(f)
                except yaml.YAMLError as e:
                    raise ValueError(f"{file_path}: not valid YAML: {e}") from None
            if data is None:  # empty, comment-only or `null`
                data = {}
            if not isinstance(data, dict):
                raise ValueError(
                    f"{file_path}: the config must be a mapping, got {type(data).__name__}"
                )
            cfg = _merge_dict_into_config(cfg, data)

        # 2. Env vars (MNEMOSTACK_*)
        cfg = _apply_env_overrides(cfg)
        explicit = data.get("recall")
        explicit = explicit if isinstance(explicit, dict) else {}
        if all(
            key in explicit or os.environ.get("MNEMOSTACK_" + key.upper())
            for key in ("timestamp_key", "timestamp_format")
        ):
            cfg.timestamp_index = (cfg.recall.timestamp_key, cfg.recall.timestamp_format)
        from .ingest_policy import SecretPolicy

        SecretPolicy(cfg.ingest.secret_policy)
        validate_on_retracted(cfg.ingest.on_retracted)
        size = cfg.ingest.remote_window_size
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ValueError("ingest.remote_window_size must be an integer >= 1")

        # A configured budget of 0 or less means "no budget", not a broken
        # deployment: apply_token_budget requires >= 1, so passing a bad
        # file/env value through verbatim would turn a config typo into a
        # ValueError on every recall (HTTP 500s / CLI crashes).
        budget = cfg.recall.token_budget
        if budget is not None and int(budget) <= 0:
            cfg.recall.token_budget = None

        from .recall.deadline import validate_deadline

        validate_deadline(cfg.recall.overall_deadline)
        validate_arm_depth(cfg.recall.arm_depth)
        validate_reranker_settings(cfg.recall.reranker_backend, cfg.recall.decisions_model)
        cfg.recall.decisions_model = cfg.recall.decisions_model.strip()
        cfg.recall.tenant = normalize_tenant(cfg.recall.tenant)

        # Same startup-rejection contract for every source (file AND env): a
        # malformed embedding timeout must fail the load, not surface later
        # as an unrelated urlopen error inside a serving process.
        if cfg.embedding.timeout is not None:
            timeout = cfg.embedding.timeout
            if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
                raise ValueError(
                    "embedding.timeout must be a positive integer number of "
                    f"seconds, got {timeout!r}"
                )
        # Same contract for the LLM timeout, file path included: its config
        # comment defines it relative to embedding.timeout, so it validates
        # like it too.
        if cfg.llm.timeout is not None:
            llm_timeout = cfg.llm.timeout
            if isinstance(llm_timeout, bool) or not isinstance(llm_timeout, int) or llm_timeout < 1:
                raise ValueError(
                    "llm.timeout must be a positive integer number of "
                    f"seconds, got {llm_timeout!r}"
                )
        # Quantization knobs fail the load, not the first quantized query.
        ef = cfg.vector.hnsw_ef
        if ef is not None and (
            isinstance(ef, bool) or not isinstance(ef, int) or not 1 <= ef <= 2**64 - 1
        ):
            raise ValueError("vector.hnsw_ef must be a positive 64-bit integer")
        rescore = cfg.vector.quantization_rescore
        if rescore is not None and not isinstance(rescore, bool):
            raise ValueError(f"vector.quantization_rescore must be a boolean, got {rescore!r}")
        oversampling = cfg.vector.quantization_oversampling
        if oversampling is not None:
            if isinstance(oversampling, bool) or not isinstance(oversampling, (int, float)):
                raise ValueError(
                    f"vector.quantization_oversampling must be a number, got {oversampling!r}"
                )
            if not math.isfinite(oversampling) or oversampling < 1.0:
                raise ValueError(
                    "vector.quantization_oversampling must be a finite number >= 1.0, "
                    f"got {oversampling!r}"
                )
            cfg.vector.quantization_oversampling = float(oversampling)
        batch = cfg.embedding.batch_size
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            raise ValueError(
                f"embedding.batch_size must be a positive integer, got {batch!r}"
            )

        return cfg

    def save(self, path: str | Path) -> None:
        """Atomically write config with owner-only permissions."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            # NamedTemporaryFile creates mode0600; os.replace also repairs
            # the mode of a pre-existing world-readable destination.
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as f:
                tmp = Path(f.name)
                yaml.safe_dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
            os.replace(tmp, path)
        finally:
            if tmp is not None and tmp.exists():
                tmp.unlink()


def _resolve_config_path(path: str | Path | None) -> Path | None:
    if path is not None:
        return Path(path).expanduser()
    # Check env override first
    env_path = os.environ.get("MNEMOSTACK_CONFIG")
    if env_path:
        return Path(env_path).expanduser()
    # Search default paths
    for candidate in DEFAULT_CONFIG_PATHS:
        if candidate.exists():
            return candidate
    return None


def _merge_dict_into_config(cfg: Config, data: dict[str, Any]) -> Config:
    """Overlay dict onto Config. Unknown keys are ignored."""
    for section_name, section_data in data.items():
        if not isinstance(section_data, dict):
            continue
        section = getattr(cfg, section_name, None)
        if section is None:
            continue
        for key, value in section_data.items():
            if hasattr(section, key):
                setattr(section, key, value)
    return cfg


def _apply_env_overrides(cfg: Config) -> Config:
    """Apply MNEMOSTACK_* env vars to config.

    Supported:
        MNEMOSTACK_EMBEDDING_PROVIDER
        MNEMOSTACK_PROVIDER          (alias for EMBEDDING_PROVIDER)
        MNEMOSTACK_EMBEDDING        (alias for EMBEDDING_PROVIDER)
        MNEMOSTACK_EMBEDDING_MODEL
        MNEMOSTACK_OLLAMA_HOST      (Ollama endpoint for the embedding provider)
        MNEMOSTACK_EMBEDDING_TIMEOUT (seconds; embedding requests only)
        MNEMOSTACK_EMBEDDING_BATCH_SIZE (chunks per provider batch during indexing)
        MNEMOSTACK_VECTOR_HOST
        MNEMOSTACK_QDRANT_URL       (alias for VECTOR_HOST)
        MNEMOSTACK_VECTOR_COLLECTION
        MNEMOSTACK_QUANTIZATION_RESCORE      (dense search: rescore quantized hits)
        MNEMOSTACK_QUANTIZATION_OVERSAMPLING (dense search: candidate oversampling, >= 1.0)
        MNEMOSTACK_HNSW_EF          (dense search: positive integer candidate depth)
        MNEMOSTACK_LLM_PROVIDER
        MNEMOSTACK_LLM              (alias for LLM_PROVIDER)
        MNEMOSTACK_LLM_MODEL
        MNEMOSTACK_LLM_HOST         (LLM endpoint; ollama: default inherit MNEMOSTACK_OLLAMA_HOST, openai: required base URL)
        MNEMOSTACK_LLM_TIMEOUT
        MNEMOSTACK_TENANT          (tenant every recall is scoped to; see recall.tenant)
        MNEMOSTACK_GRAPH_URI
        MNEMOSTACK_GRAPH_USER
        MNEMOSTACK_GRAPH_PASSWORD
        MNEMOSTACK_GRAPH_DATABASE
        MNEMOSTACK_GRAPH_TIMEOUT
        MNEMOSTACK_GRAPH_HEALTH_TIMEOUT
        MNEMOSTACK_BM25_PATHS       (os.pathsep-separated)
        MNEMOSTACK_VECTOR_FLOOR
        MNEMOSTACK_RERANK_MODE      (relevant_only | full_reorder)
        MNEMOSTACK_RERANKER_BACKEND (llm | decisions)
        MNEMOSTACK_DECISIONS_MODEL  (default: gpt-6-luna)
        MNEMOSTACK_TOKEN_BUDGET     (default recall token budget; unset = none)
        MNEMOSTACK_RECALL_ARM_DEPTH (candidates per retrieval arm)
        MNEMOSTACK_TEXT_KEY         (payload key holding chunk text)
        MNEMOSTACK_TIMESTAMP_KEY    (payload key holding the timestamp)
        MNEMOSTACK_TIMESTAMP_FORMAT (iso | epoch | epoch_ms)
        MNEMOSTACK_TEXT_SEARCH      (auto | off | bm25 | native_bm25 | sparse)
        MNEMOSTACK_SECRET_POLICY    (off | block; ingest secret-format checks)
        MNEMOSTACK_REMOTE_WINDOW_SIZE (window chunks for API-written memories; 1 = none)
        MNEMOSTACK_ON_RETRACTED      (reactivate | keep)
        MNEMOSTACK_QDRANT_HOST  (alias for VECTOR_HOST)
        MNEMOSTACK_COLLECTION   (alias for VECTOR_COLLECTION)
        MNEMOSTACK_MEMGRAPH_URI (alias for GRAPH_URI)
    """
    env = os.environ
    if "MNEMOSTACK_SECRET_POLICY" in env:
        cfg.ingest.secret_policy = env["MNEMOSTACK_SECRET_POLICY"]
    if "MNEMOSTACK_ON_RETRACTED" in env:
        cfg.ingest.on_retracted = env["MNEMOSTACK_ON_RETRACTED"]
    if "MNEMOSTACK_REMOTE_WINDOW_SIZE" in env:
        try:
            cfg.ingest.remote_window_size = int(env["MNEMOSTACK_REMOTE_WINDOW_SIZE"])
        except ValueError:
            raise ValueError("MNEMOSTACK_REMOTE_WINDOW_SIZE must be an integer >= 1") from None

    # Embedding
    embedding_provider = (
        env.get("MNEMOSTACK_EMBEDDING_PROVIDER")
        or env.get("MNEMOSTACK_PROVIDER")
        or env.get("MNEMOSTACK_EMBEDDING")
    )
    if embedding_provider:
        cfg.embedding.provider = embedding_provider
    if v := env.get("MNEMOSTACK_EMBEDDING_MODEL"):
        cfg.embedding.model = v
    if v := env.get("MNEMOSTACK_OLLAMA_HOST"):
        cfg.embedding.ollama_host = v
    if v := env.get("MNEMOSTACK_EMBEDDING_BATCH_SIZE"):
        cfg.embedding.batch_size = int(v)
    if v := env.get("MNEMOSTACK_EMBEDDING_TIMEOUT"):
        # Strict parse on purpose: a malformed value must fail at startup,
        # not silently fall back to (or be clamped toward) a default —
        # Config.load's positive-integer validation runs after this and
        # rejects 0/negative uniformly with the file path.
        cfg.embedding.timeout = int(v)

    # Vector (with aliases)
    host = (
        env.get("MNEMOSTACK_VECTOR_HOST")
        or env.get("MNEMOSTACK_QDRANT_URL")
        or env.get("MNEMOSTACK_QDRANT_HOST")
    )
    if host:
        cfg.vector.host = host
    collection = env.get("MNEMOSTACK_VECTOR_COLLECTION") or env.get("MNEMOSTACK_COLLECTION")
    if collection:
        cfg.vector.collection = collection
    if v := env.get("MNEMOSTACK_VECTOR_HEALTH_TIMEOUT"):
        cfg.vector.health_timeout = max(1, int(v))
    if v := env.get("MNEMOSTACK_HNSW_EF"):
        try:
            cfg.vector.hnsw_ef = int(v)
        except ValueError:
            raise ValueError("MNEMOSTACK_HNSW_EF must be a positive 64-bit integer") from None
    if v := env.get("MNEMOSTACK_QUANTIZATION_RESCORE"):
        low = v.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            cfg.vector.quantization_rescore = True
        elif low in {"0", "false", "no", "off"}:
            cfg.vector.quantization_rescore = False
        else:
            raise ValueError(f"MNEMOSTACK_QUANTIZATION_RESCORE must be a boolean, got {v!r}")
    if v := env.get("MNEMOSTACK_QUANTIZATION_OVERSAMPLING"):
        try:
            cfg.vector.quantization_oversampling = float(v)
        except ValueError:
            raise ValueError(
                f"MNEMOSTACK_QUANTIZATION_OVERSAMPLING must be a number, got {v!r}"
            ) from None

    # LLM
    llm_provider = env.get("MNEMOSTACK_LLM_PROVIDER") or env.get("MNEMOSTACK_LLM")
    if llm_provider:
        cfg.llm.provider = llm_provider
    if v := env.get("MNEMOSTACK_LLM_MODEL"):
        cfg.llm.model = v
    if v := env.get("MNEMOSTACK_LLM_HOST"):
        cfg.llm.host = v
    if v := env.get("MNEMOSTACK_LLM_TIMEOUT"):
        # Strict, like MNEMOSTACK_EMBEDDING_TIMEOUT: a malformed value must
        # fail at startup; Config.load's positive-integer validation runs
        # after this and covers the file path too.
        cfg.llm.timeout = int(v)

    # Graph (with alias). Unlike every other override here, PRESENCE decides,
    # not truthiness: the graph is the one optional store, and an explicitly
    # empty MNEMOSTACK_GRAPH_URI= is the only way a deployment configured
    # purely by environment can say "off" — the HTTP server otherwise expands
    # an unset URI to its documented localhost default. The canonical name
    # wins over the alias whenever it is present at all: an explicit empty
    # string is a statement, not an accident to skip. The empty value is kept
    # as "" rather than None so ServerConfig can tell "explicitly off" from
    # "never configured"; every truthiness guard reads both as disabled. This
    # is the single resolution point for these two variables — nothing else
    # may re-read them, or two parts of one process end up disagreeing about
    # whether the graph exists.
    for _name in ("MNEMOSTACK_GRAPH_URI", "MNEMOSTACK_MEMGRAPH_URI"):
        if _name in env:
            cfg.graph.uri = env[_name]
            break
    if v := env.get("MNEMOSTACK_GRAPH_USER"):
        cfg.graph.user = v
    if v := env.get("MNEMOSTACK_GRAPH_PASSWORD"):
        cfg.graph.password = v
    if v := env.get("MNEMOSTACK_GRAPH_DATABASE"):
        cfg.graph.database = v
    if v := env.get("MNEMOSTACK_GRAPH_TIMEOUT"):
        cfg.graph.timeout = float(v)
    if v := env.get("MNEMOSTACK_GRAPH_HEALTH_TIMEOUT"):
        cfg.graph.health_timeout = float(v)

    # Recall
    if value := env.get("MNEMOSTACK_RECALL_ARM_DEPTH", "").strip():
        try:
            if not (value.isascii() and value.isdecimal()):
                raise ValueError
            cfg.recall.arm_depth = int(value)
        except ValueError:
            raise ValueError(
                "MNEMOSTACK_RECALL_ARM_DEPTH (recall.arm_depth) must be an integer "
                f"from 1 to 500, got {value!r}"
            ) from None
    if "MNEMOSTACK_RECALL_OVERALL_DEADLINE" in env:
        from .recall.deadline import validate_deadline

        value = env["MNEMOSTACK_RECALL_OVERALL_DEADLINE"]
        try:
            cfg.recall.overall_deadline = float(value)
        except ValueError:
            validate_deadline(value)
    if v := env.get("MNEMOSTACK_BM25_PATHS"):
        cfg.recall.bm25_paths = [p for p in v.split(os.pathsep) if p]
    # PRESENCE decides, not truthiness: MNEMOSTACK_TENANT="" must be able to
    # clear a tenant set in the config file (Config.load then maps the blank
    # value to none via normalize_tenant).
    if "MNEMOSTACK_TENANT" in env:
        cfg.recall.tenant = env["MNEMOSTACK_TENANT"]
    if v := env.get("MNEMOSTACK_VECTOR_FLOOR"):
        cfg.recall.vector_floor = max(0, int(v))
    if v := env.get("MNEMOSTACK_RERANK_MODE"):
        cfg.recall.rerank_mode = v
    if v := env.get("MNEMOSTACK_RERANKER_BACKEND"):
        cfg.recall.reranker_backend = v
    if v := env.get("MNEMOSTACK_DECISIONS_MODEL"):
        cfg.recall.decisions_model = v
    if v := env.get("MNEMOSTACK_TOKEN_BUDGET"):
        # <= 0 is normalized to "no budget" by Config.load
        cfg.recall.token_budget = int(v)
    if v := env.get("MNEMOSTACK_TEXT_KEY"):
        cfg.recall.text_key = v
    if v := env.get("MNEMOSTACK_TIMESTAMP_KEY"):
        cfg.recall.timestamp_key = v
    if v := env.get("MNEMOSTACK_TIMESTAMP_FORMAT"):
        cfg.recall.timestamp_format = v
    if v := env.get("MNEMOSTACK_TEXT_SEARCH"):
        cfg.recall.text_search = v
    return cfg


def generate_example_config() -> str:
    """Return a YAML string with all defaults + comments. Useful for `mnemostack init`."""
    return """# mnemostack configuration file
# See https://github.com/udjin-labs/mnemostack/blob/main/docs/config.md

embedding:
  provider: gemini        # gemini | ollama | huggingface | openai
  model: null             # null = provider default
  api_key_env: GEMINI_API_KEY
  ollama_host: null          # null = native OLLAMA_HOST env, then localhost
  timeout: null              # embedding request timeout (s); null = provider default
  batch_size: 64             # chunks per provider batch call during indexing

vector:
  host: http://localhost:6333
  collection: mnemostack
  chunk_size: 800
  # Legacy compatibility field; built-in index does not apply overlap.
  overlap: 100
  window_size: 1
  health_timeout: 2         # seconds; HTTP server's Qdrant liveness/readiness ping
  quantization_rescore: null      # dense search on a quantized collection; null = not sent
  quantization_oversampling: null # e.g. 2.0 with rescore: true; null = not sent
  hnsw_ef: null                 # positive integer; null keeps Qdrant's default

llm:
  provider: gemini
  model: null             # null = provider default (gemini-3-flash-preview)
  host: null              # ollama: null = inherit embedding.ollama_host; openai: required base URL
  timeout: null           # LLM request seconds; null = provider default (not inherited)

ingest:
  secret_policy: "off"     # opt-in format checks before ingest: off | block
  remote_window_size: 1    # window chunks for memories written through the API; 1 = none
  on_retracted: reactivate # re-sent retracted items in HTTP and MCP: reactivate | keep

graph:
  uri: null               # e.g. bolt://localhost:7687 to enable graph
  user: ""
  password: ""
  database: null
  timeout: 5.0
  health_timeout: 1.0

recall:
  # Legacy config field; built-in entry points use the Recaller default.
  # SDK callers can pass rrf_k directly to Recaller.
  rrf_k: 60
  top_k: 10
  confidence_threshold: 0.5
  bm25_paths: []
  # Shared across retrievers, expansion, fallback, reranking, answer LLM calls and retries.
  # Already running synchronous work is not interrupted and may finish in the background.
  # At most 64 abandoned workers remain live; beyond that, calls wait without a bound until workers finish.
  # GraphResurrection retains graph_timeout.
  # Guards in abandoned workers cannot fail the request; other arms return with recall:deadline.
  overall_deadline: null       # positive finite seconds; null disables the deadline
  vector_floor: 0
  tenant: null            # scope every recall to this tenant (MNEMOSTACK_TENANT)
  rerank_mode: relevant_only  # relevant_only | full_reorder
  reranker_backend: llm       # llm | decisions
  decisions_model: gpt-6-luna  # used with decisions; set OPENAI_API_KEY in the environment
  token_budget: null          # e.g. 2000 = trim recall results to ~2000 text tokens; 0/null = off
  arm_depth: null             # 1–500 candidates per arm; null keeps the default depth
  # Payload schema of the collection recall reads (a pre-existing collection
  # keeps its own field names; timestamps may be numeric epochs):
  text_key: text
  timestamp_key: timestamp
  timestamp_format: iso       # iso | epoch | epoch_ms
  text_search: auto           # auto | off | bm25 | native_bm25 | sparse
"""
