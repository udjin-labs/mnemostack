"""mnemostack CLI — command-line interface for hybrid recall.

Commands:
    mnemostack health --provider ollama
    mnemostack search "query" --collection mnemostack --provider gemini
    mnemostack index <file|dir> --collection mnemostack --provider gemini

Most commands need a running Qdrant (default: http://localhost:6333) and a
configured embedding provider (GEMINI_API_KEY for gemini, or a running Ollama).
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import os
import sys
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qdrant_client import QdrantClient

from . import __version__, reembed
from .config import (
    DEFAULT_CONFIG_PATHS,
    DEFAULT_DECISIONS_MODEL,
    Config,
    _builtin_openai_registered,
    generate_example_config,
    llm_kwargs,
    model_kwargs,  # noqa: F401 — re-exported: tests patch cli.model_kwargs as a construction seam
    normalize_tenant,
    provider_kwargs,
    quantization_kwargs,
)
from .embeddings import ProviderProbeError, get_provider, list_providers
from .embeddings.roles import (
    EMBEDDING_SPACE_KEY,
    EmbeddingSpaceError,
    check_document_space,
    document_space_fingerprint_via,
    embed_documents_resilient,
)
from .ingest_policy import IngestPolicyError, SecretPolicy
from .llm import get_llm, list_llms
from .markdown.sync import PAYLOAD_PATCH_BATCH
from .recall import (
    RERANK_MODES,
    AnswerGenerator,
    BM25Retriever,
    MemgraphRetriever,
    Recaller,
    RecallTrace,
    Reranker,
    Retriever,
    TemporalRetriever,
    VectorRetriever,
    build_bm25_docs,
    chunk_filter_probe_via,
    recall_flow,
    sum_tokens,
)
from .recall.decisions import DecisionsConfigError, build_decisions_reranker, read_decisions_api_key
from .recall.pipeline import (
    MAX_ACCESS_BONUS_MAX,
    FileStateStore,
    build_full_pipeline,
    default_state_path,
    resolve_access_bonus_max,
)
from .recall.recaller import CrossTenantRecallError
from .recall.reranker import RecallReranker
from .synthesis import synthesize
from .vector import VectorStore
from .vector.patch import (
    PayloadPatch,
    apply_patches_via,
    carry_snapshot_capture_time,
    carry_write_time,
    diff_payload,
)
from .vector.qdrant import (
    ID_BATCH_SIZE,
    PayloadIndexConflictError,
    payload_index_type_name,
    timestamp_index_schema,
)

if TYPE_CHECKING:
    from .server import ServerConfig


# -- Progressive tiers --------------------------------------------------------
# Tiered output budgets let agents pay only for the detail they need.
# Tier 1: enumerate what's in memory (list view, ~50 tokens).
# Tier 2: short snippets around hits (default usable recall, ~200 tokens).
# Tier 3: fuller detail around hits, more results (~500 tokens).
# When --tier is omitted, behavior is unchanged (backward compatible).
TIER_PROFILES: dict[int, dict] = {
    1: {"limit": 5, "snippet_chars": 0, "max_sources": 2},
    2: {"limit": 5, "snippet_chars": 40, "max_sources": 2},
    3: {"limit": 10, "snippet_chars": 200, "max_sources": 3},
}

def _embedding_model(args: argparse.Namespace) -> str | None:
    return getattr(args, "embedding_model", None)


def _positive_int(value: str) -> int:
    """argparse type: the same positive-integer contract as the config path."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _redact_host(host: str) -> str:
    """Host for diagnostics with userinfo credentials stripped."""
    if "@" in host:
        scheme, sep, rest = host.partition("://")
        if sep and "@" in rest:
            return f"{scheme}://***@{rest.rsplit('@', 1)[1]}"
        return f"***@{host.rsplit('@', 1)[1]}"
    return host


def _provider_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """get_provider kwargs from resolved CLI args (config/env folded into
    argparse defaults, explicit flags strongest)."""
    return provider_kwargs(
        getattr(args, "provider", "") or "",
        model=_embedding_model(args),
        ollama_host=getattr(args, "ollama_host", None),
        timeout=getattr(args, "embedding_timeout", None),
    )


def _guard_document_space(store: Any, provider: Any) -> tuple[int | None, str | None]:
    """Refuse to index into a collection embedded under a different document space.

    Dimension alone can't catch this (two different models can share a
    dimension), so the guard compares the document-space fingerprint stamped
    on existing points. Returns ``(exit_code, validated_fp)`` — exit_code
    None means proceed, and the fingerprint is the SAME resolution the
    verdict came from: the index command must stamp exactly it, or a tag
    repointed between guard and stamping would pass under space A and label
    points space B. Pre-fingerprint collections proceed with a note — new
    points are stamped and --refresh-payloads adopts owned points.
    """
    try:
        status, expected, found = check_document_space(store, provider)
    except EmbeddingSpaceError as e:
        # Fail closed: writing unstamped/unverified vectors in this window
        # could mix repointed weights into one collection.
        print(
            f"EMBEDDING SPACE UNVERIFIABLE: {e} — refusing to index; "
            "retry when the embedding provider is fully reachable",
            file=sys.stderr,
        )
        return 1, None
    except Exception as e:  # noqa: BLE001 — indexing is a WRITE path
        # A check that ERRORS (store scroll failure, a write-capable key
        # without read rights) means the space cannot be VERIFIED — same
        # fail-closed rule as an unresolvable fingerprint.
        print(
            f"EMBEDDING SPACE UNVERIFIABLE: the collection check failed "
            f"({type(e).__name__}: {e}) — refusing to index unverified; "
            "fix store access and retry",
            file=sys.stderr,
        )
        return 1, None
    if status == "mismatch":
        profile = getattr(provider, "profile", None)
        profile_name = getattr(profile, "name", "unknown")
        print(
            "EMBEDDING SPACE MISMATCH: this collection's points were embedded "
            "under a different document space:\n"
            f"  stored:  {found}\n"
            f"  current: {expected} ({provider.name}, profile {profile_name})\n"
            "A collection must hold exactly one embedding space — mixing them "
            "silently corrupts retrieval. Index into a new --collection, or "
            "rerun with --recreate to drop and rebuild this one.",
            file=sys.stderr,
        )
        return 1, None
    if status == "legacy":
        # Pre-fingerprint points were embedded from RAW text under the
        # provider's THEN-default settings. If the active profile transforms
        # documents — or the active provider config no longer reproduces the
        # legacy default (e.g. last-token pooling replacing mean) — those
        # vectors live in a DIFFERENT space than what this run would write;
        # adoption would mislabel them, so refuse.
        profile = getattr(provider, "profile", None)
        doc_transform = getattr(profile, "document_transform", None) or {}
        legacy_ok = getattr(provider, "_legacy_space_compatible", None)
        if doc_transform.get("kind", "identity") != "identity" or (
            legacy_ok is not None and not legacy_ok()
        ):
            print(
                "EMBEDDING SPACE MISMATCH: existing points carry no "
                "embedding-space fingerprint (indexed by an older mnemostack), "
                "and the active profile/provider configuration embeds "
                "differently than that era's defaults — the old vectors are "
                "NOT in this space. Reindex into a new --collection, or rerun "
                "with --recreate to drop and rebuild this one.",
                file=sys.stderr,
            )
            return 1, None
        print(
            "note: existing points carry no embedding-space fingerprint "
            "(indexed by an older mnemostack). The active profile embeds "
            "documents unchanged, so the old vectors are compatible: new "
            f"points are stamped with {expected}; --refresh-payloads adopts "
            "it for owned points.",
            file=sys.stderr,
        )
    return None, expected


def _llm_model(args: argparse.Namespace) -> str | None:
    return getattr(args, "llm_model", None)


def _apply_tier(args: argparse.Namespace) -> dict | None:
    """Return the tier profile for this call, or None if no --tier was passed.

    Also collapses --limit into the tier-enforced limit so recall doesn't over-fetch.
    """
    tier = getattr(args, "tier", None)
    if tier is None:
        return None
    profile = TIER_PROFILES[tier]
    # Tier caps limit; user-provided --limit is ignored when smaller would waste work,
    # and clamped when larger would bust the token budget.
    args.limit = min(getattr(args, "limit", profile["limit"]), profile["limit"])
    return profile


def cmd_health(args: argparse.Namespace) -> int:
    try:
        provider = get_provider(args.provider, **_provider_kwargs_from_args(args))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    try:
        dim: int | str = provider.dimension
    except ProviderProbeError as e:
        # A failed probe is an OUTAGE (exit 1, like health_check's down),
        # not a misconfiguration — deployment checks distinguish the two.
        print(f"Provider: {provider.name}")
        print(f"  embedding: DOWN — {e}")
        return 1
    print(f"Provider: {provider.name} (dim={dim})")
    ok, msg = provider.health_check()
    status = "OK" if ok else "DOWN"
    print(f"  embedding: {status} — {msg}")

    try:
        store = VectorStore(
            collection=args.collection,
            dimension=provider.dimension,
            host=args.qdrant,
        )
        exists = store.collection_exists()
        count = store.count() if exists else 0
        print(f"  qdrant:    OK — collection '{args.collection}' exists={exists} count={count}")
    except Exception as e:  # noqa: BLE001
        print(f"  qdrant:    DOWN — {e}")
        return 1

    return 0 if ok else 1


# ----- doctor: comprehensive deployment diagnostic -----

# Check statuses, ordered by severity. `misconfig` (invalid config) forces exit
# 2, `down` (a core recall dependency — embedding or Qdrant — unreachable) forces
# exit 1; `warn` / `disabled` / `ok` never fail the exit code. The LLM (answer is
# optional) and the graph (optional/fail-soft — recall works without it) never
# exceed `warn`, so a missing LLM or an unreachable graph is reported but does
# not fail a deploy/CI gate wired to the exit code.
_DOCTOR_MARKERS = {
    "ok": "OK",
    "warn": "WARN",
    "down": "DOWN",
    "misconfig": "MISCONFIG",
    "disabled": "OFF",
}


def _doctor_qdrant_memory(add, client, collection: str) -> None:
    """Informational, collection-wide memory estimates; never change storage.

    Use the existing client's HTTP transport to retain authentication, TLS,
    URL prefix, and timeout. The generated SDK has no memory endpoint yet.
    """
    fields = ("disk_bytes", "ram_bytes", "cached_bytes", "expected_cache_bytes")

    def counters(value):
        if not isinstance(value, dict):
            return None
        if any(type(value.get(key)) is not int or value[key] < 0 for key in fields):
            return None
        return {key: value[key] for key in fields}

    try:
        response = client.http.client.request(
            type_=dict, method="GET", url="/collections/{collection_name}/memory",
            path_params={"collection_name": collection},
        )
        result = response.get("result") if isinstance(response, dict) else None
        total = counters(result.get("total")) if isinstance(result, dict) else None
        if not isinstance(result, dict) or total is None:
            raise ValueError("invalid memory counters")
    except Exception as exc:  # noqa: BLE001 - optional observability must not fail recall readiness
        add(
            "qdrant.memory", "warn",
            f"collection memory estimates unavailable ({type(exc).__name__})",
            "check collection memory endpoint support and read permissions; recall may still work",
        )
        return

    components = {}
    for family in ("vectors", "sparse_vectors", "payload_index"):
        entries = result.get(family, [])
        if not isinstance(entries, list):
            continue
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            label = str(entry.get("name", index))
            direct = counters(entry)
            if direct is not None:
                components[f"{family}.{label}"] = direct
            for part in ("storage", "index", "quantized", "usage"):
                values = counters(entry.get(part))
                if values is not None:
                    components[f"{family}.{label}.{part}"] = values
    payload = counters(result.get("payload"))
    if payload is not None:
        components["payload"] = payload
    other = result.get("other", {})
    tracker = counters(other.get("id_tracker")) if isinstance(other, dict) else None
    if tracker is not None:
        components["id_tracker"] = tracker
    incomplete = bool(result.get("warnings"))
    add(
        "qdrant.memory", "warn" if incomplete else "ok",
        f"{'incomplete collection' if incomplete else 'collection'} estimates: disk={total['disk_bytes']} B, "
        f"heap RAM={total['ram_bytes']} B, page cache={total['cached_bytes']} B, "
        f"expected cache={total['expected_cache_bytes']} B (not process RSS)",
        "page cache is evictable; cold data can become cached; estimates are not a RAM limit",
        data={"total": total, "components": components},
    )


def _doctor_qdrant(
    add,
    url: str,
    collection: str,
    timeout: int,
    expected_dim: int | None,
    text_search: str = "auto",
    timestamp_index: tuple[str, str] | None = None,
    auto_without_corpus: bool = False,
) -> None:
    """Read-only Qdrant probe: reachability, collection, count, dimension match.

    Never calls ensure_collection — a diagnostic must not create a collection as
    a side effect. Mirrors VectorStore._validate_dimension's read to compare the
    stored vector size against the provider's dimension.
    """
    try:
        from qdrant_client import QdrantClient
    except ImportError as e:  # pragma: no cover - qdrant-client is a core dep
        add("qdrant", "down", f"qdrant-client not importable: {e}")
        return
    try:
        client = QdrantClient(url=url, timeout=timeout)
        client.get_collections()
    except Exception as e:  # noqa: BLE001
        add(
            "qdrant",
            "down",
            f"unreachable at {url}: {e}",
            "check the Qdrant URL and that the service is running",
        )
        return
    try:
        from qdrant_client.http.exceptions import UnexpectedResponse

        info = client.get_collection(collection)
    except ValueError as e:
        # Narrow — only a genuine "not found" is the pre-ingest case. Any other
        # ValueError (or the non-404 / non-ValueError errors below) is a real
        # failure and must read as `down`, not be masked as "collection missing".
        if "not found" not in str(e).lower():
            add("qdrant", "down", f"reachable at {url}; collection query failed: {e}")
            return
        add(
            "qdrant",
            "warn",
            f"reachable at {url}; collection '{collection}' does not exist yet",
            "index data (mnemostack index ...) to create the collection",
        )
        return
    except UnexpectedResponse as e:
        if getattr(e, "status_code", None) != 404:
            add(
                "qdrant",
                "down",
                f"reachable at {url}; collection query failed ({e})",
                "check Qdrant auth / permissions for this collection",
            )
            return
        add(
            "qdrant",
            "warn",
            f"reachable at {url}; collection '{collection}' does not exist yet",
            "index data (mnemostack index ...) to create the collection",
        )
        return
    except Exception as e:  # noqa: BLE001
        add("qdrant", "down", f"reachable at {url}; collection query failed: {e}")
        return
    count = getattr(info, "points_count", None) or 0
    size = None
    try:
        # A named-vectors config is a dict with no `.size`; skip the check then,
        # exactly as VectorStore._validate_dimension does.
        size = getattr(info.config.params.vectors, "size", None)
    except Exception:  # noqa: BLE001
        size = None
    detail = f"reachable at {url}; collection '{collection}' exists, points={count}"
    if expected_dim is not None and size is not None and int(size) != int(expected_dim):
        add(
            "qdrant",
            "down",
            detail + f"; VECTOR SIZE MISMATCH: stored={size}, provider={expected_dim}",
            "the collection was built with a different embedding model/dimension; "
            "re-index into a fresh collection or use the original provider/model",
        )
        return
    if size is not None:
        detail += f", dim={size}"
    if count == 0:
        add("qdrant", "warn", detail + " (empty — no data indexed)")
    else:
        add("qdrant", "ok", detail)
    _doctor_qdrant_memory(add, client, collection)
    # Live readiness for the configured lexical arm — the enum being valid
    # says nothing about the COLLECTION being ready; a green doctor followed
    # by a permanently-degraded lexical arm is exactly the false signal a
    # diagnostic exists to prevent.
    if text_search == "sparse":
        from mnemostack.vector.sparse import SPARSE_TEXT_VECTOR

        sparse_spaces = getattr(info.config.params, "sparse_vectors", None) or {}
        if SPARSE_TEXT_VECTOR in sparse_spaces:
            # The space existing isn't readiness — uncovered points are
            # silently invisible to sparse recall.
            try:
                from qdrant_client.models import Filter as _F
                from qdrant_client.models import HasVectorCondition as _HV

                covered = client.count(
                    collection,
                    count_filter=_F(must=[_HV(has_vector=SPARSE_TEXT_VECTOR)]),
                    exact=True,
                ).count
                gap = max(0, count - covered)
            except Exception:  # noqa: BLE001 — older server: can't verify
                gap = -1
            if gap == 0:
                add(
                    "qdrant.sparse_space",
                    "ok",
                    f"'{SPARSE_TEXT_VECTOR}' space present, all points covered",
                )
            elif gap > 0:
                add(
                    "qdrant.sparse_space",
                    "misconfig",
                    f"'{SPARSE_TEXT_VECTOR}' space present but {gap} point(s) have no sparse vector",
                    "run `mnemostack sparse-backfill`",
                )
            else:
                add(
                    "qdrant.sparse_space",
                    "warn",
                    f"'{SPARSE_TEXT_VECTOR}' space present (coverage not verifiable on this server)",
                )
        else:
            add(
                "qdrant.sparse_space",
                "misconfig",
                f"text_search=sparse but collection '{collection}' has no "
                f"'{SPARSE_TEXT_VECTOR}' space",
                "re-index under text_search=sparse (new collection) or run "
                "`mnemostack sparse-backfill` after the space is added",
            )
    # Payload indexes (informational): a real server evaluates a filtered
    # recall on an unindexed field by scanning candidate payloads — a cost
    # invisible locally, where the in-memory client matches without indexes.
    payload_schema = getattr(info, "payload_schema", None) or {}
    if payload_schema:
        listed_indexes = ", ".join(
            f"{name} ({payload_index_type_name(fi)})" for name, fi in sorted(payload_schema.items())
        )
        add("qdrant.payload_indexes", "ok", listed_indexes)
    else:
        add(
            "qdrant.payload_indexes",
            "warn",
            "none recorded — filters on any payload field scan payloads on a real server",
            "create indexes for the fields recall filters on: "
            "`mnemostack payload-index <field> --schema keyword|datetime|...`",
        )
    expected_indexes = {"invalidated_at": "datetime"}
    timestamp_schema = timestamp_index_schema(timestamp_index)
    if timestamp_schema is not None and timestamp_index is not None:
        expected_indexes[timestamp_index[0]] = timestamp_schema.value
    import shlex

    for field, expected in expected_indexes.items():
        actual = payload_index_type_name(payload_schema[field]) if field in payload_schema else None
        if actual != expected:
            command = shlex.join([
                "mnemostack", "payload-index", field, "--schema", expected,
                "--collection", collection, "--qdrant", url,
            ])
            add(
                "qdrant.payload_index", "warn",
                f"{field}: expected {expected} index, found {actual or 'none'}",
                ("drop the existing index explicitly in Qdrant first; " if actual else "")
                + f"run `{command}`",
            )
    auto_native = text_search == "auto" and auto_without_corpus
    if text_search == "native_bm25" or auto_native:
        schema = getattr(info, "payload_schema", None) or {}
        # Every configured gate field needs its own full-text index — a
        # multi-field layout with only the body field indexed would leave
        # the title arm permanently degraded on a real server.
        missing = []
        for gate_field in _lexical_gate_fields():
            field_info = schema.get(gate_field)
            is_text = (
                field_info is not None
                and "text" in str(getattr(field_info, "data_type", field_info)).lower()
            )
            params = getattr(field_info, "params", None)
            has_scoring = bool(getattr(params, "scoring", None))
            if is_text and has_scoring:
                detail = f"full-text index on '{gate_field}'"
                detail += " with BM25 scoring"
                if auto_native:
                    detail += " (text_search=auto uses native BM25)"
                add("qdrant.text_index", "ok", detail)
            else:
                missing.append(gate_field)
        for gate_field in missing:
            if auto_native:
                # Not a fault: auto simply runs without a lexical arm on a
                # collection that was never indexed for it.
                add(
                    "qdrant.text_index",
                    "disabled",
                    f"text_search=auto and no BM25-scored full-text index on "
                    f"'{gate_field}' — recall runs without a lexical arm",
                    "run `mnemostack text-index` once to enable native BM25 "
                    "(Qdrant 1.20 or newer)",
                )
                continue
            add(
                "qdrant.text_index",
                "misconfig",
                f"text_search=native_bm25 but no BM25-scored full-text index "
                f"on '{gate_field}'",
                "run `mnemostack text-index` once against this collection",
            )


def _llm_build_kwargs(args, name: str) -> dict:
    """get_llm kwargs for a CLI surface, through the shared resolution point.

    Every LLM built from `args` goes through here — reranker, answer,
    synthesize, query expansion, doctor — so the host/timeout threading rule
    exists once, not per call site (#180: the embedding path had this via
    `provider_kwargs` while eight LLM sites passed model only).
    """
    return llm_kwargs(
        name,
        model=_llm_model(args),
        llm_host=getattr(args, "_llm_host", None),
        embedding_ollama_host=getattr(args, "ollama_host", None),
        timeout=getattr(args, "_llm_timeout", None),
    )


def _doctor_llm(
    add,
    name: str,
    model: str | None,
    live: bool,
    *,
    llm_host: str | None = None,
    embedding_ollama_host: str | None = None,
    timeout: int | None = None,
) -> None:
    """LLM reachability. Never exceeds `warn` — /answer is optional."""
    # Case-insensitive: get_llm() lowercases names, so a mixed-case config value
    # is valid.
    if name.lower() not in list_llms():
        add(
            "llm",
            "warn",
            f"unknown provider '{name}' — /answer will be unavailable",
            f"set llm.provider to one of: {', '.join(sorted(list_llms()))}",
        )
        return
    try:
        llm = get_llm(
            name,
            **llm_kwargs(
                name,
                model=model,
                llm_host=llm_host,
                embedding_ollama_host=embedding_ollama_host,
                timeout=timeout,
            ),
        )
    except Exception as e:  # noqa: BLE001
        add(
            "llm",
            "warn",
            f"{name} not usable: {e} — /answer will be unavailable",
            "answer is optional; configure the LLM only if you use /answer",
        )
        return
    if not live:
        add("llm", "ok", f"{name} configured (pass --check-llm for a live probe)")
        return
    try:
        ok, msg = llm.health_check()
        add(
            "llm",
            "ok" if ok else "warn",
            f"{name} — {msg}" + ("" if ok else " (/answer would fail)"),
            None if ok else "check the LLM API key / host",
        )
    except Exception as e:  # noqa: BLE001
        add("llm", "warn", f"{name}: {e}")


def _doctor_graph(add, cfg) -> None:
    """Graph reachability. The graph is optional/fail-soft — recall works without
    it — so a configured-but-unreachable graph is a `warn`, not a `down`: it is
    reported prominently but does not fail the exit code (mirrors /readyz, which
    deliberately doesn't gate readiness on the graph). Disabled (uri unset) is
    reported as such, not a failure."""
    if not cfg.graph.uri:
        add("graph", "disabled", "not configured (graph is optional)")
        return
    store = None
    try:
        from .graph.factory import make_graph_store

        store = make_graph_store(
            cfg.graph.uri,
            timeout=cfg.graph.health_timeout,
            user=cfg.graph.user,
            password=cfg.graph.password,
            database=cfg.graph.database,
        )
        ok, msg = store.health_check()
        if ok:
            add(
                "graph",
                "ok",
                f"reachable at {cfg.graph.uri}; nodes={store.count_nodes()} "
                f"edges={store.count_edges()}",
            )
        else:
            add(
                "graph",
                "warn",
                f"configured but unreachable at {cfg.graph.uri}: {msg} "
                "(optional — recall still works; graph recall is skipped)",
                "check the Memgraph/Neo4j URI, auth, and that the service is running",
            )
    except Exception as e:  # noqa: BLE001
        add(
            "graph",
            "warn",
            f"configured but unreachable at {cfg.graph.uri}: {e} "
            "(optional — recall still works; graph recall is skipped)",
            "check the Memgraph/Neo4j URI, auth, and that the service is running",
        )
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass


def _api_key_hint(cfg: Config, provider_name: str) -> str | None:
    name = provider_name.lower()
    key_env = getattr(cfg.embedding, "api_key_env", None)
    if key_env and name == "gemini" and not os.environ.get(key_env):
        return f"set {key_env} (required for the gemini provider)"
    if name == "openai" and _builtin_openai_registered():
        from .embeddings.openai import API_KEY_ENV

        if not os.environ.get(API_KEY_ENV, "").strip():
            return f"set {API_KEY_ENV} (required for the openai provider)"
    return None


def cmd_tenant_migrate(args: argparse.Namespace) -> int:
    """Stamp a tenant_id onto existing points (single-tenant → multi-tenant).

    Read-only until you drop ``--dry-run``: reports how many points would be
    stamped. By default only points that lack a tenant_id are touched, so it's
    safe to re-run — a payload-only merge (ids and vectors untouched). After
    migrating, run the first tenant-scoped re-ingest with ``--prune`` so its
    tenant-scoped ids replace the migrated points instead of duplicating them.
    """
    try:
        store = VectorStore(
            collection=args.collection,
            dimension=1,  # dimension is irrelevant for a payload-only migration
            host=args.qdrant,
        )
        exists = store.collection_exists()  # first network call — inside the guard
    except Exception as e:  # noqa: BLE001
        # A non-dry-run migration that dies in preflight is a failed ATTEMPT at
        # a mutation — the trail must show it (same rule as tenant-export's
        # early errors). A --dry-run pass stays unaudited (nothing attempted).
        if not args.dry_run:
            _audit("tenant.migrate", tenant=args.tenant, outcome="error", error=str(e))
        print(f"error: cannot reach Qdrant at {args.qdrant}: {e}", file=sys.stderr)
        return 1
    if not exists:
        if not args.dry_run:
            _audit(
                "tenant.migrate",
                tenant=args.tenant,
                outcome="error",
                reason="collection_absent",
            )
        print(f"error: collection '{args.collection}' does not exist", file=sys.stderr)
        return 1

    only_missing = not args.all
    from qdrant_client.models import Filter, IsEmptyCondition, PayloadField

    from mnemostack.vector.qdrant import TENANT_ID_KEY

    # Exact count (client.count), not the approximate CollectionInfo.points_count
    # that VectorStore.count() reads — the --all safety check below relies on
    # (total - missing) to detect pre-stamped points, so an under-report there
    # could let --all silently relabel an existing tenant.
    try:
        total = store.client.count(collection_name=args.collection).count
        missing = store.client.count(
            collection_name=args.collection,
            count_filter=Filter(must=[IsEmptyCondition(is_empty=PayloadField(key=TENANT_ID_KEY))]),
        ).count
    except Exception as e:  # noqa: BLE001
        if not args.dry_run:
            _audit("tenant.migrate", tenant=args.tenant, outcome="error", error=str(e))
        print(f"error: cannot reach Qdrant at {args.qdrant}: {e}", file=sys.stderr)
        return 1
    # Safety: --all relabels points that already carry a tenant_id (legacy user
    # metadata OR a real other-tenant owner), so require --yes to confirm — this
    # keeps an accidental --all from collapsing a multi-tenant collection into one
    # tenant, while still giving a cleanup path for a legacy collection where
    # tenant_id was an ordinary payload field. (Default only-missing is always safe.)
    if args.all and (total - missing) > 0 and not args.yes:
        print(
            f"error: {total - missing} point(s) already carry a tenant_id; --all would "
            f"relabel them all to '{args.tenant}'. Pass --yes to confirm (use this to "
            "migrate a legacy collection where tenant_id was an ordinary payload field); "
            "run without --all to stamp only unassigned points.",
            file=sys.stderr,
        )
        return 2

    # Preflight the GRAPH --all relabel gate BEFORE mutating Qdrant, so a graph
    # that already carries tenants can't force the command to stamp the vectors
    # and then abort — leaving the collection migrated but the graph untouched.
    if args.all and not args.dry_run and not args.yes:
        rc = _graph_relabel_preflight(args)
        if rc != 0:
            # rc 1 = graph unreachable (a failed attempt — audited); rc 2 = the
            # needs---yes refusal (a validation gate, nothing attempted — not).
            if rc == 1:
                _audit(
                    "tenant.migrate",
                    tenant=args.tenant,
                    outcome="error",
                    reason="graph_preflight_failed",
                )
            return rc

    pending = missing if only_missing else total
    scope = "without a tenant_id" if only_missing else "in the collection"
    if args.dry_run:
        print(f"dry-run: would stamp tenant_id='{args.tenant}' onto {pending} point(s) {scope}")
        return _graph_stamp_tenant(args, only_missing, dry_run=True)
    try:
        stamped = store.stamp_tenant(args.tenant, only_missing=only_missing)
    except Exception as e:  # noqa: BLE001
        _audit("tenant.migrate", tenant=args.tenant, outcome="error", error=str(e))
        print(f"error: cannot reach Qdrant at {args.qdrant}: {e}", file=sys.stderr)
        return 1
    print(f"stamped tenant_id='{args.tenant}' onto {stamped} point(s) {scope}")
    rc = _graph_stamp_tenant(args, only_missing, dry_run=False)
    # Vectors are stamped at this point; a failed graph stamp = partial migration.
    _audit(
        "tenant.migrate",
        tenant=args.tenant,
        outcome="success" if rc == 0 else "partial",
        stamped=stamped,
        all=bool(args.all),
    )
    return rc


def _graph_stamp_tenant(args: argparse.Namespace, only_missing: bool, *, dry_run: bool) -> int:
    """Stamp the tenant onto the graph too, when ``--memgraph-uri`` is given.

    The graph twin of the vector stamp above: adopts tenancy on an existing
    single-tenant graph so tenant-scoped graph recall (which filters on the
    node/edge ``tenant`` property) can see the migrated facts. Opt-in — a
    vector-only deployment passes no ``--memgraph-uri`` and this is a no-op.
    Returns an exit code (0 ok, 1 graph unreachable) so a graph failure surfaces.
    """
    memgraph_uri = getattr(args, "memgraph_uri", None) or None
    if not memgraph_uri:
        return 0
    from .graph.factory import make_graph_store

    try:
        gs = make_graph_store(
            memgraph_uri,
            timeout=getattr(args, "graph_timeout", 5.0),
            **_graph_auth(args),
        )
    except Exception as e:  # noqa: BLE001
        print(f"error: cannot reach graph at {memgraph_uri}: {e}", file=sys.stderr)
        return 1
    try:
        counts = gs.stamp_tenant(args.tenant, only_missing=only_missing, dry_run=dry_run)
    except Exception as e:  # noqa: BLE001
        print(f"error: graph tenant stamp failed: {e}", file=sys.stderr)
        return 1
    finally:
        gs.close()
    action = "would stamp" if dry_run else "stamped"
    print(
        f"graph: {action} tenant='{args.tenant}' onto {counts['nodes']} node(s) "
        f"and {counts['relationships']} relationship(s)"
    )
    return 0


def _graph_relabel_preflight(args: argparse.Namespace) -> int:
    """Gate a graph ``--all`` force-relabel behind ``--yes`` when the graph already
    carries tenants — run *before* any store is mutated (see ``cmd_tenant_migrate``).

    The vector ``--yes`` gate only inspects Qdrant, so a graph that already holds
    tenant values (a real multi-tenant graph) could otherwise be collapsed into one
    tenant. Counts both **nodes and relationships** carrying a tenant, since the
    relabel rewrites edges too. Returns 0 (ok / no graph), 1 (unreachable), or 2
    (refused — needs ``--yes``).
    """
    if getattr(args, "yes", False):
        return 0  # operator confirmed the relabel
    memgraph_uri = getattr(args, "memgraph_uri", None) or None
    if not memgraph_uri:
        return 0
    from .graph.factory import make_graph_store

    try:
        gs = make_graph_store(
            memgraph_uri,
            timeout=getattr(args, "graph_timeout", 5.0),
            **_graph_auth(args),
        )
    except Exception as e:  # noqa: BLE001
        print(f"error: cannot reach graph at {memgraph_uri}: {e}", file=sys.stderr)
        return 1
    try:
        total = gs.stamp_tenant(args.tenant, only_missing=False, dry_run=True)
        missing = gs.stamp_tenant(args.tenant, only_missing=True, dry_run=True)
    except Exception as e:  # noqa: BLE001
        print(f"error: graph tenant check failed: {e}", file=sys.stderr)
        return 1
    finally:
        gs.close()
    already = (total["nodes"] - missing["nodes"]) + (
        total["relationships"] - missing["relationships"]
    )
    if already > 0:
        print(
            f"error: {already} graph record(s) (nodes + edges) already carry a tenant; "
            f"--all would relabel every node/edge to '{args.tenant}'. Pass --yes to "
            "confirm, or run without --all to stamp only untenanted records.",
            file=sys.stderr,
        )
        return 2
    return 0


def _require_tenant_arg(args: argparse.Namespace) -> str | None:
    """The tenant id from ``--tenant``, VERBATIM, or None (error printed).

    An empty/whitespace value must fail closed — for export it would silently
    dump nothing, and for rm the stores' own guards would refuse anyway, but the
    operator deserves one clear message instead of five store errors.

    The value is deliberately NOT normalized (no strip): the onboarding paths
    (``keys add``, ``quota set``, stamped ``tenant_id``) store whatever was
    passed, so export/rm must match it byte-for-byte — a silently stripped
    ``" acme "`` would under-delete and then falsely report "fully removed".
    """
    tenant = str(getattr(args, "tenant", "") or "")
    if not tenant.strip():
        print("error: --tenant requires a non-empty tenant id", file=sys.stderr)
        return None
    return tenant


def cmd_tenant_export(args: argparse.Namespace) -> int:
    """Export a tenant's vector points (vectors + payloads) as JSONL.

    The vector points are the source of truth — the graph is derived (file links
    from re-indexing, fact triples from enrichment) and per-tenant learning state
    is behavioral, so a point dump is the honest portable backup. One JSON object
    per line: a ``meta`` header, then ``{"kind": "point", id, vector, payload}``
    rows. NOT included (documented): service keys (secrets — copy the key store
    explicitly if that's intended), quotas, learning state, graph records.
    """
    import json as _json

    tenant = _require_tenant_arg(args)
    if tenant is None:
        return 2
    try:
        store = VectorStore(collection=args.collection, dimension=1, host=args.qdrant)
        if not store.collection_exists():
            _audit("tenant.export", tenant=tenant, outcome="error", reason="collection_absent")
            print(f"error: collection '{args.collection}' does not exist", file=sys.stderr)
            return 1
    except Exception as e:  # noqa: BLE001
        _audit("tenant.export", tenant=tenant, outcome="error", error=str(e))
        print(f"error: cannot reach Qdrant at {args.qdrant}: {e}", file=sys.stderr)
        return 1

    # A file export is written ATOMICALLY (temp in the same dir + replace): a
    # backup command must never truncate an existing dump and leave a partial
    # file at the trusted path when Qdrant drops mid-scroll. The final name
    # (over)writes only after the export completed. mkstemp (unique, O_EXCL,
    # 0600) — a predictable ".tmp" name could truncate/unlink another user's
    # file or follow a planted symlink in a shared directory.
    import tempfile

    tmp_path: Path | None = None
    if args.output == "-":
        out = sys.stdout
    else:
        try:
            target = Path(args.output)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(target.parent) or ".", prefix=target.name + ".", suffix=".tmp"
            )
            tmp_path = Path(tmp_name)
            out = os.fdopen(fd, "w", encoding="utf-8")
        except OSError as e:
            _audit("tenant.export", tenant=tenant, outcome="error", error=str(e))
            print(f"error: cannot write {args.output}: {e}", file=sys.stderr)
            return 1
    count = 0
    try:
        meta = {
            "kind": "meta",
            "format": "mnemostack-tenant-export/1",
            "tenant": tenant,
            "collection": args.collection,
            "vectors": not args.no_vectors,
        }
        out.write(_json.dumps(meta, ensure_ascii=False) + "\n")
        for hit in store.scroll(with_vectors=not args.no_vectors, tenant=tenant):
            row: dict[str, Any] = {"kind": "point", "id": hit.id, "payload": hit.payload}
            if hit.vector is not None:
                row["vector"] = hit.vector
            out.write(_json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        if out is not sys.stdout:
            out.close()
            assert tmp_path is not None
            # mkstemp made the temp 0600; if we're replacing an existing dump,
            # keep ITS mode rather than silently narrowing a 0644 backup (the
            # export carries no plaintext secrets — keys aren't exported).
            try:
                prev_mode = os.stat(args.output).st_mode & 0o777
                os.chmod(tmp_path, prev_mode)
            except FileNotFoundError:
                pass  # new file: leave mkstemp's owner-only default
            except OSError:
                pass  # best-effort; a platform without chmod keeps 0600
            os.replace(tmp_path, args.output)  # success: land the dump atomically
            tmp_path = None
    except Exception as e:  # noqa: BLE001
        _audit("tenant.export", tenant=tenant, outcome="error", error=str(e), points=count)
        print(f"error: export failed after {count} point(s): {e}", file=sys.stderr)
        return 1
    finally:
        if out is not sys.stdout:
            try:
                out.close()
            except Exception:  # noqa: BLE001 — already closed on success
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink()  # failed run: drop the partial temp
            except OSError:
                pass
    # A whole-corpus read of one tenant's data — exactly what a trail must show.
    _audit(
        "tenant.export",
        tenant=tenant,
        points=count,
        output="stdout" if args.output == "-" else args.output,
    )
    print(
        f"exported {count} point(s) for tenant '{tenant}'"
        + ("" if args.output == "-" else f" to {args.output}"),
        file=sys.stderr if args.output == "-" else sys.stdout,
    )
    if count == 0:
        # An empty dump is valid (a provisioned-but-empty tenant) but is more
        # often a typo'd tenant id — don't let it pass as a trusted backup.
        print(
            f"warning: 0 points matched tenant '{tenant}' — check the tenant id "
            "before trusting this as a backup",
            file=sys.stderr,
        )
    return 0


def _abort_keys_alive(tenant: str, failed: list[str], gs: Any) -> int:
    """Abort the tenant-rm data sweep because a usable tenant key remains.

    Whether revocation was *refused* (last admin key) or *failed* (unwritable
    store), the outcome is the same: a write-capable key survives, and any store
    swept now could be re-written the moment it's cleaned. Nothing below the key
    step has been deleted at this point, so aborting keeps the offboarding
    atomic for the re-run.
    """
    print(
        "skipping vector/graph/quota/learning-state deletion while the tenant "
        "retains an active key — nothing was deleted; fix the key store (or issue "
        "another admin key) and re-run",
        file=sys.stderr,
    )
    if gs is not None:
        gs.close()
    _audit("tenant.rm", tenant=tenant, outcome="aborted", failed=failed)
    print(f"tenant '{tenant}' NOT removed — FAILED: {', '.join(failed)}", file=sys.stderr)
    return 1


def cmd_tenant_rm(args: argparse.Namespace) -> int:
    """Offboard a tenant: delete its data and config across every store.

    Touches five stores — vector points, graph nodes/edges (when
    ``--memgraph-uri`` is given), service keys, quota, and the per-tenant
    learning-state partitions. Counts everything first; ``--dry-run`` stops
    there, and the actual deletion is gated behind ``--yes`` (there is no
    interactive fallback — an irreversible cross-store wipe deserves an explicit
    flag). Best-effort per store: a failure in one is reported and the rest
    proceed, with a nonzero exit if anything failed — so a partial outage
    doesn't strand the whole offboarding, and the report says what remains.

    Concurrency contract — this is a BEST-EFFORT sweep, not a distributed
    transaction. It revokes the tenant's keys BEFORE deleting data, so once the
    sweep starts no further *authenticated* write can land; each data store is
    then swept from live state (never a stale preflight count), and a final
    key re-scan catches a key that raced in mid-sweep. What one CLI pass CANNOT
    do is lock out key issuance cluster-wide or stop out-of-band/unauthenticated
    writers — for a hard guarantee, quiesce writers (pause the servers / freeze
    issuance) first. The command reports what it swept and never claims more.
    """
    tenant = _require_tenant_arg(args)
    if tenant is None:
        return 2

    # ---- count phase (read-only; a store outage degrades to "unknown") ----
    # Stores that could not even be INSPECTED. They pre-seed the delete phase's
    # failure list: an unreachable store's cleanup can't happen, but it must not
    # strand the other stores (best-effort) — and must never read as success.
    unavailable: dict[str, str] = {}

    store = None
    points: int | None = None
    collection_absent = False
    try:
        store = VectorStore(collection=args.collection, dimension=1, host=args.qdrant)
        if store.collection_exists():
            points = store.count(tenant=tenant)
        else:
            points = 0
            collection_absent = True  # nothing to delete — not a failure
    except Exception as e:  # noqa: BLE001 — a Qdrant outage must not strand the rest
        unavailable["vector points"] = f"cannot reach Qdrant at {args.qdrant}: {e}"

    # --no-graph explicitly opts out of graph cleanup (a vector-only deployment);
    # it wins over the configured/default URI.
    if getattr(args, "no_graph", False):
        raw_graph = None
    else:
        raw_graph = getattr(args, "memgraph_uri", None)
    # An EXPLICIT but empty --memgraph-uri (e.g. `--memgraph-uri "$UNSET"`) signals
    # intent to clean the graph but would coerce to None and silently skip it,
    # then still report "fully removed". Reject it rather than treat it as omission.
    if raw_graph is not None and not str(raw_graph).strip():
        print(
            "error: --memgraph-uri was given an empty value; omit it to skip the "
            "graph, or pass the bolt URI to clean it",
            file=sys.stderr,
        )
        return 2
    memgraph_uri = raw_graph or None
    graph_counts = None
    gs = None
    if memgraph_uri:
        from .graph.factory import make_graph_store

        try:
            gs = make_graph_store(
                memgraph_uri, timeout=getattr(args, "graph_timeout", 5.0), **_graph_auth(args)
            )
            graph_counts = gs.delete_tenant(tenant, dry_run=True)
        except Exception as e:  # noqa: BLE001 — a graph outage must not strand the rest
            unavailable["graph"] = f"cannot reach graph at {memgraph_uri}: {e}"
            if gs is not None:
                gs.close()
                gs = None

    # Mirror the key-store factory's backend set: `file` is handled locally,
    # `openbao` is genuinely external (the store's own tooling revokes) — but a
    # TYPO ("flie") must be a cleanup failure, not a silent skip that lets the
    # tenant's local keys survive an offboarding reported as fully removed.
    _ks_backend = (os.environ.get("MNEMOSTACK_KEYSTORE") or "").strip().lower() or "file"
    external_keys = _ks_backend == "openbao"
    key_ids: list[str] = []
    if _ks_backend == "file":
        try:
            key_ids = [k["id"] for k in _keys_store(args).list_keys() if k["tenant"] == tenant]
        except Exception as e:  # noqa: BLE001 — unreadable keys = incomplete offboarding
            unavailable["service keys"] = f"key store unreadable: {e}"
    elif not external_keys:
        unavailable["service keys"] = (
            f"unknown MNEMOSTACK_KEYSTORE backend {_ks_backend!r} (valid: file, openbao)"
        )

    # Quota: get() fails OPEN (None for a corrupt store), which would silently
    # skip removal and still report success — probe with list_quotas(), which is
    # a management read and raises on a corrupt/unreadable store.
    quota_present = False
    try:
        quota_present = any(q["tenant"] == tenant for q in _quota_store(args).list_quotas())
    except Exception as e:  # noqa: BLE001
        unavailable["quota"] = f"quota store unreadable: {e}"

    from .recall.pipeline import FileStateStore, default_state_path
    from .recall.pipeline.state import tenant_state_key

    # Honor MNEMOSTACK_STATE_PATH like the servers do (the MCP server reads it),
    # or tenant-rm would inspect/clean a DIFFERENT state file than the live
    # server and report full removal while the tenant's partitions survive.
    state_path = (
        getattr(args, "state_path", None)
        or os.environ.get("MNEMOSTACK_STATE_PATH")
        or default_state_path()
    )
    state_keys = [tenant_state_key(base, tenant) for base in ("q_table", "ior_log")]
    state_store = None
    present_state: list[str] = []
    try:
        # Construction can itself fail (mkdir on a bad --state-path); and get()
        # fails OPEN on a corrupt file (recall must survive it), so parse the
        # file strictly here — offboarding must know it couldn't inspect.
        state_store = FileStateStore(state_path)
        import json as _json

        # FileStateStore expands ~; use the SAME expanded path for the strict
        # preflight read, or preview/dry-run inspects a different file than delete.
        spath = Path(state_path).expanduser()
        if spath.exists():
            _json.loads(spath.read_text())
            present_state = [k for k in state_keys if state_store.get(k) is not None]
    except Exception as e:  # noqa: BLE001
        unavailable["learning state"] = f"state store unusable: {e}"

    def _line(label: str, value: str, unavailable_as: str | None = None) -> None:
        if unavailable_as is not None and unavailable_as in unavailable:
            print(f"  {label} unknown — store unavailable")
        else:
            print(f"  {label} {value}")

    print(f"tenant '{tenant}':")
    _line(
        "vector points:   ",
        f"{points}" + (" (collection absent)" if collection_absent else ""),
        "vector points",
    )
    if "graph" in unavailable:
        print("  graph:            unknown — store unavailable")
    elif graph_counts is not None:
        print(f"  graph nodes:      {graph_counts['nodes']}")
        print(f"  graph edges:      {graph_counts['relationships']}")
        if graph_counts.get("detached"):
            print(
                f"  graph collateral: {graph_counts['detached']} unowned edge(s) "
                "attached to the tenant's nodes (removed with them)"
            )
    else:
        print("  graph:            (skipped — no --memgraph-uri)")
    if external_keys:
        confirmed = " — confirmed revoked" if args.external_keys_revoked else ""
        print(
            "  service keys:     managed externally (MNEMOSTACK_KEYSTORE); "
            f"revoke them in that store{confirmed or ' + pass --external-keys-revoked'}"
        )
    else:
        _line("service keys:    ", f"{len(key_ids)}", "service keys")
    _line("quota:           ", "set" if quota_present else "none", "quota")
    _line("learning state:  ", f"{len(present_state)} partition(s)", "learning state")
    for name, reason in unavailable.items():
        print(f"warning: {name}: {reason}", file=sys.stderr)

    if args.dry_run:
        if gs is not None:
            gs.close()
        print("dry-run: nothing deleted")
        if unavailable:
            print(
                "warning: counts are incomplete — "
                + ", ".join(unavailable)
                + " could not be inspected",
                file=sys.stderr,
            )
            return 1
        return 0
    if not args.yes:
        if gs is not None:
            gs.close()
        print(
            "error: deleting a tenant is irreversible and spans every store; "
            "re-run with --yes to confirm (use --dry-run to preview)",
            file=sys.stderr,
        )
        return 2

    # ---- delete phase (best-effort per store, loud report) ----
    # Unreachable stores are failures up front: their cleanup did NOT happen.
    failed: list[str] = list(unavailable)
    # Keys are handled FIRST: on a live authenticated deployment the tenant's
    # key could otherwise keep writing (feedback, graph facts) into stores this
    # command has already cleaned, and "fully removed" would be stale the moment
    # it printed. Auth re-verifies per request/tool-call, so cutting the key off
    # before the data stores are swept closes that window.
    if "service keys" in unavailable:
        # We couldn't even INSPECT the local keys (no read access, corrupt file,
        # unknown backend). The servers may still verify those keys, so a live
        # write/admin key could re-write swept data — abort like the other
        # active-key cases rather than sweep with keys of unknown state.
        print(
            f"error: tenant '{tenant}' service keys could not be inspected — "
            "cannot confirm they're revoked. Fix key-store access and re-run.",
            file=sys.stderr,
        )
        return _abort_keys_alive(tenant, failed, gs)
    if external_keys:
        # tenant-rm can't revoke a key it only verifies (it lives in the
        # external store). Refuse to sweep unless the operator confirms they
        # revoked it out-of-band — otherwise a live key re-writes the data back.
        if not args.external_keys_revoked:
            failed.append("service keys (external store — not confirmed revoked)")
            print(
                f"error: tenant '{tenant}' keys are in an external store "
                "(MNEMOSTACK_KEYSTORE) — tenant-rm can't revoke them. Revoke the "
                "tenant's key(s) there first (e.g. `bao kv delete ...`), then re-run "
                "with --external-keys-revoked to sweep the data stores.",
                file=sys.stderr,
            )
            return _abort_keys_alive(tenant, failed, gs)
        print("service keys: external store — treated as revoked (--external-keys-revoked)")
        print(
            "note: a running server may still accept a just-revoked external key "
            "until its verify cache expires (MNEMOSTACK_OPENBAO_CACHE_TTL) — ensure "
            "that elapsed (or restart the servers) before trusting this removal",
            file=sys.stderr,
        )
    if not external_keys and "service keys" not in unavailable:
        try:
            # Atomically revoke ALL of the tenant's keys under ONE store lock,
            # re-read at this moment — not a count-phase snapshot. This catches a
            # key issued for the tenant after the earlier count (the concurrent-
            # offboarding race) and any malformed record, so no usable key can
            # survive into the data sweep below.
            result = _keys_store(args).revoke_tenant(tenant, protect_last_admin=True)
            print(f"revoked {result['revoked']} service key(s)")
            if result["last_admin_kept"]:
                failed.append("service keys (last admin key)")
                print(
                    f"error: a key of tenant '{tenant}' is the LAST usable admin key — "
                    "refusing to revoke it (that would lock out key management). Issue "
                    "an admin key for a DIFFERENT tenant (`mnemostack keys add --tenant "
                    "<other> --scopes admin`) — one for this tenant would just be kept "
                    "again — then re-run.",
                    file=sys.stderr,
                )
                # The surviving key is write-capable (admin implies write), so it
                # could re-write into any store swept below the moment it's cleaned.
                return _abort_keys_alive(tenant, failed, gs)
        except Exception as e:  # noqa: BLE001
            # A failed revocation WRITE (unwritable dir, full disk) leaves the
            # tenant's keys just as alive as the last-admin case — same abort:
            # sweeping data now would hand the still-active key a clean store
            # to re-write into.
            failed.append("service keys")
            print(f"error: key revocation failed: {e}", file=sys.stderr)
            return _abort_keys_alive(tenant, failed, gs)
    if "vector points" not in unavailable:
        assert store is not None
        try:
            # If the collection was absent at preflight, RE-CHECK it now — a racer
            # may have created the tenant's first point (and the collection)
            # between the count phase and key revocation. Keys are now revoked, so
            # no further authenticated write can land; one idempotent tenant delete
            # closes the collection-creation race. `collection_exists()` runs only
            # in this already-absent branch, so the common path keeps its single
            # round-trip — and the whole block is guarded, so Qdrant dropping
            # between preflight and here is a reported failure, not a crash.
            if collection_absent and not store.collection_exists():
                print("vector points: collection absent — nothing to delete")
            else:
                deleted = store.delete_tenant(tenant)
                print(f"deleted {deleted} vector point(s)")
        except Exception as e:  # noqa: BLE001
            failed.append("vector points")
            print(f"error: vector delete failed: {e}", file=sys.stderr)
    if gs is not None:
        try:
            gc = gs.delete_tenant(tenant)
            extra = f" (+{gc['detached']} attached unowned edge(s))" if gc.get("detached") else ""
            print(f"deleted {gc['nodes']} graph node(s), {gc['relationships']} edge(s){extra}")
        except Exception as e:  # noqa: BLE001
            failed.append("graph")
            print(f"error: graph delete failed: {e}", file=sys.stderr)
        finally:
            gs.close()
    if "quota" not in unavailable:
        # Call remove() unconditionally (it's idempotent), NOT gated on the
        # count-phase quota_present snapshot: a quota created for the tenant after
        # the count (a concurrent admin/inspector session) would otherwise survive
        # under a "fully removed" report.
        try:
            print("removed quota" if _quota_store(args).remove(tenant) else "quota: none")
        except Exception as e:  # noqa: BLE001
            failed.append("quota")
            print(f"error: quota removal failed: {e}", file=sys.stderr)
    if state_store is not None and "learning state" not in unavailable:
        removed_state = 0
        try:
            for k in state_keys:
                if state_store.delete(k):
                    removed_state += 1
            print(f"removed {removed_state} learning-state partition(s)")
        except Exception as e:  # noqa: BLE001
            failed.append("learning state")
            print(f"error: learning-state cleanup failed: {e}", file=sys.stderr)

    # Final key re-scan: a key issued for the tenant DURING the sweep (a racer
    # concurrently onboarding it) is missed by the pre-sweep revocation and could
    # have re-written data into a store we just cleaned. Re-revoke; if any turned
    # up, report a partial removal rather than claim success — the operator must
    # stop issuing keys for an offboarding tenant (or pause the servers) for a
    # hard guarantee; one CLI pass can't lock out issuance cluster-wide.
    if not external_keys and "service keys" not in unavailable:
        try:
            late = _keys_store(args).revoke_tenant(tenant, protect_last_admin=True)
            if late["revoked"] or late["last_admin_kept"]:
                failed.append("service keys (issued during sweep)")
                print(
                    f"warning: key(s) for '{tenant}' appeared DURING the sweep "
                    f"({late['revoked']} revoked"
                    + (
                        ", 1 kept as the last usable admin and still active"
                        if late["last_admin_kept"]
                        else ""
                    )
                    + ") — data may have been re-created; re-run tenant-rm (and don't "
                    "issue keys for a tenant being removed).",
                    file=sys.stderr,
                )
        except Exception as e:  # noqa: BLE001 — best-effort second pass
            failed.append("service keys (post-sweep re-scan)")
            print(f"error: post-sweep key re-scan failed: {e}", file=sys.stderr)

    if failed:
        _audit("tenant.rm", tenant=tenant, outcome="partial", failed=failed)
        print(
            f"tenant '{tenant}' partially removed — FAILED: {', '.join(failed)}; "
            "re-run after fixing the store(s) above",
            file=sys.stderr,
        )
        return 1
    _audit("tenant.rm", tenant=tenant)
    print(
        f"tenant '{tenant}' swept from all reachable stores (best-effort). Keys "
        "were revoked before the sweep, so no further authenticated write can "
        "land; completeness still assumes no out-of-band writers — quiesce "
        "writers (pause servers / freeze issuance) first for a hard guarantee."
    )
    return 0


def _audit(
    action: str, *, tenant: str | None = None, outcome: str = "success", **details: Any
) -> None:
    """Best-effort audit of a control-plane operation (see ``mnemostack.audit``:
    never raises, and a no-op unless ``MNEMOSTACK_AUDIT_FILE`` is set).

    Convention across the CLI: **mutations** (and attempted mutations that fail
    against a store) are audited; pure input-validation rejections and
    ``--dry-run`` passes — where nothing was attempted — are not.
    """
    from mnemostack.audit import audit_log_from_env

    audit_log_from_env().record(action, tenant=tenant, outcome=outcome, details=details or None)


def _keys_store(args: argparse.Namespace):
    from mnemostack.auth import FileKeyStore

    backend = (os.environ.get("MNEMOSTACK_KEYSTORE") or "file").strip().lower()
    if backend != "file":
        # `mnemostack keys` manages the LOCAL FILE store only. With an external
        # backend selected the servers verify against that store instead, so a
        # key added here would silently not authenticate — warn, loudly.
        print(
            f"warning: MNEMOSTACK_KEYSTORE={backend} is set — servers verify keys "
            "against that external store, but this command manages only the local "
            "file store. Manage keys with the external store's own tooling.",
            file=sys.stderr,
        )
    return FileKeyStore(getattr(args, "keys_file", None) or None)


def _quota_store(args: argparse.Namespace):
    from mnemostack.quotas import FileQuotaStore

    return FileQuotaStore(getattr(args, "quotas_file", None) or None)


def _int_or_none(s: str) -> int | None:
    """argparse type: an int, or None for the literal 'none'/'unlimited' (clears)."""
    if s.strip().lower() in ("none", "unlimited"):
        return None
    return int(s)


def _float_or_none(s: str) -> float | None:
    """argparse type: a float, or None for the literal 'none'/'unlimited' (clears)."""
    if s.strip().lower() in ("none", "unlimited"):
        return None
    return float(s)


def _resolve_max_points(args: argparse.Namespace, tenant: str | None) -> int | None:
    """The tenant's storage limit from the quota store, or None (no limit).

    Unscoped ingest has no tenant and no quota. A corrupt/unreadable quota store
    fails open (get() returns None) rather than blocking ingest.
    """
    if tenant is None:
        return None
    quota = _quota_store(args).get(tenant)
    return quota.max_points if quota else None


def cmd_keys_add(args: argparse.Namespace) -> int:
    """Issue a service key for a tenant. Prints the key once (never stored)."""
    from mnemostack.auth import KeyStoreError

    try:
        key_id, key = _keys_store(args).issue(args.tenant, args.scopes, args.label or "")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyStoreError as e:
        _audit("keys.issue", tenant=args.tenant, outcome="error", error=str(e))
        print(f"error: {e}", file=sys.stderr)
        return 1
    scopes_list = sorted({s.strip() for s in args.scopes.split(",") if s.strip()})
    # key_id only — never the key or its hash (audit module contract). Scopes
    # go into the event as a LIST — the same shape the inspector's keys.issue
    # writes — so trail consumers see one schema regardless of surface.
    _audit(
        "keys.issue",
        tenant=args.tenant,
        key_id=key_id,
        scopes=scopes_list,
        label=args.label or "",
    )
    print(f"key id:  {key_id}")
    print(f"tenant:  {args.tenant}")
    print(f"scopes:  {','.join(scopes_list)}")
    print("\nkey (shown once — store it now, it is not recoverable):")
    print(f"  {key}")
    if "admin" in scopes_list:
        print(
            "warning: this admin key has access to all tenants: key and quota management, "
            "record browsing in the admin console, and per-tenant metrics. "
            "Do not give it to a tenant.",
            file=sys.stderr,
        )
    return 0


def cmd_keys_list(args: argparse.Namespace) -> int:
    from mnemostack.auth import KeyStoreError

    try:
        keys = _keys_store(args).list_keys()
    except KeyStoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps(keys, ensure_ascii=False, indent=2))
        return 0
    if not keys:
        print("(no keys)")
        return 0
    print(f"{'ID':<10} {'TENANT':<20} {'SCOPES':<20} {'CREATED':<22} LABEL")
    for k in keys:
        print(
            f"{k.get('id', ''):<10} {k.get('tenant', ''):<20} "
            f"{','.join(k.get('scopes', [])):<20} {k.get('created_at', ''):<22} {k.get('label', '')}"
        )
    return 0


def cmd_keys_revoke(args: argparse.Namespace) -> int:
    from mnemostack.auth import KeyStoreError

    ks = _keys_store(args)
    # Attribution lookup BEFORE deletion, so the revoke event can say whose
    # credential was removed without joining to an issue event that may have
    # rotated out of the retained trail. Best-effort: a lookup failure must
    # never block the revocation itself.
    tenant: str | None = None
    try:
        tenant = next((k.get("tenant") for k in ks.list_keys() if k.get("id") == args.id), None)
    except Exception:  # noqa: BLE001 — attribution only; revoke proceeds
        pass
    try:
        removed = ks.revoke(args.id)
    except KeyStoreError as e:
        _audit("keys.revoke", tenant=tenant, outcome="error", key_id=args.id, error=str(e))
        print(f"error: {e}", file=sys.stderr)
        return 1
    if removed:
        _audit("keys.revoke", tenant=tenant, key_id=args.id)
        print(f"revoked key {args.id}")
        return 0
    _audit("keys.revoke", tenant=tenant, outcome="error", key_id=args.id, reason="not_found")
    print(f"error: no key with id '{args.id}'", file=sys.stderr)
    return 1


def cmd_quota_set(args: argparse.Namespace) -> int:
    """Set a tenant's resource quota (storage size and/or request rate).

    Only the fields passed on the command line change; the rest are left as they
    were (so setting a rate limit doesn't wipe a size cap). Pass ``none`` to clear.
    """
    from mnemostack.quotas import _UNSET, QuotaStoreError

    try:
        quota = _quota_store(args).set(
            args.tenant,
            max_points=getattr(args, "max_points", _UNSET),
            max_rps=getattr(args, "max_rps", _UNSET),
            burst=getattr(args, "burst", _UNSET),
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except QuotaStoreError as e:
        _audit("quota.set", tenant=args.tenant, outcome="error", error=str(e))
        print(f"error: {e}", file=sys.stderr)
        return 1
    # The RESULTING quota (partial update), so the trail shows what now applies.
    _audit(
        "quota.set",
        tenant=args.tenant,
        max_points=quota.max_points,
        max_rps=quota.max_rps,
        burst=quota.effective_burst(),
    )
    mp = "unlimited" if quota.max_points is None else str(quota.max_points)
    rps = "unlimited" if quota.max_rps is None else f"{quota.max_rps:g}"
    burst = "-" if quota.effective_burst() is None else str(quota.effective_burst())
    print(f"quota for tenant '{args.tenant}': max_points={mp}, max_rps={rps}, burst={burst}")
    return 0


def cmd_quota_list(args: argparse.Namespace) -> int:
    from mnemostack.quotas import QuotaStoreError

    try:
        quotas = _quota_store(args).list_quotas()
    except QuotaStoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps(quotas, ensure_ascii=False, indent=2))
        return 0
    if not quotas:
        print("(no quotas)")
        return 0
    from mnemostack.quotas import TenantQuota

    print(f"{'TENANT':<24} {'MAX_POINTS':<12} {'MAX_RPS':<10} BURST")
    for q in quotas:
        mp = "unlimited" if q.get("max_points") is None else str(q["max_points"])
        rps = "unlimited" if q.get("max_rps") is None else f"{q['max_rps']:g}"
        # Show the burst that actually applies (explicit, else derived from the
        # rate), matching `quota set`'s output — '-' when there's no rate.
        eff = TenantQuota(max_rps=q.get("max_rps"), burst=q.get("burst")).effective_burst()
        burst = "-" if eff is None else str(eff)
        print(f"{q.get('tenant', ''):<24} {mp:<12} {rps:<10} {burst}")
    return 0


def cmd_quota_rm(args: argparse.Namespace) -> int:
    from mnemostack.quotas import QuotaStoreError

    try:
        removed = _quota_store(args).remove(args.tenant)
    except QuotaStoreError as e:
        _audit("quota.remove", tenant=args.tenant, outcome="error", error=str(e))
        print(f"error: {e}", file=sys.stderr)
        return 1
    if removed:
        _audit("quota.remove", tenant=args.tenant)
        print(f"removed quota for tenant '{args.tenant}'")
        return 0
    _audit("quota.remove", tenant=args.tenant, outcome="error", reason="not_found")
    print(f"error: no quota set for tenant '{args.tenant}'", file=sys.stderr)
    return 1


class CollectionMissingError(RuntimeError):
    """A maintenance command requires an existing collection."""


def _maintenance_store(collection: str, qdrant: str, **kwargs: Any) -> VectorStore:
    store = VectorStore(collection=collection, dimension=1, host=qdrant, **kwargs)
    if not store.collection_exists():
        raise CollectionMissingError(f"collection '{collection}' does not exist")
    return store


def ensure_text_indexes(collection: str, qdrant: str, fields: list[str]) -> None:
    store = _maintenance_store(collection, qdrant)
    for field in fields:
        store.ensure_text_index(field, scoring=True)


def ensure_payload_index(collection: str, qdrant: str, field: str, schema: str) -> str:
    return _maintenance_store(collection, qdrant).ensure_payload_index(field, schema)


def prepare_sparse_backfill(
    collection: str, qdrant: str, *, text_key: str | None = None,
) -> VectorStore:
    if text_key is None:
        text_key = _payload_schema()[0]
    store = _maintenance_store(collection, qdrant, sparse_text=True, text_key=text_key)
    # Only validate the sparse space. The dense dimension is a placeholder.
    store.ensure_sparse_space(require_backfilled=False)
    return store


def cmd_text_index(args: argparse.Namespace) -> int:
    """Create the full-text payload index the configured text-search mode needs.

    Idempotent and non-destructive (safe on a pre-existing/mounted
    collection). It enables native BM25 scoring on the configured text field.
    """
    gate_fields = _lexical_gate_fields()
    details = {"collection": args.collection, "fields": gate_fields, "schema": "text"}
    try:
        ensure_text_indexes(args.collection, args.qdrant, gate_fields)
    except CollectionMissingError as e:
        _audit("collection.text_index", outcome="error", reason="collection_absent", **details)
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        _audit("collection.text_index", outcome="error", error=type(e).__name__, **details)
        print(f"error: cannot create text index: {e}", file=sys.stderr)
        return 1
    _audit("collection.text_index", **details)
    listed = ", ".join(f"'{f}'" for f in gate_fields)
    print(
        f"full-text index with BM25 scoring ensured on payload field(s) {listed} of "
        f"'{args.collection}' — `recall.text_search: native_bm25` is ready"
    )
    return 0


def cmd_payload_index(args: argparse.Namespace) -> int:
    """Create (or list) payload indexes for the fields recall filters on.

    A real Qdrant server evaluates a `filters={...}` condition on an
    unindexed field by scanning candidate payloads — a full-collection
    penalty invisible locally, where the in-memory client matches without
    indexes (the same operational trap `text-index` documents).
    Idempotent and non-destructive: safe on a pre-existing/mounted
    collection.
    """
    # Usage validation FIRST, before any backend contact: a malformed
    # invocation must exit 2 whether or not Qdrant is reachable — an ops
    # script distinguishing flag errors from outages depends on it.
    if args.field is None and args.schema is not None:
        # Silently ignoring --schema in list mode would let a script that
        # MEANT to create an index report success with nothing created.
        print("error: --schema requires a field to index", file=sys.stderr)
        return 2
    if args.field is not None:
        if args.schema is None:
            print("error: --schema is required to create an index", file=sys.stderr)
            return 2
        if args.schema == "text":
            print(
                "error: full-text indexes have their own command — run "
                "`mnemostack text-index` (it enables native BM25 scoring)",
                file=sys.stderr,
            )
            return 2
    details = {"collection": args.collection, "field": args.field, "schema": args.schema}
    try:
        # Construction inside the boundary too: an invalid --qdrant URL
        # raises from the client constructor and must be a CLI error, not a
        # traceback.
        if args.field is None:
            store = _maintenance_store(args.collection, args.qdrant)
            indexes = store.payload_indexes()
            if indexes:
                for name in sorted(indexes):
                    print(f"{name}: {indexes[name]}")
            else:
                print(
                    "no payload indexes recorded (note: the local in-memory "
                    "backend never records them; on a real server, filtered "
                    "recall without an index scans payloads)"
                )
            return 0
        result = ensure_payload_index(args.collection, args.qdrant, args.field, args.schema)
    except CollectionMissingError as e:
        if args.field is not None:
            _audit("collection.payload_index", outcome="error", reason="collection_absent", **details)
        print(f"error: {e}", file=sys.stderr)
        return 1
    except PayloadIndexConflictError as e:
        # The deliberate refusal (usage error) — NOT a backend failure: any
        # other ValueError here can be a genuine server error (auth,
        # reachability) and must exit 1 like text-index's, or an ops script
        # would misroute an outage as "fix your flags".
        if args.field is not None:
            _audit(
                "collection.payload_index", outcome="error", error=type(e).__name__, **details
            )
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        if args.field is not None:
            _audit("collection.payload_index", outcome="error", error=type(e).__name__, **details)
        print(f"error: cannot create payload index: {e}", file=sys.stderr)
        return 1
    _audit("collection.payload_index", **details)
    print(
        f"payload index ensured on '{args.field}' ({result}) of "
        f"'{args.collection}' — filters on this field now use the index on a "
        "real server"
    )
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    """Verify a citation against its CURRENT source document.

    Exit codes: 0 = the citation is still supported by the source (intact /
    source_changed / moved), 1 = it is not (changed / missing), 2 = it cannot
    be verified (unresolvable / no such point).
    """
    from mnemostack.provenance import resolve_citation

    store = VectorStore(collection=args.collection, dimension=1, host=args.qdrant)
    try:
        if not store.collection_exists():
            print(f"error: collection '{args.collection}' does not exist", file=sys.stderr)
            return 2
        # The CLI is the operator surface: bare source paths (no corpus root
        # in the payload) may resolve against the local filesystem here —
        # service surfaces (HTTP/MCP) never do, and they additionally confine
        # roots to the MNEMOSTACK_RESOLVE_ROOTS allowlist.
        res = resolve_citation(
            store,
            args.chunk_id,
            root=args.root,
            tenant=args.tenant,
            allow_unrooted=True,
            text_key=_payload_schema()[0],
        )
    except Exception as e:  # noqa: BLE001
        print(f"error: cannot resolve: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"{res.verdict}: {res.detail}")
        print(
            f"  source:   {res.source}" + (f" -> {res.resolved_path}" if res.resolved_path else "")
        )
        print(
            f"  snapshot: {res.snapshot}"
            + (f" (captured {res.captured_at})" if res.captured_at else "")
        )
        if res.found_offset is not None and res.found_offset != res.stored_offset:
            print(f"  offset:   {res.stored_offset} -> {res.found_offset}")
    if res.supported:
        return 0
    return 2 if res.verdict == "unresolvable" else 1


def _lexical_gate_fields() -> list[str]:
    """The configured text payload field used by native BM25."""
    return [_payload_schema()[0]]


def cmd_sparse_backfill(args: argparse.Namespace) -> int:
    """Write sparse text encodings onto every existing point (idempotent).

    The migration path for enabling `recall.text_search: sparse` on an
    already-populated collection: nothing is re-embedded — only the named
    sparse vector is updated, batch by batch.
    """
    details = {"collection": args.collection}
    try:
        store = prepare_sparse_backfill(args.collection, args.qdrant)
    except CollectionMissingError as e:
        _audit("collection.sparse_backfill", outcome="error", reason="collection_absent", **details)
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        _audit(
            "collection.sparse_backfill",
            outcome="error",
            error=type(e).__name__,
            stage="preflight",
            **details,
        )
        print(f"error: {e}", file=sys.stderr)
        return 1
    written = 0

    def _count_batch(n: int) -> None:
        nonlocal written
        written += n

    try:
        updated = store.backfill_sparse_text(on_batch=_count_batch)
    except Exception as e:  # noqa: BLE001
        # The backfill writes batch by batch, so a failure can follow real
        # updates: record the points known to be written. The stage tells a
        # reader that the preflight, which can add the sparse space, had run.
        _audit(
            "collection.sparse_backfill",
            outcome="partial" if written else "error",
            error=type(e).__name__,
            stage="backfill",
            points=written,
            **details,
        )
        print(f"error: sparse backfill failed: {e}", file=sys.stderr)
        return 1
    _audit("collection.sparse_backfill", points=updated, **details)
    print(
        f"sparse text encodings written onto {updated} point(s) of "
        f"'{args.collection}' — `recall.text_search: sparse` is ready"
    )
    return 0


def cmd_rebuild_windows(args: argparse.Namespace) -> int:
    """Rebuild the window chunks of API-written memories (idempotent).

    The repair and backfill path of `ingest.remote_window_size`: for every
    selected source it deletes the window chunks that are no longer valid or
    have another size, and writes the missing ones. It reads only stored
    memories, so retracted or deleted text never comes back. Window chunks
    written by `mnemostack index` or `Ingestor` are not touched. A stored
    memory does not record which surface wrote it: the command covers every
    memory of the selected sources that has no `index_root`.
    """
    from .remote_windows import WindowSync, sync_source_windows

    size = args.window_size
    if size < 1:
        print("error: --window-size must be >= 1", file=sys.stderr)
        return 2
    # No implicit sweep: stored memories do not record which surface wrote
    # them, so the command would also build windows over the sources of an
    # SDK `Ingestor`. The operator names the scope.
    if bool(args.source) == bool(getattr(args, "all_sources", False)):
        print("error: pass exactly one of --source (repeatable) and --all-sources", file=sys.stderr)
        return 2
    tenant = getattr(args, "tenant", None) or None
    text_key = _payload_schema()[0]
    details: dict[str, Any] = {"collection": args.collection, "window_size": size}
    try:
        # A dry run and a removal-only run (size 1) embed nothing, so they
        # need no provider.
        provider = (
            None
            if args.dry_run or size == 1
            else get_provider(args.provider, **_provider_kwargs_from_args(args))
        )
        # The write-side store when windows are embedded: under
        # `recall.text_search: sparse` every written point must carry the
        # sparse encoding, like the points of the index commands.
        store = (
            _indexing_store(args, provider)
            if provider is not None
            else VectorStore(collection=args.collection, dimension=1, host=args.qdrant)
        )
        if not store.collection_exists():
            print(f"error: collection '{args.collection}' does not exist", file=sys.stderr)
            return 2
        tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
        no_source = 0
        if args.source:
            sources = list(dict.fromkeys(args.source))
        else:
            found: dict[str, None] = {}
            for hit in store.scroll(payload_keys=["source", "chunk_kind", "tenant_id"], **tkw):
                payload = hit.payload or {}
                if payload.get("tenant_id") != tenant:
                    continue
                source = payload.get("source")
                # Window chunks name their source too: a source whose
                # memories are all gone still has to be visited.
                if isinstance(source, str) and source:
                    found[source] = None
                elif payload.get("chunk_kind") != "sliding_window":
                    no_source += 1
            sources = list(found)
        total = WindowSync()
        for source in sources:
            total.add(
                sync_source_windows(
                    store, source, tenant=tenant, window_size=size, mode="rebuild",
                    embedding=provider, max_points=_resolve_max_points(args, tenant),
                    text_key=text_key, dry_run=args.dry_run,
                    secret_policy=getattr(args, "secret_policy", "off"),
                )
            )
    except Exception as e:  # noqa: BLE001
        if not args.dry_run:
            _audit(
                "collection.rebuild_windows", tenant=tenant, outcome="error",
                error=type(e).__name__, **details,
            )
        print(f"error: rebuild-windows failed: {e}", file=sys.stderr)
        return 1
    report = {
        "dry_run": bool(args.dry_run),
        "sources": len(sources),
        "created": total.created,
        "removed": total.removed,
        "kept": total.kept,
        "skipped_ambiguous_offsets": total.ambiguous_offsets,
        "skipped_restricted": total.restricted,
        "skipped_without_source": no_source,
        "skipped_sources_with_other_windows": total.foreign_sources,
        "blocked_by_secret_policy": total.policy_blocked,
        "complete": total.complete,
        "reason": total.reason,
    }
    if not args.dry_run:
        _audit(
            "collection.rebuild_windows", tenant=tenant,
            outcome="success" if total.complete else "partial",
            created=total.created, removed=total.removed, **details,
        )
    if args.json:
        print(json.dumps(report))
    else:
        verb = "would be" if args.dry_run else "were"
        print(
            f"{len(sources)} source(s): {total.created} window(s) {verb} written, "
            f"{total.removed} removed, {total.kept} kept; skipped: "
            f"{total.ambiguous_offsets} ambiguous offset(s), {total.restricted} "
            f"memories with a validity bound or an index_root, {no_source} "
            f"memories without a source, {total.foreign_sources} source(s) with "
            f"window chunks of `index` or `Ingestor`; {total.policy_blocked} "
            "window(s) blocked by the secret policy"
        )
        if not total.complete:
            print(f"incomplete: {total.reason}; run the command again", file=sys.stderr)
    return 0 if total.complete else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    """Diagnose a mnemostack deployment: config, dependencies, versions.

    Read-only — never creates or modifies a collection. Exit codes: 0 = healthy,
    1 = a core recall dependency is down, 2 = configuration is invalid.
    """
    import platform

    cfg = Config.load()
    checks: list[dict[str, Any]] = []

    def add(
        section: str, status: str, detail: str, hint: str | None = None,
        *, data: dict[str, Any] | None = None,
    ) -> None:
        check: dict[str, Any] = {"section": section, "status": status, "detail": detail, "hint": hint}
        if data is not None:
            check["data"] = data
        checks.append(check)

    add("mnemostack", "ok", f"version {__version__}")
    add("python", "ok", platform.python_version())

    # Config validation. Provider name comes from args (seeded from config, so
    # it reflects the deployed config file / env unless overridden on the CLI).
    # Compare case-insensitively — get_provider() lowercases names, so a
    # mixed-case config value (e.g. MNEMOSTACK_PROVIDER=OLLAMA) is valid.
    provider_name = args.provider
    provider_known = provider_name.lower() in list_providers()
    if provider_known:
        add("config.embedding_provider", "ok", provider_name)
    else:
        add(
            "config.embedding_provider",
            "misconfig",
            f"unknown provider '{provider_name}'",
            f"set embedding.provider to one of: {', '.join(sorted(list_providers()))}",
        )
    if cfg.recall.rerank_mode in RERANK_MODES:
        add("config.rerank_mode", "ok", cfg.recall.rerank_mode)
    else:
        add(
            "config.rerank_mode",
            "misconfig",
            f"invalid rerank_mode '{cfg.recall.rerank_mode}'",
            f"set recall.rerank_mode to one of: {', '.join(sorted(RERANK_MODES))}",
        )
    if cfg.recall.reranker_backend == "decisions":
        from .embeddings.openai import API_KEY_ENV

        try:
            read_decisions_api_key()
        except DecisionsConfigError as exc:
            add(
                "reranker",
                "misconfig",
                str(exc),
                f"set {API_KEY_ENV}",
            )
    # timestamp_format is the other stable config enum: a typo here passes
    # config load but makes TemporalRetriever construction raise at serve
    # time — doctor must flag it, not report a false green.
    from mnemostack.config import TEXT_SEARCH_MODES, resolve_text_search_mode
    from mnemostack.recall.retrievers import TemporalRetriever as _TR

    if cfg.recall.text_search in TEXT_SEARCH_MODES:
        add("config.text_search", "ok", cfg.recall.text_search)
        if cfg.recall.bm25_paths and resolve_text_search_mode(
            cfg.recall.text_search, cfg.recall.bm25_paths
        ) == "bm25":
            add(
                "recall.bm25_paths",
                "warn",
                "file-backed BM25 can return retracted text",
                "use native_bm25 (existing collections may first need mnemostack text-index)",
            )
    else:
        add(
            "config.text_search",
            "misconfig",
            f"invalid text_search '{cfg.recall.text_search}'",
            "set recall.text_search to one of: " + ", ".join(TEXT_SEARCH_MODES),
        )
    if cfg.recall.timestamp_format in _TR.TIMESTAMP_FORMATS:
        add("config.timestamp_format", "ok", cfg.recall.timestamp_format)
    else:
        add(
            "config.timestamp_format",
            "misconfig",
            f"invalid timestamp_format '{cfg.recall.timestamp_format}'",
            "set recall.timestamp_format to one of: " + ", ".join(_TR.TIMESTAMP_FORMATS),
        )

    # Embedding provider (a hard recall dependency).
    provider = None
    if provider_known:
        try:
            provider = get_provider(provider_name, **_provider_kwargs_from_args(args))
        except ValueError as e:
            add("embedding", "misconfig", str(e), _api_key_hint(cfg, provider_name))
        except Exception as e:  # noqa: BLE001
            add("embedding", "down", str(e))
        if provider is not None:
            try:
                ok, msg = provider.health_check()
                add(
                    "embedding",
                    "ok" if ok else "down",
                    f"{provider.name} (dim={provider.dimension}) — {msg}",
                    None if ok else "check the provider is reachable and the API key/host is valid",
                )
            except Exception as e:  # noqa: BLE001
                add("embedding", "down", f"{provider.name}: {e}")
            endpoint = getattr(provider, "endpoint", None)
            if endpoint is not None:
                host = getattr(provider, "host", "")
                add(
                    "embedding_transport",
                    "ok",
                    f"host {_redact_host(host)} — endpoint {endpoint}, "
                    f"timeout {getattr(provider, 'timeout', '?')}s"
                    + (
                        " (LEGACY fallback: upgrade Ollama for native batching)"
                        if endpoint == "api/embeddings"
                        else ""
                    ),
                )
            profile = getattr(provider, "profile", None)
            if profile is not None:
                # Transforms are reported by profile identity only — never
                # user text, transformed or otherwise. Doctor is the one
                # DIAGNOSTIC caller allowed to catch an unresolvable
                # fingerprint and report it instead of failing closed.
                try:
                    fp = document_space_fingerprint_via(provider)
                except EmbeddingSpaceError as e:
                    add(
                        "embedding_profile",
                        "down",
                        f"{profile.name} v{profile.version} — {e}",
                        "index/recall fail closed until the provider is fully reachable",
                    )
                else:
                    add(
                        "embedding_profile",
                        "ok",
                        f"{profile.name} v{profile.version} — doc_space {fp or 'n/a'}",
                    )

    # Qdrant (a hard recall dependency), read-only. A failed dimension
    # discovery was already reported in the embedding section — the size
    # comparison just has nothing to compare against.
    try:
        expected_dim = provider.dimension if provider is not None else None
    except ProviderProbeError:
        expected_dim = None
    _doctor_qdrant(
        add,
        args.qdrant,
        args.collection,
        cfg.vector.health_timeout,
        expected_dim,
        text_search=cfg.recall.text_search,
        timestamp_index=cfg.timestamp_index,
        auto_without_corpus=not cfg.recall.bm25_paths,
    )

    # LLM (optional — answer only) and graph (optional).
    _doctor_llm(
        add,
        cfg.llm.provider,
        cfg.llm.model,
        bool(getattr(args, "check_llm", False)),
        llm_host=cfg.llm.host,
        # args, not cfg: doctor inherits --ollama-host from the common parent
        # (default folds the config value in), and the embedding probe reads
        # the flag — the LLM probe must see the same endpoint or a flag-only
        # override reports a false LLM failure against the wrong host.
        embedding_ollama_host=getattr(args, "ollama_host", None),
        timeout=cfg.llm.timeout,
    )
    _doctor_graph(add, cfg)

    statuses = [c["status"] for c in checks]
    exit_code = 2 if "misconfig" in statuses else (1 if "down" in statuses else 0)

    if getattr(args, "json", False):
        summary = {s: statuses.count(s) for s in _DOCTOR_MARKERS}
        print(
            json.dumps(
                {
                    "version": __version__,
                    "checks": checks,
                    "summary": summary,
                    "exit_code": exit_code,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for c in checks:
            marker = _DOCTOR_MARKERS.get(c["status"], c["status"]).ljust(9)
            print(f"[{marker}] {c['section']}: {c['detail']}")
            if c["hint"]:
                print(f"{' ' * 12}↳ {c['hint']}")
        verdict = {
            0: "healthy",
            1: "degraded — a core dependency is down",
            2: "misconfigured — fix the config and re-run",
        }[exit_code]
        print(f"\ndoctor: {verdict}")

    return exit_code


def _load_enricher(spec: str):
    """Import a payload enricher from a 'package.module:function' spec."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        print("error: --enrich must look like 'package.module:function'", file=sys.stderr)
        raise SystemExit(2)
    try:
        func = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as e:
        print(f"error: cannot load --enrich {spec!r}: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    if not callable(func):
        print(f"error: --enrich {spec!r} is not callable", file=sys.stderr)
        raise SystemExit(2)
    return func


def _parse_filters(args: argparse.Namespace) -> dict | None:
    """Parse the --filters JSON argument; exits with code 2 on bad input."""
    raw = getattr(args, "filters", None)
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"error: --filters must be valid JSON: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    if not isinstance(parsed, dict):
        print("error: --filters must be a JSON object", file=sys.stderr)
        raise SystemExit(2)
    return parsed


def _effective_token_budget(args: argparse.Namespace) -> int | None:
    """Token budget from CLI flags; 0 or negative means "no budget"."""
    budget = getattr(args, "token_budget", None)
    return budget if budget is not None and budget > 0 else None


def _add_validity_recall_flags(parser: argparse.ArgumentParser) -> None:
    """Shared --include-invalidated / --as-of flags for search and answer."""
    parser.add_argument(
        "--include-invalidated",
        action="store_true",
        help="Include facts marked stale (default: invalidated facts are hidden)",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        metavar="ISO",
        help="Point-in-time recall: return facts valid at this world-time instant",
    )


def _configured_decisions_reranker(args: argparse.Namespace) -> RecallReranker | None:
    if not getattr(args, "raw", False) and getattr(args, "_reranker_backend", "llm") == "decisions":
        return build_decisions_reranker(
            getattr(args, "_decisions_model", DEFAULT_DECISIONS_MODEL),
            getattr(args, "_arm_depth", None),
        )
    return None


def _recall_for_cli(
    args: argparse.Namespace, recaller, query: str, limit: int, *,
    reranker: RecallReranker | None = None, trace=None,
):
    """Run the same recall flow as the HTTP and MCP servers.

    Applies the configurable pipeline and the fail-open reranker so the CLI
    ranks results identically to the serving surfaces. `--raw` skips both
    and returns plain fused recall (the historical CLI behavior); filters
    apply on both paths.
    """
    require_rerank = bool(getattr(args, "require_rerank", False))
    if require_rerank and getattr(args, "raw", False):
        print("error: --require-rerank cannot be combined with --raw", file=sys.stderr)
        raise SystemExit(2)
    filters = _parse_filters(args)
    token_budget = _effective_token_budget(args)
    include_invalidated = bool(getattr(args, "include_invalidated", False))
    as_of = getattr(args, "as_of", None)
    arm_depth = getattr(args, "_arm_depth", None)
    arm_limits = (
        {"vector_limit": arm_depth, "bm25_limit": arm_depth}
        if arm_depth is not None else {}
    )
    if getattr(args, "raw", False):
        return recaller.recall(
            query,
            limit=limit,
            filters=filters,
            token_budget=token_budget,
            include_invalidated=include_invalidated,
            as_of=as_of,
            **arm_limits,
            **({"trace": trace} if trace is not None else {}),
        )
    _text_key, _ts_key, _ts_fmt = _payload_schema()
    pipeline = build_full_pipeline(
        state_store=FileStateStore(os.environ.get("MNEMOSTACK_STATE_PATH") or default_state_path()),
        # `search` and `answer` run the same freshness stage `serve` does, so
        # a deployment that turned the access signal off must get that here
        # too — otherwise the off switch depends on which command you type.
        access_bonus_max=resolve_access_bonus_max(getattr(args, "access_bonus_max", None)),
        graph_uri=getattr(args, "memgraph_uri", None) or None,
        graph_timeout=getattr(args, "graph_timeout", 5.0),
        text_key=_text_key,
        timestamp_key=_ts_key,
        timestamp_format=_ts_fmt,
        **{f"graph_{k}": v for k, v in _graph_auth(args).items()},
    )
    if reranker is None:
        try:
            reranker = Reranker(
                llm=get_llm(
                    getattr(args, "llm", "gemini"),
                    **_llm_build_kwargs(args, getattr(args, "llm", "gemini")),
                ),
                max_items=20,
                rerank_mode=getattr(args, "rerank_mode", None) or "relevant_only",
            )
        except Exception:  # noqa: BLE001 — no LLM key: search still works, unranked by LLM
            if require_rerank:
                print("error: --require-rerank: reranker unavailable", file=sys.stderr)
                raise SystemExit(2) from None
            print("warning: reranker unavailable; continuing without LLM reranking", file=sys.stderr)
    if require_rerank and trace is None:
        trace = RecallTrace()
    results = recall_flow(
        recaller,
        query,
        limit,
        pipeline=pipeline,
        reranker=reranker,
        filters=filters,
        token_budget=token_budget,
        include_invalidated=include_invalidated,
        as_of=as_of,
        trace=trace,
        **arm_limits,
    )
    if require_rerank and trace is not None and (
        trace.post_rerank is None
        or any(tag.startswith("reranker:") for tag in trace.degraded)
    ):
        print("error: --require-rerank: reranking did not succeed", file=sys.stderr)
        raise SystemExit(2)
    return results


def cmd_invalidate(args: argparse.Namespace) -> int:
    """Mark memories stale by id (non-destructive; no re-embedding)."""
    from .ingest import coerce_point_ids

    ids = coerce_point_ids(args.ids)
    # Invalidation is a payload write — no embeddings needed, so skip provider
    # construction (which for some providers loads a model). The dimension is
    # unused by set_payload/retrieve.
    store = VectorStore(collection=args.collection, dimension=1, host=args.qdrant)
    if not store.collection_exists():
        print(
            f"error: collection '{args.collection}' does not exist.",
            file=sys.stderr,
        )
        return 2
    from .remote_windows import member_retraction

    # Retracted text must not stay readable through a window chunk built for
    # API-written memories (ingest.remote_window_size).
    with member_retraction(
        store, ids, tenant=None, active=getattr(args, "_remote_window_size", 1) > 1
    ):
        updated = store.invalidate(
            ids,
            invalidated_at=args.invalidated_at,
            valid_until=args.valid_until,
            index_root=args.index_root,
        )
    if args.json:
        print(json.dumps({"invalidated": updated, "requested": len(args.ids)}))
    else:
        print(f"invalidated {updated}/{len(args.ids)} point(s)")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    reranker = _configured_decisions_reranker(args)
    profile = _apply_tier(args)
    provider = get_provider(args.provider, **_provider_kwargs_from_args(args))
    store = VectorStore(
        collection=args.collection,
        dimension=provider.dimension,
        host=args.qdrant,
        **_quantization_store_kwargs(args),
    )
    if not store.collection_exists():
        print(
            f"error: collection '{args.collection}' does not exist. Run `mnemostack index` first.",
            file=sys.stderr,
        )
        return 2

    recaller = _build_recaller(args, provider, store)
    recall_kw = {"reranker": reranker} if reranker is not None else {}
    results = _recall_for_cli(args, recaller, args.query, args.limit, **recall_kw)

    if args.json:
        snippet_chars = profile["snippet_chars"] if profile else None
        max_sources = profile["max_sources"] if profile else None
        payload = []
        for r in results:
            entry: dict = {
                "id": r.id,
                "score": round(r.score, 4),
                "sources": r.sources[:max_sources] if max_sources else r.sources,
            }
            if snippet_chars is None:
                # backward-compatible: full text + payload
                entry["text"] = r.text
                entry["annotations"] = getattr(r, "annotations", {})
                entry["payload"] = {
                    key: value
                    for key, value in r.payload.items()
                    if key not in ("_vector_floor_candidates", "_attributed_filters")
                }
            elif snippet_chars > 0:
                entry["text"] = r.text[:snippet_chars]
            # tier 1 (snippet_chars == 0) emits no text at all
            payload.append(entry)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        if not results:
            print("(no results)")
            return 0
        if profile is not None and profile["snippet_chars"] == 0:
            # Tier 1: list view — sources + score only, one line per hit
            for i, r in enumerate(results, 1):
                sources = ",".join(r.sources[: profile["max_sources"]]) or "?"
                print(f"[{i}] {r.score:.3f} {sources}")
            return 0
        preview_chars = profile["snippet_chars"] if profile else 200
        max_sources = profile["max_sources"] if profile else None
        for i, r in enumerate(results, 1):
            text = r.text or ""
            preview = (text[:preview_chars] + "...") if len(text) > preview_chars else text
            srcs = r.sources[:max_sources] if max_sources else r.sources
            sources = ",".join(srcs) or "?"
            print(f"[{i}] score={r.score:.4f} ({sources})")
            if preview:
                print(f"    {preview}")
    return 0


def cmd_synthesize(args: argparse.Namespace) -> int:
    sources = list(args.source) if args.source else None
    source_filter = _normalize_source_filter(sources)
    from mnemostack.config import resolve_text_search_mode

    provider = None
    store = None
    _lexical_mode = resolve_text_search_mode(
        _text_search_mode(), list(getattr(args, "bm25_path", []) or [])
    )
    _lexical_selected = _source_enabled_for_cli("bm25", source_filter)
    # Qdrant lexical modes only need a reachable store — constructing an embedding
    # provider for them would demand API keys a payload-only operation never
    # uses. ALL Qdrant-backed modes get the same loud collection preflight
    # (a typo'd collection must exit 2, not degrade to an empty report).
    _needs_provider = (
        _source_enabled_for_cli("vector", source_filter)
        or _source_enabled_for_cli("temporal", source_filter)
    )
    # Only an explicitly configured Qdrant mode opens a store for a
    # lexical-only synthesis. Under auto the native arm rides on the store
    # the vector or temporal source already needs; alone it would make a
    # run that never touched Qdrant depend on it (tenant probe, network).
    _needs_store_only = _lexical_selected and _lexical_mode in ("native_bm25", "sparse")
    if _needs_provider:
        provider = get_provider(args.provider, **_provider_kwargs_from_args(args))
    if _needs_provider or _needs_store_only:
        store = VectorStore(
            collection=args.collection,
            dimension=provider.dimension if provider is not None else 1,
            host=args.qdrant,
            **_quantization_store_kwargs(args),
        )
        if not store.collection_exists():
            print(
                f"error: collection '{args.collection}' does not exist. "
                f"Run `mnemostack index` first.",
                file=sys.stderr,
            )
            return 2

    recaller = _build_recaller(args, provider, store, source_filter=source_filter)
    llm = None
    if args.llm_summarize:
        llm = get_llm(args.llm, **_llm_build_kwargs(args, args.llm))
    result = synthesize(
        args.entity,
        sources=sources,
        format=args.format,
        max_results=args.limit,
        llm_summarize=args.llm_summarize,
        recaller=recaller,
        llm=llm,
        arm_depth=getattr(args, "_arm_depth", None),
    )
    if args.format == "json":
        print(json.dumps(result.to_json(), ensure_ascii=False, indent=2))
    else:
        print(result.markdown(), end="")
    return 0


def cmd_answer(args: argparse.Namespace) -> int:
    reranker = _configured_decisions_reranker(args)
    profile = _apply_tier(args)
    provider = get_provider(args.provider, **_provider_kwargs_from_args(args))
    store = VectorStore(
        collection=args.collection,
        dimension=provider.dimension,
        host=args.qdrant,
        **_quantization_store_kwargs(args),
    )
    if not store.collection_exists():
        print(
            f"error: collection '{args.collection}' does not exist. Run `mnemostack index` first.",
            file=sys.stderr,
        )
        return 2

    llm = get_llm(args.llm, **_llm_build_kwargs(args, args.llm)) if reranker is not None else None
    recaller = _build_recaller(args, provider, store)
    from .recall.trace import RecallTrace

    trace_kw: dict[str, Any] = {}
    if getattr(recaller, "overall_deadline", None) is not None:
        trace_kw["trace"] = RecallTrace()
    rerank_kw = {"reranker": reranker} if reranker is not None else {}
    results = _recall_for_cli(args, recaller, args.query, args.limit, **rerank_kw, **trace_kw)
    if llm is None:
        llm = get_llm(args.llm, **_llm_build_kwargs(args, args.llm))

    answer_generator_kwargs = {
        "llm": llm,
        "confidence_threshold": args.min_confidence,
        "timestamp_key": _payload_schema()[1],
        "timestamp_format": _payload_schema()[2],
    }
    if getattr(args, "query_expansion", False):
        answer_generator_kwargs.update(
            {
                "recaller": recaller,
                "retry_with_expansion": True,
                "expansion_llm": llm,
                "arm_depth": getattr(args, "_arm_depth", None),
            }
        )
    gen = AnswerGenerator(**answer_generator_kwargs)
    # recall_filters, the token budget, and the validity view must all reach
    # the generator too, or its retry paths would run fresh sub-recalls that
    # ignore them (an --as-of retry would answer from current facts).
    answer = gen.generate(
        args.query,
        results,
        recall_filters=_parse_filters(args),
        token_budget=_effective_token_budget(args),
        include_invalidated=bool(getattr(args, "include_invalidated", False)),
        as_of=getattr(args, "as_of", None),
        **trace_kw,
    )

    # Tier caps how many sources we emit (answer text itself is model-sized).
    sources_out = answer.sources
    if profile is not None:
        sources_out = answer.sources[: profile["max_sources"]]

    # Prefer the generator's own estimate: its retry paths can swap in a
    # freshly recalled context pool that differs from the primary results.
    tokens_estimate = getattr(answer, "context_tokens_estimate", None)
    if tokens_estimate is None:
        tokens_estimate = sum_tokens(results)

    if args.json:
        print(
            json.dumps(
                {
                    "query": args.query,
                    "answer": answer.text,
                    "confidence": round(answer.confidence, 3),
                    "sources": sources_out,
                    "fallback_recommended": gen.should_fallback(answer),
                    "tokens_estimate": tokens_estimate,
                    "tokens_used": getattr(answer, "tokens_used", None),
                    "error": answer.error,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if answer.ok else 1

    if not answer.ok:
        print(f"error: {answer.error}", file=sys.stderr)
        return 1

    # Tier 1: answer + confidence only (no SOURCES list)
    if profile is not None and profile["snippet_chars"] == 0:
        print(f"ANSWER: {answer.text}")
        print(f"CONFIDENCE: {answer.confidence:.2f}")
    else:
        print(f"ANSWER: {answer.text}")
        print(f"CONFIDENCE: {answer.confidence:.2f}")
        if sources_out:
            print("SOURCES:")
            for s in sources_out:
                print(f"  - {s}")
    if gen.should_fallback(answer):
        print(
            f"\n⚠ Low confidence ({answer.confidence:.2f}) — consider reviewing raw memories:",
            file=sys.stderr,
        )
        print(
            f'  mnemostack search "{args.query}" --provider {args.provider}',
            file=sys.stderr,
        )
    return 0


def _stable_chunk_id(source: str, offset: int, text: str, *, tenant: str | None = None) -> str:
    """Deterministic UUID for an (source, offset, text) triple.

    Same inputs always produce the same id. That makes `mnemostack index` safe
    to re-run: unchanged chunks upsert onto themselves (no duplicates), and
    edited chunks produce a different id so old content can be cleaned up.

    Delegates to the library's :func:`~mnemostack.ingest.stable_chunk_id` so
    this command, the remote write surface and the markdown indexer all
    compute the SAME id for the same chunk — including the tenant scoping,
    without which an operator re-indexing a document a client had POSTed to
    /memories would create a second, unscoped copy instead of deduplicating
    onto the tenant's points (`tenant=None` reproduces the historical id).
    """
    from .ingest import stable_chunk_id

    return stable_chunk_id(source, offset, text, tenant=tenant)


def _normalize_source_filter(sources: list[str] | None) -> set[str] | None:
    if sources is None:
        return None
    aliases = {"graph": "memgraph"}
    return {aliases.get(source.lower(), source.lower()) for source in sources}


def _source_enabled_for_cli(name: str, source_filter: set[str] | None) -> bool:
    if source_filter is not None and "bm25" in source_filter:
        # "bm25" selects the configured LEXICAL ARM, whichever mode it is.
        source_filter = source_filter | {"sparse"}
    return source_filter is None or name in source_filter


def _graph_auth(args: argparse.Namespace) -> dict[str, Any]:
    """Graph auth (user/password/database) seeded onto the namespace by build_parser."""
    return {
        "user": getattr(args, "graph_user", "") or "",
        "password": getattr(args, "graph_password", "") or "",
        "database": getattr(args, "graph_database", None),
    }


@functools.lru_cache(maxsize=1)
def _payload_schema() -> tuple[str, str, str]:
    """(text_key, timestamp_key, timestamp_format) from config/env.

    The payload schema is a property of the DEPLOYMENT (one collection = one
    schema), not of an individual command, so the CLI reads it from the same
    config/env the servers use instead of per-command flags. Cached: one
    Config.load() per process (a CLI process runs one command).

    A config that fails to load falls back to the standard schema WITH a loud
    stderr warning — for several commands this is the only place the config
    file is parsed at all, so swallowing the error silently would make a
    configured `text_key` vanish with no clue why text came back empty.
    """
    try:
        rc = Config.load().recall
        return rc.text_key, rc.timestamp_key, rc.timestamp_format
    except Exception as e:  # noqa: BLE001 — fall back, but never silently
        print(
            f"warning: config failed to load ({e}); using the standard payload "
            "schema (text/timestamp/iso) — a configured text_key/timestamp_key "
            "is NOT in effect",
            file=sys.stderr,
        )
        return "text", "timestamp", "iso"


@functools.lru_cache(maxsize=1)
def _text_search_mode() -> str:
    """recall.text_search from config/env (same deployment-level resolution
    as _payload_schema; falls back to the historical default on a broken
    config, which _payload_schema already warned about loudly)."""
    try:
        return Config.load().recall.text_search
    except Exception:  # noqa: BLE001 — _payload_schema warned already
        return "auto"


def _indexing_store(args: argparse.Namespace, provider) -> VectorStore:
    """The write-side VectorStore for index commands. Under
    ``recall.text_search: sparse`` it maintains the sparse text space (the
    collection gains the space on ensure, every upsert carries the sparse
    encoding) — one config switch drives ingest AND recall."""
    text_key = _payload_schema()[0]
    sparse = _text_search_mode() == "sparse"
    return VectorStore(
        collection=args.collection,
        dimension=provider.dimension,
        host=args.qdrant,
        sparse_text=sparse,
        text_key=text_key,
        **_timestamp_index_kwargs(),
    )


def _timestamp_index_kwargs() -> dict:
    try:
        configured = Config.load().timestamp_index
    except Exception:  # noqa: BLE001
        return {}
    return {"timestamp_index": configured} if configured is not None else {}


def _quantization_store_kwargs(args: argparse.Namespace) -> dict:
    """VectorStore kwargs for the quantization search knobs, from the
    invisible parser defaults (vector.* in the config / env). getattr:
    programmatic callers build bare Namespaces without parser defaults."""
    return quantization_kwargs(
        getattr(args, "_quant_rescore", None), getattr(args, "_quant_oversampling", None),
        getattr(args, "_hnsw_ef", None),
    )


def _allow_cross_tenant(args: argparse.Namespace) -> bool:
    """The flag OR the documented env var — both spellings reach every
    surface that builds a recaller or a server (search/answer/synthesize/
    serve/mcp-serve), not just the env-driven entry points."""
    # Parsed locally: mnemostack.server needs the optional [server] extra,
    # and search/answer must not.
    env = os.environ.get("MNEMOSTACK_ALLOW_CROSS_TENANT", "").strip().lower()
    return bool(getattr(args, "allow_cross_tenant", False)) or env in {"1", "true", "yes", "on"}


def _build_recaller(
    args: argparse.Namespace,
    provider,
    store,
    source_filter: set[str] | None = None,
) -> Recaller:
    """Build the same retriever-mode Recaller used by the service surfaces."""
    from mnemostack.config import AUTO_NATIVE_BM25, resolve_text_search_mode
    from mnemostack.recall import (
        QdrantNativeBM25Retriever,
        QdrantSparseRetriever,
    )

    text_key, timestamp_key, timestamp_format = _payload_schema()
    schema_kw = {
        "text_key": text_key,
        "timestamp_key": timestamp_key,
        "timestamp_format": timestamp_format,
    }
    bm25_paths = list(getattr(args, "bm25_path", []) or [])
    mode = resolve_text_search_mode(_text_search_mode(), bm25_paths)
    retrievers: list[Retriever] = []
    if (
        provider is not None
        and store is not None
        and _source_enabled_for_cli("vector", source_filter)
    ):
        retrievers.append(
            VectorRetriever(
                embedding=provider,
                vector_store=store,
                text_key=text_key,
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
            )
        )
    if _source_enabled_for_cli("bm25", source_filter):
        if mode == "bm25":
            bm25_docs = build_bm25_docs(bm25_paths)
            if bm25_docs:
                retrievers.append(
                    BM25Retriever(
                        docs=bm25_docs,
                        timestamp_key=timestamp_key,
                        timestamp_format=timestamp_format,
                        tenant=normalize_tenant(getattr(args, "tenant", None)),
                    )
                )
        elif mode in ("native_bm25", AUTO_NATIVE_BM25) and store is not None:
            retrievers.append(
                QdrantNativeBM25Retriever(
                    vector_store=store, require_index=mode == AUTO_NATIVE_BM25, **schema_kw
                )
            )
        elif mode == "sparse":
            sparse_store = VectorStore(
                collection=args.collection,
                dimension=1,  # sparse queries never touch the dense space
                host=args.qdrant,
                sparse_text=True,
                text_key=text_key,
            )
            retrievers.append(
                QdrantSparseRetriever(
                    vector_store=sparse_store,
                    text_key=schema_kw["text_key"],
                    timestamp_key=schema_kw["timestamp_key"],
                    timestamp_format=schema_kw["timestamp_format"],
                )
            )
    memgraph_uri = getattr(args, "memgraph_uri", None)
    if _source_enabled_for_cli("memgraph", source_filter) and memgraph_uri:
        retrievers.append(
            MemgraphRetriever(
                uri=memgraph_uri,
                **_graph_auth(args),
                chunk_filter_probe=chunk_filter_probe_via(
                    store,
                    timestamp_key=schema_kw["timestamp_key"],
                    timestamp_format=schema_kw["timestamp_format"],
                ),
            )
        )
    if (
        provider is not None
        and store is not None
        and _source_enabled_for_cli("temporal", source_filter)
    ):
        retrievers.append(
            TemporalRetriever(
                embedding=provider,
                vector_store=store,
                text_key=text_key,
                timestamp_key=timestamp_key,
                timestamp_format=timestamp_format,
            )
        )
    query_expansion = bool(getattr(args, "query_expansion", False))
    expansion_llm = None
    if query_expansion:
        expansion_llm = get_llm(
            getattr(args, "llm", "gemini"),
            **_llm_build_kwargs(args, getattr(args, "llm", "gemini")),
        )
    return Recaller(
        embedding_provider=provider,
        vector_store=store,
        retrievers=[r for r in retrievers if r is not None],
        query_expansion=query_expansion,
        expansion_llm=expansion_llm,
        vector_floor=max(0, int(getattr(args, "vector_floor", 0))),
        overall_deadline=getattr(args, "_overall_deadline", None),
        text_key=text_key,
        timestamp_key=timestamp_key,
        timestamp_format=timestamp_format,
        # --tenant flag > MNEMOSTACK_TENANT / recall.tenant (folded into the
        # flag's default). getattr: programmatic callers construct bare
        # Namespaces without parser defaults.
        default_tenant=normalize_tenant(getattr(args, "tenant", None)),
        allow_cross_tenant=_allow_cross_tenant(args),
    )


def _utcnow_iso() -> str:
    """Now, as the ISO-8601 UTC string this stack writes into `indexed_at`.

    Timezone-aware on purpose: the freshness stage reads this field as
    strict ISO, and a naive stamp would be read as UTC anyway — so a naive
    local clock would shift every indexed point by the operator's offset.
    """
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def cmd_index(args: argparse.Namespace) -> int:
    if args.chunk_size <= 0:
        # Reject before any reads or writes: an empty chunk set must not turn
        # an invalid indexing request into a destructive --prune operation.
        print("error: --chunk-size must be greater than zero", file=sys.stderr)
        return 2
    policy = SecretPolicy(getattr(args, "secret_policy", "off"))
    # One instant for the whole run: chunks written together get the same
    # write time, rather than times that differ by the wall-clock cost of
    # embedding — precision this field does not have and does not need.
    _run_indexed_at = _utcnow_iso()

    tenant = getattr(args, "tenant", None)
    if tenant is not None and not str(tenant).strip():
        # An explicitly empty --tenant (e.g. `--tenant "$UNSET_VAR"`) fails
        # closed rather than silently running unscoped — otherwise
        # `--tenant "" --recreate` slips past the guard below and drops the
        # whole shared collection.
        print(
            "error: --tenant was given an empty value; omit --tenant for an "
            "unscoped index, or pass a non-empty tenant id",
            file=sys.stderr,
        )
        return 2
    if tenant is not None and args.recreate:
        # --recreate drops and rebuilds the WHOLE collection, which in a
        # shared multi-tenant collection deletes every other tenant's
        # points. Same refusal index-markdown has carried since #114.
        print(
            "error: --recreate drops the entire collection (all tenants); it "
            "can't be scoped to --tenant. Re-index the tenant with --prune, "
            "or recreate without --tenant.",
            file=sys.stderr,
        )
        return 2
    tkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
    target = Path(args.path)
    if not target.exists():
        print(f"error: path does not exist: {target}", file=sys.stderr)
        return 2

    provider = get_provider(args.provider, **_provider_kwargs_from_args(args))
    store = _indexing_store(args, provider)
    if args.recreate and not args.yes:
        if not sys.stdin.isatty():
            print(
                "error: --recreate drops the collection; pass --yes to confirm "
                "in non-interactive mode",
                file=sys.stderr,
            )
            return 2
        points = store.count() if store.collection_exists() else 0
        reply = input(f"Drop collection '{args.collection}' ({points} points) and recreate? [y/N] ")
        if reply.strip().lower() not in {"y", "yes"}:
            print("aborted")
            return 1
    index_code = bool(getattr(args, "code", False))
    if target.is_file():
        files = [target]
    else:
        files = sorted(target.rglob("*.md")) + sorted(target.rglob("*.txt"))
        if index_code:
            from .code import language_for

            # Vendored/generated trees would drown a real repo's own code —
            # skip the well-known ones. Applies to the code walk only; the
            # historical .md/.txt walk is unchanged. One extension-agnostic
            # walk with language_for (which lowercases) so `MAIN.CPP` /
            # `Component.TSX` are found even on case-sensitive filesystems,
            # where per-extension globs would silently miss them.
            skip_dirs = {
                ".git",
                "node_modules",
                "__pycache__",
                ".venv",
                "venv",
                "dist",
                "build",
                "target",
                ".tox",
                ".mypy_cache",
                ".ruff_cache",
                ".pytest_cache",
                "vendor",
            }
            # os.walk with in-place dirnames pruning: a huge node_modules is
            # never DESCENDED into (rglob would enumerate it fully and only
            # then filter — the dominant filesystem cost on real repos).
            code_files: list[Path] = []
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = [d for d in dirnames if d not in skip_dirs]
                for fn in filenames:
                    if language_for(fn) is not None:
                        code_files.append(Path(dirpath) / fn)
            files += sorted(code_files)
    if index_code and args.window_size > 1:
        # Outside the directory branch on purpose: a single-file
        # `index app.py --code --window-size N` ignores windowing just the
        # same and must say so.
        print(
            "note: --window-size applies to prose files only; code "
            "files are chunked at definition boundaries",
            file=sys.stderr,
        )
    if not files:
        kinds = ".md/.txt/code" if index_code else ".md/.txt"
        print(f"error: no {kinds} files found under {target}", file=sys.stderr)
        return 2

    if args.window_size < 1:
        print("error: --window-size must be >= 1", file=sys.stderr)
        return 2

    from .ingest import IngestItem, apply_enrichment
    from .provenance import source_snapshot

    enricher = _load_enricher(args.enrich) if args.enrich else None

    chunks: list[tuple[str, str, dict]] = []  # (id, text, payload) triples
    # Sources are stored relative to the indexed root, so different roots can
    # produce the same source name. Record the root in the payload (additive,
    # not part of the chunk id) so --prune can tell those documents apart.
    index_root = str((target if target.is_dir() else target.parent).resolve())
    # Every visited file counts as re-indexed even if it yields zero chunks
    # (emptied / whitespace-only) — its old chunks are exactly what --prune
    # must remove.
    visited_sources: set[str] = set()
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore")
        policy.check((text, str(f)))
        source = str(f.relative_to(target if target.is_dir() else target.parent))
        visited_sources.add(source)
        # Document snapshot for verifiable citations (`mnemostack resolve`):
        # chunk offsets here are exact character offsets into this text, so
        # non-windowed chunks verify by hash AND position.
        snapshot = source_snapshot(text)
        code_language = None
        if index_code:
            from .code import language_for

            code_language = language_for(f.name)
        if code_language is not None:
            # Syntax-aware chunking for code files: offsets still exactly
            # partition the file, so ids/prune/refresh/resolve are the same
            # machinery — only WHERE we cut (and the extra metadata) differs.
            from .code import chunk_code

            for cc in chunk_code(text, code_language, max_chars=args.chunk_size):
                cid = _stable_chunk_id(source, cc.offset, cc.text, tenant=tenant)
                payload: dict[str, Any] = {
                    "text": cc.text,
                    "source": source,
                    "offset": cc.offset,
                    "index_root": index_root,
                }
                if enricher is not None:
                    apply_enrichment(
                        enricher,
                        IngestItem(
                            text=cc.text,
                            source=source,
                            offset=cc.offset,
                            metadata={"language": cc.language, "chunk_kind": "code"},
                        ),
                        payload,
                    )
                # Code metadata is AUTHORITATIVE like the snapshot below —
                # applied after enrichment so an enricher key collision can't
                # clobber the language, the identifier-token field, or
                # fabricate a symbol on a chunk the chunker left unnamed.
                payload["language"] = cc.language
                payload["chunk_kind"] = "code"
                # Identifier subtokens retained as searchable payload metadata.
                payload["code_tokens"] = " ".join(cc.tokens)
                if cc.symbol is not None:
                    payload["symbol"] = cc.symbol
                else:
                    payload.pop("symbol", None)
                # Ownership record (mirrors _enrich_keys/_md_keys): names
                # exactly what the code path wrote, so a later refresh
                # WITHOUT --code deletes the stale code metadata instead of
                # leaving stale code metadata on the point.
                from .code import CODE_OWNED_KEYS

                payload["_code_keys"] = sorted(k for k in CODE_OWNED_KEYS if k in payload)
                payload.update(snapshot)
                payload["_id_scheme"] = "stable_chunk_id"
                chunks.append((cid, cc.text, payload))
            continue  # windowing below is a prose feature, not a code one
        file_chunks: list[tuple[int, str]] = []
        for i in range(0, len(text), args.chunk_size):
            chunk = text[i : i + args.chunk_size]
            if not chunk.strip():
                continue
            file_chunks.append((i, chunk))
            cid = _stable_chunk_id(source, i, chunk, tenant=tenant)
            payload = {
                "text": chunk,
                "source": source,
                "offset": i,
                "index_root": index_root,
            }
            if enricher is not None:
                apply_enrichment(enricher, IngestItem(text=chunk, source=source, offset=i), payload)
            # The snapshot and id-scheme marker are AUTHORITATIVE — applied
            # after enrichment so an enricher key collision cannot fabricate
            # a capture time, force a false snapshot mismatch, or unmark the
            # id commitment.
            payload.update(snapshot)
            payload["_id_scheme"] = "stable_chunk_id"
            chunks.append((cid, chunk, payload))
        if args.window_size > 1:
            for start in range(0, len(file_chunks) - args.window_size + 1):
                window = file_chunks[start : start + args.window_size]
                middle_offset, _middle_text = window[args.window_size // 2]
                chunk = "\n".join(piece for _offset, piece in window)
                cid = _stable_chunk_id(source, middle_offset, chunk, tenant=tenant)
                payload = {
                    "text": chunk,
                    "source": source,
                    "offset": middle_offset,
                    "index_root": index_root,
                    "chunk_window": args.window_size,
                    "chunk_kind": "sliding_window",
                    "chunk_start_offset": window[0][0],
                    "chunk_end_offset": window[-1][0],
                }
                if enricher is not None:
                    # Window metadata travels on the item so enrichers shared
                    # with Ingestor(enrich=...) can branch on chunk_kind /
                    # window offsets for CLI window chunks too.
                    apply_enrichment(
                        enricher,
                        IngestItem(
                            text=chunk,
                            source=source,
                            offset=middle_offset,
                            metadata={
                                "chunk_window": args.window_size,
                                "chunk_kind": "sliding_window",
                                "chunk_start_offset": window[0][0],
                                "chunk_end_offset": window[-1][0],
                            },
                        ),
                        payload,
                    )
                chunks.append((cid, chunk, payload))

    # Write time, stamped ONCE over the collected chunks rather than inside
    # each branch that builds a payload. There are three of those — prose,
    # `--code`, and sliding windows — and stamping per branch had already
    # missed two of them; a fourth branch added later would miss it again.
    # This is the point every chunk reaches whatever built it — the same
    # reasoning the tenant stamp below already applies, and for the same
    # kind of consequence.
    #
    # After enrichment for the same reason the markers above are: an
    # enricher key collision must not be able to fabricate a write time.
    for *_, chunk_payload in chunks:
        policy.check(chunk_payload)
        chunk_payload["indexed_at"] = _run_indexed_at

    store.ensure_collection(recreate=args.recreate)
    guard_rc, guard_fp = _guard_document_space(store, provider)
    if guard_rc is not None:
        return guard_rc

    # Probe only this run's chunk ids. Refresh comparisons need the new
    # payload keys plus the stored ownership and lifecycle records.
    existing_ids: set[str] = set()
    existing_payloads: dict[str, dict] = {}
    prune_snapshot: list[tuple[str | int, dict]] | None = (
        [] if args.refresh_payloads else None
    )
    scope_has_points = False
    if not args.recreate and store.collection_exists():
        refresh_keys = {
            "index_root", EMBEDDING_SPACE_KEY, "_enrich_keys", "_code_keys",
            "source_content_hash", "source_captured_at", "indexed_at",
        }
        if args.refresh_payloads:
            refresh_keys.update(key for _, _, payload in chunks for key in payload)
        lookup = getattr(
            store,
            "retrieve_payload_fields" if args.refresh_payloads else "retrieve_existing_ids",
            None,
        )
        if not callable(lookup):
            if args.refresh_payloads:
                for hit in store.scroll(**tkw):
                    pid = str(hit.id)
                    existing_ids.add(pid)
                    existing_payloads[pid] = hit.payload or {}
                prune_snapshot = list(existing_payloads.items())
            else:
                existing_ids = {str(pid) for pid in store.iter_ids(**tkw)}
        else:
            chunk_ids = list(dict.fromkeys(cid for cid, _, _ in chunks))
            for start in range(0, len(chunk_ids), ID_BATCH_SIZE):
                batch_ids = chunk_ids[start : start + ID_BATCH_SIZE]
                if args.refresh_payloads:
                    found = store.retrieve_payload_fields(batch_ids, sorted(refresh_keys), **tkw)
                    existing_payloads.update(found)
                    existing_ids.update(found)
                else:
                    existing_ids.update(store.retrieve_existing_ids(list(batch_ids), **tkw))

        if args.refresh_payloads and args.prune and callable(lookup):
            from .ingest import _scroll_keywords

            snapshot_kwargs = dict(tkw)
            supported = _scroll_keywords(store.scroll)
            if supported is None or "payload_keys" in supported:
                snapshot_kwargs["payload_keys"] = ["source", "index_root"]
            prune_snapshot = [
                (hit.id, hit.payload or {}) for hit in store.scroll(**snapshot_kwargs)
            ]

        if args.refresh_payloads:
            scope_has_points = bool(existing_ids) or bool(prune_snapshot)
            if not scope_has_points and callable(lookup):
                scope_has_points = next(store.iter_ids(batch_size=1, **tkw), None) is not None

    to_embed = [c for c in chunks if c[0] not in existing_ids]
    skipped = len(chunks) - len(to_embed)

    if tenant is not None and to_embed:
        # The same storage cap the markdown indexer and the remote write
        # surface enforce: without it this path was the one way to blow past
        # `mnemostack quota set` arbitrarily. `to_embed` is exactly the growth
        # — a chunk whose id already exists re-upserts onto itself.
        #
        # Checked BEFORE embedding, so a rejected run costs no provider calls
        # and writes nothing. That earliness is also why the check is GROSS,
        # not net: unlike the markdown sync (which buffers the whole batch and
        # checks after embedding), this path streams batch-by-batch to keep a
        # large corpus at constant memory, and `--prune` only runs after the
        # upserts — so the collection really does hold current+inserted points
        # before anything is removed. A `--prune` re-index of an edited corpus
        # by a tenant at its cap is therefore refused even when it is
        # net-neutral; raise the cap for the run, or prune first.
        from .quotas import QuotaExceededError, enforce_points_quota

        max_points = _resolve_max_points(args, tenant)
        if max_points is not None:
            try:
                enforce_points_quota(tenant, store.count(tenant=tenant), len(to_embed), max_points)
            except QuotaExceededError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2

    print(
        f"Indexing {len(chunks)} chunks from {len(files)} file(s)"
        f" — {len(to_embed)} new, {skipped} already indexed (skipped)."
    )

    inserted = 0
    failed = 0
    failed_sources: set[str] = set()
    # The guard's OWN resolution: stamping anything else would open a
    # guard-approved-A / stamped-B window. Fallback resolution only for an
    # unguardable pair (no verdict exists to race against).
    doc_fp = guard_fp if guard_fp is not None else document_space_fingerprint_via(provider)

    def _fingerprint_still(current_of: str | None) -> bool:
        """Re-resolve the fingerprint and compare — a mutable tag repointed
        DURING a long run would otherwise stamp old-digest labels onto
        new-weights vectors, mixing the collection under one apparently
        valid fingerprint."""
        if current_of is None:
            return True
        try:
            return document_space_fingerprint_via(provider) == current_of
        except EmbeddingSpaceError:
            return False

    # Bounded batches with a SANDWICH check: the fingerprint is verified
    # unchanged both before a group is embedded and again before the group
    # is committed — per-point writes between two checks would let a tag
    # repointed right after a check mix up to a whole window of points into
    # the collection before detection.
    batch_size = getattr(args, "embedding_batch_size", None) or 64

    def _abort_mid_run() -> int:
        print(
            "EMBEDDING SPACE CHANGED mid-run (the model tag was repointed "
            "or became unresolvable) — aborting. Points written so far are "
            "consistent; rerunning will be refused until you --recreate or "
            "use a new --collection.",
            file=sys.stderr,
        )
        return 1

    for start in range(0, len(to_embed), batch_size):
        group = to_embed[start : start + batch_size]
        if doc_fp is not None and start and not _fingerprint_still(doc_fp):
            return _abort_mid_run()
        # One provider batch call per group (native /api/embed & co.), with
        # the shared degradation ladder isolating per-item failures.
        vectors = embed_documents_resilient(provider, [text for _, text, _ in group])
        embedded: list[tuple[str | int, list[float], dict[str, Any]]] = []
        for (cid, _text, payload), vec in zip(group, vectors, strict=False):
            if not vec:
                failed += 1
                failed_sources.add(payload["source"])
                continue
            embedded.append((cid, vec, payload))
        if doc_fp is not None and embedded and not _fingerprint_still(doc_fp):
            # Nothing from this group has been written yet — clean abort.
            return _abort_mid_run()
        if doc_fp is not None:
            for _cid, _vec, payload in embedded:
                payload[EMBEDDING_SPACE_KEY] = doc_fp
        if tenant is not None:
            # Stamped HERE, once, rather than in each chunking branch: a
            # tenant-scoped id without the payload stamp would be invisible
            # to tenant-filtered recall and to the tenant lifecycle tools.
            from .vector.qdrant import TENANT_ID_KEY

            for _cid, _vec, payload in embedded:
                payload[TENANT_ID_KEY] = tenant
        if embedded:
            # One store round-trip per group where the store supports it —
            # otherwise HTTP overhead just moves from the embedding endpoint
            # to one Qdrant request per point.
            try:
                store.upsert_batch(embedded, **tkw)
            except AttributeError:
                for bcid, bvec, bpayload in embedded:
                    store.upsert(bcid, bvec, bpayload, **tkw)
            inserted += len(embedded)

    if inserted:
        # POST-COMMIT revalidation (no atomic empty-collection claim
        # exists): a concurrent writer bootstrapping this collection under
        # another space is caught by re-sampling after our writes.
        post_rc, _post_fp = _guard_document_space(store, provider)
        if post_rc is not None:
            return post_rc

    refreshed = 0
    compared = 0
    unchanged = 0
    foreign_skipped = 0
    foreign_space_skipped = 0
    if args.refresh_payloads and scope_has_points and not _fingerprint_still(doc_fp):
        # A refresh stamps doc_fp onto points WITHOUT re-embedding — if the
        # tag repointed since the run started, that label no longer names
        # the space those vectors are in.
        print(
            "EMBEDDING SPACE CHANGED mid-run — skipping --refresh-payloads "
            "(stamping the old fingerprint now would mislabel points).",
            file=sys.stderr,
        )
        return 1
    if args.refresh_payloads and existing_ids:
        # Payload-only rewrite of chunks that were skipped as already
        # indexed: applies new payload fields (enrichment output,
        # index_root) to existing points without paying for re-embedding.
        # Only points owned by this root — or unattributed legacy points
        # (no index_root yet; adopting them IS the migration path) — are
        # touched; a point recorded under another root is left alone.
        # Batched through the store hook, one round-trip per bounded group.
        pending_patches: list[PayloadPatch] = []
        for cid, _text, payload in chunks:
            if cid not in existing_ids:
                continue
            old_payload = existing_payloads.get(cid, {})
            owner = old_payload.get("index_root")
            if owner is not None and owner != index_root:
                foreign_skipped += 1
                continue
            # set_payload merges, so enrichment keys the new run no longer
            # produces would survive and keep feeding filters/context_fields
            # stale facts. The _enrich_keys ownership record names exactly
            # what the previous enrichment wrote — delete what it owned and
            # the new payload doesn't claim, leaving foreign fields alone.
            old_fp = old_payload.get(EMBEDDING_SPACE_KEY)
            if doc_fp is not None and old_fp is not None and old_fp != doc_fp:
                # The guard samples a bounded scroll prefix, so a conflicting
                # stamp can exist beyond it — never overwrite ("launder") it
                # into the current space; leave the point untouched and loud.
                foreign_space_skipped += 1
                continue
            # Adoption path for pre-fingerprint points: a refresh doesn't
            # re-embed, and the space guard has already rejected a sampled
            # mismatch, so stamping here records the space these vectors
            # were verified (or operator-asserted) to belong to.
            if doc_fp is not None:
                payload[EMBEDDING_SPACE_KEY] = doc_fp
            # Same parity rule as the markdown sync: an unchanged content
            # snapshot keeps its stored capture time, or every warm refresh
            # would rewrite every point for the timestamp alone.
            payload = carry_snapshot_capture_time(old_payload, payload)
            # Same rule, same reason, for the write stamp: a payload refresh
            # is not a rewrite of WHEN THE POINT WAS WRITTEN. Restamping it
            # would make every warm refresh a full payload write (which the
            # zero-write test pins), and — worse — reset the age of the
            # entire corpus to today, undoing the very ageing this field
            # was added to provide.
            payload = carry_write_time(old_payload, payload)
            old_enrich = old_payload.get("_enrich_keys") or []
            stale_keys = [k for k in old_enrich if k not in payload]
            if old_enrich and "_enrich_keys" not in payload:
                stale_keys.append("_enrich_keys")
            # Same ownership rule for code metadata: a refresh whose current
            # chunk is prose (--code dropped, or the file left the code set)
            # must delete the keys the code path owned last run. The stored
            # record is validated against the CLOSED owned set — a malformed
            # or planted value (legacy tamper; the key predates its
            # reservation from enrichers) must neither crash the refresh nor
            # mark any UNRELATED payload field for deletion.
            from .code import CODE_OWNED_KEYS

            old_code_raw = old_payload.get("_code_keys")
            old_code = (
                [k for k in old_code_raw if isinstance(k, str) and k in CODE_OWNED_KEYS]
                if isinstance(old_code_raw, list)
                else []
            )
            stale_keys += [k for k in old_code if k not in payload]
            if old_code_raw is not None and "_code_keys" not in payload:
                stale_keys.append("_code_keys")  # incl. clearing a malformed record
            compared += 1
            # Write-or-skip (same contract as the markdown sync): an
            # unchanged point costs zero backend requests; a changed one is
            # rewritten whole for last-writer coherence.
            patch = diff_payload(old_payload, payload, point_id=cid, stale_keys=stale_keys)
            if patch is None:
                unchanged += 1
                continue
            # `refreshed` counts patches the store ACCEPTED (its applied
            # count) — not per-pending intentions; see the markdown sync's
            # matching accounting for the exact contract.
            pending_patches.append(patch)
            if len(pending_patches) >= PAYLOAD_PATCH_BATCH:
                refreshed += apply_patches_via(store, pending_patches, **tkw)
                pending_patches = []
        refreshed += apply_patches_via(store, pending_patches, **tkw)
        if foreign_skipped:
            print(
                f"warning: {foreign_skipped} chunk(s) skipped by --refresh-payloads: "
                "owned by another index root",
                file=sys.stderr,
            )
        if foreign_space_skipped:
            print(
                f"warning: {foreign_space_skipped} chunk(s) skipped by "
                "--refresh-payloads: stamped with a DIFFERENT embedding space — "
                "the collection mixes spaces; reindex it cleanly",
                file=sys.stderr,
            )

    pruned = 0
    if args.prune and not args.recreate:
        from .ingest import prune_stale_chunks_from_snapshot

        fresh_by_source: dict[str, set[str]] = {source: set() for source in visited_sources}
        for cid, _text, payload in chunks:
            fresh_by_source[payload["source"]].add(cid)
        # A source with a failed embedding has a fresh chunk that never landed.
        # Pruning it would delete the previous chunk without a replacement, so
        # leave such sources untouched this run.
        for source in failed_sources:
            fresh_by_source.pop(source, None)
        if failed_sources:
            print(
                f"warning: prune skipped for {len(failed_sources)} source(s) "
                "with failed embeddings; re-run after the provider recovers",
                file=sys.stderr,
            )
        # Refresh pruning uses only pre-write candidates; other runs keep
        # the adaptive live scan.
        pruned = prune_stale_chunks_from_snapshot(
            store, fresh_by_source, prune_snapshot, index_root=index_root, **tkw
        )

    print(
        f"Done: inserted/updated {inserted}, skipped {skipped},"
        f" failed-embedding {failed}, total chunks seen {len(chunks)}"
        + (
            f", payloads: {compared} compared / {unchanged} unchanged / {refreshed} patched"
            if args.refresh_payloads
            else ""
        )
        + (f", pruned {pruned} stale" if args.prune else "")
        + f" in collection '{args.collection}'."
    )
    return 0


def cmd_index_markdown(args: argparse.Namespace) -> int:
    """Index a markdown folder: frontmatter -> payload, links -> graph edges."""
    from .markdown import collect_markdown
    from .quotas import QuotaExceededError

    # Resolve to an absolute path so it's comparable with a resolved --index-root
    # when computing corpus-relative sources (relative_to needs both same-form).
    target = Path(args.path).resolve()
    if not target.exists():
        print(f"error: path does not exist: {args.path}", file=sys.stderr)
        return 2
    if args.chunk_size <= 0:
        print(
            f"error: --chunk-size must be a positive integer, got {args.chunk_size}",
            file=sys.stderr,
        )
        return 2
    watching = bool(getattr(args, "watch", False))
    if watching and not target.is_dir():
        print("error: --watch requires a directory to watch", file=sys.stderr)
        return 2
    _raw_tenant = getattr(args, "tenant", None)
    if _raw_tenant is not None and not str(_raw_tenant).strip():
        # An explicitly empty --tenant (e.g. `--tenant "$UNSET_VAR"`) must fail
        # closed, not silently normalize to an unscoped run — otherwise
        # `--tenant "" --recreate` would slip past the guard below and drop the
        # whole shared collection. Omit --tenant entirely for an unscoped index.
        print(
            "error: --tenant was given an empty value; omit --tenant for an unscoped "
            "index, or pass a non-empty tenant id",
            file=sys.stderr,
        )
        return 2
    if (getattr(args, "tenant", None) or None) is not None and args.recreate:
        # --recreate drops and rebuilds the WHOLE Qdrant collection, which in a
        # shared multi-tenant collection would delete every other tenant's points.
        # Refuse the combination — rebuild a single tenant with --prune instead.
        print(
            "error: --recreate drops the entire collection (all tenants); it can't be "
            "scoped to --tenant. Re-index the tenant with --prune, or recreate without "
            "--tenant.",
            file=sys.stderr,
        )
        return 2
    # Snapshot mtimes BEFORE the initial index so the watcher can reconcile any
    # file that changes during the (possibly long) collect/embed pass — closing
    # the gap between "indexed" and "observing".
    watch_baseline = None
    if watching:
        from .markdown.watch import _scan_mtimes

        watch_baseline = _scan_mtimes(target)

    provider = get_provider(args.provider, **_provider_kwargs_from_args(args))
    store = _indexing_store(args, provider)

    # Collect and validate the file set BEFORE any destructive collection call:
    # --recreate on a mistyped/empty path must not drop the existing collection
    # when there is nothing to index. An explicit --index-root pins the corpus
    # root so a nested single-file refresh (`index-markdown notes/sub/a.md
    # --index-root notes`) updates the same chunks/graph nodes as the parent
    # directory index, instead of inserting a second copy under a narrower root.
    root_dir = None
    if getattr(args, "index_root", None):
        root_path = Path(args.index_root).resolve()
        if not root_path.is_dir():
            print(f"error: --index-root is not a directory: {args.index_root}", file=sys.stderr)
            return 2
        if not target.is_relative_to(root_path):
            print(
                f"error: {args.path} is not under --index-root {args.index_root}",
                file=sys.stderr,
            )
            return 2
        root_dir = str(root_path)
        index_root = root_dir
    else:
        index_root = str((target if target.is_dir() else target.parent).resolve())
    # A "full root walk" is a directory index whose target IS the index_root, so
    # col.sources covers every file under the root. Only then is it safe to
    # reconcile missing sources globally (prune / clear graph links); a nested
    # subtree or single file covers only part of the root and must not.
    full_root_walk = target.is_dir() and str(target) == index_root
    tenant = getattr(args, "tenant", None) or None
    max_points = _resolve_max_points(args, tenant)
    # Forward tenant= to store/graph calls only when set (unscoped = no kwarg,
    # so a store/graph predating the kwarg still works); our own helpers take it.
    mtkw: dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
    col = collect_markdown(
        target,
        chunk_size=args.chunk_size,
        index_root=index_root,
        root_dir=root_dir,
        tenant=tenant,
        secret_policy=getattr(args, "secret_policy", "off"),
    )
    if col.files == 0:
        print(f"error: no .md files found under {target}", file=sys.stderr)
        return 2

    if args.recreate and not args.yes:
        if not sys.stdin.isatty():
            print(
                "error: --recreate drops the collection; pass --yes to confirm "
                "in non-interactive mode",
                file=sys.stderr,
            )
            return 2
        points = store.count() if store.collection_exists() else 0
        reply = input(f"Drop collection '{args.collection}' ({points} points) and recreate? [y/N] ")
        if reply.strip().lower() not in {"y", "yes"}:
            print("aborted")
            return 1
    store.ensure_collection(recreate=args.recreate)
    guard_rc, _guard_fp = _guard_document_space(store, provider)
    if guard_rc is not None:
        return guard_rc

    chunks = [(c.id, c.text, c.payload) for c in col.chunks]
    # Fetch existing points (with payloads) for this root so a chunk whose id is
    # unchanged but whose frontmatter changed still has its payload refreshed —
    # the id is derived from (index_root, source, offset, text), not the
    # metadata, so a tag/date edit would otherwise leave stale filters in Qdrant.
    existing_payloads: dict[str, dict] = {}
    if not args.recreate and store.collection_exists():
        for hit in store.scroll(filters={"index_root": index_root}, **mtkw):
            existing_payloads[str(hit.id)] = hit.payload or {}
    from .markdown.sync import ChunkSyncResult, build_link_map, upsert_markdown_chunks

    existing_ids = set(existing_payloads)
    skipped = sum(1 for c in chunks if c[0] in existing_ids)
    print(
        f"Indexing {len(chunks)} markdown chunks from {col.files} file(s)"
        f" — {len(chunks) - skipped} new, {skipped} already indexed (skipped)."
    )

    # Embed new chunks and refresh changed payloads (shared with the watcher's
    # per-file path so a full walk and a single-file update behave identically).
    from .markdown.sync import markdown_quota_check

    # Enforce the tenant's storage quota on the exact NET change (inserts minus
    # what the prune step will remove — per-source replacements plus full-root
    # deletions), checked after embedding but before any write.
    _quota_check = markdown_quota_check(
        store,
        tenant,
        max_points,
        existing_payloads,
        chunks,
        set(col.sources),
        prune=bool(args.prune and not args.recreate),
        full_root=full_root_walk,
        md_owned_only=False,  # bulk prune_stale_chunks removes every stale point of the source
    )
    initial_skipped = False
    try:
        cs = upsert_markdown_chunks(
            store,
            provider,
            chunks,
            existing_payloads,
            tenant=tenant,
            before_upsert=_quota_check,
            embedding_batch_size=getattr(args, "embedding_batch_size", None) or 64,
            secret_policy=getattr(args, "secret_policy", "off"),
        )
    except QuotaExceededError as e:
        # In --watch mode, a startup corpus over quota must NOT kill the daemon:
        # nothing was written (the check runs before any upsert), so warn and fall
        # through to the watch loop, which skips/retries files per the live quota.
        if not watching:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"warning: initial index skipped — {e}", file=sys.stderr)
        cs = ChunkSyncResult()
        initial_skipped = True
    inserted, refreshed, failed = cs.inserted, cs.refreshed, cs.failed
    if cs.space_conflicts:
        print(
            f"warning: {cs.space_conflicts} existing chunk(s) left untouched: "
            "stamped with a DIFFERENT embedding space — the collection mixes "
            "spaces; reindex it cleanly",
            file=sys.stderr,
        )
    failed_sources = cs.failed_sources

    # When the initial index was skipped over quota, NOTHING was upserted, so the
    # prune and graph-link steps below must not run: treating the collected
    # sources as "freshly refreshed" would delete the tenant's existing chunks
    # (and full-root edge reconciliation would drop their links) with no
    # replacement written. The watch loop re-indexes each file under the live
    # quota instead.
    pruned = 0
    if args.prune and not args.recreate and not initial_skipped:
        from .ingest import prune_stale_chunks_from_snapshot

        # Seed from EVERY visited file, not just files that produced chunks: a
        # file edited to empty / frontmatter-only yields no chunks but must
        # still have its old points pruned.
        fresh_by_source: dict[str, set[str]] = {source: set() for source in col.sources}
        for cid, _text, payload in chunks:
            fresh_by_source[payload["source"]].add(cid)
        # Reconcile deletions: a file removed from the folder is absent from
        # col.sources. Seed each prior source under this index_root (but no
        # longer present) with an empty fresh set so its stale points are pruned
        # instead of lingering searchable. ONLY for a full-root directory walk —
        # a single file or a nested subtree covers only part of the index_root,
        # so reconciling here would wrongly prune untouched siblings. Seeded
        # from the SAME snapshot the quota estimate used (markdown_prune_count),
        # so the real prune can't diverge from the predicted one — and the
        # second whole-root scroll this used to cost is gone.
        if full_root_walk:
            for pl in existing_payloads.values():
                prior = pl.get("source")
                if isinstance(prior, str) and prior and prior not in fresh_by_source:
                    fresh_by_source[prior] = set()
        for source in failed_sources:
            fresh_by_source.pop(source, None)
        if failed_sources:
            print(
                f"warning: prune skipped for {len(failed_sources)} source(s) "
                "with failed embeddings; re-run after the provider recovers",
                file=sys.stderr,
            )
        # Stale-id discovery from the snapshot loaded at command start — this
        # run's own upserts are exactly the fresh ids, so nothing new is ever
        # a candidate; zero additional store reads.
        pruned = prune_stale_chunks_from_snapshot(
            store,
            fresh_by_source,
            existing_payloads.items(),
            index_root=index_root,
            tenant=tenant,
        )

    # Links -> graph edges. Only when a graph is configured; sources whose
    # embeddings failed are skipped so a partial index doesn't rewrite links.
    edges_written = 0
    graph_uri = getattr(args, "memgraph_uri", None) or None
    if graph_uri and not initial_skipped:
        from .graph.factory import make_graph_store

        # Seed with every indexed source so a file whose links were all removed
        # is still synced (sync_file_links deletes its stale LINKS_TO edges).
        by_source = build_link_map(col, failed_sources)
        try:
            graph = make_graph_store(
                graph_uri,
                timeout=getattr(args, "graph_timeout", 5.0),
                **_graph_auth(args),
            )
        except Exception as exc:  # noqa: BLE001 — graph optional; indexing already succeeded
            print(f"warning: graph unavailable, links not written ({exc})", file=sys.stderr)
        else:
            try:
                # Reconcile deletions: a file removed from the folder still has
                # LINKS_TO edges in the graph. Seed each prior link-source no
                # longer present with an empty target list so sync clears its
                # stale edges. ONLY for a full-root directory walk — a single
                # file or nested subtree covers only part of the index_root, so
                # this would wrongly clear untouched siblings' edges.
                if full_root_walk:
                    for prior in graph.file_link_sources(index_root=index_root, **mtkw):
                        if prior not in by_source and prior not in failed_sources:
                            by_source[prior] = []
                for source, targets in by_source.items():
                    edges_written += graph.sync_file_links(
                        source, targets, index_root=index_root, **mtkw
                    )
            except Exception as exc:  # noqa: BLE001 — graph optional; vectors already upserted
                # A mid-run graph outage (e.g. Memgraph disconnects while
                # writing) must not fail the whole index: the vector upserts
                # already succeeded, so warn and keep the partial link sync.
                print(
                    f"warning: graph write failed, links partially written ({exc})",
                    file=sys.stderr,
                )
            finally:
                graph.close()

    print(
        f"Done: inserted/updated {inserted}, skipped {skipped},"
        f" failed-embedding {failed}, total chunks {len(chunks)}"
        + (
            f", payloads: {cs.compared} compared / {cs.unchanged} unchanged / {refreshed} patched"
            if cs.compared
            else ""
        )
        + (f", pruned {pruned} stale" if args.prune else "")
        + (f", {edges_written} link edges" if graph_uri else "")
        + f" in collection '{args.collection}'."
    )

    if getattr(args, "watch", False):
        return _watch_markdown(
            args,
            store,
            provider,
            index_root,
            str(target),
            graph_uri,
            watch_baseline,
            retry_all=initial_skipped,
            failed_sources=failed_sources,
        )
    return 0


def _watch_markdown(
    args: argparse.Namespace,
    store: Any,
    provider: Any,
    index_root: str,
    watch_root: str,
    graph_uri: str | None,
    baseline: dict[str, float] | None = None,
    *,
    retry_all: bool = False,
    failed_sources: set[str] | None = None,
) -> int:
    """Run the incremental file-watch loop after the initial index (blocking).

    ``watch_root`` is the folder to observe (what was indexed); ``index_root`` is
    the corpus root the syncer scopes ids/sources/graph nodes to — identical in
    the common case, but distinct when ``--index-root`` pins a nested subtree.

    ``retry_all`` seeds every current file for retry — set when the initial index
    was skipped wholesale (over quota), so the watcher re-indexes the existing
    corpus under the live quota instead of leaving it unindexed until touched.
    ``failed_sources`` queues initial per-source failures relative to index_root.
    """
    from .markdown.sync import MarkdownSyncer
    from .markdown.watch import _WATCHDOG, UPSERT, MarkdownWatcher

    # A single graph connection kept open for the whole watch (each event's link
    # sync reuses it). Fail-open: no graph just means links aren't synced.
    graph = None
    if graph_uri:
        from .graph.factory import make_graph_store

        try:
            graph = make_graph_store(
                graph_uri, timeout=getattr(args, "graph_timeout", 5.0), **_graph_auth(args)
            )
        except Exception as exc:  # noqa: BLE001 — graph optional; watch still syncs vectors
            print(f"warning: graph unavailable, links not watched ({exc})", file=sys.stderr)

    _watch_tenant = getattr(args, "tenant", None) or None
    syncer = MarkdownSyncer(
        store,
        provider,
        index_root=index_root,
        chunk_size=args.chunk_size,
        graph=graph,
        subtree=watch_root,  # keep referrer re-resolution inside the watched tree
        tenant=_watch_tenant,
        # A resolver (not a fixed value) so `quota set/rm` takes effect mid-watch.
        max_points_resolver=lambda: _resolve_max_points(args, _watch_tenant),
        embedding_batch_size=getattr(args, "embedding_batch_size", None) or 64,
        secret_policy=getattr(args, "secret_policy", "off"),
    )

    def _on_result(res: Any) -> None:
        if res.source is None:
            return
        if res.error:
            return
        # A failed embedding leaves the old chunks searchable (pruning is skipped
        # for that source, like the one-shot path). Surface it as a warning so a
        # transient provider outage isn't reported as a clean sync.
        if res.failed:
            print(
                f"  warning: {res.source} — {res.failed} chunk(s) failed to embed; "
                "stale content kept, will retry on a later scan",
                file=sys.stderr,
            )
            return
        verb = "removed" if res.pruned and not res.inserted and not res.refreshed else "synced"
        print(
            f"  {verb} {res.source}"
            f" (+{res.inserted}/~{res.refreshed}/-{res.pruned}"
            + (f", {res.edges} edges" if graph is not None else "")
            + ")"
        )

    def _on_error(path: str, kind: str, exc: Exception) -> None:
        if isinstance(exc, IngestPolicyError):
            print(f"  error: {exc}", file=sys.stderr)
            return
        print(f"  error syncing {path} ({kind}): {exc}", file=sys.stderr)

    watcher = MarkdownWatcher(
        syncer,
        watch_root,
        debounce=args.watch_debounce,
        poll_interval=args.watch_poll_interval,
        on_result=_on_result,
        on_error=_on_error,
    )
    if retry_all:
        # The initial index was skipped over quota; queue the existing corpus so
        # a later `quota set` re-indexes it without waiting for each file's mtime
        # to change (poll_once only re-emits changed or already-failed paths).
        watcher.queue_all_for_retry()
    else:
        for source in failed_sources or ():
            watcher.handle_event(str(Path(index_root) / source), UPSERT)
    backend = "watchdog" if _WATCHDOG else f"polling every {args.watch_poll_interval}s"
    print(f"Watching {watch_root} for changes ({backend}) — Ctrl+C to stop.")
    try:
        watcher.run(baseline=baseline)
    except KeyboardInterrupt:
        print("\nStopped watching.")
    finally:
        if graph is not None:
            graph.close()
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    """Record explicit feedback into the pipeline state store."""
    from .feedback import apply_feedback
    from .recall.pipeline import FileStateStore, build_full_pipeline

    pipeline = build_full_pipeline(
        state_store=FileStateStore(args.state_path),
        graph_uri=None,
    )
    try:
        outcome = apply_feedback(
            pipeline,
            hit_id=args.hit_id,
            signal=args.signal,
            query=args.query,
            query_type=args.query_type,
            source=args.source,
            sources=list(args.source_list or []),
            reward=args.reward,
            tenant=getattr(args, "tenant", None) or None,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    payload = outcome.to_dict()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"Recorded feedback for {payload['hit_id']}: "
            f"signal={payload['signal']} reward={payload['reward']:.3f} "
            f"query_type={payload['query_type']} "
            f"q_updates={payload['q_learning_updates']} "
            f"ior_recorded={payload['ior_recorded']}"
        )
    return 0


def cmd_reembed(args: argparse.Namespace) -> int:
    action = args.reembed_action
    details = {"source": args.source}
    if action != "estimate":
        details.update(target=args.target, provider=args.provider)
    result: Any
    try:
        with ExitStack() as stack:
            text_key = _payload_schema()[0]
            source = VectorStore(
                args.source, dimension=1, host=args.qdrant, text_key=text_key,
                **_quantization_store_kwargs(args),
            )
            stack.callback(source.client.close)
            if action == "estimate":
                result = reembed.estimate(
                    source, text_key, args.price_per_mtok, args.tokens_per_minute,
                )
            else:
                target = VectorStore(args.target, dimension=1, host=args.qdrant, text_key=text_key)
                stack.callback(target.client.close)
                provider = get_provider(args.provider, **_provider_kwargs_from_args(args))
                if action == "run":
                    migration = reembed.run(
                        source, target, provider, text_key=text_key, batch_size=args.batch_size,
                        progress=lambda done, total: print(f"{done}/{total}", file=sys.stderr),
                    )
                    result = asdict(migration)
                else:
                    source_provider = get_provider(args.source_provider, **args.source_provider_kw)
                    result = reembed.compare(
                        args.questions, (source, source_provider), (target, provider),
                    )
    except KeyboardInterrupt:
        if action == "run":
            _audit("collection.reembed", outcome="aborted", **details)
            print("Re-embed interrupted. Run the same command to resume.", file=sys.stderr)
            return 130
        raise
    except Exception as e:  # noqa: BLE001 — CLI operation failed
        if action == "run":
            _audit("collection.reembed", outcome="error", error=type(e).__name__, **details)
        print(f"error: {e}", file=sys.stderr)
        return 1
    if action == "run":
        _audit("collection.reembed", **details)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_alias(args: argparse.Namespace) -> int:
    setting = args.alias_action == "set"
    details = {
        "alias": args.alias,
        "collection": args.collection,
        "allow_dimension_change": args.allow_dimension_change,
        "allow_incomplete": args.allow_incomplete,
    } if setting else {}
    try:
        with closing(QdrantClient(url=args.qdrant)) as client:
            if setting:
                reembed.switch_alias(
                    client, args.alias, args.collection,
                    allow_dimension_change=args.allow_dimension_change,
                    allow_incomplete=args.allow_incomplete,
                )
                result = {args.alias.strip(): args.collection.strip()}
            else:
                result = reembed.aliases(client)
    except Exception as e:  # noqa: BLE001 — CLI operation failed
        if setting:
            _audit("collection.alias", outcome="error", error=type(e).__name__, **details)
        print(f"error: {e}", file=sys.stderr)
        return 1
    if setting:
        _audit("collection.alias", **details)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _add_embedding_flags(
    parser: argparse.ArgumentParser, cfg: Config, *, target: bool = False,
) -> None:
    parser.add_argument(
        "--provider",
        default=None if target else cfg.embedding.provider,
        required=target,
        choices=list_providers(),
        help="Embedding provider" if target else
        f"Embedding provider (default: {cfg.embedding.provider})",
    )
    parser.add_argument(
        "--embedding-model",
        default=None if target else cfg.embedding.model,
        help="Embedding model override",
    )
    parser.add_argument(
        "--ollama-host",
        default=cfg.embedding.ollama_host,
        help="Ollama endpoint for the embedding provider",
    )


def build_parser(config_light: bool = False) -> argparse.ArgumentParser:
    # `config_light` skips loading the stack config (used only to seed arg
    # defaults) so a command that needs no embedding/vector/recall config —
    # notably `keys` — isn't blocked by an unrelated malformed config/env.
    cfg = Config() if config_light else Config.load()
    p = argparse.ArgumentParser(prog="mnemostack", description="Memory stack for AI agents")
    p.add_argument("--version", action="version", version=f"mnemostack {__version__}")
    # Graph auth (user/password/database) is sourced from the config file / env,
    # not typed CLI flags (a password on argv leaks via `ps`). Seed it onto every
    # command's namespace so the graph construction helpers can thread it through.
    p.set_defaults(
        graph_user=cfg.graph.user,
        graph_password=cfg.graph.password,
        graph_database=cfg.graph.database,
        secret_policy=cfg.ingest.secret_policy,
        _overall_deadline=cfg.recall.overall_deadline,
        _arm_depth=cfg.recall.arm_depth,
        _reranker_backend=cfg.recall.reranker_backend,
        _decisions_model=cfg.recall.decisions_model,
        _remote_window_size=cfg.ingest.remote_window_size,
        _on_retracted=cfg.ingest.on_retracted,
    )
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--secret-policy", choices=("off", "block"), default=cfg.ingest.secret_policy,
        help="Ingest secret-format policy (default: config/env, otherwise off)",
    )
    _add_embedding_flags(common, cfg)
    common.add_argument(
        "--embedding-batch-size",
        type=_positive_int,
        default=cfg.embedding.batch_size,
        help=(
            "Chunks embedded per provider batch call during indexing (also "
            "the commit-group size) — bounds memory on large ingests "
            "(default: 64)"
        ),
    )
    common.add_argument(
        "--embedding-timeout",
        type=_positive_int,
        default=cfg.embedding.timeout,
        help=(
            "Embedding request timeout in seconds — independent of the short "
            "vector liveness timeout; local model cold starts can be slow "
            "(default: provider default)"
        ),
    )
    common.add_argument(
        "--collection", default=cfg.vector.collection, help="Qdrant collection name"
    )
    common.add_argument("--qdrant", default=cfg.vector.host, help="Qdrant URL")

    p_reembed = sub.add_parser("reembed", help="Copy data into a new embedding space")
    reembed_sub = p_reembed.add_subparsers(dest="reembed_action", required=True)
    for action in ("estimate", "run", "compare"):
        command = reembed_sub.add_parser(action)
        command.add_argument("--source", default=cfg.vector.collection)
        command.add_argument("--qdrant", default=cfg.vector.host)
        command.set_defaults(func=cmd_reembed)
        if action == "estimate":
            command.add_argument("--price-per-mtok", type=float)
            command.add_argument("--tokens-per-minute", type=float)
        else:
            command.add_argument("--target", required=True)
            _add_embedding_flags(command, cfg, target=True)
            command.set_defaults(embedding_timeout=cfg.embedding.timeout)
            if action == "run":
                command.add_argument("--batch-size", type=_positive_int, default=cfg.embedding.batch_size)
            else:
                command.add_argument("questions", nargs="+")
                command.set_defaults(
                    source_provider=cfg.embedding.provider,
                    source_provider_kw=cfg.embedding_provider_kwargs(),
                    _quant_rescore=cfg.vector.quantization_rescore,
                    _quant_oversampling=cfg.vector.quantization_oversampling,
                    _hnsw_ef=cfg.vector.hnsw_ef,
                )

    p_alias = sub.add_parser("alias", help="Manage Qdrant collection aliases")
    alias_sub = p_alias.add_subparsers(dest="alias_action", required=True)
    for action in ("show", "set"):
        command = alias_sub.add_parser(action)
        command.add_argument("--qdrant", default=cfg.vector.host)
        if action == "set":
            command.add_argument("alias")
            command.add_argument("collection")
            command.add_argument(
                "--allow-dimension-change", action="store_true",
                help="Allow different vector dimensions",
            )
            command.add_argument(
                "--allow-incomplete", action="store_true",
                help="Allow an incomplete re-embed target in an emergency",
            )
        command.set_defaults(func=cmd_alias)

    p_health = sub.add_parser("health", parents=[common], help="Check stack health")
    p_health.set_defaults(func=cmd_health)

    p_doctor = sub.add_parser(
        "doctor",
        parents=[common],
        help="Diagnose config + dependencies (read-only; exit 0 ok / 1 down / 2 misconfigured)",
    )
    p_doctor.add_argument("--json", action="store_true", help="Emit the diagnostic report as JSON")
    p_doctor.add_argument(
        "--check-llm",
        action="store_true",
        help="Include a live (billable) LLM generation probe (default: config check only)",
    )
    p_doctor.set_defaults(func=cmd_doctor)

    p_text_index = sub.add_parser(
        "text-index",
        parents=[common],
        help="Create the BM25-scored full-text index used by native_bm25 "
        "on a real Qdrant server (idempotent, non-destructive)",
    )
    p_text_index.set_defaults(func=cmd_text_index)

    p_payload_index = sub.add_parser(
        "payload-index",
        parents=[common],
        help="Create or list payload indexes for the fields recall filters on "
        "(a real server scans payloads for filters on unindexed fields; "
        "idempotent, non-destructive)",
    )
    p_payload_index.add_argument(
        "field",
        nargs="?",
        default=None,
        help="Payload field to index; omit to list the collection's existing indexes",
    )
    p_payload_index.add_argument(
        "--schema",
        choices=["keyword", "integer", "float", "bool", "datetime", "text"],
        default=None,
        help="Index type for the field's values: keyword for string tags/ids, "
        "datetime for recall.timestamp_format=iso timestamps, integer/float "
        "for epoch timestamps and numerics, bool for flags (text redirects "
        "to `mnemostack text-index`)",
    )
    p_payload_index.set_defaults(func=cmd_payload_index)

    p_resolve = sub.add_parser(
        "resolve",
        parents=[common],
        help="Verify a citation: resolve a chunk id back to its source "
        "document and report an honest verdict (intact / source_changed / "
        "moved / changed / missing / unresolvable)",
    )
    p_resolve.add_argument("chunk_id", help="the [id:...] value from recall/answer output")
    p_resolve.add_argument(
        "--root",
        default=None,
        help="Where relative sources are looked up (default: the payload's own index_root)",
    )
    p_resolve.add_argument(
        "--tenant",
        default=cfg.recall.tenant,
        help="Tenant scope for the lookup (default: recall.tenant / MNEMOSTACK_TENANT)",
    )
    p_resolve.add_argument("--json", action="store_true", help="Emit the full resolution as JSON")
    p_resolve.set_defaults(func=cmd_resolve)

    p_sparse_backfill = sub.add_parser(
        "sparse-backfill",
        parents=[common],
        help="Write sparse text encodings onto every existing point — the "
        "migration path for `recall.text_search: sparse` on a populated "
        "collection (idempotent, nothing re-embedded)",
    )
    p_sparse_backfill.set_defaults(func=cmd_sparse_backfill)

    p_rebuild_windows = sub.add_parser(
        "rebuild-windows",
        parents=[common],
        help="Rebuild the window chunks of API-written memories from the "
        "stored memories (backfill and repair for ingest.remote_window_size; "
        "idempotent)",
    )
    p_rebuild_windows.add_argument(
        "--tenant",
        default=cfg.recall.tenant,
        help="Tenant whose memories are rebuilt (default: recall.tenant / "
        "MNEMOSTACK_TENANT; unset = the unscoped memories)",
    )
    p_rebuild_windows.add_argument(
        "--source",
        action="append",
        default=None,
        help="Source to rebuild; repeatable",
    )
    p_rebuild_windows.add_argument(
        "--all-sources",
        action="store_true",
        help="Rebuild every source of the tenant: all memories that have a "
        "source and no index_root, whichever surface wrote them",
    )
    p_rebuild_windows.add_argument(
        "--window-size",
        type=int,
        default=cfg.ingest.remote_window_size,
        help="Window size (default: ingest.remote_window_size). 1 removes the "
        "API-built windows",
    )
    p_rebuild_windows.add_argument(
        "--quotas-file",
        default=None,
        help="Tenant quotas file; window chunks count against max_points",
    )
    p_rebuild_windows.add_argument(
        "--dry-run", action="store_true", help="Report the counts without writing"
    )
    p_rebuild_windows.add_argument("--json", action="store_true", help="JSON output")
    p_rebuild_windows.set_defaults(func=cmd_rebuild_windows)

    p_tenant_migrate = sub.add_parser(
        "tenant-migrate",
        parents=[common],
        help="Stamp a tenant_id onto existing points (single-tenant -> multi-tenant)",
    )
    p_tenant_migrate.add_argument("--tenant", required=True, help="tenant_id to assign")
    p_tenant_migrate.add_argument(
        "--all",
        action="store_true",
        help="Stamp every point (default: only points that lack a tenant_id)",
    )
    p_tenant_migrate.add_argument(
        "--dry-run", action="store_true", help="Report the count without writing"
    )
    p_tenant_migrate.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Confirm --all when points already carry a tenant_id (relabels them)",
    )
    p_tenant_migrate.add_argument(
        "--memgraph-uri",
        default=None,
        help="Also stamp the tenant onto the graph at this bolt URI (nodes + edges). "
        "Omit to migrate the vector store only.",
    )
    p_tenant_migrate.add_argument(
        "--graph-timeout",
        type=float,
        default=cfg.graph.timeout,
        help="Memgraph connection timeout in seconds (default 5.0)",
    )
    p_tenant_migrate.set_defaults(func=cmd_tenant_migrate)

    p_tenant_export = sub.add_parser(
        "tenant-export",
        parents=[common],
        help="Export a tenant's vector points (vectors + payloads) as JSONL",
    )
    p_tenant_export.add_argument("--tenant", required=True, help="tenant_id to export")
    p_tenant_export.add_argument(
        "-o",
        "--output",
        default="-",
        help="Output file ('-' = stdout, the default; progress then goes to stderr). "
        "Written atomically: an existing file is replaced only after the export "
        "completes",
    )
    p_tenant_export.add_argument(
        "--no-vectors",
        action="store_true",
        help="Payloads only (smaller dump; restoring requires re-embedding)",
    )
    p_tenant_export.set_defaults(func=cmd_tenant_export)

    p_tenant_rm = sub.add_parser(
        "tenant-rm",
        parents=[common],
        help="Offboard a tenant: delete its points, graph records, keys, quota, and "
        "learning state (counts first; --dry-run / --yes)",
    )
    p_tenant_rm.add_argument("--tenant", required=True, help="tenant_id to remove")
    p_tenant_rm.add_argument(
        "--dry-run", action="store_true", help="Report per-store counts without deleting"
    )
    p_tenant_rm.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Confirm the irreversible cross-store deletion",
    )
    p_tenant_rm.add_argument(
        "--external-keys-revoked",
        action="store_true",
        help="With an external key store (MNEMOSTACK_KEYSTORE=openbao), confirm you "
        "have ALREADY revoked the tenant's key(s) there AND that running servers "
        "no longer accept them (their positive-verify cache has expired past "
        "MNEMOSTACK_OPENBAO_CACHE_TTL, or they were restarted) — tenant-rm can't "
        "verify this and otherwise refuses to sweep while a key could still write",
    )
    p_tenant_rm.add_argument(
        "--memgraph-uri",
        # A graph configured in config/env is swept by default; an EMPTY/unset
        # config value normalizes to None so it reads as "no graph configured"
        # (matching doctor's `if not cfg.graph.uri`) — not an explicit-empty-flag
        # error. Only an empty value passed on the CLI hits that error below.
        default=cfg.graph.uri or None,
        help="Also delete the tenant's graph nodes/edges at this bolt URI. "
        "Defaults to the configured graph (config/env), so a graph deployment is "
        "swept automatically; passes through as unset only when no graph is "
        "configured. Pass an explicit URI to override.",
    )
    p_tenant_rm.add_argument(
        "--no-graph",
        action="store_true",
        help="Explicitly skip graph deletion (a vector-only deployment). Required "
        "instead of --memgraph-uri when the stack config can't be loaded, so a "
        "config-file-only graph can't be silently missed.",
    )
    p_tenant_rm.add_argument(
        "--graph-timeout",
        type=float,
        default=cfg.graph.timeout,
        help="Memgraph connection timeout in seconds (default 5.0)",
    )
    p_tenant_rm.add_argument(
        "--keys-file",
        default=None,
        help="Key store path (default: $MNEMOSTACK_KEYS_FILE or ~/.config/mnemostack/keys.json)",
    )
    p_tenant_rm.add_argument(
        "--quotas-file",
        default=None,
        help="Quota store path (default: $MNEMOSTACK_QUOTAS_FILE or "
        "~/.config/mnemostack/quotas.json)",
    )
    p_tenant_rm.add_argument(
        "--state-path",
        default=None,
        help="Learning-state file (default: the server's default state path)",
    )
    p_tenant_rm.set_defaults(func=cmd_tenant_rm)

    p_keys = sub.add_parser(
        "keys", help="Manage service keys for multi-tenant auth (add / list / revoke)"
    )
    ksub = p_keys.add_subparsers(dest="keys_action")

    def _keys_help(_args: argparse.Namespace) -> int:
        p_keys.print_help()
        return 2

    p_keys.set_defaults(func=_keys_help)
    _keys_file_help = (
        "Key store path (default: $MNEMOSTACK_KEYS_FILE or ~/.config/mnemostack/keys.json)"
    )
    pk_add = ksub.add_parser("add", help="Issue a key for a tenant")
    pk_add.add_argument("--tenant", required=True, help="tenant_id the key is scoped to")
    pk_add.add_argument(
        "--scopes",
        default="read",
        help="Comma-separated scopes: read,write,admin (default read); "
        "admin grants access to all tenants for key and quota management, "
        "admin console record browsing, and per-tenant metrics",
    )
    pk_add.add_argument("--label", default="", help="Human label (e.g. app name)")
    pk_add.add_argument("--keys-file", default=None, help=_keys_file_help)
    pk_add.set_defaults(func=cmd_keys_add)
    pk_list = ksub.add_parser("list", help="List keys (hashes never shown)")
    pk_list.add_argument("--json", action="store_true", help="JSON output")
    pk_list.add_argument("--keys-file", default=None, help=_keys_file_help)
    pk_list.set_defaults(func=cmd_keys_list)
    pk_revoke = ksub.add_parser("revoke", help="Revoke a key by its id")
    pk_revoke.add_argument("id", help="key id (from `keys list`)")
    pk_revoke.add_argument("--keys-file", default=None, help=_keys_file_help)
    pk_revoke.set_defaults(func=cmd_keys_revoke)

    # ---- quota ----
    p_quota = sub.add_parser("quota", help="Manage per-tenant resource quotas (set / list / rm)")
    qsub = p_quota.add_subparsers(dest="quota_action")

    def _quota_help(_args: argparse.Namespace) -> int:
        p_quota.print_help()
        return 2

    p_quota.set_defaults(func=_quota_help)
    from mnemostack.quotas import _UNSET

    _quotas_file_help = (
        "Quota store path (default: $MNEMOSTACK_QUOTAS_FILE or ~/.config/mnemostack/quotas.json)"
    )
    pq_set = qsub.add_parser(
        "set",
        help="Set a tenant's quota (changes only the fields you pass)",
    )
    pq_set.add_argument("--tenant", required=True, help="tenant_id to limit")
    pq_set.add_argument(
        "--max-points",
        type=_int_or_none,
        default=_UNSET,
        metavar="N|none",
        help="Max vector points the tenant may store ('none' to clear the limit)",
    )
    pq_set.add_argument(
        "--max-rps",
        type=_float_or_none,
        default=_UNSET,
        metavar="R|none",
        help="Max sustained requests/sec at the authenticated HTTP surface ('none' to clear)",
    )
    pq_set.add_argument(
        "--burst",
        type=_int_or_none,
        default=_UNSET,
        metavar="N|none",
        help="Rate-limit burst capacity (defaults to max-rps rounded up; 'none' to clear)",
    )
    pq_set.add_argument("--quotas-file", default=None, help=_quotas_file_help)
    pq_set.set_defaults(func=cmd_quota_set)
    pq_list = qsub.add_parser("list", help="List tenant quotas")
    pq_list.add_argument("--json", action="store_true", help="JSON output")
    pq_list.add_argument("--quotas-file", default=None, help=_quotas_file_help)
    pq_list.set_defaults(func=cmd_quota_list)
    pq_rm = qsub.add_parser("rm", help="Remove a tenant's quota")
    pq_rm.add_argument("--tenant", required=True, help="tenant_id whose quota to drop")
    pq_rm.add_argument("--quotas-file", default=None, help=_quotas_file_help)
    pq_rm.set_defaults(func=cmd_quota_rm)

    p_search = sub.add_parser("search", parents=[common], help="Hybrid recall")
    p_search.add_argument("query", help="Search query text")
    p_search.add_argument("--limit", type=int, default=cfg.recall.top_k, help="Max results")
    p_search.add_argument("--json", action="store_true", help="JSON output")
    p_search.add_argument("--require-rerank", action="store_true", help="Exit 2 if reranking is unavailable or falls back")
    p_search.add_argument(
        "--bm25-path",
        action="append",
        default=list(cfg.recall.bm25_paths),
        help="Directory/file to index for the BM25 retriever (can be given multiple times)",
    )
    p_search.add_argument(
        "--memgraph-uri",
        default=cfg.graph.uri,
        help="Memgraph URI to enable graph recall (e.g. bolt://localhost:7687)",
    )
    p_search.add_argument(
        "--raw",
        action="store_true",
        help="Skip the ranking pipeline and LLM reranker (plain fused recall)",
    )
    p_search.add_argument(
        "--rerank-mode",
        choices=sorted(RERANK_MODES),
        default=cfg.recall.rerank_mode,
        help="LLM reranker contract: relevant_only returns a subset, full_reorder ranks all",
    )
    p_search.add_argument(
        "--filters",
        default=None,
        help=(
            "JSON object of payload filters applied inside every retriever, "
            'e.g. \'{"tenant": "a"}\' or \'{"timestamp": {"gte": "2026-01-01"}}\''
        ),
    )
    p_search.add_argument(
        "--tier",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help=(
            "Progressive output budget: 1=list only (~50 tok), 2=snippets (~200 tok), "
            "3=detail (~500 tok). Omit for full output (back-compat)."
        ),
    )
    p_search.add_argument(
        "--llm",
        default=cfg.llm.provider,
        choices=list_llms(),
        help="LLM provider for query expansion",
    )
    p_search.add_argument(
        "--llm-model",
        default=cfg.llm.model,
        help="LLM model override (default: provider default or config value)",
    )
    p_search.add_argument(
        "--query-expansion",
        action="store_true",
        help="Expand query with an LLM and fuse recall over original + variants",
    )
    p_search.add_argument(
        "--access-bonus-max",
        type=float,
        default=None,
        help=(
            "Ceiling on the freshness stage's access bonus (default 0.25, "
            "clamped to 1.0). 0 removes the access signal from ranking. "
            "Env: MNEMOSTACK_ACCESS_BONUS_MAX"
        ),
    )
    p_search.add_argument(
        "--vector-floor",
        type=int,
        default=cfg.recall.vector_floor,
        help="Append missing top-N raw-vector candidates after fusion/rerank",
    )
    p_search.add_argument(
        "--token-budget",
        type=int,
        default=cfg.recall.token_budget,
        help=(
            "Hard cap on the total (estimated) text tokens of the returned "
            "results: the final ranking is cut to the prefix that fits"
        ),
    )
    _add_validity_recall_flags(p_search)
        # Not flags: config-file/env LLM host+timeout ride along so every
    # cmd_* that builds an LLM reads one place (_llm_build_kwargs).
    p_search.add_argument(
        "--tenant",
        default=cfg.recall.tenant,
        help="Scope every recall to this tenant (default: recall.tenant / MNEMOSTACK_TENANT). Over a multi-tenant collection an unscoped recall fails.",
    )
    p_search.add_argument(
        "--allow-cross-tenant",
        action="store_true",
        help="Allow an UNSCOPED recall over a multi-tenant collection (no effect while a tenant is set via --tenant / recall.tenant / MNEMOSTACK_TENANT). Also MNEMOSTACK_ALLOW_CROSS_TENANT. Tooling inside the trust boundary; not a security control.",
    )
    p_search.set_defaults(_llm_host=cfg.llm.host, _llm_timeout=cfg.llm.timeout)
    p_search.set_defaults(
        _quant_rescore=cfg.vector.quantization_rescore,
        _quant_oversampling=cfg.vector.quantization_oversampling,
        _hnsw_ef=cfg.vector.hnsw_ef,
    )
    p_search.set_defaults(func=cmd_search)

    p_invalidate = sub.add_parser(
        "invalidate",
        parents=[common],
        help="Mark memories stale by id (non-destructive, no re-embedding)",
    )
    p_invalidate.add_argument("ids", nargs="+", help="Point id(s) to invalidate")
    p_invalidate.add_argument(
        "--invalidated-at",
        default=None,
        help="System-time stamp (ISO-8601); default: now (UTC)",
    )
    p_invalidate.add_argument(
        "--valid-until",
        default=None,
        help="World-time the fact stopped being true (ISO-8601); optional",
    )
    p_invalidate.add_argument(
        "--index-root",
        default=None,
        help="Owner guard: skip points owned by a different index_root",
    )
    p_invalidate.add_argument("--json", action="store_true", help="JSON output")
    p_invalidate.set_defaults(func=cmd_invalidate)

    p_synthesize = sub.add_parser(
        "synthesize",
        parents=[common],
        help="Collect all known information about an entity",
    )
    p_synthesize.add_argument("entity", help="Entity name, handle, or identifier")
    p_synthesize.add_argument("--limit", type=int, default=50, help="Max facts to include")
    p_synthesize.add_argument(
        "--source",
        action="append",
        choices=["vector", "bm25", "graph", "memgraph", "temporal"],
        help="Retriever source to use ('bm25' selects the CONFIGURED lexical arm — see recall.text_search) (can be given multiple times; default: all available)",
    )
    p_synthesize.add_argument(
        "--bm25-path",
        action="append",
        default=list(cfg.recall.bm25_paths),
        help="Directory/file to index for the BM25 retriever (can be given multiple times)",
    )
    p_synthesize.add_argument(
        "--memgraph-uri",
        default=cfg.graph.uri,
        help="Memgraph URI to enable graph synthesis (e.g. bolt://localhost:7687)",
    )
    p_synthesize.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Output format",
    )
    p_synthesize.add_argument(
        "--llm-summarize",
        action="store_true",
        help="Run an optional LLM pass to produce a coherent summary",
    )
    p_synthesize.add_argument(
        "--llm", default=cfg.llm.provider, choices=list_llms(), help="LLM provider for summaries"
    )
    p_synthesize.add_argument(
        "--llm-model",
        default=cfg.llm.model,
        help="LLM model override (default: provider default or config value)",
    )
    p_synthesize.add_argument(
        "--query-expansion",
        action="store_true",
        help="Expand entity query with an LLM and fuse recall over original + variants",
    )
    p_synthesize.add_argument(
        "--vector-floor",
        type=int,
        default=cfg.recall.vector_floor,
        help="Append missing top-N raw-vector candidates after fusion/rerank",
    )
    p_synthesize.add_argument(
        "--tenant",
        default=cfg.recall.tenant,
        help="Scope every recall to this tenant (default: recall.tenant / MNEMOSTACK_TENANT). Over a multi-tenant collection an unscoped recall fails.",
    )
    p_synthesize.add_argument(
        "--allow-cross-tenant",
        action="store_true",
        help="Allow an UNSCOPED recall over a multi-tenant collection (no effect while a tenant is set via --tenant / recall.tenant / MNEMOSTACK_TENANT). Also MNEMOSTACK_ALLOW_CROSS_TENANT. Tooling inside the trust boundary; not a security control.",
    )
    p_synthesize.set_defaults(_llm_host=cfg.llm.host, _llm_timeout=cfg.llm.timeout)
    p_synthesize.set_defaults(
        _quant_rescore=cfg.vector.quantization_rescore,
        _quant_oversampling=cfg.vector.quantization_oversampling,
        _hnsw_ef=cfg.vector.hnsw_ef,
    )
    p_synthesize.set_defaults(func=cmd_synthesize)

    p_answer = sub.add_parser(
        "answer", parents=[common], help="Synthesize concise answer from memories"
    )
    p_answer.add_argument("query", help="Question to answer")
    p_answer.add_argument("--require-rerank", action="store_true", help="Exit 2 if reranking is unavailable or falls back")
    p_answer.add_argument(
        "--limit", type=int, default=cfg.recall.top_k, help="Max memories to consider"
    )
    p_answer.add_argument(
        "--bm25-path",
        action="append",
        default=list(cfg.recall.bm25_paths),
        help="Directory/file to index for the BM25 retriever (can be given multiple times)",
    )
    p_answer.add_argument(
        "--memgraph-uri",
        default=cfg.graph.uri,
        help="Memgraph URI to enable graph recall (e.g. bolt://localhost:7687)",
    )
    p_answer.add_argument(
        "--raw",
        action="store_true",
        help="Skip the ranking pipeline and LLM reranker (plain fused recall)",
    )
    p_answer.add_argument(
        "--rerank-mode",
        choices=sorted(RERANK_MODES),
        default=cfg.recall.rerank_mode,
        help="LLM reranker contract: relevant_only returns a subset, full_reorder ranks all",
    )
    p_answer.add_argument(
        "--filters",
        default=None,
        help=(
            "JSON object of payload filters applied inside every retriever, "
            'e.g. \'{"tenant": "a"}\' or \'{"timestamp": {"gte": "2026-01-01"}}\''
        ),
    )
    p_answer.add_argument(
        "--tier",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help=(
            "Progressive output budget: 1=answer only (~50 tok), 2=answer+few sources (~200 tok), "
            "3=answer+more sources (~500 tok). Omit for full output (back-compat)."
        ),
    )
    p_answer.add_argument(
        "--llm",
        default=cfg.llm.provider,
        choices=list_llms(),
        help="LLM provider for answer generation",
    )
    p_answer.add_argument(
        "--llm-model",
        default=cfg.llm.model,
        help="LLM model override (default: provider default or config value)",
    )
    p_answer.add_argument(
        "--min-confidence",
        type=float,
        default=cfg.recall.confidence_threshold,
        help="Fallback suggestion threshold",
    )
    p_answer.add_argument(
        "--query-expansion",
        action="store_true",
        help="Expand query with an LLM and fuse recall over original + variants",
    )
    p_answer.add_argument(
        "--access-bonus-max",
        type=float,
        default=None,
        help=(
            "Ceiling on the freshness stage's access bonus (default 0.25, "
            "clamped to 1.0). 0 removes the access signal from ranking. "
            "Env: MNEMOSTACK_ACCESS_BONUS_MAX"
        ),
    )
    p_answer.add_argument(
        "--vector-floor",
        type=int,
        default=cfg.recall.vector_floor,
        help="Append missing top-N raw-vector candidates after fusion/rerank",
    )
    p_answer.add_argument(
        "--token-budget",
        type=int,
        default=cfg.recall.token_budget,
        help=(
            "Hard cap on the total (estimated) text tokens of the memories fed to the answer LLM"
        ),
    )
    _add_validity_recall_flags(p_answer)
    p_answer.add_argument("--json", action="store_true", help="JSON output")
    p_answer.add_argument(
        "--tenant",
        default=cfg.recall.tenant,
        help="Scope every recall to this tenant (default: recall.tenant / MNEMOSTACK_TENANT). Over a multi-tenant collection an unscoped recall fails.",
    )
    p_answer.add_argument(
        "--allow-cross-tenant",
        action="store_true",
        help="Allow an UNSCOPED recall over a multi-tenant collection (no effect while a tenant is set via --tenant / recall.tenant / MNEMOSTACK_TENANT). Also MNEMOSTACK_ALLOW_CROSS_TENANT. Tooling inside the trust boundary; not a security control.",
    )
    p_answer.set_defaults(_llm_host=cfg.llm.host, _llm_timeout=cfg.llm.timeout)
    p_answer.set_defaults(
        _quant_rescore=cfg.vector.quantization_rescore,
        _quant_oversampling=cfg.vector.quantization_oversampling,
        _hnsw_ef=cfg.vector.hnsw_ef,
    )
    p_answer.set_defaults(func=cmd_answer)

    p_index = sub.add_parser("index", parents=[common], help="Index files into vector store")
    p_index.add_argument("path", help="File or directory to index")
    p_index.add_argument("--quotas-file", default=None, help=_quotas_file_help)
    p_index.add_argument(
        "--tenant",
        default=None,
        metavar="ID",
        help=(
            "Index this corpus under a tenant: chunk ids and payloads are "
            "scoped to it, so the ids match what the same document written "
            "through the authenticated remote surface produces, and "
            "--prune/--refresh-payloads manage those points (default: "
            "unscoped / single-tenant)"
        ),
    )
    p_index.add_argument(
        "--chunk-size", type=int, default=cfg.vector.chunk_size, help="Chunk size in chars"
    )
    p_index.add_argument(
        "--window-size",
        type=int,
        default=cfg.vector.window_size,
        help="Adjacent chunks to concatenate into overlapping context chunks (1 disables)",
    )
    p_index.add_argument(
        "--code",
        action="store_true",
        help=(
            "Also index source-code files (common languages by extension), "
            "chunked at top-level definition boundaries instead of fixed "
            "character windows. Code chunks carry language/symbol metadata "
            "and a code_tokens payload field with identifier subtokens "
            "(camelCase/snake_case split). Boundary detection is heuristic: a "
            "missed boundary degrades to plain character chunking, never "
            "worse. Prose files (.md/.txt) keep the classic chunker."
        ),
    )
    p_index.add_argument("--recreate", action="store_true", help="Drop existing collection")
    p_index.add_argument(
        "--enrich",
        default=None,
        help=(
            "Dotted path 'package.module:function' to a payload enricher: called "
            "with each chunk as an IngestItem, returns a dict merged into the "
            "chunk payload (fail-open; cannot override text/source/offset)"
        ),
    )
    p_index.add_argument(
        "--refresh-payloads",
        action="store_true",
        help=(
            "Rewrite payloads of already-indexed chunks in place, without "
            "re-embedding — applies --enrich output and other new payload "
            "fields to existing points"
        ),
    )
    p_index.add_argument(
        "--prune",
        action="store_true",
        help=(
            "After indexing, delete stale chunks of the indexed files — points whose "
            "ids the files no longer produce (edits shifted offsets, documents shrank). "
            "Scoped to this indexing root: other sources, same-named files indexed "
            "from other roots, and chunks indexed by versions that did not record a "
            "root are not touched."
        ),
    )
    p_index.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip the confirmation prompt for --recreate",
    )
    p_index.set_defaults(func=cmd_index)

    p_index_md = sub.add_parser(
        "index-markdown",
        parents=[common],
        help="Index a markdown folder: frontmatter -> filters, links -> graph edges",
    )
    p_index_md.add_argument("path", help="Markdown file or directory to index")
    p_index_md.add_argument(
        "--tenant",
        default=None,
        metavar="ID",
        help=(
            "Index this corpus under a tenant: chunk ids, payloads, and graph "
            "nodes/edges are scoped to it, so authenticated multi-tenant recall "
            "sees only its own markdown (default: unscoped / single-tenant)"
        ),
    )
    p_index_md.add_argument(
        "--quotas-file",
        default=None,
        help="Quota store to enforce the tenant's max-points limit (default: "
        "$MNEMOSTACK_QUOTAS_FILE or ~/.config/mnemostack/quotas.json)",
    )
    p_index_md.add_argument(
        "--index-root",
        default=None,
        metavar="DIR",
        help=(
            "Corpus root for a single-file refresh; source paths become relative "
            "to it so `index-markdown vault/sub/a.md --index-root vault` updates "
            "the same chunks as the directory index (default: the file's parent)"
        ),
    )
    p_index_md.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Target chars per chunk; the markdown chunker splits on headers (default 1200)",
    )
    p_index_md.add_argument(
        "--memgraph-uri",
        default=cfg.graph.uri,
        help=(
            "Memgraph/Neo4j bolt URI to write wikilink/markdown-link edges "
            "(File -[LINKS_TO]-> File); omit to index chunks + frontmatter only"
        ),
    )
    p_index_md.add_argument(
        "--graph-timeout",
        type=float,
        default=cfg.graph.timeout,
        help="Graph connection timeout in seconds (default 5.0)",
    )
    p_index_md.add_argument("--recreate", action="store_true", help="Drop existing collection")
    p_index_md.add_argument(
        "--prune",
        action="store_true",
        help="After indexing, delete stale chunks the files no longer produce (per index root)",
    )
    p_index_md.add_argument(
        "--yes", "-y", action="store_true", help="Skip the confirmation prompt for --recreate"
    )
    p_index_md.add_argument(
        "--watch",
        action="store_true",
        help="After the initial index, keep watching the folder and sync changes "
        "incrementally (add/modify/delete). Requires a directory. Ctrl+C to stop.",
    )
    p_index_md.add_argument(
        "--watch-debounce",
        type=float,
        default=0.5,
        help="Quiet window (seconds) to coalesce rapid file events under --watch (default 0.5)",
    )
    p_index_md.add_argument(
        "--watch-poll-interval",
        type=float,
        default=1.0,
        help="Polling interval (seconds) when the watchdog extra isn't installed (default 1.0)",
    )
    p_index_md.set_defaults(func=cmd_index_markdown)

    p_feedback = sub.add_parser(
        "feedback",
        help="Record explicit feedback for stateful recall learning",
    )
    p_feedback.add_argument("hit_id", help="Memory/result id the feedback refers to")
    p_feedback.add_argument(
        "--signal",
        required=True,
        choices=["useful", "irrelevant", "clicked"],
        help="Feedback signal",
    )
    p_feedback.add_argument("--query", default=None, help="Original query")
    p_feedback.add_argument(
        "--query-type",
        default=None,
        help="Explicit query type override (otherwise inferred from --query)",
    )
    p_feedback.add_argument(
        "--source",
        default=None,
        help="Single retriever/source label",
    )
    p_feedback.add_argument(
        "--source-list",
        action="append",
        default=[],
        help="Retriever/source label; can be given multiple times",
    )
    p_feedback.add_argument(
        "--reward",
        type=float,
        default=None,
        help="Optional reward override in [0, 1]",
    )
    p_feedback.add_argument(
        "--state-path",
        default=os.environ.get("MNEMOSTACK_STATE_PATH") or default_state_path(),
        help="Pipeline state file path",
    )
    p_feedback.add_argument(
        "--tenant",
        default=cfg.recall.tenant,
        metavar="ID",
        help="Record the feedback into this tenant's learning-state partition "
        "(default: recall.tenant / MNEMOSTACK_TENANT, else unscoped) — the "
        "same partition the scoped search/answer read",
    )
    p_feedback.add_argument("--json", action="store_true", help="JSON output")
    p_feedback.set_defaults(func=cmd_feedback)

    p_mcp = sub.add_parser(
        "mcp-serve",
        parents=[common],
        help="Run MCP server (stdio or authenticated HTTP). Requires: pip install 'mnemostack[mcp]'",
    )
    p_mcp.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p_mcp.add_argument("--host", default="127.0.0.1", help="HTTP MCP listen address")
    p_mcp.add_argument("--port", type=int, default=8001, help="HTTP MCP listen port")
    p_mcp.add_argument("--llm", default=cfg.llm.provider, help="LLM provider for answer generation")
    p_mcp.add_argument(
        "--llm-model",
        default=cfg.llm.model,
        help="LLM model override (default: provider default or config value)",
    )
    p_mcp.add_argument(
        "--memgraph-uri",
        default=cfg.graph.uri,
        help="Memgraph URI to enable graph tools (e.g. bolt://localhost:7687)",
    )
    p_mcp.add_argument(
        "--graph-timeout",
        type=float,
        default=cfg.graph.timeout,
        help="Memgraph connection timeout in seconds (default 5.0)",
    )
    p_mcp.add_argument(
        "--bm25-path",
        action="append",
        default=list(cfg.recall.bm25_paths),
        help="Directory/file to index for the BM25 retriever (can be given multiple times)",
    )
    p_mcp.add_argument(
        "--state-path",
        default=os.environ.get("MNEMOSTACK_STATE_PATH") or default_state_path(),
        help="Pipeline state file path for feedback",
    )
    p_mcp.add_argument(
        "--access-bonus-max",
        type=float,
        default=None,
        help=(
            "Ceiling on the freshness stage's access bonus (default 0.25, "
            "clamped to 1.0). 0 removes the access signal from ranking. "
            "Env: MNEMOSTACK_ACCESS_BONUS_MAX"
        ),
    )
    p_mcp.add_argument(
        "--vector-floor",
        type=int,
        default=cfg.recall.vector_floor,
        help="Append missing top-N raw-vector candidates after fusion/rerank",
    )
    p_mcp.add_argument(
        "--rerank-mode",
        choices=sorted(RERANK_MODES),
        default=cfg.recall.rerank_mode,
        help="LLM reranker contract: relevant_only returns a subset, full_reorder ranks all",
    )
    p_mcp.add_argument(
        "--token-budget",
        type=int,
        default=cfg.recall.token_budget,
        help="Default recall token budget for search/answer tool calls",
    )
    p_mcp.add_argument(
        "--auth",
        action="store_true",
        help=(
            "Run the MCP server as an authenticated tenant: tools require the "
            "key's scope and recall is scoped to its tenant. Provide the key with "
            "--api-key or MNEMOSTACK_API_KEY. Issue keys with `mnemostack keys add`"
        ),
    )
    p_mcp.add_argument(
        "--api-key",
        default=None,
        help="Service key the MCP process runs as (or set MNEMOSTACK_API_KEY)",
    )
    p_mcp.add_argument(
        "--keys-file",
        default=None,
        help="Service-key store path (default: $MNEMOSTACK_KEYS_FILE or ~/.config/mnemostack/keys.json)",
    )
    p_mcp.add_argument(
        "--quotas-file",
        default=None,
        help=(
            "Tenant quota store the remember tool enforces (default: "
            "$MNEMOSTACK_QUOTAS_FILE or the standard path). Point it at the "
            "SAME file `serve --quotas-file` uses so MCP writes obey the "
            "same per-tenant caps as HTTP writes."
        ),
    )
    p_mcp.add_argument(
        "--tenant",
        default=cfg.recall.tenant,
        help="Scope every recall to this tenant (default: recall.tenant / MNEMOSTACK_TENANT). Over a multi-tenant collection an unscoped recall fails.",
    )
    p_mcp.add_argument(
        "--allow-cross-tenant",
        action="store_true",
        help="Allow an UNSCOPED recall over a multi-tenant collection (no effect while a tenant is set via --tenant / recall.tenant / MNEMOSTACK_TENANT). Also MNEMOSTACK_ALLOW_CROSS_TENANT. Tooling inside the trust boundary; not a security control.",
    )
    p_mcp.set_defaults(_llm_host=cfg.llm.host, _llm_timeout=cfg.llm.timeout)
    p_mcp.set_defaults(
        _quant_rescore=cfg.vector.quantization_rescore,
        _quant_oversampling=cfg.vector.quantization_oversampling,
        _hnsw_ef=cfg.vector.hnsw_ef,
    )
    p_mcp.set_defaults(func=cmd_mcp_serve)

    p_init = sub.add_parser(
        "init", help="Create an example config file at ~/.config/mnemostack/config.yaml"
    )
    p_init.add_argument("--path", default=None, help="Custom config path")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config")
    p_init.set_defaults(func=cmd_init)

    p_config = sub.add_parser("config", help="Show currently resolved config")
    p_config.add_argument(
        "--config", default=None, help="Explicit config path (overrides defaults)"
    )
    p_config.set_defaults(func=cmd_config_show)

    def _add_server_recall_flags(
        parser: argparse.ArgumentParser, *, graph_uri_fallback: str | None = None
    ) -> None:
        parser.add_argument(
            "--memgraph-uri",
            # `is None`, not `or`: the config layer keeps an explicitly empty
            # MNEMOSTACK_GRAPH_URI= as "" (graph off), and `or` would re-expand
            # that to the localhost default, silently re-enabling what the
            # operator just disabled. Only a never-configured graph gets the
            # documented server default.
            default=cfg.graph.uri if cfg.graph.uri is not None else graph_uri_fallback,
            help='Memgraph bolt URI for the graph retriever ("" disables graph)',
        )
        parser.add_argument(
            "--graph-timeout",
            type=float,
            default=cfg.graph.timeout,
            help="Memgraph connection timeout in seconds (default 5.0)",
        )
        parser.add_argument(
            "--bm25-path",
            action="append",
            default=list(cfg.recall.bm25_paths),
            help="Directory/file to index for the BM25 retriever (can be given multiple times)",
        )
        parser.add_argument(
            "--state-path",
            default=os.environ.get("MNEMOSTACK_STATE_PATH") or default_state_path(),
            help="Pipeline state file path",
        )
        parser.add_argument(
            "--auto-record-ior",
            action="store_true",
            help="Record returned recall ids for inhibition-of-return state",
        )
        parser.add_argument(
            "--retry-on-weak",
            action="store_true",
            help=(
                "Ask a nearly-empty recall again in other words: paraphrase with "
                "the answer LLM and merge one more round. Each variant repeats the "
                "caller's own recall, reranker included, so a weak recall costs up "
                "to 3 LLM calls (1 paraphrase + 1 rerank per variant) and 2 extra "
                "retrieval rounds. Env: MNEMOSTACK_RETRY_ON_WEAK"
            ),
        )
        parser.add_argument(
            "--retry-weak-below",
            type=int,
            default=None,
            help=(
                "How few results count as weak (default 1: only a recall that returned "
                "nothing at all). Also settable as MNEMOSTACK_RETRY_WEAK_BELOW."
            ),
        )
        parser.add_argument(
            "--record-access",
            action="store_true",
            help=(
                "Stamp access_count/last_accessed on every point a recall returns "
                "(reinforcement for the freshness stage). Turns reads into writes; "
                "best-effort and fail-open. Env: MNEMOSTACK_RECORD_ACCESS"
            ),
        )
        parser.add_argument(
            "--access-bonus-max",
            type=float,
            default=None,
            help=(
                "Ceiling on the freshness stage's access bonus (default 0.25, "
                f"clamped to {MAX_ACCESS_BONUS_MAX}). 0 removes the access signal from "
                "ranking entirely — use it if your clients stamp last_accessed "
                "themselves and you do not want it steering rank. "
                "Env: MNEMOSTACK_ACCESS_BONUS_MAX"
            ),
        )
        parser.add_argument(
            "--vector-floor",
            type=int,
            default=cfg.recall.vector_floor,
            help="Append missing top-N raw-vector candidates after fusion/rerank",
        )
        parser.add_argument(
            "--rerank-mode",
            choices=sorted(RERANK_MODES),
            default=cfg.recall.rerank_mode,
            help="LLM reranker contract: relevant_only returns a subset, full_reorder ranks all",
        )
        parser.add_argument(
            "--token-budget",
            type=int,
            default=cfg.recall.token_budget,
            help="Server-wide default recall token budget; per-request token_budget overrides it",
        )
        parser.add_argument(
            "--tenant",
            default=cfg.recall.tenant,
            help="Scope every recall to this tenant (default: recall.tenant / MNEMOSTACK_TENANT). Over a multi-tenant collection an unscoped recall fails.",
        )
        parser.add_argument(
            "--allow-cross-tenant",
            action="store_true",
            help="Allow an UNSCOPED recall over a multi-tenant collection (no effect while a tenant is set via --tenant / recall.tenant / MNEMOSTACK_TENANT). Also MNEMOSTACK_ALLOW_CROSS_TENANT. Tooling inside the trust boundary; not a security control.",
        )
        parser.set_defaults(
            _quant_rescore=cfg.vector.quantization_rescore,
            _quant_oversampling=cfg.vector.quantization_oversampling,
            _hnsw_ef=cfg.vector.hnsw_ef,
        )
        parser.add_argument(
            "--llm",
            default=cfg.llm.provider,
            help="LLM provider for answers and LLM reranking (use 'none' to disable)",
        )
        parser.add_argument(
            "--llm-model",
            default=cfg.llm.model,
            help="LLM model override (default: provider default or config value)",
        )
        parser.set_defaults(_llm_host=cfg.llm.host, _llm_timeout=cfg.llm.timeout)

    p_serve = sub.add_parser(
        "serve",
        parents=[common],
        help="Run HTTP API (FastAPI). Requires: pip install 'mnemostack[server]'",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Port (default 8000)")
    _add_server_recall_flags(p_serve, graph_uri_fallback="bolt://localhost:7687")
    p_serve.add_argument(
        "--qdrant-health-timeout",
        type=int,
        default=cfg.vector.health_timeout,
        help="Qdrant timeout (seconds) for /healthz, /readyz, /status probes (default 2)",
    )
    p_serve.add_argument(
        "--auth",
        action="store_true",
        help=(
            "Require a service key on /recall /answer /feedback (default-deny); "
            "the key resolves the tenant + scopes. Issue keys with `mnemostack keys add`"
        ),
    )
    p_serve.add_argument(
        "--keys-file",
        default=None,
        help="Service-key store path (default: $MNEMOSTACK_KEYS_FILE or ~/.config/mnemostack/keys.json)",
    )
    p_serve.add_argument(
        "--quotas-file",
        default=None,
        help=(
            "Quota store for per-tenant request rate limits (--auth only; a tenant's "
            "max_rps is enforced). Default: $MNEMOSTACK_QUOTAS_FILE or "
            "~/.config/mnemostack/quotas.json"
        ),
    )
    p_serve.add_argument(
        "--reload", action="store_true", help="Enable uvicorn auto-reload (dev only)"
    )
    p_serve.set_defaults(func=cmd_serve)

    p_inspect = sub.add_parser(
        "inspect",
        parents=[common],
        help="Run the read-only web inspector (operator console). Requires [server]",
    )
    p_inspect.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    p_inspect.add_argument("--port", type=int, default=8100, help="Port (default 8100)")
    _add_server_recall_flags(p_inspect)
    p_inspect.add_argument(
        "--qdrant-health-timeout",
        type=int,
        default=cfg.vector.health_timeout,
        help="Qdrant reachability-probe timeout (s) for the inspector (default from config)",
    )
    p_inspect.add_argument(
        "--auth",
        action="store_true",
        help=(
            "Admin console: require an admin service key on every /api call and "
            "unlock key/quota management (issue/revoke keys, set/remove quotas). "
            "Without it the inspector is a read-only data browser."
        ),
    )
    p_inspect.add_argument(
        "--keys-file",
        default=None,
        help="Service-key store path (default: $MNEMOSTACK_KEYS_FILE or ~/.config/mnemostack/keys.json)",
    )
    p_inspect.add_argument(
        "--quotas-file",
        default=None,
        help="Quota store path (default: $MNEMOSTACK_QUOTAS_FILE or ~/.config/mnemostack/quotas.json)",
    )
    p_inspect.set_defaults(func=cmd_inspect)

    p_graph_migrate = sub.add_parser(
        "graph-migrate-current",
        help="Backfill legacy NULL graph validity markers to 'current'",
    )
    p_graph_migrate.add_argument(
        "--memgraph-uri",
        default=cfg.graph.uri or "bolt://localhost:7687",
        help="Memgraph bolt URI (default bolt://localhost:7687)",
    )
    p_graph_migrate.add_argument(
        "--dry-run",
        action="store_true",
        help="Only count graph items that would be updated",
    )
    p_graph_migrate.add_argument(
        "--timeout",
        type=float,
        default=cfg.graph.timeout,
        help="Memgraph connection timeout in seconds (default 5.0)",
    )
    p_graph_migrate.set_defaults(func=cmd_graph_migrate_current)

    return p


def _server_config_from_args(
    args: argparse.Namespace, *, graph_health_timeout: float | None = None
) -> ServerConfig:
    from mnemostack.server import ServerConfig, _env_bool, _env_int

    _schema_text, _schema_ts, _schema_fmt = _payload_schema()
    # CLI wins, env fills in, the default is last — the flag defaults to
    # None precisely so "not passed" is distinguishable from "passed 1".
    # Without this, `MNEMOSTACK_RETRY_WEAK_BELOW` worked only for the
    # programmatic-ASGI deployment and was silently ignored by `serve`,
    # which is the entry point the documentation points at first.
    # Explicit flag beats env. Bounds are ServerConfig's to apply, not this
    # call site's — a knob clamped at each entry point is a rule stated three
    # times, and library callers would get none of them.
    _access_bonus_max = resolve_access_bonus_max(getattr(args, "access_bonus_max", None))
    _weak_below = getattr(args, "retry_weak_below", None)
    _weak_below = (
        max(1, int(_weak_below))
        if _weak_below is not None
        else _env_int("MNEMOSTACK_RETRY_WEAK_BELOW", 1)
    )
    return ServerConfig(
        provider_name=args.provider,
        secret_policy=getattr(args, "secret_policy", "off"),
        embedding_model=_embedding_model(args),
        ollama_host=getattr(args, "ollama_host", None),
        embedding_timeout=getattr(args, "embedding_timeout", None),
        llm_name=args.llm,
        llm_model=_llm_model(args),
        collection=args.collection,
        qdrant_url=args.qdrant,
        graph_uri=args.memgraph_uri,
        llm_host=getattr(args, "_llm_host", None),
        llm_timeout=getattr(args, "_llm_timeout", None),
        default_tenant=normalize_tenant(getattr(args, "tenant", None)),
        allow_cross_tenant=_allow_cross_tenant(args),
        quantization_rescore=getattr(args, "_quant_rescore", None),
        quantization_oversampling=getattr(args, "_quant_oversampling", None),
        hnsw_ef=getattr(args, "_hnsw_ef", None),
        graph_user=_graph_auth(args)["user"],
        graph_password=_graph_auth(args)["password"],
        graph_database=_graph_auth(args)["database"],
        graph_timeout=args.graph_timeout,
        graph_health_timeout=(
            ServerConfig.graph_health_timeout if graph_health_timeout is None else graph_health_timeout
        ),
        qdrant_health_timeout=args.qdrant_health_timeout,
        bm25_paths=list(args.bm25_path) if args.bm25_path else None,
        vector_floor=max(0, int(args.vector_floor)),
        overall_deadline=getattr(args, "_overall_deadline", None),
        arm_depth=getattr(args, "_arm_depth", None),
        remote_window_size=getattr(args, "_remote_window_size", 1),
        on_retracted=getattr(args, "_on_retracted", "reactivate"),
        rerank_mode=args.rerank_mode,
        reranker_backend=getattr(args, "_reranker_backend", "llm"),
        decisions_model=getattr(args, "_decisions_model", DEFAULT_DECISIONS_MODEL),
        token_budget=_effective_token_budget(args),
        state_path=args.state_path,
        auto_record_ior=(
            getattr(args, "auto_record_ior", False) or _env_bool("MNEMOSTACK_AUTO_RECORD_IOR")
        ),
        # Hand-built namespaces may predate optional flags.
        record_access=(
            getattr(args, "record_access", False) or _env_bool("MNEMOSTACK_RECORD_ACCESS")
        ),
        access_bonus_max=_access_bonus_max,
        retry_on_weak=(
            getattr(args, "retry_on_weak", False) or _env_bool("MNEMOSTACK_RETRY_ON_WEAK")
        ),
        retry_weak_below=_weak_below,
        # Honor MNEMOSTACK_AUTH_ENABLED too: cmd_serve builds ServerConfig
        # explicitly (never from_env), so without this the documented env toggle
        # would silently leave the endpoints unauthenticated.
        auth_enabled=getattr(args, "auth", False) or _env_bool("MNEMOSTACK_AUTH_ENABLED"),
        keys_file=getattr(args, "keys_file", None),
        quotas_file=getattr(args, "quotas_file", None),
        text_key=_schema_text,
        timestamp_key=_schema_ts,
        timestamp_format=_schema_fmt,
        **_timestamp_index_kwargs(),
        text_search=_text_search_mode(),
        resolve_roots=[
            p for p in os.environ.get("MNEMOSTACK_RESOLVE_ROOTS", "").split(os.pathsep) if p
        ],
    )


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the FastAPI HTTP server."""
    try:
        import uvicorn

        from mnemostack.server import build_app
    except ImportError as exc:
        print(
            f"error: server extra not installed ({exc}). Install with: "
            "pip install 'mnemostack[server]'",
            file=sys.stderr,
        )
        return 2

    cfg = _server_config_from_args(args)
    app = build_app(cfg)

    if args.host == "0.0.0.0":
        auth_state = (
            "protected routes require service keys; public probes remain open"
            if cfg.auth_enabled
            else "the API is unauthenticated"
        )
        print(
            f"warning: binding to 0.0.0.0 exposes all interfaces ({auth_state})",
            file=sys.stderr,
        )

    print(f"mnemostack serve: http://{args.host}:{args.port}")
    print(f"  provider:   {cfg.provider_name}")
    if cfg.embedding_model:
        print(f"  embed model: {cfg.embedding_model}")
    if cfg.llm_model:
        print(f"  llm model:  {cfg.llm_model}")
    print(f"  collection: {cfg.collection}")
    print(f"  qdrant:     {cfg.qdrant_url}")
    print(f"  memgraph:   {cfg.graph_uri}")
    print(f"  state:      {cfg.state_path}")
    print(f"  auto IoR:   {cfg.auto_record_ior}")
    print(f"  access rec: {cfg.record_access}")
    print(f"  access bonus max: {cfg.access_bonus_max}")
    print(f"  weak retry: {cfg.retry_on_weak} (below {cfg.retry_weak_below})")
    print(f"  docs:       http://{args.host}:{args.port}/docs")
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
    return 0


def cmd_graph_migrate_current(args: argparse.Namespace) -> int:
    """Backfill legacy graph NULL validity markers to the explicit current marker."""
    from .graph.factory import make_graph_store

    store = make_graph_store(args.memgraph_uri, timeout=args.timeout, **_graph_auth(args))
    index_failures: list[tuple[str, str]] = []
    try:
        counts = store.backfill_current_markers(dry_run=args.dry_run)
        if not args.dry_run:
            index_failures = store.create_name_indexes()
    finally:
        store.close()

    action = "Would update" if args.dry_run else "Updated"
    print(f"{action} {counts['nodes']} node(s) and {counts['relationships']} relationship(s).")
    for statement, error in index_failures:
        print(f"warning: index not created ({error}): {statement}", file=sys.stderr)
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    """Create an example config file at the standard location."""
    target = Path(args.path).expanduser() if args.path else DEFAULT_CONFIG_PATHS[0]
    if target.exists() and not args.force:
        print(
            f"error: config already exists at {target} (use --force to overwrite)", file=sys.stderr
        )
        return 2
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(generate_example_config())
    print(f"Config written to {target}")
    print("Edit it and re-run `mnemostack health` to verify.")
    return 0


def cmd_config_show(args: argparse.Namespace) -> int:
    """Print the currently resolved config (file + env overrides)."""
    import yaml

    # --config names a file main()'s preflight never loaded: same clean error.
    try:
        cfg = Config.load(args.config)
    except (ValueError, TypeError) as e:
        print(f"error: invalid configuration: {e}", file=sys.stderr)
        return 2
    data = cfg.to_dict()
    if data.get("graph", {}).get("password"):
        data["graph"]["password"] = "[redacted]"
    print(yaml.safe_dump(data, default_flow_style=False, sort_keys=False))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Run the read-only web inspector (a memory operations console)."""
    try:
        import uvicorn

        from mnemostack.inspector import build_inspector_app
    except ImportError as exc:
        print(
            f"error: server extra not installed ({exc}). Install with: "
            "pip install 'mnemostack[server]'",
            file=sys.stderr,
        )
        return 2

    # The inspector uses --graph-timeout for its reachability probe as well.
    cfg = _server_config_from_args(args, graph_health_timeout=args.graph_timeout)
    app = build_inspector_app(cfg)
    admin = cfg.auth_enabled
    if args.host == "0.0.0.0":
        print(
            "warning: the inspector exposes memory contents"
            + (" and tenant administration (key/quota management)" if admin else "")
            + "; binding to 0.0.0.0 makes it reachable on all interfaces — keep it "
            "behind auth/TLS or bound to localhost",
            file=sys.stderr,
        )
    mode = "admin console — admin key required" if admin else "read-only"
    print(f"mnemostack inspect: http://{args.host}:{args.port}  ({mode})")
    print(f"  collection: {cfg.collection}")
    print(f"  qdrant:     {cfg.qdrant_url}")
    print(f"  memgraph:   {cfg.graph_uri}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def cmd_mcp_serve(args: argparse.Namespace) -> int:
    try:
        from .mcp import build_server
    except ImportError as e:
        print(
            f"error: MCP server requires fastmcp. Install with: pip install 'mnemostack[mcp]'\n{e}",
            file=sys.stderr,
        )
        return 2

    transport = getattr(args, "transport", "stdio")
    auth_enabled = args.auth or os.environ.get("MNEMOSTACK_AUTH_ENABLED", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    if transport == "http" and (not auth_enabled or args.api_key):
        print("error: HTTP MCP requires --auth and client Bearer keys; do not pass --api-key", file=sys.stderr)
        return 2
    if transport == "http" and not 1 <= getattr(args, "port", 8001) <= 65535:
        print("error: HTTP MCP port must be between 1 and 65535", file=sys.stderr)
        return 2
    _schema_text, _schema_ts, _schema_fmt = _payload_schema()
    mcp = build_server(
        secret_policy=getattr(args, "secret_policy", "off"),
        collection=args.collection,
        embedding_provider=args.provider,
        embedding_model=_embedding_model(args),
        ollama_host=getattr(args, "ollama_host", None),
        embedding_timeout=getattr(args, "embedding_timeout", None),
        llm_provider=args.llm,
        llm_model=_llm_model(args),
        llm_host=getattr(args, "_llm_host", None),
        llm_timeout=getattr(args, "_llm_timeout", None),
        default_tenant=normalize_tenant(getattr(args, "tenant", None)),
        allow_cross_tenant=_allow_cross_tenant(args),
        quantization_rescore=getattr(args, "_quant_rescore", None),
        quantization_oversampling=getattr(args, "_quant_oversampling", None),
        hnsw_ef=getattr(args, "_hnsw_ef", None),
        qdrant_host=args.qdrant,
        memgraph_uri=args.memgraph_uri,
        graph_user=_graph_auth(args)["user"],
        graph_password=_graph_auth(args)["password"],
        graph_database=_graph_auth(args)["database"],
        graph_timeout=args.graph_timeout,
        bm25_paths=list(args.bm25_path) if args.bm25_path else None,
        state_path=args.state_path,
        vector_floor=max(0, int(args.vector_floor)),
        overall_deadline=getattr(args, "_overall_deadline", None),
        arm_depth=getattr(args, "_arm_depth", None),
        remote_window_size=getattr(args, "_remote_window_size", 1),
        on_retracted=getattr(args, "_on_retracted", "reactivate"),
        rerank_mode=args.rerank_mode,
        reranker_backend=getattr(args, "_reranker_backend", "llm"),
        decisions_model=getattr(args, "_decisions_model", DEFAULT_DECISIONS_MODEL),
        token_budget=_effective_token_budget(args),
        # Honor the env toggles too (parity with serve / the MCP main()).
        auth_enabled=auth_enabled,
        api_key=(args.api_key or os.environ.get("MNEMOSTACK_API_KEY") or None) if transport == "stdio" else None,
        transport=transport,
        keys_file=args.keys_file,
        # getattr: programmatic callers construct bare Namespaces without
        # every parser default (the tier tests do exactly that).
        quotas_file=getattr(args, "quotas_file", None),
        # Same resolver as `serve`: the documented env var must not depend
        # on which command starts the server.
        access_bonus_max=resolve_access_bonus_max(getattr(args, "access_bonus_max", None)),
        text_key=_schema_text,
        timestamp_key=_schema_ts,
        timestamp_format=_schema_fmt,
        text_search=_text_search_mode(),
        resolve_roots=[
            p for p in os.environ.get("MNEMOSTACK_RESOLVE_ROOTS", "").split(os.pathsep) if p
        ],
    )
    if transport == "http":
        mcp.run(
            transport="http", host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8001), stateless_http=True, json_response=True,
        )
    else:
        mcp.run()
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else argv
    # `keys` and `quota` manage their own stores and need no stack config, so a
    # malformed unrelated config/env must not block managing a key or a quota.
    subcmd = next((a for a in raw if not a.startswith("-")), None)
    if subcmd in {"tenant-rm", "tenant-export"}:
        # Lifecycle commands only need vector/graph *defaults* from the config
        # (they never touch embedding/LLM/recall settings), but unlike `keys`
        # they DO benefit from the config's graph auth — so try the full load
        # first: a malformed unrelated value (e.g. MNEMOSTACK_TOKEN_BUDGET=notint)
        # must not block an emergency backup or offboarding.
        try:
            parser = build_parser()
        except Exception as e:  # noqa: BLE001
            # Fall back — but NEVER to destructive defaults: with the config
            # unreadable, the built-in http://localhost:6333/"mnemostack" seeds
            # could point tenant-rm --yes (or a trusted backup) at the wrong
            # store. Require the target to be named explicitly on the CLI.
            def _passed(flag: str) -> bool:
                return any(a == flag or a.startswith(flag + "=") for a in raw)

            missing = [f for f in ("--qdrant", "--collection") if not _passed(f)]
            # tenant-rm claims full removal, but with the config unreadable we
            # CAN'T see a graph configured in the config FILE — so require an
            # explicit graph decision (a URI, or --no-graph) rather than silently
            # skipping a graph that might exist. (--memgraph-uri's cfg-default is
            # None here since config_light built a bare Config.)
            if (
                subcmd == "tenant-rm"
                and not _passed("--memgraph-uri")
                and not _passed("--no-graph")
            ):
                missing.append("--memgraph-uri or --no-graph (config-file graph is invisible now)")
            if missing:
                print(
                    f"error: stack config failed to load ({e}); refusing to fall "
                    f"back to built-in defaults for {subcmd} — pass "
                    f"{' and '.join(missing)} explicitly (and graph credentials "
                    "via env if the graph is authenticated)",
                    file=sys.stderr,
                )
                return 2
            print(
                f"warning: stack config failed to load ({e}); using built-in "
                "defaults for everything not passed explicitly. Graph settings "
                "from the CONFIG FILE are invisible here — if it configures a "
                "graph, pass --memgraph-uri explicitly",
                file=sys.stderr,
            )
            parser = build_parser(config_light=True)
            # config_light built a bare Config() that skipped the graph-auth ENV
            # overrides, so re-apply them: an authenticated Memgraph must still
            # receive its credentials (else graph deletion fails and the sweep
            # proceeds, reporting removal while graph records survive).
            parser.set_defaults(
                graph_user=os.environ.get("MNEMOSTACK_GRAPH_USER") or None,
                graph_password=os.environ.get("MNEMOSTACK_GRAPH_PASSWORD") or None,
                graph_database=os.environ.get("MNEMOSTACK_GRAPH_DATABASE") or None,
            )
    else:
        config_light = subcmd in {"keys", "quota"}
        if not config_light:
            # A config rejected at load (bad value, wrong type, malformed file):
            # the CLI's error convention, not a traceback. Only the load is
            # guarded, so a defect in build_parser still surfaces as one.
            try:
                Config.load()
            except (ValueError, TypeError) as e:
                print(f"error: invalid configuration: {e}", file=sys.stderr)
                return 2
        parser = build_parser(config_light=config_light)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (
        ProviderProbeError, EmbeddingSpaceError, CrossTenantRecallError, IngestPolicyError,
        DecisionsConfigError,
    ) as e:
        # Typed, operator-actionable refusals (dimension undiscoverable,
        # embedding spaces would mix) follow the CLI's error convention —
        # a clean message and exit 2, never a raw traceback.
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
