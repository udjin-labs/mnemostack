"""Copy a collection into a new embedding space and manage serving aliases."""

from __future__ import annotations

import errno
import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any
from urllib.parse import quote

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from mnemostack.embeddings.profiles import EMBEDDING_SPACE_KEY
from mnemostack.embeddings.roles import (
    EmbeddingSpaceError,
    document_space_fingerprint_via,
    embed_documents_resilient,
    embed_query_via,
    recall_space_error,
)
from mnemostack.vector import VectorStore
from mnemostack.vector.qdrant import TENANT_ID_KEY, _payload_selector
from mnemostack.vector.sparse import SPARSE_TEXT_VECTOR, SparseTextEncoder

_MIGRATION_KEY = "mnemostack_reembed"


def estimate(
    store: VectorStore,
    text_key: str,
    price_per_mtok: float | None = None,
    tokens_per_minute: float | None = None,
) -> dict[str, Any]:
    """Estimate migration volume, including points without a tenant."""
    if price_per_mtok is not None and (not math.isfinite(price_per_mtok) or price_per_mtok < 0):
        raise ValueError("price_per_mtok must be finite and non-negative")
    if tokens_per_minute is not None and (
        not math.isfinite(tokens_per_minute) or tokens_per_minute <= 0
    ):
        raise ValueError("tokens_per_minute must be finite and positive")
    tenants: Counter[str | None] = Counter()
    characters = 0
    for point in store.scroll(with_vectors=False, payload_keys=[text_key, TENANT_ID_KEY]):
        tenant = point.payload.get(TENANT_ID_KEY)
        tenants[tenant if isinstance(tenant, str) else None] += 1
        value = point.payload.get(text_key)
        if isinstance(value, str):
            characters += len(value)
    tokens = characters / 4
    unscoped = tenants.pop(None, 0)
    return {
        "points_per_tenant": dict(tenants),
        "unscoped_points": unscoped,
        "total_points": tenants.total() + unscoped,
        "characters": characters,
        "tokens": tokens,
        "cost": None if price_per_mtok is None else tokens / 1_000_000 * price_per_mtok,
        "minutes": None if tokens_per_minute is None else tokens / tokens_per_minute,
    }


class _SparseCancelled(Exception):
    """Stop sparse backfill at its batch callback."""


@dataclass(frozen=True)
class ReembedResult:
    processed: int
    skipped: int
    deleted: int = 0
    reembedded: int = 0
    payload_updated: int = 0


def run(
    source_store: VectorStore,
    target_store: VectorStore,
    provider: Any,
    *,
    text_key: str,
    batch_size: int,
    progress: Callable[[int, int], None] | None = None,
    cancel: Event | None = None,
    jobs_path: Path | None = None,
) -> ReembedResult:
    """Copy stored points and report copied or resumed points and missing text."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    def cancelled() -> bool:
        return cancel is not None and cancel.is_set()

    if cancelled():
        return ReembedResult(0, 0)

    # Pin a serving alias for the entire scroll and require a physical destination.
    source_store = copy(source_store)
    source_aliases = aliases(source_store.client)
    source_store.collection = source_aliases.get(source_store.collection, source_store.collection)
    if target_store.collection in aliases(target_store.client):
        raise ValueError("target must be a physical collection name")
    if source_store.collection == target_store.collection:
        raise ValueError("source and target must be different collections")

    with _target_lock(target_store.collection, jobs_path):
        return _copy_points(
            source_store, target_store, provider, text_key=text_key, batch_size=batch_size,
            progress=progress, cancelled=cancelled,
        )


class ReembedBusyError(RuntimeError):
    """Another operation holds the target lock."""


@contextmanager
def _target_lock(collection: str, jobs_path: Path | None) -> Iterator[None]:
    # Import lazily because the job runner also calls reembed.run.
    from mnemostack.jobs import _lock_file, default_jobs_path

    directory = (jobs_path if jobs_path is not None else default_jobs_path()).resolve().parent
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / f"reembed-{quote(collection, safe='')}.lock"
    with lock_path.open("a+b") as lock_file:
        try:
            _lock_file(lock_file.fileno())
        except OSError as e:
            if e.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise ReembedBusyError(
                    f"re-embed already running for target '{collection}', or alias update in progress"
                ) from e
            raise
        yield


def _copy_points(
    source_store: VectorStore,
    target_store: VectorStore,
    provider: Any,
    *,
    text_key: str,
    batch_size: int,
    progress: Callable[[int, int], None] | None,
    cancelled: Callable[[], bool],
) -> ReembedResult:
    source = source_store.client.get_collection(source_store.collection)
    sparse = (source.config.params.sparse_vectors or {}).get(SPARSE_TEXT_VECTOR)
    source_vectors = source.config.params.vectors
    dimension = provider.dimension
    fingerprint = document_space_fingerprint_via(provider)
    if not fingerprint:
        raise EmbeddingSpaceError("re-embed requires a provider with an embedding-space fingerprint")
    client = target_store.client
    target = target_store.collection
    provenance = {
        "source_collection": source_store.collection,
        "target_space": fingerprint,
    }
    if cancelled():
        return ReembedResult(0, 0)
    if not target_store.collection_exists():
        try:
            created = client.create_collection(
                collection_name=target,
                vectors_config=(
                    source_vectors.model_copy(update={"size": dimension})
                    if isinstance(source_vectors, models.VectorParams)
                    else models.VectorParams(size=dimension, distance=target_store.distance)
                ),
                hnsw_config=models.HnswConfigDiff.model_validate(
                    source.config.hnsw_config.model_dump(
                        include=set(models.HnswConfigDiff.model_fields),
                    )
                ),
                quantization_config=source.config.quantization_config,
                replication_factor=source.config.params.replication_factor,
                write_consistency_factor=source.config.params.write_consistency_factor,
                shard_number=source.config.params.shard_number,
                sparse_vectors_config={SPARSE_TEXT_VECTOR: sparse} if sparse is not None else None,
                metadata={_MIGRATION_KEY: provenance},
            )
        except (ValueError, UnexpectedResponse) as e:
            # Local and remote Qdrant can reject a concurrent create differently.
            if "already exists" not in str(e).lower() and not (
                isinstance(e, UnexpectedResponse) and e.status_code == 409
            ):
                raise
            created = False
        if not created and not target_store.collection_exists():
            raise RuntimeError("Qdrant did not create the target collection")
        if target in aliases(client):
            raise ValueError("target must be a physical collection name")

    target_info = client.get_collection(target)
    marker = (target_info.config.metadata or {}).get(_MIGRATION_KEY)
    if not isinstance(marker, dict) or any(marker.get(k) != v for k, v in provenance.items()):
        raise ValueError("target has no matching re-embed provenance")
    vectors = target_info.config.params.vectors
    if not isinstance(vectors, models.VectorParams) or vectors.size != dimension:
        raise ValueError(f"target must have an unnamed dense vector of dimension {dimension}")

    def mark_completed(completed: bool, skipped: int | None = None) -> None:
        metadata = {**provenance, "completed": completed}
        if skipped is not None:
            metadata["skipped"] = skipped
        if not client.update_collection(
            collection_name=target,
            metadata={_MIGRATION_KEY: metadata},
        ):
            raise RuntimeError("Qdrant did not update the re-embed provenance")

    if marker.get("completed") is True:
        mark_completed(False)
    if sparse is not None:
        target_store.ensure_sparse_space(require_backfilled=False)
    target_indexes = target_info.payload_schema
    for field, index in source.payload_schema.items():
        schema = index.params or index.data_type
        target_index = target_indexes.get(field)
        if target_index is None or (target_index.params or target_index.data_type) != schema:
            client.create_payload_index(
                collection_name=target, field_name=field, field_schema=schema, wait=True,
            )

    def batches(
        store: VectorStore, *, with_payload: bool = True,
    ) -> Iterable[list[models.Record]]:
        offset = None
        while not cancelled():
            points, offset = store.client.scroll(
                collection_name=store.collection, limit=batch_size, offset=offset,
                with_payload=with_payload, with_vectors=False,
            )
            if points:
                yield points
            if offset is None:
                break

    def text(point: models.Record) -> str | None:
        value = (point.payload or {}).get(text_key)
        return value if isinstance(value, str) and value.strip() else None

    def target_payload(point: models.Record) -> dict[str, Any]:
        return {**(point.payload or {}), EMBEDDING_SPACE_KEY: fingerprint}

    def upsert(points: list[models.Record], texts: list[str]) -> None:
        if not points:
            return
        embedded = embed_documents_resilient(provider, texts)
        if any(len(vector) != dimension for vector in embedded):
            raise RuntimeError("provider failed to embed all documents in the batch")
        if document_space_fingerprint_via(provider) != fingerprint:
            raise EmbeddingSpaceError("embedding space changed during the batch")
        client.upsert(
            collection_name=target, wait=True,
            points=[
                models.PointStruct(id=point.id, vector=vector, payload=target_payload(point))
                for point, vector in zip(points, embedded, strict=True)
            ],
        )

    def target_points(
        batch: list[models.Record], *, with_payload: bool | list[str],
    ) -> dict[str, models.Record]:
        points = client.retrieve(
            collection_name=target, ids=[point.id for point in batch],
            with_payload=with_payload, with_vectors=False,
        )
        for point in points:
            if (point.payload or {}).get(EMBEDDING_SPACE_KEY) != fingerprint:
                raise EmbeddingSpaceError(f"target point {point.id} has a different embedding space")
        return {str(point.id): point for point in points}

    total = source_store.count()
    done = 0
    skipped = 0
    if progress is not None:
        progress(done, total)
    for batch in batches(source_store):
        existing = target_points(batch, with_payload=_payload_selector([EMBEDDING_SPACE_KEY]))
        pending: list[models.Record] = []
        texts: list[str] = []
        for point in batch:
            value = text(point)
            if value is None:
                skipped += 1
            elif str(point.id) not in existing:
                pending.append(point)
                texts.append(value)
        upsert(pending, texts)
        done += len(batch)
        if progress is not None:
            progress(done, total)
    if cancelled():
        return ReembedResult(done - skipped, skipped)

    # Scroll both collections by ID, looking up each page in the other collection.
    # This bounds memory and handles source changes that occurred during the copy.
    done = skipped = deleted = reembedded = payload_updated = 0
    for batch in batches(source_store):
        existing = target_points(batch, with_payload=True)
        pending = []
        texts = []
        for point in batch:
            value = text(point)
            current = existing.get(str(point.id))
            if value is None:
                skipped += 1
                continue
            done += 1
            if current is None or text(current) != value:
                pending.append(point)
                texts.append(value)
            elif current.payload != target_payload(point):
                client.overwrite_payload(
                    collection_name=target, payload=target_payload(point),
                    points=[point.id], wait=True,
                )
                payload_updated += 1
        upsert(pending, texts)
        reembedded += len(pending)

    for batch in batches(target_store, with_payload=False):
        source_ids_with_text = {
            str(point.id)
            for point in source_store.client.retrieve(
                collection_name=source_store.collection, ids=[point.id for point in batch],
                with_payload=True, with_vectors=False,
            )
            if text(point) is not None
        }
        stale = [point.id for point in batch if str(point.id) not in source_ids_with_text]
        if stale:
            client.delete(collection_name=target, points_selector=stale, wait=True)
            deleted += len(stale)

    result = ReembedResult(done, skipped, deleted, reembedded, payload_updated)
    if sparse is not None and not cancelled():
        sparse_store = copy(target_store)
        sparse_store.sparse_text = True
        sparse_store.text_key = text_key
        sparse_store._sparse_encoder = SparseTextEncoder()

        def checkpoint(_: int) -> None:
            if cancelled():
                raise _SparseCancelled

        try:
            sparse_store.backfill_sparse_text(batch_size=batch_size, on_batch=checkpoint)
        except _SparseCancelled:
            return result
    if not cancelled():
        mark_completed(skipped == 0, skipped)
    return result


def compare(
    questions: Iterable[str],
    source: tuple[VectorStore, Any],
    target: tuple[VectorStore, Any],
    k: int = 5,
) -> list[dict[str, Any]]:
    """Return side-by-side dense rankings using each side's query encoder."""
    if k < 1:
        raise ValueError("k must be positive")

    target_store = copy(target[0])
    target_store.search_params = source[0].search_params
    target = (target_store, target[1])

    for side, (store, provider) in (("source", source), ("target", target)):
        if error := recall_space_error(store, provider):
            raise EmbeddingSpaceError(f"{side} collection '{store.collection}': {error}")

    def search(question: str, store: VectorStore, provider: Any) -> list[dict[str, Any]]:
        hits = store.search(
            embed_query_via(provider, question), limit=k, min_score=-math.inf,
            hide_invalidated=True,
        )
        return [{"id": hit.id, "text": hit.payload.get(store.text_key, "")} for hit in hits]

    return [
        {"question": question, "source": search(question, *source),
         "target": search(question, *target)}
        for question in questions
    ]


def aliases(client: QdrantClient) -> dict[str, str]:
    return {entry.alias_name: entry.collection_name for entry in client.get_aliases().aliases}


def _dimensions(config: models.CollectionConfig) -> dict[str, int]:
    vectors = config.params.vectors
    if isinstance(vectors, models.VectorParams):
        return {"": vectors.size}
    return {name: params.size for name, params in (vectors or {}).items()}


def switch_alias(
    client: QdrantClient, alias: str, collection: str, *,
    allow_dimension_change: bool = False, allow_incomplete: bool = False,
    jobs_path: Path | None = None,
) -> None:
    from mnemostack.jobs import has_reembed_job

    alias, collection = alias.strip(), collection.strip()
    if not alias or not collection:
        raise ValueError("alias and collection must be non-empty")
    if collection in aliases(client) or not client.collection_exists(collection):
        raise ValueError(f"target collection '{collection}' does not exist as a physical collection")
    metadata = client.get_collection(collection).config.metadata or {}
    managed = _MIGRATION_KEY in metadata
    if not managed:
        try:
            managed = has_reembed_job(collection, jobs_path)
        except Exception:
            # An unreadable jobs database cannot rule out an active re-embed.
            managed = True
    with (_target_lock(collection, jobs_path) if managed else nullcontext()):
        current_aliases = aliases(client)
        if collection in current_aliases or not client.collection_exists(collection):
            raise ValueError(f"target collection '{collection}' does not exist as a physical collection")
        current = current_aliases.get(alias)
        if not allow_incomplete or (current is not None and not allow_dimension_change):
            config = client.get_collection(collection).config
            metadata = config.metadata or {}
            if not allow_incomplete and _MIGRATION_KEY in metadata:
                marker = metadata[_MIGRATION_KEY]
                if (
                    not isinstance(marker, dict)
                    or marker.get("completed") is not True
                    or marker.get("skipped") != 0
                ):
                    raise ValueError("target re-embed is incomplete; use --allow-incomplete to override")
            if (
                not allow_dimension_change and current is not None
                and _dimensions(client.get_collection(current).config) != _dimensions(config)
            ):
                raise ValueError(
                    "target vector dimensions differ from the current alias target; "
                    "use --allow-dimension-change to override"
                )
        operations: list[models.AliasOperations] = []
        if current is not None:
            operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(
                alias_name=alias,
            )))
        operations.append(models.CreateAliasOperation(create_alias=models.CreateAlias(
            alias_name=alias, collection_name=collection,
        )))
        if not client.update_collection_aliases(change_aliases_operations=operations):
            raise RuntimeError("Qdrant did not update the collection alias")
