"""Copy a collection into a new embedding space and manage serving aliases."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable
from copy import copy
from threading import Event
from typing import Any

from qdrant_client import QdrantClient, models

from mnemostack.embeddings.profiles import EMBEDDING_SPACE_KEY
from mnemostack.embeddings.roles import (
    EmbeddingSpaceError,
    document_space_fingerprint_via,
    embed_documents_resilient,
    embed_query_via,
)
from mnemostack.vector import VectorStore
from mnemostack.vector.qdrant import TENANT_ID_KEY
from mnemostack.vector.sparse import SPARSE_TEXT_VECTOR, SparseTextEncoder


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


def run(
    source_store: VectorStore,
    target_store: VectorStore,
    provider: Any,
    *,
    text_key: str,
    batch_size: int,
    progress: Callable[[int, int], None] | None = None,
    cancel: Event | None = None,
) -> int:
    """Copy stored points, returning the number processed, including resumed IDs."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    def cancelled() -> bool:
        return cancel is not None and cancel.is_set()

    if cancelled():
        return 0

    # Pin a serving alias for the entire scroll and require a physical destination.
    source_store = copy(source_store)
    source_aliases = aliases(source_store.client)
    source_store.collection = source_aliases.get(source_store.collection, source_store.collection)
    if target_store.collection in aliases(target_store.client):
        raise ValueError("target must be a physical collection name")
    if source_store.collection == target_store.collection:
        raise ValueError("source and target must be different collections")

    source = source_store.client.get_collection(source_store.collection)
    sparse = (source.config.params.sparse_vectors or {}).get(SPARSE_TEXT_VECTOR)
    source_vectors = source.config.params.vectors
    distance = (
        source_vectors.distance if isinstance(source_vectors, models.VectorParams)
        else target_store.distance
    )
    dimension = provider.dimension
    fingerprint = document_space_fingerprint_via(provider)
    client = target_store.client
    target = target_store.collection
    if target_store.collection_exists():
        vectors = client.get_collection(target).config.params.vectors
        if not isinstance(vectors, models.VectorParams) or vectors.size != dimension:
            raise ValueError(f"target must have an unnamed dense vector of dimension {dimension}")
    elif not client.create_collection(
        collection_name=target,
        vectors_config=models.VectorParams(size=dimension, distance=distance),
        sparse_vectors_config={SPARSE_TEXT_VECTOR: sparse} if sparse is not None else None,
    ):
        raise RuntimeError("Qdrant did not create the target collection")

    if sparse is not None:
        target_store.ensure_sparse_space(require_backfilled=False)
    target_indexes = client.get_collection(target).payload_schema
    for field, index in source.payload_schema.items():
        schema = index.params or index.data_type
        existing = target_indexes.get(field)
        if existing is None or (existing.params or existing.data_type) != schema:
            client.create_payload_index(
                collection_name=target, field_name=field, field_schema=schema, wait=True,
            )

    total = source_store.count()
    done = 0
    if progress is not None:
        progress(done, total)
    offset = None
    while not cancelled():
        batch, offset = source_store.client.scroll(
            collection_name=source_store.collection, limit=batch_size, offset=offset,
            with_payload=True, with_vectors=False,
        )
        if not batch:
            break
        existing_points = client.retrieve(
            collection_name=target, ids=[point.id for point in batch],
            with_payload=[EMBEDDING_SPACE_KEY], with_vectors=False,
        )
        for point in existing_points:
            stamp = (point.payload or {}).get(EMBEDDING_SPACE_KEY)
            if stamp is not None and stamp != fingerprint:
                raise EmbeddingSpaceError(f"target point {point.id} has a different embedding space")
        existing_ids = {str(point.id) for point in existing_points}
        pending = [point for point in batch if str(point.id) not in existing_ids]
        texts = []
        for point in pending:
            value = (point.payload or {}).get(text_key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"source point {point.id} has no stored text in {text_key!r}")
            texts.append(value)
        if pending:
            embedded = embed_documents_resilient(provider, texts)
            if any(len(vector) != dimension for vector in embedded):
                raise RuntimeError("provider failed to embed all documents in the batch")
            if fingerprint is not None and document_space_fingerprint_via(provider) != fingerprint:
                raise EmbeddingSpaceError("embedding space changed during the batch")
            writes = []
            for point, vector in zip(pending, embedded, strict=True):
                payload = dict(point.payload or {})
                payload.pop(EMBEDDING_SPACE_KEY, None)
                if fingerprint is not None:
                    payload[EMBEDDING_SPACE_KEY] = fingerprint
                # Copy trusted stored ownership along with the rest of the payload.
                writes.append(models.PointStruct(id=point.id, vector=vector, payload=payload))
            client.upsert(collection_name=target, points=writes, wait=True)
        done += len(batch)
        if progress is not None:
            progress(done, total)
        if offset is None:
            break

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
            pass
    return done


def compare(
    questions: Iterable[str],
    source: tuple[VectorStore, Any],
    target: tuple[VectorStore, Any],
    k: int = 5,
) -> list[dict[str, Any]]:
    """Return side-by-side dense rankings using each side's query encoder."""
    if k < 1:
        raise ValueError("k must be positive")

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


def switch_alias(client: QdrantClient, alias: str, collection: str) -> None:
    alias, collection = alias.strip(), collection.strip()
    if not alias or not collection:
        raise ValueError("alias and collection must be non-empty")
    operations: list[models.AliasOperations] = []
    if alias in aliases(client):
        operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(
            alias_name=alias,
        )))
    operations.append(models.CreateAliasOperation(create_alias=models.CreateAlias(
        alias_name=alias, collection_name=collection,
    )))
    if not client.update_collection_aliases(change_aliases_operations=operations):
        raise RuntimeError("Qdrant did not update the collection alias")
