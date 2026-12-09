"""Re-embedding with a fake provider and in-memory Qdrant."""

from copy import copy
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient, models

from mnemostack import reembed
from mnemostack.embeddings.profiles import EMBEDDING_SPACE_KEY
from mnemostack.embeddings.roles import recall_space_error
from mnemostack.vector import VectorStore
from mnemostack.vector.sparse import SPARSE_TEXT_VECTOR


class FakeProvider:
    dimension = 3

    def __init__(self):
        self.batches = []
        self.queries = []

    def document_space_fingerprint(self):
        return "new-space"

    def embed_documents(self, texts):
        self.batches.append(texts)
        return [[float(len(text)), 0.0, 1.0] for text in texts]

    def embed_query(self, question):
        self.queries.append(question)
        return [1.0, 0.0, 0.0]


@pytest.fixture
def stores(monkeypatch, request):
    client = QdrantClient(":memory:")
    monkeypatch.setattr("mnemostack.vector.qdrant.QdrantClient", Mock(return_value=client))
    source = VectorStore("source", dimension=2, text_key="body")
    target = VectorStore("target", dimension=1, text_key="body")
    client.create_collection(
        source.collection, vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT),
        sparse_vectors_config={SPARSE_TEXT_VECTOR: models.SparseVectorParams()}
        if getattr(request, "param", False) else None,
    )
    client.upsert(source.collection, [
        models.PointStruct(id=11, vector=[1.0, 0.0], payload={
            "body": "first", "tenant_id": "alpha", EMBEDDING_SPACE_KEY: "old-space",
        }),
        models.PointStruct(id=33, vector=[0.0, 1.0], payload={"body": "second"}),
        models.PointStruct(id=51, vector=[2.0, 0.0], payload={
            "body": "the third", "tenant_id": "beta", "source": "notes",
            "invalidated_at": "2026-12-10T00:00:00Z",
        }),
    ])
    yield source, target
    client.close()


def test_estimate(stores):
    source, _ = stores
    source.scroll = Mock(wraps=source.scroll)
    result = reembed.estimate(source, "body", price_per_mtok=2, tokens_per_minute=2)
    source.scroll.assert_called_once_with(with_vectors=False, payload_keys=["body", "tenant_id"])
    assert result == {
        "points_per_tenant": {"alpha": 1, "beta": 1},
        "unscoped_points": 1, "total_points": 3, "characters": 20,
        "tokens": 5, "cost": 0.00001, "minutes": 2.5,
    }


def test_run_copies_payloads_and_indexes_and_resumes(stores, monkeypatch):
    source, target = stores
    client = source.client
    schemas = {
        "tenant_id": models.PayloadSchemaType.KEYWORD,
        "body": models.TextIndexParams(type=models.TextIndexType.TEXT, phrase_matching=True),
    }
    get_collection = client.get_collection
    create_index = Mock(return_value=None)

    def collection_info(name):
        info = get_collection(name)
        if name == "source":
            info.payload_schema = {
                field: models.PayloadIndexInfo(
                    data_type=schema if isinstance(schema, models.PayloadSchemaType)
                    else models.PayloadSchemaType.TEXT,
                    params=None if isinstance(schema, models.PayloadSchemaType) else schema,
                    points=3,
                )
                for field, schema in schemas.items()
            }
        return info

    monkeypatch.setattr(client, "get_collection", collection_info)
    monkeypatch.setattr(client, "create_payload_index", create_index)
    reembed.switch_alias(client, "live", source.collection)
    live = copy(source)
    live.collection = "live"

    provider = FakeProvider()
    progress = Mock()
    assert reembed.run(live, target, provider, text_key="body", batch_size=2, progress=progress) == 3
    assert progress.call_args_list == [((0, 3), {}), ((2, 3), {}), ((3, 3), {})]
    assert provider.batches == [["first", "second"], ["the third"]]
    assert [(call.kwargs["field_name"], call.kwargs["field_schema"])
            for call in create_index.call_args_list] == list(schemas.items())
    originals, _ = client.scroll(source.collection, with_vectors=False)
    copied, _ = client.scroll(target.collection, with_vectors=True)
    assert [point.id for point in copied] == [11, 33, 51]
    assert [point.vector for point in copied] == [[5, 0, 1], [6, 0, 1], [9, 0, 1]]
    assert [point.payload for point in copied] == [
        {**point.payload, EMBEDDING_SPACE_KEY: "new-space"} for point in originals
    ]
    assert recall_space_error(target, provider) is None

    provider.batches.clear()
    assert reembed.run(live, target, provider, text_key="body", batch_size=1) == 3
    assert provider.batches == []


def test_run_cancels_between_batches_then_resumes(stores):
    source, target = stores
    cancel = Event()
    provider = FakeProvider()

    def progress(done, total):
        assert total == 3
        if done == 1:
            cancel.set()

    assert reembed.run(
        source, target, provider, text_key="body", batch_size=1, progress=progress, cancel=cancel,
    ) == 1
    assert provider.batches == [["first"]]
    assert target.retrieve_existing_ids([11, 33, 51]) == {"11"}
    assert reembed.run(source, target, provider, text_key="body", batch_size=2) == 3
    assert provider.batches == [["first"], ["second"], ["the third"]]


@pytest.mark.parametrize("stores", [True], indirect=True)
def test_run_backfills_sparse_vectors(stores):
    source, target = stores
    reembed.run(source, target, FakeProvider(), text_key="body", batch_size=2)
    points, _ = target.client.scroll(target.collection, with_vectors=True)
    assert len(points) == 3
    assert all(SPARSE_TEXT_VECTOR in point.vector for point in points)


def test_switch_alias_is_atomic():
    client = Mock()
    client.get_aliases.return_value = SimpleNamespace(aliases=[
        SimpleNamespace(alias_name="live", collection_name="old"),
    ])
    assert reembed.aliases(client) == {"live": "old"}
    reembed.switch_alias(client, "live", "new")
    client.update_collection_aliases.assert_called_once_with(change_aliases_operations=[
        models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name="live")),
        models.CreateAliasOperation(create_alias=models.CreateAlias(
            alias_name="live", collection_name="new",
        )),
    ])
    client.delete_collection.assert_not_called()


def test_compare_uses_query_paths_and_returns_ranked_ids_and_texts(stores):
    source, target = stores
    new_provider = FakeProvider()
    old_provider = FakeProvider()
    old_provider.embed_query = Mock(return_value=[1.0, 0.0])
    reembed.run(source, target, new_provider, text_key="body", batch_size=2)
    result = reembed.compare(["which?"], (source, old_provider), (target, new_provider), k=2)
    old_provider.embed_query.assert_called_once_with("which?")
    assert new_provider.queries == ["which?"]
    assert result == [{
        "question": "which?",
        "source": [{"id": 11, "text": "first"}, {"id": 33, "text": "second"}],
        "target": [{"id": 33, "text": "second"}, {"id": 11, "text": "first"}],
    }]
