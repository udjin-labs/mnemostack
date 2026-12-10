"""Re-embedding with a fake provider and in-memory Qdrant."""

import sqlite3
from contextlib import closing
from copy import copy
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient, models

from mnemostack import reembed
from mnemostack.embeddings.profiles import EMBEDDING_SPACE_KEY
from mnemostack.embeddings.roles import EmbeddingSpaceError, recall_space_error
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
def stores(monkeypatch, request, tmp_path):
    monkeypatch.setenv("MNEMOSTACK_JOBS_FILE", str(tmp_path / "jobs.sqlite"))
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
    result = reembed.run(live, target, provider, text_key="body", batch_size=2, progress=progress)
    assert result == reembed.ReembedResult(3, 0)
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

    client.upsert(source.collection, [
        models.PointStruct(id=60, vector=[1.0, 0.0], payload={
            "body": "new write", EMBEDDING_SPACE_KEY: "another-source-space",
        }),
    ])
    provider.batches.clear()
    assert reembed.run(source, target, provider, text_key="body", batch_size=1) == (
        reembed.ReembedResult(4, 0)
    )
    assert provider.batches == [["new write"]]
    assert client.get_collection(target.collection).config.metadata == {
        "mnemostack_reembed": {
            "source_collection": "source", "target_space": "new-space", "completed": True, "skipped": 0,
        },
    }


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
    ) == reembed.ReembedResult(1, 0)
    assert provider.batches == [["first"]]
    assert target.retrieve_existing_ids([11, 33, 51]) == {"11"}
    with pytest.raises(ValueError, match="re-embed is incomplete"):
        reembed.switch_alias(target.client, "live", target.collection)
    reembed.switch_alias(target.client, "override", target.collection, allow_incomplete=True)
    assert reembed.run(source, target, provider, text_key="body", batch_size=2) == (
        reembed.ReembedResult(3, 0)
    )
    reembed.switch_alias(target.client, "live", target.collection)
    assert provider.batches == [["first"], ["second"], ["the third"]]


@pytest.mark.parametrize("existing", [False, True])
def test_run_requires_a_fingerprint(stores, existing):
    source, target = stores
    if existing:
        target.client.create_collection(
            target.collection,
            vectors_config=models.VectorParams(size=3, distance=models.Distance.DOT),
            metadata={"mnemostack_reembed": {"source_collection": "source", "target_space": None}},
        )
    provider = SimpleNamespace(dimension=3, embed_documents=Mock())
    with pytest.raises(EmbeddingSpaceError, match="requires .* embedding-space fingerprint"):
        reembed.run(source, target, provider, text_key="body", batch_size=2)
    assert target.collection_exists() is existing
    provider.embed_documents.assert_not_called()


def test_run_preserves_dense_storage_settings(stores, monkeypatch):
    source, target = stores
    client = source.client
    quantization = models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True),
    )
    params = models.VectorParams(
        size=2, distance=models.Distance.DOT, on_disk=True,
        hnsw_config=models.HnswConfigDiff(m=24, on_disk=True), quantization_config=quantization,
    )
    get_collection = client.get_collection

    def collection_info(name):
        info = get_collection(name)
        if name == source.collection:
            info.config.params.vectors = params
            info.config.params.replication_factor = 3
            info.config.params.write_consistency_factor = 2
            info.config.params.shard_number = 4
            info.config.hnsw_config.m = 32
            info.config.quantization_config = quantization
        return info

    create_collection = Mock(wraps=client.create_collection)
    monkeypatch.setattr(client, "get_collection", collection_info)
    monkeypatch.setattr(client, "create_collection", create_collection)
    reembed.run(source, target, FakeProvider(), text_key="body", batch_size=2)
    settings = create_collection.call_args.kwargs
    assert settings["vectors_config"] == params.model_copy(update={"size": 3})
    assert params.size == 2
    assert settings["hnsw_config"].m == 32
    assert settings["quantization_config"] == quantization
    assert settings["replication_factor"] == 3
    assert settings["write_consistency_factor"] == 2
    assert settings["shard_number"] == 4


@pytest.mark.parametrize("populated", [False, True])
def test_run_rejects_unclaimed_target(stores, populated):
    source, target = stores
    client = target.client
    client.create_collection(
        target.collection, vectors_config=models.VectorParams(size=3, distance=models.Distance.DOT),
    )
    if populated:
        client.upsert(target.collection, [
            models.PointStruct(id=11, vector=[1.0, 0.0, 0.0], payload={
                EMBEDDING_SPACE_KEY: "new-space",
            }),
        ])
    provider = FakeProvider()
    with pytest.raises(ValueError, match="no matching re-embed provenance"):
        reembed.run(source, target, provider, text_key="body", batch_size=2)
    assert target.count() == int(populated)
    assert provider.batches == []


def test_run_skips_missing_text(stores):
    source, target = stores
    client = source.client
    client.delete_payload(source.collection, keys=["body"], points=[33])
    provider = FakeProvider()
    options = {"text_key": "body", "batch_size": 2}
    assert reembed.run(source, target, provider, **options) == reembed.ReembedResult(2, 1)
    assert target.retrieve_existing_ids([11, 33, 51]) == {"11", "51"}
    assert provider.batches == [["first"], ["the third"]]
    marker = client.get_collection(target.collection).config.metadata["mnemostack_reembed"]
    assert marker["completed"] is False
    assert marker["skipped"] == 1
    reembed.switch_alias(client, "live", source.collection)
    with pytest.raises(ValueError, match="--allow-incomplete"):
        reembed.switch_alias(client, "live", target.collection, allow_dimension_change=True)
    with pytest.raises(ValueError, match="--allow-dimension-change"):
        reembed.switch_alias(client, "live", target.collection, allow_incomplete=True)
    reembed.switch_alias(
        client, "live", target.collection, allow_dimension_change=True, allow_incomplete=True,
    )


@pytest.mark.parametrize("populated", [False, True])
def test_run_refuses_a_different_target_space(stores, monkeypatch, populated):
    source, target = stores
    provider = FakeProvider()
    cancel = Event()

    def progress(done, total):
        if not populated:
            cancel.set()

    options = {"text_key": "body", "batch_size": 2}
    reembed.run(source, target, provider, progress=progress, cancel=cancel, **options)
    assert target.count() == (3 if populated else 0)
    monkeypatch.setattr(provider, "document_space_fingerprint", lambda: "other-new-space")
    with pytest.raises(ValueError, match="no matching re-embed provenance"):
        reembed.run(source, target, provider, **options)


def test_competing_runs_share_target_lock(stores, tmp_path):
    source, target = stores
    first, second = FakeProvider(), FakeProvider()
    options = {"text_key": "body", "batch_size": 2}
    attempts = Mock()

    def progress(done, total):
        if done == 0:
            with pytest.raises(RuntimeError, match="re-embed already running for target 'target'"):
                reembed.run(source, target, second, **options)
            attempts()

    assert reembed.run(
        source, target, first, jobs_path=tmp_path / "inspector.sqlite", progress=progress, **options,
    ) == reembed.ReembedResult(3, 0)
    attempts.assert_called_once()
    assert second.batches == []
    assert reembed.run(source, target, second, **options) == reembed.ReembedResult(3, 0)


def test_competing_create_on_different_hosts_keeps_first_marker(stores, monkeypatch, tmp_path):
    source, target = stores
    create = target.client.create_collection
    winner = FakeProvider()
    monkeypatch.setattr(winner, "document_space_fingerprint", lambda: "winning-space")
    options = {"text_key": "body", "batch_size": 2}

    def competing_create(**kwargs):
        monkeypatch.setattr(target.client, "create_collection", create)
        reembed.run(source, target, winner, jobs_path=tmp_path / "remote" / "jobs.sqlite", **options)
        return create(**kwargs)

    monkeypatch.setattr(target.client, "create_collection", competing_create)
    loser = FakeProvider()
    with pytest.raises(ValueError, match="no matching re-embed provenance"):
        reembed.run(source, target, loser, **options)
    assert loser.batches == []
    assert recall_space_error(target, winner) is None


@pytest.mark.parametrize("stores", [True], indirect=True)
def test_run_backfills_sparse_vectors(stores, monkeypatch):
    source, target = stores
    backfill = VectorStore.backfill_sparse_text

    def fail_backfill(self, **kwargs):
        with pytest.raises(reembed.ReembedBusyError, match="re-embed already running"):
            reembed.switch_alias(target.client, "live", target.collection)
        raise RuntimeError("backfill failed")

    monkeypatch.setattr(VectorStore, "backfill_sparse_text", fail_backfill)
    with pytest.raises(RuntimeError, match="backfill failed"):
        reembed.run(source, target, FakeProvider(), text_key="body", batch_size=2)
    with pytest.raises(ValueError, match="re-embed is incomplete"):
        reembed.switch_alias(target.client, "live", target.collection)
    monkeypatch.setattr(VectorStore, "backfill_sparse_text", backfill)
    reembed.run(source, target, FakeProvider(), text_key="body", batch_size=2)
    reembed.switch_alias(target.client, "live", target.collection)
    points, _ = target.client.scroll(target.collection, with_vectors=True)
    assert len(points) == 3
    assert all(SPARSE_TEXT_VECTOR in point.vector for point in points)


def test_switch_alias_is_atomic(tmp_path):
    client = Mock()
    client.get_aliases.return_value = SimpleNamespace(aliases=[
        SimpleNamespace(alias_name="live", collection_name="old"),
    ])
    client.get_collection.return_value.config.params.vectors = models.VectorParams(
        size=3, distance=models.Distance.DOT,
    )
    client.get_collection.return_value.config.metadata = None
    assert reembed.aliases(client) == {"live": "old"}
    reembed.switch_alias(client, "live", "new", jobs_path=tmp_path / "jobs.sqlite")
    client.update_collection_aliases.assert_called_once_with(change_aliases_operations=[
        models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name="live")),
        models.CreateAliasOperation(create_alias=models.CreateAlias(
            alias_name="live", collection_name="new",
        )),
    ])
    client.delete_collection.assert_not_called()


def test_switch_alias_validates_target_and_dimension(stores):
    source, target = stores
    client = source.client
    reembed.switch_alias(client, "live", source.collection)
    with pytest.raises(ValueError, match="does not exist"):
        reembed.switch_alias(client, "live", "missing", allow_dimension_change=True, allow_incomplete=True)
    reembed.run(source, target, FakeProvider(), text_key="body", batch_size=2)
    with pytest.raises(ValueError, match="vector dimensions differ"):
        reembed.switch_alias(client, "live", target.collection)
    assert reembed.aliases(client) == {"live": source.collection}
    reembed.switch_alias(client, "live", target.collection, allow_dimension_change=True)
    assert reembed.aliases(client) == {"live": target.collection}


def test_switch_alias_without_provenance_does_not_need_a_jobs_directory(stores, tmp_path):
    source, _ = stores
    blocked = tmp_path / "blocked"
    blocked.touch()
    reembed.switch_alias(source.client, "live", source.collection, jobs_path=blocked / "jobs.sqlite")
    assert reembed.aliases(source.client) == {"live": source.collection}


@pytest.mark.parametrize("provenance_error", [False, True])
def test_switch_alias_locks_target_with_job_provenance(stores, tmp_path, monkeypatch, provenance_error):
    source, _ = stores
    path = tmp_path / "jobs.sqlite"
    if provenance_error:
        from mnemostack import jobs

        def unavailable(*_args):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(jobs, "has_reembed_job", unavailable)
    else:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE jobs (kind TEXT, collection TEXT)")
            db.execute("INSERT INTO jobs VALUES ('reembed', ?)", (source.collection,))
    with reembed._target_lock(source.collection, path):
        with pytest.raises(reembed.ReembedBusyError):
            reembed.switch_alias(source.client, "live", source.collection, jobs_path=path)
    reembed.switch_alias(source.client, "live", source.collection, jobs_path=path)
    assert reembed.aliases(source.client) == {"live": source.collection}


def test_compare_uses_query_paths_and_returns_ranked_ids_and_texts(stores):
    source, target = stores
    new_provider = FakeProvider()
    old_provider = FakeProvider()
    old_provider.document_space_fingerprint = lambda: "old-space"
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

@pytest.mark.parametrize("side", ["source", "target"])
def test_compare_refuses_mismatched_embedding_space(stores, side):
    source, target = stores
    new_provider = FakeProvider()
    old_provider = FakeProvider()
    old_provider.document_space_fingerprint = lambda: "old-space"
    reembed.run(source, target, new_provider, text_key="body", batch_size=2)
    mismatched = FakeProvider()
    mismatched.document_space_fingerprint = lambda: "wrong-space"
    with pytest.raises(EmbeddingSpaceError, match=rf"{side} collection .*embedding space"):
        reembed.compare(
            ["which?"],
            (source, mismatched if side == "source" else old_provider),
            (target, mismatched if side == "target" else new_provider),
        )
    assert not (old_provider.queries or new_provider.queries or mismatched.queries)


@pytest.mark.parametrize("stores", [False, True], indirect=True)
def test_reconcile_replays_source_changes_during_copy(stores):
    source, target = stores
    client = source.client
    provider = FakeProvider()

    def mutate_after_copy(done, total):
        if done != total:
            return
        client.delete(source.collection, [11])
        client.overwrite_payload(source.collection, {"body": "changed text"}, [33])
        client.overwrite_payload(
            source.collection, {"body": "the third", "retracted_at": "2026-12-10"}, [51],
        )
        client.upsert(source.collection, [
            models.PointStruct(id=5, vector=[1.0, 0.0], payload={"body": "new"}),
        ])
        marker = client.get_collection(target.collection).config.metadata[
            "mnemostack_reembed"
        ]
        assert marker.get("completed") is not True

    result = reembed.run(
        source, target, provider, text_key="body", batch_size=1, progress=mutate_after_copy,
    )
    assert result == reembed.ReembedResult(3, 0, deleted=1, reembedded=2, payload_updated=1)
    points, _ = client.scroll(target.collection, with_vectors=True)
    assert [point.id for point in points] == [5, 33, 51]
    assert points[1].payload == {"body": "changed text", EMBEDDING_SPACE_KEY: "new-space"}
    assert points[2].payload == {
        "body": "the third", "retracted_at": "2026-12-10", EMBEDDING_SPACE_KEY: "new-space",
    }
    assert provider.batches[-2:] == [["new"], ["changed text"]]
    assert client.get_collection(target.collection).config.metadata[
        "mnemostack_reembed"
    ]["completed"] is True


def test_reconcile_deletes_missing_text_and_preserves_flat_dotted_text(stores):
    source, target = stores
    client = source.client
    for point_id in (11, 33, 51):
        client.overwrite_payload(source.collection, {"body.text": f"text {point_id}"}, [point_id])
    options = {"text_key": "body.text", "batch_size": 1}
    provider = FakeProvider()

    assert reembed.run(source, target, provider, **options) == reembed.ReembedResult(3, 0)
    assert target.count() == 3
    client.overwrite_payload(source.collection, {}, [11])
    client.delete(source.collection, [33])
    assert reembed.run(source, target, provider, **options) == reembed.ReembedResult(1, 1, deleted=2)
    points, _ = client.scroll(target.collection)
    assert {point.id: point.payload["body.text"] for point in points} == {
        51: "text 51",
    }


def test_cutover_holds_target_lock_through_alias_update(stores, monkeypatch, tmp_path):
    source, target = stores
    client = target.client
    provider = FakeProvider()
    options = {"text_key": "body", "batch_size": 2, "jobs_path": tmp_path / "custom.sqlite"}
    reembed.run(source, target, provider, **options)
    get_collection = client.get_collection
    update_aliases = client.update_collection_aliases

    def assert_busy():
        with pytest.raises(reembed.ReembedBusyError, match="alias update in progress"):
            reembed.run(source, target, provider, **options)

    marker_reads = []

    def read_marker(collection):
        if marker_reads:
            assert_busy()
        marker_reads.append(collection)
        return get_collection(collection)

    def update(**kwargs):
        assert_busy()
        return update_aliases(**kwargs)

    monkeypatch.setattr(client, "get_collection", read_marker)
    monkeypatch.setattr(client, "update_collection_aliases", update)
    reembed.switch_alias(client, "live", target.collection, jobs_path=options["jobs_path"])
    assert marker_reads == [target.collection, target.collection]
    assert reembed.aliases(client) == {"live": target.collection}


def test_alias_cli_forwards_and_audits_overrides(monkeypatch):
    from mnemostack import cli

    client = Mock()
    monkeypatch.setattr(cli, "QdrantClient", Mock(return_value=client))
    switch = Mock()
    audit = Mock()
    monkeypatch.setattr(cli, "_audit", audit)
    monkeypatch.setattr(reembed, "switch_alias", switch)
    parser = cli.build_parser(config_light=True)
    with pytest.raises(SystemExit):
        parser.parse_args(["alias", "set", "live", "next", "--force"])
    for flag, dimensions, incomplete in [
        ("--allow-dimension-change", True, False),
        ("--allow-incomplete", False, True),
    ]:
        args = parser.parse_args(["alias", "set", "live", "next", flag])
        assert args.func(args) == 0
        switch.assert_called_with(
            client, "live", "next", allow_dimension_change=dimensions, allow_incomplete=incomplete,
        )
        details = {
            "alias": "live", "collection": "next",
            "allow_dimension_change": dimensions, "allow_incomplete": incomplete,
        }
        audit.assert_called_with("collection.alias", **details)
        switch.side_effect = ValueError("rejected")
        assert args.func(args) == 1
        audit.assert_called_with("collection.alias", outcome="error", error="ValueError", **details)
        switch.side_effect = None
