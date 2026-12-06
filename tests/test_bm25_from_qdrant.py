from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient, models

from mnemostack.recall import (
    BM25,
    BM25Doc,
    BM25Retriever,
    Recaller,
    RecallResult,
    bm25_docs_from_qdrant,
)
from mnemostack.recall.deadline import Deadline
from mnemostack.recall.trace import RecallTrace


class FakeQdrantClient:
    def __init__(self, points):
        self.points = points
        self.calls = []
        self.retrieve_calls = []

    def retrieve(self, *, collection_name, ids, with_payload, with_vectors):
        self.retrieve_calls.append((collection_name, ids, with_payload, with_vectors))
        return [item for item in self.points if item.id in ids]

    def scroll(self, **kwargs):
        self.calls.append(kwargs)
        points = self._apply_filter(kwargs.get("scroll_filter"))
        offset = kwargs.get("offset") or 0
        limit = kwargs.get("limit") or 10
        end = offset + limit
        batch = points[offset:end]
        next_offset = end if end < len(points) else None
        return batch, next_offset

    def _apply_filter(self, scroll_filter):
        if scroll_filter is None:
            return self.points
        must = getattr(scroll_filter, "must", None) or []
        points = self.points
        for condition in must:
            if getattr(condition, "key", None) != "timestamp":
                continue
            time_range = getattr(condition, "range", None)
            gte = _iso_key(getattr(time_range, "gte", None))
            lte = _iso_key(getattr(time_range, "lte", None))
            filtered = []
            for item in points:
                timestamp = _iso_key((item.payload or {}).get("timestamp"))
                if timestamp is None:
                    continue
                if gte is not None and timestamp < gte:
                    continue
                if lte is not None and timestamp > lte:
                    continue
                filtered.append(item)
            points = filtered
        return points


def _iso_key(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, str):
        return value.replace("+00:00", "Z")
    return str(value)


def point(pid, payload):
    return SimpleNamespace(id=pid, payload=payload)


def test_bm25_docs_from_qdrant_reads_payload_text_and_metadata():
    client = FakeQdrantClient(
        [
            point(
                "a", {"text": "MERGED pull request 71706", "source_file": "transcript:one.jsonl"}
            ),
            point("b", {"text": "ordinary note", "source": "notes.md"}),
            point("c", {"text": "   "}),
            point("d", {"other": "missing text"}),
        ]
    )

    docs = bm25_docs_from_qdrant(client, "memory", batch_size=2, limit=10)

    assert [d.id for d in docs] == ["a", "b"]
    assert docs[0].text == "MERGED pull request 71706"
    assert docs[0].payload["qdrant_id"] == "a"
    assert docs[0].payload["source"] == "transcript:one.jsonl"
    assert docs[1].payload["source"] == "notes.md"
    assert len(client.calls) == 2
    assert client.calls[0]["collection_name"] == "memory"
    assert client.calls[0]["with_payload"] is True
    assert client.calls[0]["with_vectors"] is False


def test_bm25_docs_from_qdrant_omits_source_when_absent():
    # Regression (#72): a point with neither source nor source_file must NOT
    # get source=None written into its doc payload — that None poisoned every
    # downstream `.get("source", "")` consumer and crashed FreshnessStage.
    client = FakeQdrantClient([point("a", {"text": "MERGED pull request 71706"})])

    docs = bm25_docs_from_qdrant(client, "memory")

    assert len(docs) == 1
    assert "source" not in docs[0].payload  # absent, not present-and-None
    assert docs[0].payload.get("source", "") == ""  # downstream consumers stay safe


def test_bm25_docs_from_qdrant_supports_filter_and_limit():
    client = FakeQdrantClient(
        [
            point("a", {"text": "keep exact-token", "chunk_type": "transcript"}),
            point("b", {"text": "skip exact-token", "chunk_type": "other"}),
            point("c", {"text": "keep another exact-token", "chunk_type": "transcript"}),
        ]
    )

    docs = bm25_docs_from_qdrant(
        client,
        "memory",
        limit=2,
        batch_size=1,
        id_prefix="transcript",
        payload_filter=lambda p: p.get("chunk_type") == "transcript",
    )

    assert [d.id for d in docs] == [
        "bm25:transcript:a",
        "bm25:transcript:c",
    ]


def test_bm25_retriever_from_qdrant_finds_exact_token():
    client = FakeQdrantClient(
        [
            point(
                "msg-1",
                {"text": "[09:20] user said MERGED! PR 71706", "source_file": "transcript:s.jsonl"},
            ),
            point("msg-2", {"text": "unrelated conversation about weather"}),
        ]
    )

    retriever = BM25Retriever.from_qdrant(client, "memory")
    results = retriever.search("MERGED 71706", limit=1)

    assert len(results) == 1
    assert results[0].id == "msg-1"
    assert "MERGED" in results[0].text
    assert results[0].sources == ["bm25"]


def test_bm25_retriever_from_qdrant_uses_custom_tokenizer():
    def analyzer(text: str) -> list[str]:
        return [
            {"forms": "form", "form": "form"}.get(token, token)
            for token in text.lower().split()
        ]

    client = FakeQdrantClient([point("a", {"text": "forms"})])

    retriever = BM25Retriever.from_qdrant(client, "memory", tokenizer=analyzer)
    results = retriever.search("form", limit=1)

    assert [r.id for r in results] == ["a"]


def test_bm25_retriever_from_qdrant_does_not_retokenize_custom_corpus():
    calls = []

    def analyzer(text: str) -> list[str]:
        calls.append(text)
        return [
            {"forms": "form", "form": "form"}.get(token, token)
            for token in text.lower().split()
        ]

    client = FakeQdrantClient([point("a", {"text": "forms"})])

    retriever = BM25Retriever.from_qdrant(client, "memory", tokenizer=analyzer)
    assert calls == ["forms"]

    results = retriever.search("form", limit=1)

    assert [r.id for r in results] == ["a"]
    assert calls == ["forms", "form"]


def test_bm25_from_qdrant_fuses_with_vector_result_by_qdrant_id():
    class FakeVectorRetriever:
        name = "vector"

        def search(self, query, limit=20, filters=None):
            return [
                RecallResult(
                    id="msg-1",
                    text="[09:20] user said MERGED! PR 71706",
                    score=0.9,
                    payload={"text": "[09:20] user said MERGED! PR 71706"},
                    sources=["vector"],
                )
            ]

    client = FakeQdrantClient(
        [
            point("msg-1", {"text": "[09:20] user said MERGED! PR 71706"}),
        ]
    )

    recaller = Recaller(
        retrievers=[
            FakeVectorRetriever(),
            BM25Retriever.from_qdrant(client, "memory"),
        ]
    )
    results = recaller.recall("MERGED 71706", limit=5)

    assert len(results) == 1
    assert results[0].id == "msg-1"
    assert set(results[0].sources) == {"vector", "bm25"}


def test_bm25_from_qdrant_unbounded_by_default():
    client = FakeQdrantClient([point(f"p-{idx}", {"text": f"chunk {idx}"}) for idx in range(5_000)])

    docs = bm25_docs_from_qdrant(client, "memory", batch_size=777)

    assert len(docs) == 5_000
    assert docs[0].id == "p-0"
    assert docs[-1].id == "p-4999"
    assert len(client.calls) == 7


def test_bm25_from_qdrant_explicit_limit_respects_cap():
    client = FakeQdrantClient([point(f"p-{idx}", {"text": f"chunk {idx}"}) for idx in range(5_000)])

    docs = bm25_docs_from_qdrant(client, "memory", limit=100, batch_size=33)

    assert len(docs) == 100
    assert docs[-1].id == "p-99"
    assert sum(call["limit"] for call in client.calls) == 100


def test_bm25_from_qdrant_newer_than_filter():
    client = FakeQdrantClient(
        [
            point("old", {"text": "old chunk", "timestamp": "2026-04-01T00:00:00Z"}),
            point("new", {"text": "new chunk", "timestamp": "2026-04-20T00:00:00Z"}),
            point("missing", {"text": "missing timestamp"}),
        ]
    )

    docs = bm25_docs_from_qdrant(
        client,
        "memory",
        newer_than="2026-04-10T00:00:00Z",
    )

    assert [doc.id for doc in docs] == ["new"]


def test_bm25_from_qdrant_older_than_filter():
    client = FakeQdrantClient(
        [
            point("old", {"text": "old chunk", "timestamp": "2026-04-01T00:00:00Z"}),
            point("new", {"text": "new chunk", "timestamp": "2026-04-20T00:00:00Z"}),
            point("missing", {"text": "missing timestamp"}),
        ]
    )

    docs = bm25_docs_from_qdrant(
        client,
        "memory",
        older_than="2026-04-10T00:00:00Z",
    )

    assert [doc.id for doc in docs] == ["old"]


def test_bm25_from_qdrant_combined_time_filter():
    client = FakeQdrantClient(
        [
            point("too-old", {"text": "too old", "timestamp": "2026-04-01T00:00:00Z"}),
            point("inside", {"text": "inside", "timestamp": "2026-04-15T00:00:00Z"}),
            point("too-new", {"text": "too new", "timestamp": "2026-04-30T00:00:00Z"}),
        ]
    )

    docs = bm25_docs_from_qdrant(
        client,
        "memory",
        newer_than="2026-04-10T00:00:00Z",
        older_than="2026-04-20T00:00:00Z",
    )

    assert [doc.id for doc in docs] == ["inside"]
    condition = client.calls[0]["scroll_filter"].must[0]
    assert condition.key == "timestamp"


def test_bm25_from_qdrant_retraction_and_restore_use_live_validity():
    item = point(1, {"text": "recall", "valid_from": "2026-04-01T00:00:00Z"})
    client = FakeQdrantClient([item])
    retriever = BM25Retriever.from_qdrant(client, "memory")
    recaller = Recaller(retrievers=[retriever])

    item.payload.update(
        invalidated_at="2026-04-20T00:00:00Z", valid_until="2026-04-20T00:00:00Z"
    )
    assert retriever.search("recall") == []
    assert recaller.recall("recall") == []
    assert [h.id for h in recaller.recall("recall", include_invalidated=True)] == [1]
    assert [h.id for h in recaller.recall("recall", as_of="2026-04-15T00:00:00Z")] == [1]
    assert retriever.search("recall", as_of="2026-04-25T00:00:00Z") == []

    del item.payload["invalidated_at"]
    del item.payload["valid_until"]
    assert [h.id for h in retriever.search("recall")] == [1]


def test_bm25_from_qdrant_refills_after_deleted_candidates():
    client = FakeQdrantClient([point(i, {"text": "recall"}) for i in range(5)])
    retriever = BM25Retriever.from_qdrant(client, "memory")

    del client.points[:2]

    assert [h.id for h in retriever.search("recall", limit=1)] == [2]
    assert [ids for _, ids, _, _ in client.retrieve_calls] == [[0, 1], [2, 3]]


def test_bm25_from_qdrant_filters_and_returns_current_metadata():
    item = point(1, {"text": "recall", "source_file": "old.md", "enabled": True})
    client = FakeQdrantClient([item])
    retriever = BM25Retriever.from_qdrant(client, "memory", payload_filter=lambda p: p["enabled"])

    item.payload["source_file"] = "new.md"
    assert retriever.search("recall", filters={"source": "old.md"}) == []
    assert retriever.search("recall", filters={"source": "new.md"}) == []
    [hit] = retriever.search("recall")
    assert hit.payload == {**item.payload, "source": "new.md", "qdrant_id": "1"}

    retriever.refresh()
    [hit] = retriever.search("recall", filters={"source": "new.md"})
    assert hit.payload == {**item.payload, "source": "new.md", "qdrant_id": "1"}

    item.payload["enabled"] = False
    assert retriever.search("recall") == []


def test_bm25_from_qdrant_rejects_tenant_move_and_refreshes_probe():
    item = point(1, {"text": "recall", "tenant_id": "old"})
    client = FakeQdrantClient([item])
    retriever = BM25Retriever.from_qdrant(client, "memory")

    item.payload["tenant_id"] = "new"
    assert retriever.search("recall", tenant="old") == []
    assert retriever.search("recall", tenant="new") == []
    assert retriever.search("recall") == []
    retriever.refresh()
    assert retriever.tenant_probe_store.tenant_sample() == ["new"]
    assert [h.id for h in retriever.search("recall", tenant="new")] == [1]


def test_bm25_from_qdrant_ignores_reused_ids_until_refresh():
    client = FakeQdrantClient([point(1, {"text": "old recall"})])
    retriever = BM25Retriever.from_qdrant(client, "memory")

    client.points[0] = point(1, {"text": "replacement recall"})
    assert retriever.search("old") == []
    assert retriever.search("recall") == []
    assert retriever.search("replacement") == []
    retriever.refresh()
    assert [h.text for h in retriever.search("replacement")] == ["replacement recall"]


def test_bm25_from_qdrant_resolves_prefixed_ids_to_native_types():
    uuid = "6e2705c3-3bff-4c3a-8f0c-a60f48c91b2e"
    client = FakeQdrantClient([
        point(1, {"text": "recall", "qdrant_id": "custom"}),
        point(uuid, {"text": "recall"}),
    ])
    retriever = BM25Retriever.from_qdrant(client, "memory", id_prefix="archive:chat")

    assert [h.id for h in retriever.search("recall")] == [
        "bm25:archive:chat:1",
        f"bm25:archive:chat:{uuid}",
    ]
    assert client.retrieve_calls == [("memory", [1, uuid], True, False)]


@pytest.fixture
def local_qdrant():
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection("memory", vectors_config={})
        client.upsert(
            "memory",
            [
                models.PointStruct(
                    id=pid,
                    vector={},
                    payload={
                        "text": "recall",
                        "chunk_type": "transcript",
                        "timestamp": "2026-04-20T00:00:00Z",
                    },
                )
                for pid in (1, 2)
            ],
        )
        yield client


@pytest.mark.parametrize(
    ("build_options", "updated_payload"),
    [
        (
            {
                "scroll_filter": models.Filter(
                    must=[
                        models.FieldCondition(
                            key="chunk_type", match=models.MatchValue(value="transcript")
                        )
                    ]
                )
            },
            {"chunk_type": "note"},
        ),
        (
            {"newer_than": "2026-04-10T00:00:00Z"},
            {"timestamp": "2026-04-01T00:00:00Z"},
        ),
    ],
    ids=["scroll-filter", "timestamp-window"],
)
def test_bm25_from_qdrant_rechecks_build_scope(local_qdrant, build_options, updated_payload):
    retriever = BM25Retriever.from_qdrant(local_qdrant, "memory", **build_options)
    assert {hit.id for hit in retriever.search("recall")} == {1, 2}

    local_qdrant.set_payload("memory", payload=updated_payload, points=[1])

    assert [hit.id for hit in retriever.search("recall")] == [2]
    retriever.refresh()
    assert [hit.id for hit in retriever.search("recall")] == [2]


def test_bm25_from_qdrant_retrieves_unscoped_candidates(local_qdrant, monkeypatch):
    retrieve = local_qdrant.retrieve
    calls = []

    def record_retrieve(**kwargs):
        calls.append(kwargs)
        return retrieve(**kwargs)

    monkeypatch.setattr(local_qdrant, "retrieve", record_retrieve)
    retriever = BM25Retriever.from_qdrant(local_qdrant, "memory")

    assert {hit.id for hit in retriever.search("recall")} == {1, 2}
    assert len(calls) == 1
    assert set(calls[0]["ids"]) == {1, 2}


def test_bm25_from_qdrant_propagates_store_errors(monkeypatch):
    client = FakeQdrantClient([point(1, {"text": "recall"})])
    retriever = BM25Retriever.from_qdrant(client, "memory")

    def fail(**kwargs):
        raise OSError("store unavailable")

    monkeypatch.setattr(client, "retrieve", fail)
    with pytest.raises(OSError, match="store unavailable"):
        retriever.search("recall")


def test_bm25_from_qdrant_refresh_indexes_insert_and_edit_with_original_options():
    item = point(1, {"body": "old"})
    client = FakeQdrantClient([item])
    retriever = BM25Retriever.from_qdrant(
        client, "archive", text_key="body", batch_size=1, tokenizer=lambda text: [text.lower()]
    )

    item.payload["body"] = "Edited"
    client.points.append(point(2, {"body": "Inserted"}))
    assert retriever.search("edited") == []
    assert retriever.search("inserted") == []

    retriever.refresh()

    assert [h.text for h in retriever.search("edited")] == ["Edited"]
    assert [h.text for h in retriever.search("inserted")] == ["Inserted"]
    assert all(call["limit"] == 1 for call in client.calls)
    assert all(call["collection_name"] == "archive" for call in client.calls)


def test_bm25_from_qdrant_search_completes_during_refresh_scroll(monkeypatch):
    client = FakeQdrantClient([point(1, {"text": "existing recall"})])
    retriever = BM25Retriever.from_qdrant(client, "memory")
    client.points.append(point(2, {"text": "inserted recall"}))
    scroll_started = Event()
    release_scroll = Event()
    scroll = client.scroll

    def blocked_scroll(**kwargs):
        scroll_started.set()
        assert release_scroll.wait(timeout=5), "refresh scroll was not released"
        return scroll(**kwargs)

    monkeypatch.setattr(client, "scroll", blocked_scroll)
    with ThreadPoolExecutor(max_workers=2) as executor:
        refresh = executor.submit(retriever.refresh)
        try:
            assert scroll_started.wait(timeout=2), "refresh did not reach scroll"
            search = executor.submit(retriever.search, "recall")
            assert [hit.id for hit in search.result(timeout=2)] == [1]
        finally:
            release_scroll.set()
        refresh.result(timeout=2)

    assert [hit.id for hit in retriever.search("inserted")] == [2]


def test_bm25_from_qdrant_prefilters_small_tenant_before_overfetch():
    client = FakeQdrantClient([
        *(point(i, {"text": "recall", "tenant_id": "large"}) for i in range(100)),
        point(100, {"text": "recall", "tenant_id": "small"}),
    ])
    retriever = BM25Retriever.from_qdrant(client, "memory")

    assert [h.id for h in retriever.search("recall", limit=1, tenant="small")] == [100]
    assert client.retrieve_calls == [("memory", [100], True, False)]


def test_bm25_from_qdrant_prefilters_project_before_top_k(local_qdrant):
    local_qdrant.upsert(
        "memory",
        [
            models.PointStruct(
                id=pid,
                vector={},
                payload={
                    "text": "recall" if pid < 60 else "recall with many extra words",
                    "project": "a" if pid < 60 else "b",
                },
            )
            for pid in range(10, 61)
        ],
    )
    retriever = BM25Retriever.from_qdrant(local_qdrant, "memory")

    assert [hit.id for hit in retriever.search("recall", limit=5, filters={"project": "b"})] == [60]


def test_bm25_from_qdrant_refills_past_thirty_deleted_hits(local_qdrant):
    local_qdrant.upsert(
        "memory",
        [
            models.PointStruct(
                id=pid,
                vector={},
                payload={"text": "identifier" if pid < 40 else "identifier with many extra words"},
            )
            for pid in range(10, 41)
        ],
    )
    retriever = BM25Retriever.from_qdrant(local_qdrant, "memory")
    local_qdrant.delete("memory", points_selector=list(range(10, 40)))

    assert [hit.id for hit in retriever.search("identifier", limit=1)] == [40]


def test_bm25_from_qdrant_ranks_once_per_search_during_refill(local_qdrant, monkeypatch):
    local_qdrant.upsert(
        "memory",
        [
            models.PointStruct(
                id=pid,
                vector={},
                payload={"text": "identifier" if pid < 160 else "identifier with extra words"},
            )
            for pid in range(10, 210)
        ],
    )
    retriever = BM25Retriever.from_qdrant(local_qdrant, "memory")
    local_qdrant.delete("memory", points_selector=list(range(10, 160)))
    search = Mock(wraps=retriever.bm25.search)
    monkeypatch.setattr(retriever.bm25, "search", search)

    for limit in (5, 60):
        search.reset_mock()
        results = retriever.search("identifier", limit=limit)

        search.assert_called_once_with("identifier", limit=len(retriever.bm25.docs), predicate=None)
        assert [hit.id for hit in results] == list(range(160, min(160 + limit, 210)))


def test_bm25_predicate_only_visits_matching_docs_in_corpus_order():
    index = BM25([
        BM25Doc(1, "unrelated"),
        BM25Doc(2, "identifier extra"),
        BM25Doc(3, "identifier"),
        BM25Doc(4, "different"),
        BM25Doc(5, "identifier extra"),
        BM25Doc(6, "identifier extra"),
    ])
    seen = []

    def predicate(doc):
        seen.append(doc.id)
        return doc.id != 3

    ranked = index.search("identifier", limit=len(index.docs))
    expected = [(doc, score) for doc, score in ranked if predicate(doc)][:2]
    seen.clear()

    assert index.search("identifier", limit=2, predicate=predicate) == expected
    assert [doc.id for doc, _ in expected] == [2, 5]
    assert seen == [2, 3, 5, 6]


def test_mca_returns_caller_docs_after_deadline_expires():
    recaller = Recaller(
        retrievers=[BM25Retriever(docs=[BM25Doc(1, "api_key_rotation runbook")])],
        mca_prefilter=True,
    )
    trace = RecallTrace(deadline=Deadline(0.001))
    sleep(0.005)

    assert [hit.id for hit in recaller._mca_hits("api_key_rotation", 10, None, trace=trace)] == [1]


def test_mca_validates_qdrant_hits_after_retraction_and_deletion(local_qdrant):
    local_qdrant.set_payload("memory", payload={"text": "api_key_rotation"}, points=[1, 2])
    retriever = BM25Retriever.from_qdrant(local_qdrant, "memory", id_prefix="archive")
    recaller = Recaller(retrievers=[retriever], mca_prefilter=True)
    expected = {"bm25:archive:1", "bm25:archive:2"}
    assert {hit.id for hit in recaller.recall("api_key_rotation")} == expected

    local_qdrant.set_payload(
        "memory",
        payload={"invalidated_at": "2026-04-20T00:00:00Z", "valid_until": "2026-04-20T00:00:00Z"},
        points=[1],
    )
    local_qdrant.delete("memory", points_selector=[2])

    assert recaller.recall("api_key_rotation") == []
    assert [
        hit.id for hit in recaller.recall("api_key_rotation", include_invalidated=True)
    ] == ["bm25:archive:1"]


def test_mca_drops_qdrant_hits_when_validation_fails(local_qdrant, monkeypatch):
    local_qdrant.set_payload("memory", payload={"text": "api_key_rotation"}, points=[1])
    retriever = BM25Retriever.from_qdrant(local_qdrant, "memory")
    recaller = Recaller(retrievers=[retriever], mca_prefilter=True)
    assert [hit.id for hit in recaller.recall("api_key_rotation")] == [1]

    local_qdrant.delete("memory", points_selector=[1])

    def fail(**kwargs):
        raise OSError("store unavailable")

    monkeypatch.setattr(local_qdrant, "retrieve", fail)
    trace = RecallTrace()

    assert recaller.recall("api_key_rotation", trace=trace) == []
    assert "retriever:mca:failed" in trace.degraded
    [mca] = [arm for arm in trace.retrievers if arm.name == "mca"]
    assert mca.error == "OSError: store unavailable"
    assert mca.ranked == []


def test_mca_qdrant_validation_respects_recall_deadline(local_qdrant, monkeypatch):
    class FastDenseRetriever:
        name = "vector"

        def search(self, query, limit=20, filters=None):
            return [RecallResult(id=3, text="dense hit", score=0.9, payload={}, sources=["vector"])]

    local_qdrant.set_payload("memory", payload={"text": "api_key_rotation"}, points=[1])
    retriever = BM25Retriever.from_qdrant(local_qdrant, "memory")
    release_retrieve = Event()
    validation_started = Event()
    validate = retriever.validate_ranked_hits

    def record_validation(hits, **kwargs):
        if any("mca" in hit.sources for hit in hits):
            validation_started.set()
        return validate(hits, **kwargs)

    def blocked_retrieve(**kwargs):
        assert release_retrieve.wait(timeout=2), "retrieve was not released"
        return []

    monkeypatch.setattr(retriever, "validate_ranked_hits", record_validation)
    monkeypatch.setattr(local_qdrant, "retrieve", blocked_retrieve)
    recaller = Recaller(
        retrievers=[retriever, FastDenseRetriever()], mca_prefilter=True, overall_deadline=0.5
    )
    trace = RecallTrace()

    start = monotonic()
    try:
        results = recaller.recall("api_key_rotation", trace=trace)
        assert monotonic() - start < 2
        assert validation_started.is_set()
        assert [(hit.id, hit.sources) for hit in results] == [(3, ["vector"])]
        assert "recall:deadline" in trace.degraded
    finally:
        release_retrieve.set()
