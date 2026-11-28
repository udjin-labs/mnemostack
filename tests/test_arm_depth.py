"""Exercise configured recall depth through the command and server entry points."""

import asyncio
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from mnemostack import cli
from mnemostack.llm.base import LLMResponse
from mnemostack.recall import Recaller, RecallResult, RecallTrace
from mnemostack.recall.answer import AnswerGenerator
from mnemostack.recall.flow import recall_flow
from mnemostack.recall.retrievers import (
    BM25Retriever,
    QdrantNativeBM25Retriever,
    QdrantSparseRetriever,
    Retriever,
)
from mnemostack.synthesis import synthesize

_INFERENCE_QUESTION = "What would likely cause the schedule to change?"
_SUB_QUERY = "schedule change evidence"


class _Arm(Retriever):
    def __init__(self, name):
        self.name = name

    def search(self, query, limit=20, filters=None, **kwargs):
        if query == "miss":
            return []
        return [
            RecallResult(
                id=f"{self.name}-{i}",
                text=f"Memory {i} from {self.name}",
                score=1 / (i + 1),
                payload={},
                sources=[self.name],
            )
            for i in range(min(limit, 100))
        ]


@pytest.fixture
def recall_setup(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("recall:\n  text_search: bm25\n  bm25_paths: [corpus]\n")
    monkeypatch.setenv("MNEMOSTACK_CONFIG", str(config))
    monkeypatch.setenv("MNEMOSTACK_STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setenv("MNEMOSTACK_MEMGRAPH_URI", "")
    monkeypatch.delenv("MNEMOSTACK_RECALL_ARM_DEPTH", raising=False)
    cli._payload_schema.cache_clear()
    cli._text_search_mode.cache_clear()

    traces = []
    reranked_counts = []
    recall = Recaller.recall

    def traced_recall(self, query, **kwargs):
        trace = kwargs.get("trace")
        if trace is None:
            trace = kwargs["trace"] = RecallTrace()
        traces.append((query, trace))
        return recall(self, query, **kwargs)

    def generate(prompt, **kwargs):
        candidates = sum(line.startswith("ID=R") for line in prompt.splitlines())
        if candidates:
            reranked_counts.append(candidates)
            return LLMResponse(text=f"R{candidates - 1}")
        if prompt.startswith("Generate 2-4 evidence-seeking search queries"):
            return LLMResponse(text=json.dumps({"queries": [_SUB_QUERY]}))
        if _INFERENCE_QUESTION in prompt and not any(query == _SUB_QUERY for query, _ in traces):
            return LLMResponse(text="Draft answer.\nCONFIDENCE: 0.1")
        return LLMResponse(text="A memory was found.")

    def patch_backends(module):
        monkeypatch.setattr(module, "get_provider", lambda *a, **kw: SimpleNamespace(dimension=3))
        monkeypatch.setattr(module, "get_llm", lambda *a, **kw: SimpleNamespace(generate=generate))
        monkeypatch.setattr(
            module, "VectorStore",
            lambda **kw: SimpleNamespace(collection_exists=lambda: True, dimension=3),
        )
        monkeypatch.setattr(module, "VectorRetriever", lambda **kw: _Arm("vector"))
        monkeypatch.setattr(module, "BM25Retriever", lambda **kw: _Arm("bm25"))
        monkeypatch.setattr(module, "TemporalRetriever", lambda **kw: _Arm("temporal"))
        is_http = module.__name__ == "mnemostack.server"
        if is_http:
            monkeypatch.setattr(module, "_make_probe_client", lambda *a: None)
        docs_builder = "_build_bm25_docs" if is_http else "build_bm25_docs"
        monkeypatch.setattr(module, docs_builder, lambda paths: [object()])

    monkeypatch.setattr(Recaller, "recall", traced_recall)
    yield patch_backends, traces, reranked_counts
    cli._payload_schema.cache_clear()
    cli._text_search_mode.cache_clear()


def _counts(trace):
    return {arm["name"]: len(arm["ranked"]) for arm in trace["retrievers"]}


def test_retriever_mode_vector_limit_sizes_every_arm(monkeypatch):
    lexical = [
        BM25Retriever([], name="corpus"),
        QdrantNativeBM25Retriever(SimpleNamespace()),
        QdrantSparseRetriever(SimpleNamespace(sparse_text=True), name="terms"),
    ]
    for arm in lexical:
        monkeypatch.setattr(arm, "search", _Arm(arm.name).search)
    recaller = Recaller(
        retrievers=[_Arm("vector"), _Arm("temporal"), *lexical],
        mca_prefilter=True,
    )
    monkeypatch.setattr(recaller, "_mca_hits", _Arm("mca").search)
    results = recaller.recall("memory", limit=300, include_invalidated=True, vector_limit=50)

    assert Counter(result.sources[0] for result in results) == {
        "vector": 50, "temporal": 50, "corpus": 50, "bm25": 50, "terms": 50, "mca": 50,
    }


@pytest.mark.parametrize("depth", [0, -1])
def test_library_entry_points_reject_nonpositive_depth(depth):
    with pytest.raises(ValueError, match="arm_depth"):
        AnswerGenerator(llm=None, arm_depth=depth)
    with pytest.raises(ValueError, match="arm_depth"):
        synthesize("memory", arm_depth=depth)
    for limit in ("vector_limit", "bm25_limit"):
        with pytest.raises(ValueError, match=limit):
            recall_flow(Recaller(), "memory", **{limit: depth})
    with pytest.raises(ValueError, match="vector_limit"):
        Recaller().search_many([], limit=10, vector_limit=depth)


@pytest.mark.parametrize("depth", [1.5, True])
def test_synthesize_rejects_noninteger_arm_depth(depth):
    with pytest.raises(ValueError, match="arm_depth must be a positive integer"):
        synthesize("memory", arm_depth=depth)


@pytest.mark.parametrize("depth", [None, 100])
def test_http_arm_depth(monkeypatch, recall_setup, depth):
    pytest.importorskip("fastapi")
    import uvicorn
    from fastapi.testclient import TestClient

    from mnemostack import server

    patch_backends, traces, reranked_counts = recall_setup
    patch_backends(server)
    apps = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
    if depth is not None:
        monkeypatch.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", str(depth))
    assert server.ServerConfig.from_env().arm_depth == depth
    assert cli.main(["serve"]) == 0
    client = TestClient(apps[0])

    for endpoint, result_field in [("/recall", "results"), ("/answer", "memories")]:
        response = client.post(endpoint, json={
            "query": _INFERENCE_QUESTION if endpoint == "/answer" else "memory",
            "limit": 2,
            "include_trace": True,
        })
        assert response.status_code == 200, response.text
        payload = response.json()
        trace = payload["trace"]
        assert _counts(trace) == dict.fromkeys(("bm25", "temporal", "vector"), depth or 20)
        assert len(trace["fused"]) == (depth or 30)
        assert len(trace["stages"][0]["ranked"]) == (depth or 30)
        assert len(payload[result_field]) == 2
    sub_trace, = [trace for query, trace in traces if query == _SUB_QUERY]
    assert _counts(sub_trace.to_dict()) == dict.fromkeys(("bm25", "temporal", "vector"), depth or 20)
    assert reranked_counts == [20, 20]


@pytest.mark.parametrize("depth", [None, 50])
def test_weak_recall_retries_at_configured_depth(monkeypatch, recall_setup, tmp_path, depth):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mnemostack import server
    from mnemostack.recall.expansion import QueryExpander

    patch_backends, _, _ = recall_setup
    patch_backends(server)
    if depth is not None:
        monkeypatch.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", str(depth))
    else:
        flow = server.recall_flow
        retry = server.retry_weak_recall

        def legacy_flow(recaller, query, limit, *, pipeline, reranker, filters, trace,
                        token_budget, include_invalidated, as_of, tenant):
            return flow(recaller, query, limit, pipeline=pipeline, reranker=reranker,
                        filters=filters, trace=trace, token_budget=token_budget,
                        include_invalidated=include_invalidated, as_of=as_of, tenant=tenant)

        def legacy_retry(recaller, query, limit, *, llm, results, below, pipeline, reranker,
                         filters, trace, token_budget, include_invalidated, as_of, tenant):
            return retry(recaller, query, limit, llm=llm, results=results, below=below,
                         pipeline=pipeline, reranker=reranker, filters=filters, trace=trace,
                         token_budget=token_budget, include_invalidated=include_invalidated,
                         as_of=as_of, tenant=tenant)

        monkeypatch.setattr(server, "recall_flow", legacy_flow)
        monkeypatch.setattr(server, "retry_weak_recall", legacy_retry)
    monkeypatch.setenv("MNEMOSTACK_RETRY_ON_WEAK", "true")
    monkeypatch.setattr(QueryExpander, "generate_variants", lambda self, query: ["memory"])
    cfg = server.ServerConfig.from_env()
    cfg.state_path = str(tmp_path / "state.json")
    client = TestClient(server.build_app(cfg))
    response = client.post("/recall", json={"query": "miss", "limit": 2, "include_trace": True})
    assert response.status_code == 200, response.text
    payload = response.json()
    counts = _counts(payload["trace"])
    assert {name: counts[f"{name}:retry"] for name in ("bm25", "temporal", "vector")} == (
        dict.fromkeys(("bm25", "temporal", "vector"), depth or 20)
    )
    assert len(payload["results"]) == 2


def test_mcp_arm_depth(monkeypatch, recall_setup):
    pytest.importorskip("fastmcp")
    from mnemostack.mcp import server

    patch_backends, traces, reranked_counts = recall_setup
    patch_backends(server)
    monkeypatch.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", "50")
    apps = []
    monkeypatch.setattr(server.FastMCP, "run", lambda self: apps.append(self))
    assert cli.main(["mcp-serve"]) == 0
    mcp = apps[0]

    search = asyncio.run(mcp.call_tool(
        "mnemostack_search", {"query": "memory", "limit": 2, "include_trace": True}
    )).structured_content
    assert search["ok"]
    assert _counts(search["trace"]) == {"bm25": 50, "temporal": 50, "vector": 50}
    assert len(search["results"]) == 2

    answer = asyncio.run(mcp.call_tool(
        "mnemostack_answer", {"query": _INFERENCE_QUESTION, "limit": 2}
    )).structured_content
    assert answer["ok"]
    sub_trace, = [trace for query, trace in traces if query == _SUB_QUERY]
    assert _counts(sub_trace.to_dict()) == {"bm25": 50, "temporal": 50, "vector": 50}
    assert reranked_counts == [20, 20]


@pytest.mark.parametrize(
    "command, flags", [
        ("search", []),
        ("search", ["--raw"]),
        ("search", ["--query-expansion"]),
        ("answer", []),
        ("synthesize", []),
    ],
)
def test_cli_arm_depth(monkeypatch, recall_setup, capsys, command, flags):
    patch_backends, traces, reranked_counts = recall_setup
    patch_backends(cli)
    monkeypatch.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", "50")
    if "--query-expansion" in flags:
        monkeypatch.setattr(Recaller, "_expanded_queries", lambda self, query: [query, "variant"])
    format_flags = ["--format", "json"] if command == "synthesize" else ["--json"]
    assert cli.main([command, "memory", "--limit", "2", *format_flags, *flags]) == 0
    entries = traces[0][1].retrievers
    assert len(entries) == (6 if "--query-expansion" in flags else 3)
    assert {entry.name for entry in entries} == {"bm25", "temporal", "vector"}
    assert all(len(entry.ranked) == 50 for entry in entries)
    output = json.loads(capsys.readouterr().out)
    if command == "search":
        assert len(output) == 2
    if command in {"search", "answer"} and "--raw" not in flags:
        assert reranked_counts == [20]


def test_cli_synthesis_dedupes_before_applying_fact_limit(monkeypatch, recall_setup, capsys):
    patch_backends, _, _ = recall_setup
    patch_backends(cli)
    monkeypatch.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", "50")

    def search(self, query, limit=20, filters=None):
        texts = ["The roof is red.", "The roof is red.", "The garden has a pond."]
        return [
            RecallResult(id=i, text=text, score=1 / (i + 1), payload={}, sources=[self.name])
            for i, text in enumerate(texts[:limit])
        ]

    monkeypatch.setattr(_Arm, "search", search)
    assert cli.main([
        "synthesize", "memory", "--source", "vector", "--limit", "2", "--format", "json",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert [fact["text"] for fact in output["facts"]] == [
        "The roof is red.", "The garden has a pond.",
    ]
