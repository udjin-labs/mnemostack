"""Exercise configured recall depth through the command and server entry points."""

import asyncio
import io
import json
import os
import subprocess
import sys
from collections import Counter
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mnemostack import cli
from mnemostack.llm.base import LLMResponse
from mnemostack.recall import Recaller, RecallResult, RecallTrace
from mnemostack.recall import decisions as decisions_api
from mnemostack.recall.answer import AnswerGenerator
from mnemostack.recall.flow import recall_flow
from mnemostack.recall.pipeline import Pipeline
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
            for i in range(limit)
        ]


@pytest.fixture
def recall_setup(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("recall:\n  text_search: bm25\n  bm25_paths: [corpus]\n")
    monkeypatch.setenv("MNEMOSTACK_CONFIG", str(config))
    monkeypatch.setenv("MNEMOSTACK_STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setenv("MNEMOSTACK_MEMGRAPH_URI", "")
    monkeypatch.delenv("MNEMOSTACK_RECALL_ARM_DEPTH", raising=False)
    monkeypatch.delenv("MNEMOSTACK_RERANKER_BACKEND", raising=False)
    monkeypatch.delenv("MNEMOSTACK_DECISIONS_MODEL", raising=False)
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


def _decisions_response(answers):
    response = io.BytesIO(json.dumps({"answers": answers}).encode())
    response.status = 200
    response.headers = Message()
    return response


@pytest.fixture
def decisions_request(monkeypatch, recall_setup):
    monkeypatch.setenv("MNEMOSTACK_RERANKER_BACKEND", "decisions")
    monkeypatch.setenv("MNEMOSTACK_DECISIONS_MODEL", "test-decisions-model")
    monkeypatch.setenv("MNEMOSTACK_LLM_PROVIDER", "none")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-decisions-key")

    def respond(request, *, timeout):
        questions = json.loads(request.data)["questions"]
        return _decisions_response([
            {"name": question["name"], "type": "predicate", "probability": int(i == len(questions) - 1)}
            for i, question in enumerate(questions)
        ])

    send = Mock(side_effect=respond)
    monkeypatch.setattr(decisions_api, "_OPENER", SimpleNamespace(open=send))
    return send


@pytest.mark.parametrize("depth, expected", [(None, 20), (50, 50), (500, 400)])
@pytest.mark.parametrize("surface", ["serve", "asgi", "mcp-serve", "mcp-module", "search"])
def test_decisions_depth_by_surface(
    monkeypatch, recall_setup, decisions_request, tmp_path, capsys, surface, depth, expected,
):
    patch_backends, _, reranked_counts = recall_setup
    if depth is not None:
        monkeypatch.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", str(depth))
    no_llm = Mock(side_effect=AssertionError("Unexpected LLM initialization"))
    if surface in {"serve", "asgi"}:
        pytest.importorskip("fastapi")
        import uvicorn
        from fastapi.testclient import TestClient

        from mnemostack import server

        patch_backends(server)
        monkeypatch.setattr(server, "get_llm", no_llm)
        if surface == "serve":
            apps = []
            monkeypatch.setattr(uvicorn, "run", lambda app, **kw: apps.append(app))
            assert cli.main(["serve"]) == 0
            app, = apps
        else:
            config = server.ServerConfig.from_env()
            config.state_path = str(tmp_path / "state.json")
            app = server.build_app(config)
        response = TestClient(app).post("/recall", json={"query": "memory", "limit": 2})
        assert response.status_code == 200, response.text
        result = response.json()
        assert "reranker:unavailable" not in result["degraded"]
        hits = result["results"]
    elif surface in {"mcp-serve", "mcp-module"}:
        pytest.importorskip("fastmcp")
        from mnemostack.mcp import server

        patch_backends(server)
        monkeypatch.setattr(server, "get_llm", no_llm)
        apps = []
        monkeypatch.setattr(server.FastMCP, "run", lambda self: apps.append(self))
        if surface == "mcp-serve":
            assert cli.main(["mcp-serve"]) == 0
        else:
            server.main()
        mcp, = apps
        result = asyncio.run(mcp.call_tool(
            "mnemostack_search", {"query": "memory", "limit": 2},
        )).structured_content
        assert result["ok"]
        assert "reranker:unavailable" not in result["degraded"]
        hits = result["results"]
    else:
        patch_backends(cli)
        monkeypatch.setattr(cli, "get_llm", no_llm)
        assert cli.main(["search", "memory", "--limit", "2", "--require-rerank", "--json"]) == 0
        hits = json.loads(capsys.readouterr().out)
    no_llm.assert_not_called()
    assert reranked_counts == []
    assert decisions_request.call_count == 1
    body = json.loads(decisions_request.call_args.args[0].data)
    assert body["model"] == "test-decisions-model"
    assert len(body["questions"]) == expected
    assert hits[0]["text"] == body["input"].rsplit(f"\n\n[P{expected}]\n", 1)[1]


def test_cli_answer_uses_decisions_for_reranking(
    monkeypatch, recall_setup, decisions_request, capsys,
):
    patch_backends, _, reranked_counts = recall_setup
    patch_backends(cli)
    monkeypatch.setenv("MNEMOSTACK_LLM_PROVIDER", "gemini")
    assert cli.main(["answer", "memory", "--limit", "2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["answer"] == "A memory was found."
    assert reranked_counts == []
    assert decisions_request.call_count == 1


def test_cli_answer_missing_llm_key_skips_decisions(monkeypatch, recall_setup, decisions_request):
    get_llm = cli.get_llm
    patch_backends, _, _ = recall_setup
    patch_backends(cli)
    monkeypatch.setattr(cli, "get_llm", get_llm)
    monkeypatch.setenv("MNEMOSTACK_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY not set"):
        cli.main(["answer", "memory", "--limit", "2"])
    decisions_request.assert_not_called()


def test_cli_answer_requires_default_reranker_with_missing_key(monkeypatch, recall_setup, capsys):
    get_llm = cli.get_llm
    patch_backends, _, _ = recall_setup
    patch_backends(cli)
    monkeypatch.setattr(cli, "get_llm", get_llm)
    monkeypatch.setenv("MNEMOSTACK_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(SystemExit) as exc:
        cli.main(["answer", "memory", "--require-rerank"])
    assert exc.value.code == 2
    assert capsys.readouterr().err == "error: --require-rerank: reranker unavailable\n"


@pytest.mark.parametrize("surface", ["serve", "mcp-serve", "search", "answer"])
def test_decisions_missing_key_at_cli_startup(
    monkeypatch, decisions_request, capsys, surface,
):
    if surface == "serve":
        pytest.importorskip("fastapi")
    if surface == "mcp-serve":
        pytest.importorskip("fastmcp")
    monkeypatch.delenv("OPENAI_API_KEY")
    args = ["memory"] if surface in {"search", "answer"} else []
    assert cli.main([surface, *args]) == 2
    assert "OPENAI_API_KEY is required for the Decisions reranker" in capsys.readouterr().err
    decisions_request.assert_not_called()


@pytest.mark.parametrize("command", ["search", "answer"])
def test_cli_raw_works_without_decisions_key(
    monkeypatch, recall_setup, decisions_request, capsys, command,
):
    patch_backends, _, reranked_counts = recall_setup
    patch_backends(cli)
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("MNEMOSTACK_LLM_PROVIDER", "gemini")

    assert cli.main([command, "memory", "--raw", "--limit", "2", "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    if command == "search":
        assert len(output) == 2
    else:
        assert output["answer"] == "A memory was found."
    assert reranked_counts == []
    decisions_request.assert_not_called()

    with pytest.raises(SystemExit) as caught:
        cli.main([command, "memory", "--raw", "--require-rerank"])
    assert caught.value.code == 2
    assert "--require-rerank cannot be combined with --raw" in capsys.readouterr().err


def test_mcp_module_exits_cleanly_without_decisions_key(monkeypatch, decisions_request):
    pytest.importorskip("fastmcp")
    monkeypatch.delenv("OPENAI_API_KEY")
    env = os.environ.copy()
    src = Path(__file__).resolve().parents[1] / "src"
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{pythonpath}" if pythonpath else str(src)
    completed = subprocess.run(
        [sys.executable, "-m", "mnemostack.mcp.server"],
        capture_output=True, text=True, timeout=20, check=False,
        env=env,
    )
    assert completed.returncode == 2, completed.stderr
    assert completed.stderr.strip() == "error: OPENAI_API_KEY is required for the Decisions reranker"
    assert completed.stdout == ""


def test_mcp_explicit_reranker_overrides_decisions(monkeypatch, recall_setup, tmp_path):
    pytest.importorskip("fastmcp")
    from mnemostack.mcp import server

    patch_backends, _, reranked_counts = recall_setup
    patch_backends(server)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    no_llm = Mock(side_effect=AssertionError("Unexpected LLM initialization"))
    monkeypatch.setattr(server, "get_llm", no_llm)
    explicit = Mock()
    explicit.rerank.side_effect = lambda query, hits: hits[::-1]
    mcp = server.build_server(
        llm_provider="none", reranker_backend="decisions", reranker=explicit,
        state_path=str(tmp_path / "state.json"),
    )
    result = asyncio.run(mcp.call_tool(
        "mnemostack_search", {"query": "memory", "limit": 2},
    )).structured_content
    assert result["ok"], result
    explicit.rerank.assert_called_once()
    assert reranked_counts == []
    no_llm.assert_not_called()


@pytest.mark.parametrize("surface", ["http", "mcp"])
@pytest.mark.parametrize("fault", ["timeout", "empty", "partial"])
def test_decisions_failure_preserves_fused_order(
    monkeypatch, recall_setup, decisions_request, tmp_path, caplog, surface, fault,
):
    patch_backends, _, _ = recall_setup
    query = "private recall query"
    sensitive = ("fake-decisions-key", query, "Memory 0 from vector")
    if fault == "timeout":
        decisions_request.side_effect = TimeoutError(" ".join(sensitive))
        message = "Decisions request timed out"
    else:
        answers = [] if fault == "empty" else [
            {"name": "p2", "type": "predicate", "probability": 1},
        ]
        decisions_request.side_effect = None
        decisions_request.return_value = _decisions_response(answers)
        message = "Decisions HTTP 200: malformed response"
    kwargs = {"query": query, "limit": 2, "include_trace": True}
    if surface == "http":
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from mnemostack import server

        patch_backends(server)
        monkeypatch.setattr(server, "build_full_pipeline", lambda **kw: Pipeline([]))
        config = server.ServerConfig.from_env()
        config.state_path = str(tmp_path / "state.json")
        response = TestClient(server.build_app(config)).post("/recall", json=kwargs)
        assert response.status_code == 200, response.text
        result = response.json()
    else:
        pytest.importorskip("fastmcp")
        from mnemostack.mcp import server

        patch_backends(server)
        monkeypatch.setattr(server, "build_full_pipeline", lambda **kw: Pipeline([]))
        mcp = server.build_server(llm_provider="none", reranker_backend="decisions")
        result = asyncio.run(mcp.call_tool("mnemostack_search", kwargs)).structured_content
        assert result["ok"]
    assert [hit["id"] for hit in result["results"]] == [
        row[0] for row in result["trace"]["fused"][:2]
    ]
    assert "reranker:fallback" in result["degraded"]
    assert message in caplog.text
    assert all(value not in caplog.text for value in sensitive)
    assert decisions_request.call_count == 1
