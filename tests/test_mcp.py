"""Tests for MCP server — verifies build_server wires up tools correctly."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_fastmcp = pytest.importorskip("fastmcp")

from mnemostack.ingest import validate_remote_item  # noqa: E402
from mnemostack.mcp import build_server  # noqa: E402


def _list_tool_names(mcp) -> set[str]:
    """Extract registered tool names from a FastMCP instance."""
    tools = asyncio.run(mcp.list_tools())
    return {t.name for t in tools}


def test_build_server_returns_fastmcp():
    mcp = build_server(collection="test", embedding_provider="ollama")
    assert mcp is not None
    assert mcp.name == "mnemostack"


def test_build_server_registers_core_tools():
    mcp = build_server(collection="test", embedding_provider="ollama")
    names = _list_tool_names(mcp)
    assert "mnemostack_health" in names
    assert "mnemostack_search" in names
    assert "mnemostack_answer" in names


def test_build_server_without_memgraph_skips_graph_tools():
    mcp = build_server(collection="test", embedding_provider="ollama")
    names = _list_tool_names(mcp)
    assert "mnemostack_graph_query" not in names
    assert "mnemostack_graph_add_triple" not in names
    assert "mnemostack_graph_invalidate" not in names


def test_build_server_with_memgraph_adds_graph_tools():
    mcp = build_server(
        collection="test",
        embedding_provider="ollama",
        memgraph_uri="bolt://localhost:7687",
    )
    names = _list_tool_names(mcp)
    assert "mnemostack_graph_query" in names
    assert "mnemostack_graph_add_triple" in names
    assert "mnemostack_graph_invalidate" in names


def test_mcp_search_strips_internal_vector_floor_payload(monkeypatch):
    import mnemostack.mcp.server as srv

    class _FakeEmbedding:
        dimension = 3

    class _FakeVectorStore:
        def __init__(self, **_):
            pass

    class _FakeRecaller:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, **kwargs):
            return [
                SimpleNamespace(
                    id="a",
                    text="text",
                    score=0.9,
                    sources=["vector"],
                    annotations={"freshness": .5},
                    payload={
                        "public": "ok",
                        "_vector_floor_candidates": [{"id": "hidden"}],
                    },
                )
            ]

    monkeypatch.setattr(srv, "get_provider", lambda *_args, **_kwargs: _FakeEmbedding())
    monkeypatch.setattr(srv, "VectorStore", _FakeVectorStore)
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", _FakeRecaller)

    mcp = build_server(collection="test", embedding_provider="ollama", vector_floor=1)

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q", "limit": 1}))

    payload = result.structured_content
    result_payload = payload["results"][0]["payload"]
    # pipeline stages may annotate the payload (freshness, q_value, ...);
    # the contract is: public keys present, internal floor metadata stripped
    assert result_payload["public"] == "ok"
    assert payload["results"][0]["annotations"]["freshness"] == 0.5
    assert "_vector_floor_candidates" not in result_payload


def test_mcp_search_preserves_vector_floor_after_rerank_slice(monkeypatch):
    import mnemostack.mcp.server as srv

    class _FakeEmbedding:
        dimension = 3

    class _FakeVectorStore:
        def __init__(self, **_):
            pass

    class _FakeRecaller:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, **kwargs):
            return [
                SimpleNamespace(id="a", text="winner", score=0.9, sources=[], payload={}),
                SimpleNamespace(
                    id="v",
                    text="protected",
                    score=0.7,
                    sources=["vector"],
                    payload={"raw_vector_score": 0.95},
                ),
            ]

        def apply_vector_floor_after_rerank(self, results, recalled_results):
            return results + [r for r in recalled_results if r.id == "v"]

    class _FakeReranker:
        def __init__(self, **_):
            pass

        def rerank(self, query, results):
            return list(results)  # successful no-op rerank returns a new list

    monkeypatch.setattr(srv, "get_provider", lambda *_args, **_kwargs: _FakeEmbedding())
    monkeypatch.setattr(srv, "get_llm", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(srv, "VectorStore", _FakeVectorStore)
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", _FakeRecaller)
    monkeypatch.setattr(srv, "Reranker", _FakeReranker)

    mcp = build_server(collection="test", embedding_provider="ollama", vector_floor=1)

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q", "limit": 1}))

    payload = result.structured_content
    assert [item["id"] for item in payload["results"]] == ["a", "v"]


def test_mcp_search_passes_configured_rerank_mode(monkeypatch):
    import mnemostack.mcp.server as srv

    reranker_kwargs = {}

    class _FakeEmbedding:
        dimension = 3

    class _FakeVectorStore:
        def __init__(self, **_):
            pass

    class _FakeRecaller:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, **kwargs):
            return [
                SimpleNamespace(id="a", text="first", score=0.9, sources=[], payload={}),
                SimpleNamespace(id="b", text="second", score=0.8, sources=[], payload={}),
            ]

    class _FakeReranker:
        def __init__(self, **kwargs):
            reranker_kwargs.update(kwargs)

        def rerank(self, query, results):
            return list(reversed(results))

    monkeypatch.setattr(srv, "get_provider", lambda *_args, **_kwargs: _FakeEmbedding())
    monkeypatch.setattr(srv, "get_llm", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(srv, "VectorStore", _FakeVectorStore)
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", _FakeRecaller)
    monkeypatch.setattr(srv, "Reranker", _FakeReranker)

    mcp = build_server(
        collection="test",
        embedding_provider="ollama",
        rerank_mode="full_reorder",
    )

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q", "limit": 2}))

    payload = result.structured_content
    assert reranker_kwargs["rerank_mode"] == "full_reorder"
    assert [item["id"] for item in payload["results"]] == ["b", "a"]


def test_mcp_answer_passes_configured_rerank_mode(monkeypatch):
    import mnemostack.mcp.server as srv

    reranker_kwargs = {}
    answer_memories = []

    class _FakeEmbedding:
        dimension = 3

    class _FakeVectorStore:
        def __init__(self, **_):
            pass

    class _FakeRecaller:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, **kwargs):
            return [
                SimpleNamespace(id="a", text="first", score=0.9, sources=[], payload={}),
                SimpleNamespace(id="b", text="second", score=0.8, sources=[], payload={}),
            ]

    class _FakeReranker:
        def __init__(self, **kwargs):
            reranker_kwargs.update(kwargs)

        def rerank(self, query, results):
            return list(reversed(results))

    class _FakeAnswerGenerator:
        def __init__(self, **_):
            pass

        def generate(self, query, memories, **kwargs):
            answer_memories.extend(memories)
            return SimpleNamespace(
                ok=True,
                text="answer",
                confidence=0.8,
                sources=[],
                error=None,
            )

        def should_fallback(self, answer):
            return False

    monkeypatch.setattr(srv, "get_provider", lambda *_args, **_kwargs: _FakeEmbedding())
    monkeypatch.setattr(srv, "get_llm", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(srv, "VectorStore", _FakeVectorStore)
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", _FakeRecaller)
    monkeypatch.setattr(srv, "Reranker", _FakeReranker)
    monkeypatch.setattr(srv, "AnswerGenerator", _FakeAnswerGenerator)

    mcp = build_server(
        collection="test",
        embedding_provider="ollama",
        rerank_mode="full_reorder",
    )

    result = asyncio.run(mcp.call_tool("mnemostack_answer", {"query": "q", "limit": 2}))

    assert result.structured_content["ok"] is True
    assert reranker_kwargs["rerank_mode"] == "full_reorder"
    assert [item.id for item in answer_memories] == ["b", "a"]


def _patch_minimal(monkeypatch, srv, recaller_cls, reranker_cls=None):
    class _FakeEmbedding:
        dimension = 3

    class _FakeVectorStore:
        def __init__(self, **_):
            pass

    class _PassReranker:
        def __init__(self, **_):
            pass

        def rerank(self, query, results):
            return list(results)  # successful no-op rerank returns a new list

    monkeypatch.setattr(srv, "get_provider", lambda *_args, **_kwargs: _FakeEmbedding())
    monkeypatch.setattr(srv, "get_llm", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(srv, "VectorStore", _FakeVectorStore)
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", recaller_cls)
    monkeypatch.setattr(srv, "Reranker", reranker_cls or _PassReranker)


class _OneHitRecaller:
    def __init__(self, **_):
        pass

    def recall(self, query, limit=10, **kwargs):
        return [SimpleNamespace(id="a", text="text", score=0.9, sources=["vector"], payload={})]


def test_mcp_search_returns_degraded_empty_when_healthy(monkeypatch):
    import mnemostack.mcp.server as srv

    _patch_minimal(monkeypatch, srv, _OneHitRecaller)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q"}))
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["degraded"] == []
    assert "trace" not in payload


def test_mcp_search_trace_opt_in(monkeypatch):
    import mnemostack.mcp.server as srv

    _patch_minimal(monkeypatch, srv, _OneHitRecaller)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(
        mcp.call_tool("mnemostack_search", {"query": "q", "include_trace": True})
    )
    payload = result.structured_content

    assert payload["ok"] is True
    assert "trace" in payload
    assert "fused" in payload["trace"]


def test_build_server_uses_injected_reranker_without_resolving_an_llm(monkeypatch):
    """A ready reranker instance wins over internal construction — and no
    answer LLM is resolved for reranking, so a scoring reranker works with no
    generative LLM configured (previously this took a get_llm monkeypatch)."""
    import mnemostack.mcp.server as srv

    class _Reversing:
        def rerank(self, query, results):
            return list(reversed(results))

    class _TwoHitRecaller:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, **kwargs):
            return [
                SimpleNamespace(id=i, text=i, score=s, sources=["vector"], payload={})
                for i, s in (("a", 0.9), ("b", 0.8))
            ]

    _patch_minimal(monkeypatch, srv, _TwoHitRecaller)

    def _no_llm(*_a, **_k):
        raise AssertionError("an injected reranker must not resolve an LLM")

    monkeypatch.setattr(srv, "get_llm", _no_llm)
    mcp = build_server(
        collection="test", embedding_provider="ollama", reranker=_Reversing()
    )

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q"}))
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["degraded"] == []  # injected reranker ran, no fallback
    assert [r["id"] for r in payload["results"]] == ["b", "a"]


def test_build_server_recall_middleware_wraps_the_flow(monkeypatch):
    """The middleware receives the REAL recall_flow first, so it can widen /
    merge / re-rank around it and forward **kwargs verbatim — no need to
    reproduce the flow's keyword contract. Two hits truncated to one prove
    the middleware's RETURN VALUE is what the tool answers with."""
    import mnemostack.mcp.server as srv

    class _TwoHits:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, **kwargs):
            return [
                SimpleNamespace(id=i, text=i, score=s, sources=["vector"], payload={})
                for i, s in (("a", 0.9), ("b", 0.8))
            ]

    seen: dict = {}

    def middleware(flow, recaller, query, limit, **kwargs):
        seen["flow_is_module_flow"] = flow is srv.recall_flow
        seen["kwargs"] = set(kwargs)
        results = flow(recaller, query, limit, **kwargs)
        assert len(results) == 2  # the wrapped flow really ran
        return results[:1]  # a policy decision only visible if consumed

    _patch_minimal(monkeypatch, srv, _TwoHits)
    mcp = build_server(
        collection="test", embedding_provider="ollama", recall_middleware=middleware
    )

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q"}))
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["count"] == 1  # 2 recalled — only the middleware's cut survives
    assert [r["id"] for r in payload["results"]] == ["a"]
    assert seen["flow_is_module_flow"]
    assert {"pipeline", "reranker", "filters", "trace", "token_budget",
            "include_invalidated", "as_of", "tenant"} <= seen["kwargs"]


def test_broken_injected_reranker_still_degrades_fail_open(monkeypatch):
    """An injected instance that raises at rerank time takes the same
    fail-open path as the built-in one: results served, reranker:fallback."""
    import mnemostack.mcp.server as srv

    class _Boom:
        def rerank(self, query, results):
            raise RuntimeError("cross-encoder down")

    _patch_minimal(monkeypatch, srv, _OneHitRecaller)
    mcp = build_server(
        collection="test", embedding_provider="ollama", reranker=_Boom()
    )

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q"}))
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["results"]
    assert payload["degraded"] == ["reranker:fallback"]


def test_mcp_search_reports_no_parse_as_note_not_degradation(monkeypatch):
    """A query without a parseable date is ROUTINE — the client payload
    surfaces it authoritatively in notes, while degraded keeps a DEPRECATED
    back-compat duplicate (until the next major) so pre-notes clients
    matching the stable tag string keep working."""
    import mnemostack.mcp.server as srv

    class _NoParseRecaller:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, **kwargs):
            trace = kwargs.get("trace")
            if trace is not None:
                # What the temporal retriever's explain_empty produces on
                # any date-less query.
                trace.mark("temporal:no_parse")
            return [
                SimpleNamespace(
                    id="a", text="text", score=0.9, sources=["vector"], payload={}
                )
            ]

    _patch_minimal(monkeypatch, srv, _NoParseRecaller)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q"}))
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["degraded"] == ["temporal:no_parse"]
    assert payload["notes"] == ["temporal:no_parse"]


def test_mcp_search_degraded_on_reranker_failure(monkeypatch):
    import mnemostack.mcp.server as srv

    class _BoomReranker:
        def __init__(self, **_):
            pass

        def rerank(self, query, results):
            raise RuntimeError("llm down")

    _patch_minimal(monkeypatch, srv, _OneHitRecaller, _BoomReranker)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q"}))
    payload = result.structured_content

    assert payload["ok"] is True  # fail-open
    assert payload["degraded"] == ["reranker:fallback"]
    assert payload["results"]


def test_mcp_answer_carries_degraded(monkeypatch):
    import mnemostack.mcp.server as srv

    class _FakeAnswerGen:
        def __init__(self, **_):
            pass

        def generate(self, query, memories, **kwargs):
            return SimpleNamespace(
                ok=True, text="42", confidence=0.9, sources=["s"], error=None
            )

        def should_fallback(self, answer):
            return False

    _patch_minimal(monkeypatch, srv, _OneHitRecaller)
    monkeypatch.setattr(srv, "AnswerGenerator", _FakeAnswerGen)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(mcp.call_tool("mnemostack_answer", {"query": "q"}))
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["degraded"] == []
    assert payload["notes"] == []  # both lists present on the answer payload too


def test_mcp_answer_missing_llm_key_skips_decisions(monkeypatch):
    import mnemostack.mcp.server as srv
    from mnemostack.recall import decisions

    get_llm = srv.get_llm
    _patch_minimal(monkeypatch, srv, _OneHitRecaller)
    monkeypatch.setattr(srv, "get_llm", get_llm)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-decisions-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    opener = MagicMock()
    opener.open.side_effect = RuntimeError("unexpected Decisions request")
    monkeypatch.setattr(decisions, "_OPENER", opener)
    mcp = build_server(
        collection="test", embedding_provider="ollama",
        llm_provider="gemini", reranker_backend="decisions",
    )

    result = asyncio.run(mcp.call_tool("mnemostack_answer", {"query": "q"}))

    assert result.structured_content == {
        "ok": False,
        "query": "q",
        "error": "GEMINI_API_KEY not set (env var or explicit api_key param)",
    }
    opener.open.assert_not_called()


def test_main_state_path_defaults_to_none(monkeypatch):
    """`mnemostack-mcp` must not pin the legacy /tmp path: with the env var
    unset, build_server receives None and resolves default_state_path()."""
    import mnemostack.mcp.server as srv

    captured: dict = {}

    def _fake_build_server(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr(srv, "build_server", _fake_build_server)
    monkeypatch.delenv("MNEMOSTACK_STATE_PATH", raising=False)

    srv.main()

    assert captured["state_path"] is None


def test_main_state_path_respects_env(monkeypatch):
    import mnemostack.mcp.server as srv

    captured: dict = {}

    def _fake_build_server(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr(srv, "build_server", _fake_build_server)
    monkeypatch.setenv("MNEMOSTACK_STATE_PATH", "/custom/state.json")

    srv.main()

    assert captured["state_path"] == "/custom/state.json"


def test_mcp_search_threads_filters_to_recaller(monkeypatch):
    import mnemostack.mcp.server as srv

    captured = {}

    class _FilterCapturingRecaller:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, filters=None, **kwargs):
            captured["filters"] = filters
            return [
                SimpleNamespace(id="a", text="text", score=0.9, sources=["vector"], payload={})
            ]

    _patch_minimal(monkeypatch, srv, _FilterCapturingRecaller)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(
        mcp.call_tool("mnemostack_search", {"query": "q", "filters": {"tenant": "a"}})
    )

    assert result.structured_content["ok"] is True
    assert captured["filters"] == {"tenant": "a"}


class _ThreeHitRecaller:
    def __init__(self, **_):
        pass

    def recall(self, query, limit=10, **kwargs):
        # each text is 4 ASCII chars ≈ 1 estimated token
        return [
            SimpleNamespace(
                id=str(i), text="tttt", score=0.9 - i * 0.1, sources=["vector"], payload={}
            )
            for i in range(min(limit, 3))
        ]


def test_mcp_search_reports_tokens_estimate(monkeypatch):
    import mnemostack.mcp.server as srv

    _patch_minimal(monkeypatch, srv, _ThreeHitRecaller)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q", "limit": 3}))
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["tokens_estimate"] == 3


def test_mcp_search_token_budget_trims_results(monkeypatch):
    import mnemostack.mcp.server as srv

    _patch_minimal(monkeypatch, srv, _ThreeHitRecaller)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(
        mcp.call_tool("mnemostack_search", {"query": "q", "limit": 3, "token_budget": 2})
    )
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["count"] == 2
    assert payload["tokens_estimate"] == 2


def test_mcp_server_default_token_budget_applies(monkeypatch):
    import mnemostack.mcp.server as srv

    _patch_minimal(monkeypatch, srv, _ThreeHitRecaller)
    mcp = build_server(collection="test", embedding_provider="ollama", token_budget=1)

    result = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q", "limit": 3}))
    assert result.structured_content["count"] == 1

    # per-call budget overrides the server-wide default
    result = asyncio.run(
        mcp.call_tool("mnemostack_search", {"query": "q", "limit": 3, "token_budget": 3})
    )
    assert result.structured_content["count"] == 3


def test_mcp_answer_reports_tokens(monkeypatch):
    import mnemostack.mcp.server as srv

    class _FakeAnswerGen:
        def __init__(self, **_):
            pass

        def generate(self, query, memories, **kwargs):
            return SimpleNamespace(
                ok=True, text="42", confidence=0.9, sources=["s"], error=None, tokens_used=123
            )

        def should_fallback(self, answer):
            return False

    _patch_minimal(monkeypatch, srv, _ThreeHitRecaller)
    monkeypatch.setattr(srv, "AnswerGenerator", _FakeAnswerGen)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(
        mcp.call_tool("mnemostack_answer", {"query": "q", "limit": 3, "token_budget": 2})
    )
    payload = result.structured_content

    assert payload["ok"] is True
    assert payload["tokens_estimate"] == 2
    assert payload["tokens_used"] == 123


def test_mcp_answer_prefers_generator_context_estimate(monkeypatch):
    import mnemostack.mcp.server as srv

    class _FakeAnswerGen:
        def __init__(self, **_):
            pass

        def generate(self, query, memories, **kwargs):
            return SimpleNamespace(
                ok=True,
                text="42",
                confidence=0.9,
                sources=["s"],
                error=None,
                tokens_used=None,
                # the retry paths can answer from a different pool than the
                # primary recall — the surface must report this value
                context_tokens_estimate=77,
            )

        def should_fallback(self, answer):
            return False

    _patch_minimal(monkeypatch, srv, _ThreeHitRecaller)
    monkeypatch.setattr(srv, "AnswerGenerator", _FakeAnswerGen)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(mcp.call_tool("mnemostack_answer", {"query": "q", "limit": 3}))
    assert result.structured_content["tokens_estimate"] == 77


def test_mcp_invalidate_tool_marks_ids(monkeypatch):
    import mnemostack.mcp.server as srv

    class _RecordingVector:
        def __init__(self, **_):
            self.calls = []

        def invalidate(self, ids, *, invalidated_at=None, valid_until=None, index_root=None):
            self.calls.append((list(ids), invalidated_at, valid_until))
            return len(ids)

    vec = _RecordingVector()

    class _FakeEmbedding:
        dimension = 3

    monkeypatch.setattr(srv, "get_provider", lambda *_a, **_k: _FakeEmbedding())
    monkeypatch.setattr(srv, "VectorStore", lambda **_: vec)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(
        mcp.call_tool(
            "mnemostack_invalidate",
            {"ids": ["7", "d9428888-122b-11e1-b85c-61cd3cbb3210"],
             "valid_until": "2026-06-01"},
        )
    )
    payload = result.structured_content
    assert payload["ok"] is True
    assert payload["requested"] == 2
    assert payload["invalidated"] == 2
    assert vec.calls == [
        ([7, "d9428888-122b-11e1-b85c-61cd3cbb3210"], None, "2026-06-01")
    ]


def test_mcp_invalidate_tool_registered():
    mcp = build_server(collection="test", embedding_provider="ollama")
    names = _list_tool_names(mcp)
    assert "mnemostack_invalidate" in names


def test_mcp_search_threads_validity_params(monkeypatch):
    import mnemostack.mcp.server as srv

    captured = {}

    class _CapturingRecaller:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, filters=None, include_invalidated=False,
                   as_of=None, **_):
            captured["include_invalidated"] = include_invalidated
            captured["as_of"] = as_of
            return [SimpleNamespace(id="a", text="t", score=0.9, sources=["v"], payload={})]

        def apply_vector_floor_after_rerank(self, results, recalled):
            return results

    _patch_minimal(monkeypatch, srv, _CapturingRecaller)
    mcp = build_server(collection="test", embedding_provider="ollama")

    asyncio.run(
        mcp.call_tool(
            "mnemostack_search",
            {"query": "q", "include_invalidated": True, "as_of": "2026-03-01"},
        )
    )
    assert captured == {"include_invalidated": True, "as_of": "2026-03-01"}


def test_mcp_invalidate_works_without_embedding_provider(monkeypatch):
    import mnemostack.mcp.server as srv

    class _RecordingVector:
        def __init__(self, **_):
            self.called = False

        def invalidate(self, ids, **_):
            self.called = True
            return len(ids)

    vec = _RecordingVector()

    def _no_provider(*_a, **_k):
        raise RuntimeError("GEMINI_API_KEY not set")

    # Embedding provider is unavailable — invalidation is payload-only and must
    # still work (it builds a dimension-only store, no embeddings).
    monkeypatch.setattr(srv, "get_provider", _no_provider)
    monkeypatch.setattr(srv, "VectorStore", lambda **_: vec)
    mcp = build_server(collection="test", embedding_provider="ollama")

    result = asyncio.run(mcp.call_tool("mnemostack_invalidate", {"ids": ["7"]}))
    payload = result.structured_content
    assert payload["ok"] is True
    assert payload["invalidated"] == 1
    assert vec.called is True


def test_mcp_invalidate_accepts_numeric_ids(monkeypatch):
    import mnemostack.mcp.server as srv

    class _RecordingVector:
        def __init__(self, **_):
            self.ids = None

        def invalidate(self, ids, **_):
            self.ids = list(ids)
            return len(ids)

    vec = _RecordingVector()

    class _FakeEmbedding:
        dimension = 3

    monkeypatch.setattr(srv, "get_provider", lambda *_a, **_k: _FakeEmbedding())
    monkeypatch.setattr(srv, "VectorStore", lambda **_: vec)
    mcp = build_server(collection="test", embedding_provider="ollama")

    # JSON integer ids must not be rejected by the tool schema, and reach
    # invalidate as ints (matching numeric-id Qdrant collections).
    result = asyncio.run(mcp.call_tool("mnemostack_invalidate", {"ids": [1, 2]}))
    assert result.structured_content["ok"] is True
    assert vec.ids == [1, 2]


def test_mcp_invalidate_passes_index_root(monkeypatch):
    import mnemostack.mcp.server as srv

    class _RecordingVector:
        def __init__(self, **_):
            self.kwargs = None

        def invalidate(self, ids, **kwargs):
            self.kwargs = kwargs
            return len(ids)

    vec = _RecordingVector()

    class _FakeEmbedding:
        dimension = 3

    monkeypatch.setattr(srv, "get_provider", lambda *_a, **_k: _FakeEmbedding())
    monkeypatch.setattr(srv, "VectorStore", lambda **_: vec)
    mcp = build_server(collection="test", embedding_provider="ollama")

    asyncio.run(mcp.call_tool(
        "mnemostack_invalidate", {"ids": ["7"], "index_root": "/root/A"}
    ))
    assert vec.kwargs["index_root"] == "/root/A"


def test_mcp_invalidate_shared_contract_and_error_kind(monkeypatch):
    """Lifecycle-surface parity: the tool enforces the same validator as
    POST /invalidate and reports error_kind on every failure shape."""
    import mnemostack.mcp.server as srv

    class _RecordingVector:
        def __init__(self, **_):
            self.called = False

        def invalidate(self, ids, **_):
            self.called = True
            return len(ids)

    vec = _RecordingVector()

    class _FakeEmbedding:
        dimension = 3

    monkeypatch.setattr(srv, "get_provider", lambda *_a, **_k: _FakeEmbedding())
    monkeypatch.setattr(srv, "VectorStore", lambda **_: vec)
    mcp = build_server(collection="test", embedding_provider="ollama")

    bad = asyncio.run(
        mcp.call_tool(
            "mnemostack_invalidate", {"ids": ["7"], "valid_until": "garbage"}
        )
    ).structured_content
    assert bad["ok"] is False and bad["error_kind"] == "invalid_argument"
    assert vec.called is False  # rejected before any store round-trip

    blank = asyncio.run(
        mcp.call_tool("mnemostack_invalidate", {"ids": ["7"], "index_root": " "})
    ).structured_content
    assert blank["ok"] is False and blank["error_kind"] == "invalid_argument"
    assert vec.called is False

    # List bounds are enforced INSIDE the handler (no schema-level caps), so
    # violations return the documented structured shape, not a protocol error.
    over = asyncio.run(
        mcp.call_tool("mnemostack_invalidate", {"ids": ["7"] * 257})
    ).structured_content
    assert over["ok"] is False and over["error_kind"] == "invalid_argument"
    empty = asyncio.run(
        mcp.call_tool("mnemostack_invalidate", {"ids": []})
    ).structured_content
    assert empty["ok"] is False and empty["error_kind"] == "invalid_argument"
    assert vec.called is False

    # A digit string past CPython's int-from-str limit must be classified
    # as invalid_argument, not leak a ValueError as error_kind "error".
    huge = asyncio.run(
        mcp.call_tool("mnemostack_invalidate", {"ids": ["9" * 5000]})
    ).structured_content
    assert huge["ok"] is False and huge["error_kind"] == "invalid_argument"
    assert vec.called is False


def test_mcp_invalidate_pre_bootstrap_is_zero_not_error(monkeypatch):
    """Agent-R6: before the first write the collection doesn't exist —
    HTTP /invalidate reports zero effect; the MCP twin must match instead
    of surfacing an opaque error_kind 'error'."""
    import mnemostack.mcp.server as srv

    class _FreshVector:
        def __init__(self, **_):
            self.invalidate_called = False

        def collection_exists(self):
            return False

        def invalidate(self, ids, **_):  # pragma: no cover — must not run
            self.invalidate_called = True
            raise ValueError("Collection not found")

    vec = _FreshVector()

    class _FakeEmbedding:
        dimension = 3

    monkeypatch.setattr(srv, "get_provider", lambda *_a, **_k: _FakeEmbedding())
    monkeypatch.setattr(srv, "VectorStore", lambda **_: vec)
    mcp = build_server(collection="test", embedding_provider="ollama")

    res = asyncio.run(
        mcp.call_tool("mnemostack_invalidate", {"ids": ["7"]})
    ).structured_content
    assert res == {"ok": True, "requested": 1, "invalidated": 0}
    assert vec.invalidate_called is False


# --- service-key auth (multi-tenant) ---


def _auth_mcp(
    tmp_path, monkeypatch, *, scopes="read", tenant="alpha", rec=None, memgraph=None,
    secret_policy="off", on_retracted="reactivate",
):
    import mnemostack.mcp.server as srv
    from mnemostack.auth import FileKeyStore

    monkeypatch.setattr(srv, "get_provider", lambda *a, **k: SimpleNamespace(dimension=3))
    monkeypatch.setattr(srv, "VectorStore", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])

    class _Rec:
        def __init__(self, **_):
            pass

        def recall(self, query, limit=10, **kwargs):
            if rec is not None:
                rec["tenant"] = kwargs.get("tenant")
            return []

    monkeypatch.setattr(srv, "Recaller", _Rec)
    ks = tmp_path / "keys.json"
    _kid, key = FileKeyStore(ks).issue(tenant, scopes)
    return build_server(
        collection="test",
        embedding_provider="ollama",
        memgraph_uri=memgraph,
        auth_enabled=True,
        api_key=key,
        keys_file=str(ks),
        secret_policy=secret_policy,
        on_retracted=on_retracted,
    )


def test_mcp_auth_boot_validates_key(tmp_path):
    from mnemostack.auth import FileKeyStore

    with pytest.raises(ValueError):  # auth on but no key
        build_server(collection="t", embedding_provider="ollama", auth_enabled=True, api_key=None)
    ks = tmp_path / "keys.json"
    FileKeyStore(ks).issue("alpha", "read")
    with pytest.raises(ValueError):  # auth on but wrong key
        build_server(
            collection="t",
            embedding_provider="ollama",
            auth_enabled=True,
            api_key="msk_wrong",
            keys_file=str(ks),
        )


def test_mcp_auth_scope_enforced(tmp_path, monkeypatch):
    mcp = _auth_mcp(tmp_path, monkeypatch, scopes="read")  # read only
    s = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q", "limit": 1}))
    assert s.structured_content["ok"] is True  # read scope: allowed
    f = asyncio.run(mcp.call_tool("mnemostack_feedback", {"hit_id": "x", "signal": "useful"}))
    assert f.structured_content["ok"] is False and "scope" in f.structured_content["error"]


def test_mcp_auth_threads_tenant_into_feedback(tmp_path, monkeypatch):
    # mnemostack_feedback records into the key's tenant partition of the learning
    # state, so one tenant's feedback can't move another's ranking.
    import mnemostack.mcp.server as srv

    captured: dict[str, object] = {}

    def _spy(_pipeline, **kw):
        captured.update(kw)
        return SimpleNamespace(to_dict=lambda: {"ok": True})

    monkeypatch.setattr(srv, "apply_feedback", _spy)
    mcp = _auth_mcp(tmp_path, monkeypatch, tenant="acme", scopes="write")
    asyncio.run(mcp.call_tool("mnemostack_feedback", {"hit_id": "h", "signal": "useful"}))
    assert captured["tenant"] == "acme"


def test_mcp_auth_threads_tenant_into_recall(tmp_path, monkeypatch):
    rec = {}
    mcp = _auth_mcp(tmp_path, monkeypatch, tenant="acme", rec=rec)
    asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q", "limit": 1}))
    assert rec["tenant"] == "acme"  # recall scoped to the key's tenant


def test_mcp_auth_revoked_key_denies_mid_session(tmp_path, monkeypatch):
    import mnemostack.mcp.server as srv
    from mnemostack.auth import FileKeyStore

    monkeypatch.setattr(srv, "get_provider", lambda *a, **k: SimpleNamespace(dimension=3))
    monkeypatch.setattr(srv, "VectorStore", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", lambda **_: SimpleNamespace(recall=lambda *a, **k: []))
    ks = tmp_path / "keys.json"
    store = FileKeyStore(ks)
    kid, key = store.issue("alpha", "read")
    mcp = build_server(
        collection="t", embedding_provider="ollama", auth_enabled=True, api_key=key, keys_file=str(ks)
    )
    store.revoke(kid)  # revoked after boot — per-call re-verify must catch it
    r = asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q"}))
    assert r.structured_content["ok"] is False and "revoked" in r.structured_content["error"]


def test_mcp_graph_tools_scoped_under_tenant(tmp_path, monkeypatch):
    # Graph tools are tenant-scoped now (not fail-closed): the caller's tenant is
    # threaded into the structured query/write so it only ever touches its own
    # tenant's subgraph.
    import mnemostack.graph.factory as gf

    rec: dict[str, str | None] = {}

    class _FakeGS:
        def query_triples(self, **kw):
            rec["q_tenant"] = kw.get("tenant")
            return []

        def add_triple(self, **kw):
            rec["w_tenant"] = kw.get("tenant")

        def close(self):
            pass

    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: _FakeGS())
    # admin implies read + write, so one key exercises both tools.
    mcp = _auth_mcp(tmp_path, monkeypatch, tenant="acme", scopes="admin", memgraph="bolt://x")

    q = asyncio.run(mcp.call_tool("mnemostack_graph_query", {}))
    assert q.structured_content["ok"] is True
    assert rec["q_tenant"] == "acme"  # read query confined to the key's tenant

    w = asyncio.run(
        mcp.call_tool(
            "mnemostack_graph_add_triple", {"subject": "a", "predicate": "KNOWS", "obj": "b"}
        )
    )
    assert w.structured_content["ok"] is True
    assert rec["w_tenant"] == "acme"  # write stamped with the key's tenant


def test_mcp_graph_add_triple_validates_memory_id_in_callers_tenant(tmp_path, monkeypatch):
    from test_inspector import _seeded_store

    import mnemostack.graph.factory as factory
    import mnemostack.mcp.server as srv

    graph = MagicMock()
    monkeypatch.setattr(factory, "make_graph_store", MagicMock(return_value=graph))
    mcp = _auth_mcp(tmp_path, monkeypatch, scopes="write", memgraph="bolt://graph")
    store = _seeded_store()
    monkeypatch.setattr(srv, "VectorStore", lambda **_: store)

    def call(memory_id):
        result = asyncio.run(mcp.call_tool("mnemostack_graph_add_triple", {
            "subject": "Alice", "predicate": "OWNS", "obj": "Atlas", "memory_id": memory_id,
        }))
        return result.structured_content

    for memory_id in (3, 999, "invalid"):
        result = call(memory_id)
        assert result["ok"] is False
        assert result["error_kind"] == "invalid_argument"
        assert result["status_code"] == 422
        if memory_id != "invalid":
            assert result["error"] == "memory_id not found"
    graph.add_triple.assert_not_called()
    assert call("001")["ok"] is True
    assert graph.add_triple.call_args.kwargs["properties"] == {"memory_id": "1"}
    assert graph.add_triple.call_args.kwargs["tenant"] == "alpha"


@pytest.mark.parametrize("secret_policy", ["off", "block"])
def test_mcp_graph_add_triple_keep_and_restore(tmp_path, monkeypatch, secret_policy):
    graph = MagicMock()
    graph.add_triple.side_effect = lambda **kwargs: kwargs["keep_closed"]
    monkeypatch.setattr("mnemostack.graph.factory.make_graph_store", lambda *a, **kw: graph)
    mcp = _auth_mcp(
        tmp_path, monkeypatch, scopes="write", memgraph="bolt://x",
        secret_policy=secret_policy, on_retracted="keep",
    )
    args = {"subject": "alice", "predicate": "KNOWS", "obj": "bob"}
    for payload, kept in ((args, True), ({**args, "restore": True}, False)):
        result = asyncio.run(mcp.call_tool("mnemostack_graph_add_triple", payload))
        assert result.structured_content == {"ok": True, **args, "kept_closed": kept}
        assert graph.add_triple.call_args.kwargs["keep_closed"] is kept


def test_mcp_graph_add_triple_needs_write_scope(tmp_path, monkeypatch):
    # A read-only key can't write graph facts even though the tool is un-gated.
    import mnemostack.graph.factory as gf

    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: MagicMock())
    mcp = _auth_mcp(tmp_path, monkeypatch, tenant="acme", scopes="read", memgraph="bolt://x")
    w = asyncio.run(
        mcp.call_tool(
            "mnemostack_graph_add_triple", {"subject": "a", "predicate": "KNOWS", "obj": "b"}
        )
    )
    assert w.structured_content["ok"] is False and "scope" in w.structured_content["error"]


@pytest.mark.parametrize("secret_policy", ["off", "block"])
def test_mcp_graph_invalidate_needs_write_scope(tmp_path, monkeypatch, secret_policy):
    import mnemostack.graph.factory as gf

    graph = MagicMock()
    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: graph)
    mcp = _auth_mcp(tmp_path, monkeypatch, scopes="read", memgraph="bolt://x",
                    secret_policy=secret_policy)
    subject = ["a"] if secret_policy == "block" else "a"
    result = asyncio.run(mcp.call_tool(
        "mnemostack_graph_invalidate", {"subject": subject, "predicate": "P", "obj": "b"},
    )).structured_content
    assert result["ok"] is False and result["error_kind"] == "unauthorized"
    graph.invalidate.assert_not_called()


@pytest.mark.parametrize("auth_enabled", [True, False])
def test_mcp_graph_invalidate_passes_tenant_and_allows_secret(tmp_path, monkeypatch, auth_enabled):
    import mnemostack.graph.factory as gf

    graph = MagicMock()
    graph.invalidate.return_value = 1
    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: graph)
    if auth_enabled:
        mcp = _auth_mcp(tmp_path, monkeypatch, scopes="write", tenant="acme", memgraph="bolt://x",
                        secret_policy="block")
    else:
        mcp = build_server(memgraph_uri="bolt://x", auth_enabled=False, default_tenant="acme",
                           secret_policy="block")
    token = "gh" + "p_" + "test" + "Ab7cDe9f" * 4
    result = asyncio.run(mcp.call_tool(
        "mnemostack_graph_invalidate",
        {"subject": token, "predicate": "P", "obj": "b", "valid_until": "2026-01-01"},
    )).structured_content
    assert result == {"ok": True, "closed": 1}
    graph.invalidate.assert_called_once_with(token, "P", "b", "2026-01-01", tenant="acme")


@pytest.mark.parametrize("wrong_name", [False, True])
def test_mcp_graph_invalidate_rejects_malformed_arguments(tmp_path, monkeypatch, caplog, wrong_name):
    import mnemostack.graph.factory as gf

    make_store = MagicMock()
    monkeypatch.setattr(gf, "make_graph_store", make_store)
    mcp = _auth_mcp(tmp_path, monkeypatch, scopes="write", memgraph="bolt://x",
                    secret_policy="block")
    token = "gh" + "p_" + "test" + "Ab7cDe9f" * 4
    arguments = {"predicate": "P", "obj": "b"}
    if wrong_name:
        arguments.update(subject="a", wrong_argument=token)
    else:
        arguments["subject"] = [token]
    with caplog.at_level("DEBUG"):
        result = asyncio.run(mcp.call_tool("mnemostack_graph_invalidate", arguments))
    assert result.structured_content == {
        "ok": False, "error": "invalid tool arguments", "error_kind": "invalid_argument",
    }
    assert token not in str(result)
    assert token not in caplog.text
    make_store.assert_not_called()


@pytest.mark.parametrize("invalid", [
    {"subject": " "}, {"valid_until": "bad date"}, {"valid_until": "current"},
    {"valid_until": "9999-12-31T23:59:59-01:00"},
    {"valid_until": "0001-01-01T00:00:00+01:00"},
])
def test_mcp_graph_invalidate_rejects_invalid_fields(tmp_path, monkeypatch, invalid):
    import mnemostack.graph.factory as gf

    graph = MagicMock()
    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: graph)
    mcp = _auth_mcp(tmp_path, monkeypatch, scopes="write", memgraph="bolt://x")
    result = asyncio.run(mcp.call_tool(
        "mnemostack_graph_invalidate", {"subject": "a", "predicate": "P", "obj": "b", **invalid},
    )).structured_content
    assert result["ok"] is False and result["error_kind"] == "invalid_argument"
    if "valid_until" in invalid:
        assert result["error"] == "valid_until must be ISO-8601"
    graph.invalidate.assert_not_called()


def test_mcp_graph_invalidate_closes_store_on_failure(tmp_path, monkeypatch):
    import mnemostack.graph.factory as gf

    graph = MagicMock()
    graph.invalidate.side_effect = RuntimeError("graph failed")
    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: graph)
    mcp = _auth_mcp(tmp_path, monkeypatch, scopes="write", memgraph="bolt://x")
    result = asyncio.run(mcp.call_tool(
        "mnemostack_graph_invalidate", {"subject": "a", "predicate": "P", "obj": "b"},
    )).structured_content
    assert result["ok"] is False and result["error_kind"] == "error"
    graph.close.assert_called_once_with()


def test_mcp_graph_invalidate_succeeds_when_close_fails(tmp_path, monkeypatch, caplog):
    import mnemostack.graph.factory as gf

    private_message = "private graph store close details"
    graph = MagicMock()
    graph.invalidate.return_value = 1
    graph.close.side_effect = RuntimeError(private_message)
    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: graph)
    mcp = _auth_mcp(tmp_path, monkeypatch, scopes="write", memgraph="bolt://x")
    with caplog.at_level("DEBUG"):
        result = asyncio.run(mcp.call_tool(
            "mnemostack_graph_invalidate", {"subject": "a", "predicate": "P", "obj": "b"},
        ))
    assert result.structured_content == {"ok": True, "closed": 1}
    assert private_message not in str(result)
    assert private_message not in caplog.text


def test_mcp_auth_recall_pipeline_keeps_scoped_graph(tmp_path, monkeypatch):
    # The graph is tenant-scoped now, so under auth the recall pipeline KEEPS the
    # graph: GraphResurrection confines its walk to the caller's tenant (via the
    # pipeline context) rather than being dropped entirely.
    import mnemostack.mcp.server as srv

    real = srv.build_full_pipeline
    captured = {}

    def _spy(**kw):
        captured.setdefault("graph_uri", kw.get("graph_uri"))
        return real(**kw)

    monkeypatch.setattr(srv, "build_full_pipeline", _spy)
    mcp = _auth_mcp(tmp_path, monkeypatch, memgraph="bolt://x")
    asyncio.run(mcp.call_tool("mnemostack_search", {"query": "q", "limit": 1}))
    assert captured["graph_uri"] == "bolt://x"


# ----------------------------------------------------- mnemostack_remember


class _RememberEmbedding:
    dimension = 3

    def __init__(self):
        self.embedded: list[str] = []

    def embed(self, text):
        self.embedded.append(text)
        return [0.1, 0.2, 0.3]

    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]


def _remember_mcp(
    tmp_path, monkeypatch, *, scopes="read,write", tenant="alpha",
    secret_policy="off", on_retracted="reactivate",
):
    """MCP server with a REAL in-memory vector store behind the remember tool."""
    from qdrant_client import QdrantClient

    import mnemostack.mcp.server as srv
    from mnemostack.auth import FileKeyStore
    from mnemostack.vector import VectorStore

    emb = _RememberEmbedding()
    store = VectorStore(collection="rem", dimension=3)
    store.client = QdrantClient(":memory:")
    store.ensure_collection()
    monkeypatch.setattr(srv, "get_provider", lambda *a, **k: emb)
    monkeypatch.setattr(srv, "VectorStore", lambda **_: store)
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", lambda **_: MagicMock())
    ks = tmp_path / "keys.json"
    _kid, key = FileKeyStore(ks).issue(tenant, scopes)
    mcp = build_server(
        collection="rem",
        embedding_provider="ollama",
        auth_enabled=True,
        api_key=key,
        keys_file=str(ks),
        secret_policy=secret_policy,
        on_retracted=on_retracted,
    )
    return mcp, store, emb


def test_mcp_remember_stores_under_the_key_tenant(tmp_path, monkeypatch):
    mcp, store, _emb = _remember_mcp(tmp_path, monkeypatch)
    r = asyncio.run(
        mcp.call_tool(
            "mnemostack_remember",
            {"text": "the sky was green", "source": "chat", "metadata": {"k": "v"}},
        )
    )
    payload = r.structured_content
    assert payload["ok"] is True and payload["stored"] == 1
    pid = payload["results"][0]["id"]
    point = store.client.retrieve(store.collection, ids=[pid], with_payload=True)[0]
    assert point.payload["tenant_id"] == "alpha"  # tenant from the process KEY
    assert point.payload["k"] == "v"


@pytest.mark.parametrize("invalid", [False, True])
def test_mcp_secret_policy_prevents_embedding_and_validation_echo(tmp_path, monkeypatch, caplog, invalid):
    mcp, store, emb = _remember_mcp(tmp_path, monkeypatch, secret_policy="block")
    token = "gh" + "p_" + "test" + "Ab7cDe9f" * 4
    args = {"text": [token] if invalid else token, "source": "fixture"}
    result = asyncio.run(mcp.call_tool("mnemostack_remember", args)).structured_content
    assert result == {"ok": False, "error": "ingest blocked by secret policy", "error_kind": "ingest_policy"}
    assert store.count() == 0 and not emb.embedded
    assert token not in caplog.text


def test_mcp_remember_duplicates_cost_no_embedding(tmp_path, monkeypatch):
    mcp, _store, emb = _remember_mcp(tmp_path, monkeypatch)
    args = {"text": "same fact", "source": "chat"}
    first = asyncio.run(mcp.call_tool("mnemostack_remember", args)).structured_content
    n = len(emb.embedded)
    second = asyncio.run(mcp.call_tool("mnemostack_remember", args)).structured_content
    assert first["stored"] == 1 and second["duplicates"] == 1
    assert len(emb.embedded) == n  # retry embedded nothing


@pytest.mark.parametrize("secret_policy", ["off", "block"])
def test_mcp_remember_keep_and_restore(tmp_path, monkeypatch, secret_policy):
    mcp, store, emb = _remember_mcp(
        tmp_path, monkeypatch, secret_policy=secret_policy, on_retracted="keep",
    )
    args = {"text": "same fact", "source": "chat"}
    first = asyncio.run(mcp.call_tool("mnemostack_remember", args)).structured_content
    assert first["ok"] and first["results"][0]["retraction"] is None
    pid = first["results"][0]["id"]
    store.invalidate([pid], tenant="alpha")
    for payload, status, retraction in (
        (args, "duplicate", "kept"),
        ({**args, "restore": True}, "stored", "reactivated"),
    ):
        result = asyncio.run(mcp.call_tool("mnemostack_remember", payload)).structured_content
        assert result["ok"]
        assert result["results"] == [
            {"id": pid, "status": status, "offset": 0, "retraction": retraction},
        ]
    assert emb.embedded == [args["text"]]


def test_mcp_remember_rejects_reserved_metadata(tmp_path, monkeypatch):
    mcp, _store, _emb = _remember_mcp(tmp_path, monkeypatch)
    r = asyncio.run(
        mcp.call_tool(
            "mnemostack_remember", {"text": "x", "metadata": {"tenant_id": "evil"}}
        )
    ).structured_content
    assert r["ok"] is False and "tenant_id" in r["error"]


def test_mcp_remember_needs_write_scope(tmp_path, monkeypatch):
    mcp, _store, _emb = _remember_mcp(tmp_path, monkeypatch, scopes="read")
    r = asyncio.run(
        mcp.call_tool("mnemostack_remember", {"text": "x"})
    ).structured_content
    assert r["ok"] is False and "scope" in r["error"]


def test_mcp_remember_chunks_documents(tmp_path, monkeypatch):
    from mnemostack.ingest import REMOTE_CHUNK_SIZE

    mcp, _store, _emb = _remember_mcp(tmp_path, monkeypatch)
    r = asyncio.run(
        mcp.call_tool(
            "mnemostack_remember",
            {"text": "z" * (REMOTE_CHUNK_SIZE + 5), "source": "doc.md", "chunk": True},
        )
    ).structured_content
    assert r["ok"] is True and r["stored"] == 2
    assert [x["offset"] for x in r["results"]] == [0, REMOTE_CHUNK_SIZE]


def test_mcp_remember_rejects_negative_offset(tmp_path, monkeypatch):
    # Codex/agent round-2 pins: the MCP tool SCHEMA mirrors HTTP's ge=0, so
    # a negative offset is rejected at the protocol layer (introspecting
    # clients see the cap); the shared validator remains the backstop.
    mcp, _store, _emb = _remember_mcp(tmp_path, monkeypatch)
    with pytest.raises(Exception, match="greater than or equal|-5"):
        asyncio.run(mcp.call_tool("mnemostack_remember", {"text": "x", "offset": -5}))
    assert "non-negative" in validate_remote_item("x", "s", None, [], {}, offset=-5)


def test_mcp_remember_enforces_quota_with_error_kind(tmp_path, monkeypatch):
    """Review pins: build_server(quotas_file=) reaches the remember tool,
    and quota failure is distinguishable from a validation error."""
    from qdrant_client import QdrantClient

    import mnemostack.mcp.server as srv
    from mnemostack.auth import FileKeyStore
    from mnemostack.quotas import FileQuotaStore
    from mnemostack.vector import VectorStore

    emb = _RememberEmbedding()
    store = VectorStore(collection="rq", dimension=3)
    store.client = QdrantClient(":memory:")
    store.ensure_collection()
    monkeypatch.setattr(srv, "get_provider", lambda *a, **k: emb)
    monkeypatch.setattr(srv, "VectorStore", lambda **_: store)
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", lambda **_: MagicMock())
    ks = tmp_path / "keys.json"
    _kid, key = FileKeyStore(ks).issue("alpha", "read,write")
    qf = tmp_path / "quotas.json"
    FileQuotaStore(qf).set("alpha", max_points=1)
    mcp = build_server(
        collection="rq",
        embedding_provider="ollama",
        auth_enabled=True,
        api_key=key,
        keys_file=str(ks),
        quotas_file=str(qf),
    )
    ok = asyncio.run(
        mcp.call_tool("mnemostack_remember", {"text": "first", "source": "s"})
    ).structured_content
    assert ok["ok"] is True and ok["stored"] == 1
    over = asyncio.run(
        mcp.call_tool("mnemostack_remember", {"text": "second", "source": "s"})
    ).structured_content
    assert over["ok"] is False and over["error_kind"] == "quota_exceeded"
    bad = asyncio.run(
        mcp.call_tool("mnemostack_remember", {"text": "x", "metadata": {"tenant_id": "z"}})
    ).structured_content
    assert bad["error_kind"] == "invalid_argument"


def test_mcp_remember_oversized_chunk_expansion_is_invalid_argument(tmp_path, monkeypatch):
    """Round-2 pin: a document expanding past the per-call chunk budget maps
    to error_kind=invalid_argument (split it), not a generic backend error
    an agent would blindly retry."""
    from mnemostack.ingest import REMOTE_CHUNK_SIZE, REMOTE_MAX_CHUNKS_PER_REQUEST

    mcp, _store, _emb = _remember_mcp(tmp_path, monkeypatch)
    text = "z" * (REMOTE_CHUNK_SIZE * (REMOTE_MAX_CHUNKS_PER_REQUEST + 1))
    r = asyncio.run(
        mcp.call_tool(
            "mnemostack_remember", {"text": text, "source": "doc.md", "chunk": True}
        )
    ).structured_content
    assert r["ok"] is False and r["error_kind"] == "invalid_argument"
    assert "split" in r["error"]


def test_mcp_remember_auth_failures_carry_error_kind(tmp_path, monkeypatch):
    mcp, _store, _emb = _remember_mcp(tmp_path, monkeypatch, scopes="read")
    r = asyncio.run(
        mcp.call_tool("mnemostack_remember", {"text": "x"})
    ).structured_content
    assert r["ok"] is False and r["error_kind"] == "unauthorized"


def test_mcp_write_store_carries_sparse_flag_under_sparse_mode(tmp_path, monkeypatch):
    """Codex-R3 P1: the remember tool writes through _get_vector's store —
    under text_search=sparse it must be built sparse-aware, or remembered
    points silently drop out of the sparse lexical arm."""
    import mnemostack.mcp.server as srv

    captured: dict = {}

    class _RecordingStore:
        def __init__(self, **kw):
            captured.update(kw)

        def count(self):
            return 0

    monkeypatch.setattr(srv, "get_provider", lambda *a, **k: SimpleNamespace(dimension=3))
    monkeypatch.setattr(srv, "VectorStore", _RecordingStore)
    monkeypatch.setattr(srv, "VectorRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "TemporalRetriever", lambda **_: MagicMock())
    monkeypatch.setattr(srv, "build_bm25_docs", lambda _paths: [])
    monkeypatch.setattr(srv, "Recaller", lambda **_: MagicMock())
    mcp = build_server(
        collection="sp",
        embedding_provider="ollama",
        text_search="sparse",
        text_key="content",
    )
    # Force the lazy vector component: remember touches it on first write.
    asyncio.run(mcp.call_tool("mnemostack_remember", {"text": "x", "source": "s"}))
    assert captured.get("sparse_text") is True
    assert captured.get("text_key") == "content"


def test_mcp_build_server_rejects_bad_timestamp_format(tmp_path, monkeypatch):
    """Agent-R4 P1: MCP builds retrievers lazily, so the format must be
    validated at BOOT (like HTTP's eager TemporalRetriever) — otherwise a
    typo'd config reaches the remember tool's domain conversion first."""
    import mnemostack.mcp.server as srv

    monkeypatch.setattr(srv, "get_provider", lambda *a, **k: SimpleNamespace(dimension=3))
    monkeypatch.setattr(srv, "VectorStore", lambda **_: MagicMock())
    with pytest.raises(ValueError, match="timestamp_format"):
        build_server(
            collection="t", embedding_provider="ollama", timestamp_format="epoc_typo"
        )


def test_mcp_remember_all_failed_reports_embedding_failed(tmp_path, monkeypatch):
    mcp, _store, emb = _remember_mcp(tmp_path, monkeypatch)

    def _broken_embed(text):
        emb.embedded.append(text)
        return []

    monkeypatch.setattr(emb, "embed", _broken_embed)
    r = asyncio.run(
        mcp.call_tool("mnemostack_remember", {"text": "will not embed", "source": "s"})
    ).structured_content
    assert r["ok"] is False and r["error_kind"] == "embedding_failed"


def test_mcp_build_server_rejects_colliding_schema_keys(tmp_path, monkeypatch):
    import mnemostack.mcp.server as srv

    monkeypatch.setattr(srv, "get_provider", lambda *a, **k: SimpleNamespace(dimension=3))
    monkeypatch.setattr(srv, "VectorStore", lambda **_: MagicMock())
    with pytest.raises(ValueError, match="pipeline"):
        build_server(collection="t", embedding_provider="ollama", timestamp_key="tags")


def test_mcp_graph_add_triple_shares_the_remote_contract(tmp_path, monkeypatch):
    """Agent-R16 P2: MCP graph writes enforce the SAME contract as
    POST /triples — punctuation predicates that would silently collapse
    into one relationship type are invalid_argument, not ok:true."""
    import mnemostack.graph.factory as gf

    added: list = []

    class _G:
        def add_triple(self, **kw):
            added.append(kw)

        def close(self):
            pass

    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: _G())
    mcp = _auth_mcp(tmp_path, monkeypatch, tenant="acme", scopes="admin", memgraph="bolt://x")
    bad = asyncio.run(
        mcp.call_tool(
            "mnemostack_graph_add_triple",
            {"subject": "a", "predicate": "works at", "obj": "b"},
        )
    ).structured_content
    assert bad["ok"] is False and bad["error_kind"] == "invalid_argument"
    inv = asyncio.run(
        mcp.call_tool(
            "mnemostack_graph_add_triple",
            {"subject": "a", "predicate": "works_on", "obj": "b",
             "valid_from": "2026-02-01", "valid_until": "2026-01-01"},
        )
    ).structured_content
    assert inv["ok"] is False and "precede" in inv["error"]
    ok = asyncio.run(
        mcp.call_tool(
            "mnemostack_graph_add_triple",
            {"subject": "a", "predicate": "works_on", "obj": "b"},
        )
    ).structured_content
    assert ok["ok"] is True and added[-1]["predicate"] == "works_on"


@pytest.mark.parametrize("date", ["9999-12-31T23:59:59-01:00", "0001-01-01T00:00:00+01:00"])
@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("valid_from", "valid_from must be ISO-8601"),
        ("valid_until", "valid_until must be ISO-8601 or 'current'"),
    ],
)
def test_mcp_graph_add_triple_rejects_utc_overflow(tmp_path, monkeypatch, field, message, date):
    graph = MagicMock()
    monkeypatch.setattr("mnemostack.graph.factory.make_graph_store", lambda *a, **kw: graph)
    mcp = _auth_mcp(tmp_path, monkeypatch, scopes="write", memgraph="bolt://x")
    result = asyncio.run(mcp.call_tool(
        "mnemostack_graph_add_triple",
        {"subject": "a", "predicate": "KNOWS", "obj": "b", field: date},
    ))
    assert result.structured_content == {
        "ok": False, "error_kind": "invalid_argument", "error": message,
    }
    graph.add_triple.assert_not_called()


def test_mcp_graph_add_triple_caps_and_unicode(tmp_path, monkeypatch):
    """R17 pins: MCP triple writes are capped like HTTP (512-char entities)
    via the SHARED validator, and non-ASCII-letter predicates are legal —
    the store's sanitizer keeps them losslessly."""
    import mnemostack.graph.factory as gf

    added: list = []

    class _G:
        def add_triple(self, **kw):
            added.append(kw)

        def close(self):
            pass

    monkeypatch.setattr(gf, "make_graph_store", lambda *a, **k: _G())
    mcp = _auth_mcp(tmp_path, monkeypatch, tenant="acme", scopes="admin", memgraph="bolt://x")
    big = asyncio.run(
        mcp.call_tool(
            "mnemostack_graph_add_triple",
            {"subject": "a", "predicate": "P" * 600, "obj": "b"},
        )
    ).structured_content
    assert big["ok"] is False and big["error_kind"] == "invalid_argument"
    uni = asyncio.run(
        mcp.call_tool(
            "mnemostack_graph_add_triple",
            {"subject": "компания", "predicate": "работает_в", "obj": "офис"},
        )
    ).structured_content
    assert uni["ok"] is True and added[-1]["predicate"] == "работает_в"
    # R18: Unicode number-but-not-digit characters (No/Nl) are rejected on
    # the MCP surface too — leading they'd be underscore-mangled by
    # _safe_rel, embedded they'd crash Cypher's rel-type grammar.
    for bad in ("²abc", "Ⅳabc", "a①bc"):
        res = asyncio.run(
            mcp.call_tool(
                "mnemostack_graph_add_triple",
                {"subject": "a", "predicate": bad, "obj": "b"},
            )
        ).structured_content
        assert res["ok"] is False and res["error_kind"] == "invalid_argument", bad
