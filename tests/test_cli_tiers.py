"""Test Progressive Tiers API (--tier {1,2,3}) for mnemostack CLI.

Tier 1: ≤50 tokens (sources list, no text)
Tier 2: ≤200 tokens (short snippets)
Tier 3: ≤500 tokens (fuller detail)
No tier: backward-compatible full output
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest

from mnemostack.cli import (
    TIER_PROFILES,
    _apply_tier,
    _build_recaller,
    build_parser,
    cmd_answer,
    cmd_mcp_serve,
    cmd_search,
)


class FakeResult:
    def __init__(self, rid, score, text, sources, payload=None):
        self.id = rid
        self.score = score
        self.text = text
        self.sources = sources
        self.payload = payload or {}


FAKE_RESULTS = [
    FakeResult(i, 0.9 - i * 0.05, f"example text content {i} " * 30, ["vector", "bm25"], {"k": i})
    for i in range(12)
]


def test_tier_profiles_schema():
    """Each tier has required keys and sensible bounds."""
    for _tier, profile in TIER_PROFILES.items():
        assert "limit" in profile
        assert "snippet_chars" in profile
        assert "max_sources" in profile
        assert profile["limit"] > 0
        assert profile["snippet_chars"] >= 0
        assert profile["max_sources"] >= 1
    # Tier progression: 1 < 2 < 3 in output size
    assert TIER_PROFILES[1]["snippet_chars"] < TIER_PROFILES[2]["snippet_chars"]
    assert TIER_PROFILES[2]["snippet_chars"] < TIER_PROFILES[3]["snippet_chars"]
    assert TIER_PROFILES[1]["limit"] <= TIER_PROFILES[3]["limit"]


def test_apply_tier_no_tier_returns_none():
    args = argparse.Namespace(tier=None, limit=10)
    assert _apply_tier(args) is None
    assert args.limit == 10  # unchanged


def test_apply_tier_caps_limit_to_tier():
    args = argparse.Namespace(tier=1, limit=100)
    profile = _apply_tier(args)
    assert profile == TIER_PROFILES[1]
    assert args.limit == TIER_PROFILES[1]["limit"]  # clamped


def test_build_recaller_uses_retriever_mode_by_default():
    args = argparse.Namespace(bm25_path=[], memgraph_uri=None, vector_floor=2)
    provider = MagicMock(dimension=3)
    store = MagicMock()

    recaller = _build_recaller(args, provider, store)

    # text_search=auto without a file corpus: the native BM25 arm, gated on the index.
    assert [r.name for r in recaller.retrievers] == ["vector", "bm25", "temporal"]
    assert recaller.retrievers[1].require_index is True
    assert recaller.vector_floor == 2


def _run_search_capture(tier, json_out=False, results=None):
    """Run cmd_search with mocked retrieval, capture stdout."""
    results = results if results is not None else FAKE_RESULTS
    args = argparse.Namespace(
        provider="fake",
        collection="test",
        qdrant="http://localhost:6333",
        query="anything",
        limit=10,
        json=json_out,
        tier=tier,
        raw=True,
    )
    mock_provider = MagicMock(dimension=3072)
    mock_store = MagicMock()
    mock_store.collection_exists.return_value = True
    mock_recaller = MagicMock()
    mock_recaller.recall.return_value = results[
        : args.limit if tier is None else TIER_PROFILES[tier]["limit"]
    ]

    buf = StringIO()
    with (
        patch("mnemostack.cli.get_provider", return_value=mock_provider),
        patch("mnemostack.cli.VectorStore", return_value=mock_store),
        patch("mnemostack.cli.Recaller", return_value=mock_recaller),
        patch("sys.stdout", buf),
    ):
        rc = cmd_search(args)
    return rc, buf.getvalue()


def test_tier1_list_view_text_output():
    """Tier 1 plain output: no text preview, just index/score/sources."""
    rc, out = _run_search_capture(tier=1)
    assert rc == 0
    # Should be 5 short lines
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == TIER_PROFILES[1]["limit"]
    # No "score=" detailed format, no text preview
    for line in lines:
        assert "score=" not in line  # short format uses space-separated
        assert "example text content" not in line  # no text


def test_tier1_json_no_text_field():
    """Tier 1 JSON: each entry has id/score/sources but no text/payload."""
    rc, out = _run_search_capture(tier=1, json_out=True)
    assert rc == 0
    payload = json.loads(out)
    assert len(payload) == TIER_PROFILES[1]["limit"]
    for entry in payload:
        assert "id" in entry
        assert "score" in entry
        assert "sources" in entry
        assert "text" not in entry  # tier 1 strips text
        assert "payload" not in entry


def test_tier2_snippet_length_capped():
    """Tier 2 JSON: text present but ≤ snippet_chars."""
    rc, out = _run_search_capture(tier=2, json_out=True)
    assert rc == 0
    payload = json.loads(out)
    max_chars = TIER_PROFILES[2]["snippet_chars"]
    for entry in payload:
        assert "text" in entry
        assert len(entry["text"]) <= max_chars


def test_search_json_strips_internal_vector_floor_payload():
    results = [
        FakeResult(
            "a",
            0.9,
            "text",
            ["vector"],
            {
                "public": "ok",
                "_vector_floor_candidates": [{"id": "hidden", "text": "hidden"}],
            },
        )
    ]

    rc, out = _run_search_capture(tier=None, json_out=True, results=results)

    assert rc == 0
    payload = json.loads(out)
    assert payload[0]["payload"] == {"public": "ok"}
    assert payload[0]["annotations"] == {}


def test_mcp_serve_passes_vector_floor_to_build_server():
    args = argparse.Namespace(
        collection="test",
        provider="fake",
        embedding_model=None,
        llm="fake-llm",
        llm_model=None,
        qdrant="http://localhost:6333",
        memgraph_uri=None,
        graph_timeout=5.0,
        bm25_path=[],
        state_path="/tmp/state.json",
        vector_floor=3,
        rerank_mode="full_reorder",
        auth=False,
        api_key=None,
        keys_file=None,
    )
    fake_mcp = MagicMock()

    with patch("mnemostack.mcp.build_server", return_value=fake_mcp) as build_server:
        rc = cmd_mcp_serve(args)

    assert rc == 0
    build_server.assert_called_once()
    assert build_server.call_args.kwargs["vector_floor"] == 3
    assert build_server.call_args.kwargs["rerank_mode"] == "full_reorder"
    fake_mcp.run.assert_called_once()


def test_mcp_http_uses_request_keys_and_stateless_transport(monkeypatch):
    from mnemostack.config import Config

    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config()))
    monkeypatch.setenv("MNEMOSTACK_API_KEY", "fixture-stdio-key")
    args = build_parser().parse_args(["mcp-serve", "--transport", "http", "--auth", "--port", "8123"])
    fake_mcp = MagicMock()
    with patch("mnemostack.mcp.build_server", return_value=fake_mcp) as factory:
        assert cmd_mcp_serve(args) == 0
    assert factory.call_args.kwargs["transport"] == "http"
    assert factory.call_args.kwargs["api_key"] is None
    assert factory.call_args.kwargs["auth_enabled"] is True
    fake_mcp.run.assert_called_once_with(
        transport="http", host="127.0.0.1", port=8123, stateless_http=True, json_response=True,
    )


@pytest.mark.parametrize("flags", [[], ["--auth", "--api-key", "fixture"], ["--auth", "--port", "0"]])
def test_mcp_http_rejects_unsafe_startup(monkeypatch, flags):
    from mnemostack.config import Config

    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config()))
    monkeypatch.delenv("MNEMOSTACK_AUTH_ENABLED", raising=False)
    args = build_parser().parse_args(["mcp-serve", "--transport", "http", *flags])
    with patch("mnemostack.mcp.build_server") as factory:
        assert cmd_mcp_serve(args) == 2
    factory.assert_not_called()


def test_tier3_more_results_longer_text():
    """Tier 3: up to 10 results, text up to 200 chars."""
    rc, out = _run_search_capture(tier=3, json_out=True)
    assert rc == 0
    payload = json.loads(out)
    assert len(payload) == TIER_PROFILES[3]["limit"]
    max_chars = TIER_PROFILES[3]["snippet_chars"]
    for entry in payload:
        assert len(entry["text"]) <= max_chars


def test_no_tier_backward_compatible():
    """Without --tier, output contains full text and payload (original behavior)."""
    rc, out = _run_search_capture(tier=None, json_out=True)
    assert rc == 0
    payload = json.loads(out)
    # limit defaults to 10
    assert len(payload) <= 10
    for entry in payload:
        assert "text" in entry
        assert "payload" in entry  # full payload only in back-compat mode
        # Full text, not truncated
        assert len(entry["text"]) > TIER_PROFILES[2]["snippet_chars"]


def test_tier_sources_capped():
    """Tier caps the number of source labels per result."""
    rc, out = _run_search_capture(tier=1, json_out=True)
    payload = json.loads(out)
    max_sources = TIER_PROFILES[1]["max_sources"]
    for entry in payload:
        assert len(entry["sources"]) <= max_sources


def test_search_passes_embedding_model_to_provider():
    args = argparse.Namespace(
        provider="fake",
        embedding_model="embed-custom",
        collection="test",
        qdrant="http://localhost:6333",
        query="anything",
        limit=10,
        json=True,
        tier=None,
        bm25_path=[],
        memgraph_uri=None,
    )
    mock_provider = MagicMock(dimension=3072)
    mock_store = MagicMock()
    mock_store.collection_exists.return_value = True
    mock_recaller = MagicMock()
    mock_recaller.recall.return_value = []

    with (
        patch("mnemostack.cli.get_provider", return_value=mock_provider) as get_provider_mock,
        patch("mnemostack.cli.VectorStore", return_value=mock_store),
        patch("mnemostack.cli.Recaller", return_value=mock_recaller),
        patch("sys.stdout", StringIO()),
    ):
        rc = cmd_search(args)

    assert rc == 0
    get_provider_mock.assert_called_once_with("fake", model="embed-custom")


def test_answer_passes_llm_model_to_provider():
    args = argparse.Namespace(
        provider="fake",
        embedding_model="embed-custom",
        llm="fake-llm",
        llm_model="llm-custom",
        collection="test",
        qdrant="http://localhost:6333",
        query="anything",
        limit=10,
        json=True,
        tier=None,
        raw=True,
        bm25_path=[],
        memgraph_uri=None,
        min_confidence=0.5,
    )
    mock_provider = MagicMock(dimension=3072)
    mock_store = MagicMock()
    mock_store.collection_exists.return_value = True
    mock_recaller = MagicMock()
    mock_recaller.recall.return_value = []

    class _FakeAnswer:
        text = "ok"
        confidence = 1.0
        sources = []
        error = None
        ok = True

    class _FakeAnswerGenerator:
        def __init__(self, llm, confidence_threshold, **kwargs):
            self.llm = llm
            self.confidence_threshold = confidence_threshold

        def generate(self, query, results, **kwargs):
            return _FakeAnswer()

        def should_fallback(self, answer):
            return False

    with (
        patch("mnemostack.cli.get_provider", return_value=mock_provider),
        patch("mnemostack.cli.get_llm", return_value=object()) as get_llm_mock,
        patch("mnemostack.cli.VectorStore", return_value=mock_store),
        patch("mnemostack.cli.Recaller", return_value=mock_recaller),
        patch("mnemostack.cli.AnswerGenerator", _FakeAnswerGenerator),
        patch("sys.stdout", StringIO()),
    ):
        rc = cmd_answer(args)

    assert rc == 0
    get_llm_mock.assert_called_once_with("fake-llm", model="llm-custom")


def test_default_search_runs_full_flow():
    """Without --raw the CLI ranks like the servers: pipeline + flow."""

    args = argparse.Namespace(
        provider="fake",
        collection="test",
        qdrant="http://localhost:6333",
        query="anything",
        limit=2,
        json=True,
        tier=None,
        raw=False,
        llm="fake-llm",
        llm_model=None,
        memgraph_uri=None,
        bm25_path=[],
    )
    mock_provider = MagicMock(dimension=3072)
    mock_store = MagicMock()
    mock_store.collection_exists.return_value = True
    mock_recaller = MagicMock()
    mock_recaller.recall.return_value = FAKE_RESULTS[:6]
    mock_recaller.apply_vector_floor_after_rerank.side_effect = lambda res, recalled: res
    fake_pipeline = MagicMock()
    fake_pipeline.apply.side_effect = lambda q, res, **_: res

    buf = StringIO()
    with (
        patch("mnemostack.cli.get_provider", return_value=mock_provider),
        patch("mnemostack.cli.VectorStore", return_value=mock_store),
        patch("mnemostack.cli.Recaller", return_value=mock_recaller),
        patch("mnemostack.cli.build_full_pipeline", return_value=fake_pipeline),
        patch("mnemostack.cli.get_llm", side_effect=RuntimeError("no key")),
        patch("sys.stdout", buf),
    ):
        rc = cmd_search(args)

    assert rc == 0
    # wide raw pool requested (3x limit, min 30) — same as the servers
    assert mock_recaller.recall.call_args.kwargs["limit"] == 30
    fake_pipeline.apply.assert_called_once()
    # reranker construction failed (no key) — search still worked, fail-open
    payload = json.loads(buf.getvalue())
    assert len(payload) == 2


def test_search_passes_rerank_mode_to_reranker():
    """`--rerank-mode` / config value must reach the Reranker — CLI ranks like
    the servers only if the reranker contract matches too."""

    args = argparse.Namespace(
        provider="fake",
        collection="test",
        qdrant="http://localhost:6333",
        query="anything",
        limit=2,
        json=True,
        tier=None,
        raw=False,
        llm="fake-llm",
        llm_model=None,
        memgraph_uri=None,
        bm25_path=[],
        rerank_mode="full_reorder",
    )
    mock_provider = MagicMock(dimension=3072)
    mock_store = MagicMock()
    mock_store.collection_exists.return_value = True
    mock_recaller = MagicMock()
    mock_recaller.recall.return_value = FAKE_RESULTS[:6]
    mock_recaller.apply_vector_floor_after_rerank.side_effect = lambda res, recalled: res
    fake_pipeline = MagicMock()
    fake_pipeline.apply.side_effect = lambda q, res, **_: res
    fake_reranker = MagicMock()
    fake_reranker.rerank.side_effect = lambda q, res: res

    with (
        patch("mnemostack.cli.get_provider", return_value=mock_provider),
        patch("mnemostack.cli.VectorStore", return_value=mock_store),
        patch("mnemostack.cli.Recaller", return_value=mock_recaller),
        patch("mnemostack.cli.build_full_pipeline", return_value=fake_pipeline),
        patch("mnemostack.cli.get_llm", return_value=MagicMock()),
        patch("mnemostack.cli.Reranker", return_value=fake_reranker) as reranker_cls,
        patch("sys.stdout", StringIO()),
    ):
        rc = cmd_search(args)

    assert rc == 0
    assert reranker_cls.call_args.kwargs["rerank_mode"] == "full_reorder"


def test_search_and_answer_parsers_accept_rerank_mode():
    import mnemostack.cli as cli_mod

    parser = cli_mod.build_parser()
    args = parser.parse_args(["search", "q", "--rerank-mode", "full_reorder"])
    assert args.rerank_mode == "full_reorder"
    args = parser.parse_args(["answer", "q", "--rerank-mode", "full_reorder"])
    assert args.rerank_mode == "full_reorder"
    # default comes from config (relevant_only unless overridden)
    args = parser.parse_args(["search", "q"])
    assert args.rerank_mode


@pytest.mark.parametrize("command", ["search", "answer"])
def test_cli_parsers_accept_required_reranking(command):
    assert build_parser().parse_args([command, "q", "--require-rerank"]).require_rerank
    assert not build_parser().parse_args([command, "q"]).require_rerank


@pytest.mark.parametrize("failure", ["llm_init", "reranker_init", "fallback", "exception", "success", "raw"])
def test_required_reranking_cannot_silently_return_a_found_fact(failure, capsys):
    from mnemostack.cli import _recall_for_cli

    args = argparse.Namespace(require_rerank=True, raw=failure == "raw", llm="fake", memgraph_uri=None)
    recaller = MagicMock()
    recaller.recall.return_value = FAKE_RESULTS[:2]
    recaller.apply_vector_floor_after_rerank.side_effect = lambda res, recalled: res
    pipeline = MagicMock()
    pipeline.apply.side_effect = lambda q, res, **kw: res
    reranker = MagicMock(fallback_keeps_input_object=True)
    reranker.rerank.side_effect = (RuntimeError("private provider body") if failure == "exception"
                                  else lambda q, res: res if failure == "fallback" else list(res))
    with (
        patch("mnemostack.cli.build_full_pipeline", return_value=pipeline),
        patch("mnemostack.cli.get_llm", side_effect=RuntimeError("private provider body") if failure == "llm_init" else None),
        patch("mnemostack.cli.Reranker", side_effect=RuntimeError("private provider body") if failure == "reranker_init" else None,
              return_value=reranker),
    ):
        if failure == "success":
            assert _recall_for_cli(args, recaller, "fact", 2) == FAKE_RESULTS[:2]
        else:
            with pytest.raises(SystemExit) as caught:
                _recall_for_cli(args, recaller, "fact", 2)
            assert caught.value.code == 2
            captured = capsys.readouterr()
            assert not captured.out
            assert "private provider body" not in captured.err
            assert "require-rerank" in captured.err


def test_search_filters_flag_threads_to_recall():
    args = argparse.Namespace(
        provider="fake",
        collection="test",
        qdrant="http://localhost:6333",
        query="anything",
        limit=2,
        json=True,
        tier=None,
        raw=True,
        llm="fake-llm",
        llm_model=None,
        memgraph_uri=None,
        bm25_path=[],
        rerank_mode="relevant_only",
        filters='{"tenant": "a"}',
    )
    mock_provider = MagicMock(dimension=3072)
    mock_store = MagicMock()
    mock_store.collection_exists.return_value = True
    mock_recaller = MagicMock()
    mock_recaller.recall.return_value = FAKE_RESULTS[:2]

    with (
        patch("mnemostack.cli.get_provider", return_value=mock_provider),
        patch("mnemostack.cli.VectorStore", return_value=mock_store),
        patch("mnemostack.cli.Recaller", return_value=mock_recaller),
        patch("sys.stdout", StringIO()),
    ):
        rc = cmd_search(args)

    assert rc == 0
    assert mock_recaller.recall.call_args.kwargs["filters"] == {"tenant": "a"}


def test_search_filters_invalid_json_exits_2(capsys):
    args = argparse.Namespace(
        provider="fake",
        collection="test",
        qdrant="http://localhost:6333",
        query="anything",
        limit=2,
        json=True,
        tier=None,
        raw=True,
        llm="fake-llm",
        llm_model=None,
        memgraph_uri=None,
        bm25_path=[],
        rerank_mode="relevant_only",
        filters="{not json",
    )
    mock_provider = MagicMock(dimension=3072)
    mock_store = MagicMock()
    mock_store.collection_exists.return_value = True

    with (
        patch("mnemostack.cli.get_provider", return_value=mock_provider),
        patch("mnemostack.cli.VectorStore", return_value=mock_store),
        patch("mnemostack.cli.Recaller", return_value=MagicMock()),
        pytest.raises(SystemExit) as exc_info,
    ):
        cmd_search(args)

    assert exc_info.value.code == 2
    assert "--filters" in capsys.readouterr().err


def test_token_budget_flag_parses_on_all_recall_commands(monkeypatch):
    for key in list(os.environ):
        if key.startswith("MNEMOSTACK_"):
            monkeypatch.delenv(key)
    parser = build_parser()
    assert parser.parse_args(["search", "q", "--token-budget", "500"]).token_budget == 500
    assert parser.parse_args(["answer", "q", "--token-budget", "800"]).token_budget == 800
    assert parser.parse_args(["mcp-serve", "--token-budget", "900"]).token_budget == 900
    # without the flag (and without config/env) there is no budget
    assert parser.parse_args(["search", "q"]).token_budget is None


def test_serve_passes_token_budget_to_server_config(monkeypatch):
    import sys

    import mnemostack.server as srv
    from mnemostack.cli import cmd_serve

    # uvicorn is not a test dependency; cmd_serve only needs it importable
    monkeypatch.setitem(sys.modules, "uvicorn", MagicMock())

    args = argparse.Namespace(
        provider="fake",
        embedding_model=None,
        llm="fake-llm",
        llm_model=None,
        collection="test",
        qdrant="http://localhost:6333",
        memgraph_uri=None,
        graph_timeout=5.0,
        qdrant_health_timeout=2,
        bm25_path=[],
        state_path="/tmp/state.json",
        vector_floor=0,
        rerank_mode="relevant_only",
        token_budget=1234,
        auto_record_ior=False,
        auth=False,
        keys_file=None,
        host="127.0.0.1",
        port=8000,
        reload=False,
    )

    captured = {}

    def _fake_build_app(cfg):
        captured["cfg"] = cfg
        return MagicMock()

    with patch.object(srv, "build_app", _fake_build_app):
        rc = cmd_serve(args)

    assert rc == 0
    assert captured["cfg"].token_budget == 1234


def test_serve_honors_auth_enabled_env(monkeypatch):
    import sys

    import mnemostack.server as srv
    from mnemostack.cli import cmd_serve

    monkeypatch.setitem(sys.modules, "uvicorn", MagicMock())
    monkeypatch.setenv("MNEMOSTACK_AUTH_ENABLED", "1")  # env toggle, no --auth flag

    args = argparse.Namespace(
        provider="fake",
        embedding_model=None,
        llm="fake-llm",
        llm_model=None,
        collection="test",
        qdrant="http://localhost:6333",
        memgraph_uri=None,
        graph_timeout=5.0,
        qdrant_health_timeout=2,
        bm25_path=[],
        state_path="/tmp/state.json",
        vector_floor=0,
        rerank_mode="relevant_only",
        token_budget=None,
        auto_record_ior=False,
        auth=False,  # not passed on the CLI — must be enabled by the env var
        keys_file=None,
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
    captured = {}

    def _fake_build_app(cfg):
        captured["cfg"] = cfg
        return MagicMock()

    with patch.object(srv, "build_app", _fake_build_app):
        cmd_serve(args)
    assert captured["cfg"].auth_enabled is True


@pytest.fixture
def server_cli_configs(monkeypatch):
    import mnemostack.config as config
    import mnemostack.inspector as inspector
    import mnemostack.server as server

    for key in list(os.environ):
        if key.startswith("MNEMOSTACK_"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATHS", [])
    monkeypatch.setitem(sys.modules, "uvicorn", MagicMock())
    serve_app = MagicMock()
    inspector_app = MagicMock()
    monkeypatch.setattr(server, "build_app", serve_app)
    monkeypatch.setattr(inspector, "build_inspector_app", inspector_app)

    def run(*flags):
        parser = build_parser()
        for command in (["serve", *flags], ["inspect", "--auth", *flags]):
            args = parser.parse_args(command)
            assert args.func(args) == 0
        return serve_app.call_args.args[0], inspector_app.call_args.args[0]

    return run


@pytest.mark.parametrize(
    "flags,field,expected",
    [
        (["--provider", "ollama"], "provider_name", "ollama"),
        (["--embedding-model", "custom"], "embedding_model", "custom"),
        (["--ollama-host", "http://ollama:11434"], "ollama_host", "http://ollama:11434"),
        (["--embedding-timeout", "19"], "embedding_timeout", 19),
        (["--collection", "other"], "collection", "other"),
        (["--qdrant", "http://vectors:6333"], "qdrant_url", "http://vectors:6333"),
        (["--secret-policy", "block"], "secret_policy", "block"),
        (["--memgraph-uri", "bolt://graph:7687"], "graph_uri", "bolt://graph:7687"),
        (["--memgraph-uri", ""], "graph_uri", ""),
        (["--graph-timeout", "7.5"], "graph_timeout", 7.5),
        (["--state-path", "state.json"], "state_path", "state.json"),
        (["--bm25-path", "notes", "--bm25-path", "wiki"], "bm25_paths", ["notes", "wiki"]),
        (["--auto-record-ior"], "auto_record_ior", True),
        (["--record-access"], "record_access", True),
        (["--access-bonus-max", "0.1"], "access_bonus_max", 0.1),
        (["--retry-on-weak"], "retry_on_weak", True),
        (["--retry-weak-below", "3"], "retry_weak_below", 3),
        (["--vector-floor", "3"], "vector_floor", 3),
        (["--rerank-mode", "full_reorder"], "rerank_mode", "full_reorder"),
        (["--token-budget", "900"], "token_budget", 900),
        (["--tenant", "alpha"], "default_tenant", "alpha"),
        (["--allow-cross-tenant"], "allow_cross_tenant", True),
        (["--llm", "none"], "llm_name", "none"),
        (["--llm-model", "custom"], "llm_model", "custom"),
    ],
)
def test_serve_and_inspect_config_from_recall_flags(server_cli_configs, flags, field, expected):
    serve, inspect = server_cli_configs(*flags)

    assert getattr(serve, field) == getattr(inspect, field) == expected


@pytest.mark.parametrize("graph_uri", [None, "", "bolt://graph:7687"])
def test_serve_and_inspect_recall_config_without_flags(server_cli_configs, monkeypatch, graph_uri):
    if graph_uri is not None:
        monkeypatch.setenv("MNEMOSTACK_GRAPH_URI", graph_uri)
        monkeypatch.setenv("MNEMOSTACK_BM25_PATHS", "notes")
        monkeypatch.setenv("MNEMOSTACK_RETRY_WEAK_BELOW", "4")
        monkeypatch.setenv("MNEMOSTACK_TOKEN_BUDGET", "800")
        monkeypatch.setenv("MNEMOSTACK_TENANT", "alpha")
    serve, inspect = server_cli_configs()

    assert inspect.auth_enabled is True
    assert inspect.graph_health_timeout == inspect.graph_timeout
    # Only serve falls back to a local graph when none is configured.
    assert serve.graph_uri == ("bolt://localhost:7687" if graph_uri is None else graph_uri)
    assert inspect.graph_uri == graph_uri
    assert inspect == replace(
        serve, auth_enabled=True, graph_health_timeout=serve.graph_timeout, graph_uri=graph_uri,
    )


def test_cmd_invalidate_calls_store(monkeypatch, capsys):
    import mnemostack.cli as cli

    class _FakeStore:
        def __init__(self, **_):
            self.calls = []

        def collection_exists(self):
            return True

        def invalidate(self, ids, *, invalidated_at=None, valid_until=None, index_root=None):
            self.calls.append((list(ids), invalidated_at, valid_until, index_root))
            return len(ids)

    store = _FakeStore()
    monkeypatch.setattr(cli, "VectorStore", lambda **_: store)

    args = argparse.Namespace(
        collection="test",
        qdrant="http://localhost:6333",
        ids=["a", "b"],
        invalidated_at=None,
        valid_until="2026-06-01",
        index_root="/root/A",
        json=True,
    )
    rc = cli.cmd_invalidate(args)
    assert rc == 0
    assert store.calls == [(["a", "b"], None, "2026-06-01", "/root/A")]
    out = json.loads(capsys.readouterr().out)
    assert out == {"invalidated": 2, "requested": 2}


def test_cmd_invalidate_missing_collection_exits_2(monkeypatch):
    import mnemostack.cli as cli

    class _FakeStore:
        def __init__(self, **_):
            pass

        def collection_exists(self):
            return False

    monkeypatch.setattr(cli, "VectorStore", lambda **_: _FakeStore())
    args = argparse.Namespace(
        collection="missing", qdrant="http://localhost:6333", ids=["a"],
        invalidated_at=None, valid_until=None, index_root=None, json=False,
    )
    assert cli.cmd_invalidate(args) == 2


def test_validity_flags_parse_on_search_and_answer(monkeypatch):
    for key in list(os.environ):
        if key.startswith("MNEMOSTACK_"):
            monkeypatch.delenv(key)
    parser = build_parser()
    s = parser.parse_args(["search", "q", "--include-invalidated", "--as-of", "2026-03-01"])
    assert s.include_invalidated is True
    assert s.as_of == "2026-03-01"
    a = parser.parse_args(["answer", "q"])
    assert a.include_invalidated is False
    assert a.as_of is None
    inv = parser.parse_args(["invalidate", "id1", "id2", "--valid-until", "2026-06-01"])
    assert inv.ids == ["id1", "id2"]
    assert inv.valid_until == "2026-06-01"


def test_cmd_invalidate_coerces_digit_ids(monkeypatch):
    import mnemostack.cli as cli

    class _FakeStore:
        def __init__(self, **_):
            self.ids = None

        def collection_exists(self):
            return True

        def invalidate(self, ids, **_):
            self.ids = list(ids)
            return len(ids)

    store = _FakeStore()
    monkeypatch.setattr(cli, "VectorStore", lambda **_: store)
    args = argparse.Namespace(
        collection="t", qdrant="http://localhost:6333",
        ids=["1", "abc", "a1b2"], invalidated_at=None, valid_until=None,
        index_root=None, json=False,
    )
    assert cli.cmd_invalidate(args) == 0
    # digit-only -> int; anything with non-digits stays a string
    assert store.ids == [1, "abc", "a1b2"]


def test_search_json_includes_ranking_annotations():
    from mnemostack.recall import RecallResult

    result = RecallResult("a", "text", .9, {"freshness": "client"}, ["vector"],
                          annotations={"freshness": .5})
    rc, output = _run_search_capture(tier=None, json_out=True, results=[result])
    assert rc == 0
    entry = json.loads(output)[0]
    assert entry["annotations"] == {"freshness": .5}
    assert entry["payload"] == {"freshness": "client"}
