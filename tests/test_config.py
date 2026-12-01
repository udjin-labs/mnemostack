"""Tests for Config loader."""

import os

import pytest

from mnemostack.config import Config, generate_example_config


@pytest.fixture
def isolated_env(monkeypatch):
    """Remove all MNEMOSTACK_* env vars to avoid pollution."""
    for key in list(os.environ.keys()):
        if key.startswith("MNEMOSTACK_"):
            monkeypatch.delenv(key)
    monkeypatch.delenv("MNEMOSTACK_CONFIG", raising=False)
    yield monkeypatch


def test_default_config_values(isolated_env, tmp_path, monkeypatch):
    # Disable default file search by pointing HOME to an empty dir
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = Config.load()
    assert cfg.embedding.provider == "gemini"
    assert cfg.vector.collection == "mnemostack"
    assert cfg.llm.provider == "gemini"
    assert cfg.graph.uri is None
    assert cfg.recall.rrf_k == 60
    assert cfg.ingest.on_retracted == "reactivate"


def test_on_retracted_file_and_env(isolated_env, tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("ingest:\n  on_retracted: keep\n")
    assert Config.load(cfg_path).ingest.on_retracted == "keep"
    isolated_env.setenv("MNEMOSTACK_ON_RETRACTED", "reactivate")
    assert Config.load(cfg_path).ingest.on_retracted == "reactivate"
    pytest.importorskip("fastapi")
    from mnemostack.server import ServerConfig

    isolated_env.setenv("MNEMOSTACK_CONFIG", str(cfg_path))
    isolated_env.setenv("MNEMOSTACK_ON_RETRACTED", "keep")
    assert ServerConfig.from_env().on_retracted == "keep"


@pytest.mark.parametrize("value", ["unknown", ""])
def test_on_retracted_rejects_invalid_file_and_env(isolated_env, tmp_path, value):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"ingest:\n  on_retracted: {value!r}\n")
    with pytest.raises(ValueError, match=r"ingest\.on_retracted"):
        Config.load(cfg_path)
    cfg_path.write_text("ingest:\n  on_retracted: keep\n")
    isolated_env.setenv("MNEMOSTACK_ON_RETRACTED", value)
    with pytest.raises(ValueError, match=r"ingest\.on_retracted"):
        Config.load(cfg_path)


def test_load_from_yaml(isolated_env, tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
embedding:
  provider: ollama
  model: nomic-embed-text

vector:
  collection: my-memory
  chunk_size: 400

graph:
  uri: bolt://localhost:7687
"""
    )
    cfg = Config.load(cfg_path)
    assert cfg.embedding.provider == "ollama"
    assert cfg.embedding.model == "nomic-embed-text"
    assert cfg.vector.collection == "my-memory"
    assert cfg.vector.chunk_size == 400
    assert cfg.graph.uri == "bolt://localhost:7687"
    # Unspecified values keep defaults
    assert cfg.recall.rrf_k == 60


def test_arm_depth_defaults_and_env_precedence(isolated_env, tmp_path):
    cfg_path = tmp_path / "config.yaml"
    assert Config.load(cfg_path).recall.arm_depth is None
    cfg_path.write_text("recall: {arm_depth: null}\n")
    assert Config.load(cfg_path).recall.arm_depth is None
    cfg_path.write_text("recall: {arm_depth: 1}\n")
    assert Config.load(cfg_path).recall.arm_depth == 1
    isolated_env.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", " 500 \t")
    assert Config.load(cfg_path).recall.arm_depth == 500


def test_decisions_settings_default_and_env_precedence(isolated_env, tmp_path):
    cfg_path = tmp_path / "config.yaml"
    recall = Config.load(cfg_path).recall
    assert (recall.reranker_backend, recall.decisions_model) == ("llm", "gpt-6-luna")

    cfg_path.write_text("recall: {reranker_backend: decisions, decisions_model: file-model}\n")
    recall = Config.load(cfg_path).recall
    assert (recall.reranker_backend, recall.decisions_model) == ("decisions", "file-model")

    isolated_env.setenv("MNEMOSTACK_RERANKER_BACKEND", "llm")
    isolated_env.setenv("MNEMOSTACK_DECISIONS_MODEL", "env-model")
    recall = Config.load(cfg_path).recall
    assert (recall.reranker_backend, recall.decisions_model) == ("llm", "env-model")


def test_decisions_model_is_stripped_after_loading(isolated_env, tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text('recall: {decisions_model: " gpt-6-luna "}\n')
    assert Config.load(cfg_path).recall.decisions_model == "gpt-6-luna"

    isolated_env.setenv("MNEMOSTACK_DECISIONS_MODEL", " env-model \t")
    assert Config.load(cfg_path).recall.decisions_model == "env-model"


@pytest.mark.parametrize(("field", "value"), [
    ("reranker_backend", "unknown"),
    ("reranker_backend", "[]"),
    ("decisions_model", "123"),
    ("decisions_model", "'   '"),
    ("decisions_model", "null"),
])
def test_invalid_decisions_settings_in_yaml(isolated_env, tmp_path, field, value):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"recall: {{{field}: {value}}}\n")
    with pytest.raises(ValueError, match=rf"recall\.{field}"):
        Config.load(cfg_path)


@pytest.mark.parametrize(("env", "value", "field"), [
    ("MNEMOSTACK_RERANKER_BACKEND", "unknown", "reranker_backend"),
    ("MNEMOSTACK_DECISIONS_MODEL", "   ", "decisions_model"),
])
def test_invalid_decisions_settings_in_env(isolated_env, tmp_path, env, value, field):
    isolated_env.setenv(env, value)
    with pytest.raises(ValueError, match=rf"recall\.{field}"):
        Config.load(tmp_path / "config.yaml")


@pytest.mark.parametrize("value", ["", " \t"])
def test_blank_arm_depth_env_leaves_config_unchanged(isolated_env, tmp_path, value):
    cfg_path = tmp_path / "config.yaml"
    isolated_env.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", value)
    assert Config.load(cfg_path).recall.arm_depth is None
    cfg_path.write_text("recall: {arm_depth: 50}\n")
    assert Config.load(cfg_path).recall.arm_depth == 50


@pytest.mark.parametrize("value", ["0", "-1", "501", "2.0", "true", "'50'", "[]", "{}"])
def test_invalid_arm_depth_in_yaml(isolated_env, tmp_path, value):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"recall:\n  arm_depth: {value}\n")
    with pytest.raises(ValueError, match=r"recall\.arm_depth must be an integer from 1 to 500"):
        Config.load(cfg_path)


@pytest.mark.parametrize("value", ["0", "-1", "501", "2.0", "true", "many", "1_0", "５０", "+50"])
def test_invalid_arm_depth_in_env_fails_at_startup(isolated_env, tmp_path, capsys, value):
    from mnemostack.cli import main

    isolated_env.setenv("MNEMOSTACK_CONFIG", str(tmp_path / "config.yaml"))
    isolated_env.setenv("MNEMOSTACK_RECALL_ARM_DEPTH", value)
    assert main(["serve"]) == 2
    assert "recall.arm_depth" in capsys.readouterr().err


def test_provider_kwargs_include_configured_models(isolated_env, tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
embedding:
  model: text-embedding-004
llm:
  model: gemini-2.5-pro
"""
    )
    cfg = Config.load(cfg_path)

    assert cfg.embedding_provider_kwargs() == {"model": "text-embedding-004"}
    assert cfg.llm_provider_kwargs() == {"model": "gemini-2.5-pro"}


def test_provider_kwargs_omit_unset_models(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = Config.load()

    assert cfg.embedding_provider_kwargs() == {}
    assert cfg.llm_provider_kwargs() == {}


def test_env_overrides_file(isolated_env, tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("vector:\n  collection: from-file\n")
    isolated_env.setenv("MNEMOSTACK_COLLECTION", "from-env")
    cfg = Config.load(cfg_path)
    assert cfg.vector.collection == "from-env"


def test_env_vars_direct(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    isolated_env.setenv("MNEMOSTACK_EMBEDDING_PROVIDER", "huggingface")
    isolated_env.setenv("MNEMOSTACK_GRAPH_URI", "bolt://foo:7687")
    cfg = Config.load()
    assert cfg.embedding.provider == "huggingface"
    assert cfg.graph.uri == "bolt://foo:7687"


def test_env_aliases_cover_cli_http_mcp_surfaces(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    isolated_env.setenv("MNEMOSTACK_PROVIDER", "ollama")
    isolated_env.setenv("MNEMOSTACK_QDRANT_URL", "http://qdrant:6333")
    isolated_env.setenv("MNEMOSTACK_COLLECTION", "memory")
    isolated_env.setenv("MNEMOSTACK_LLM", "ollama")
    isolated_env.setenv("MNEMOSTACK_MEMGRAPH_URI", "bolt://memgraph:7687")
    isolated_env.setenv("MNEMOSTACK_GRAPH_TIMEOUT", "2.5")
    isolated_env.setenv("MNEMOSTACK_GRAPH_HEALTH_TIMEOUT", "0.5")
    isolated_env.setenv("MNEMOSTACK_VECTOR_HEALTH_TIMEOUT", "5")
    isolated_env.setenv("MNEMOSTACK_BM25_PATHS", f"/a{os.pathsep}/b")
    isolated_env.setenv("MNEMOSTACK_VECTOR_FLOOR", "4")
    isolated_env.setenv("MNEMOSTACK_RERANK_MODE", "full_reorder")

    cfg = Config.load()

    assert cfg.embedding.provider == "ollama"
    assert cfg.vector.host == "http://qdrant:6333"
    assert cfg.vector.collection == "memory"
    assert cfg.vector.health_timeout == 5
    assert cfg.llm.provider == "ollama"
    assert cfg.graph.uri == "bolt://memgraph:7687"
    assert cfg.graph.timeout == 2.5
    assert cfg.graph.health_timeout == 0.5
    assert cfg.recall.bm25_paths == ["/a", "/b"]
    assert cfg.recall.vector_floor == 4
    assert cfg.recall.rerank_mode == "full_reorder"


def test_cli_parser_defaults_from_config_env(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    isolated_env.setenv("MNEMOSTACK_PROVIDER", "ollama")
    isolated_env.setenv("MNEMOSTACK_QDRANT_URL", "http://qdrant:6333")
    isolated_env.setenv("MNEMOSTACK_COLLECTION", "memory")
    isolated_env.setenv("MNEMOSTACK_EMBEDDING_MODEL", "embed-from-env")
    isolated_env.setenv("MNEMOSTACK_LLM", "ollama")
    isolated_env.setenv("MNEMOSTACK_LLM_MODEL", "llm-from-env")
    isolated_env.setenv("MNEMOSTACK_MEMGRAPH_URI", "bolt://memgraph:7687")
    isolated_env.setenv("MNEMOSTACK_BM25_PATHS", "/notes")
    isolated_env.setenv("MNEMOSTACK_VECTOR_FLOOR", "3")
    isolated_env.setenv("MNEMOSTACK_RERANK_MODE", "full_reorder")

    from mnemostack.cli import build_parser

    args = build_parser().parse_args(["answer", "hello"])

    assert args.provider == "ollama"
    assert args.embedding_model == "embed-from-env"
    assert args.llm == "ollama"
    assert args.llm_model == "llm-from-env"
    assert args.qdrant == "http://qdrant:6333"
    assert args.collection == "memory"
    assert args.memgraph_uri == "bolt://memgraph:7687"
    assert args.bm25_path == ["/notes"]

    search_args = build_parser().parse_args(["search", "hello"])
    assert search_args.vector_floor == 3

    serve_args = build_parser().parse_args(["serve"])
    assert serve_args.vector_floor == 3
    assert serve_args.rerank_mode == "full_reorder"

    mcp_args = build_parser().parse_args(["mcp-serve"])
    assert mcp_args.vector_floor == 3
    assert mcp_args.rerank_mode == "full_reorder"

    answer_args = build_parser().parse_args(["answer", "hello"])
    assert answer_args.vector_floor == 3

    synthesize_args = build_parser().parse_args(["synthesize", "alice"])
    assert synthesize_args.vector_floor == 3


def test_server_config_from_env_uses_config_aliases(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    isolated_env.setenv("MNEMOSTACK_PROVIDER", "ollama")
    isolated_env.setenv("MNEMOSTACK_EMBEDDING_MODEL", "embed-from-env")
    isolated_env.setenv("MNEMOSTACK_LLM", "ollama")
    isolated_env.setenv("MNEMOSTACK_LLM_MODEL", "llm-from-env")
    isolated_env.setenv("MNEMOSTACK_QDRANT_URL", "http://qdrant:6333")
    isolated_env.setenv("MNEMOSTACK_COLLECTION", "memory")
    isolated_env.setenv("MNEMOSTACK_GRAPH_URI", "bolt://memgraph:7687")
    isolated_env.setenv("MNEMOSTACK_GRAPH_TIMEOUT", "2.5")
    isolated_env.setenv("MNEMOSTACK_GRAPH_HEALTH_TIMEOUT", "0.5")
    isolated_env.setenv("MNEMOSTACK_BM25_PATHS", "/notes")
    isolated_env.setenv("MNEMOSTACK_AUTO_RECORD_IOR", "true")
    isolated_env.setenv("MNEMOSTACK_VECTOR_FLOOR", "2")
    isolated_env.setenv("MNEMOSTACK_RERANK_MODE", "full_reorder")

    from mnemostack.server import ServerConfig

    cfg = ServerConfig.from_env()

    assert cfg.provider_name == "ollama"
    assert cfg.embedding_model == "embed-from-env"
    assert cfg.llm_name == "ollama"
    assert cfg.llm_model == "llm-from-env"
    assert cfg.qdrant_url == "http://qdrant:6333"
    assert cfg.collection == "memory"
    assert cfg.graph_uri == "bolt://memgraph:7687"
    assert cfg.graph_timeout == 2.5
    assert cfg.graph_health_timeout == 0.5
    assert cfg.bm25_paths == ["/notes"]
    assert cfg.auto_record_ior is True
    assert cfg.vector_floor == 2
    assert cfg.rerank_mode == "full_reorder"


def test_save_roundtrip(isolated_env, tmp_path):
    cfg = Config()
    cfg.embedding.provider = "ollama"
    cfg.vector.collection = "roundtrip-test"
    cfg_path = tmp_path / "out.yaml"
    cfg.save(cfg_path)
    loaded = Config.load(cfg_path)
    assert loaded.embedding.provider == "ollama"
    assert loaded.vector.collection == "roundtrip-test"


def test_generate_example_config_is_valid_yaml():
    import yaml

    data = yaml.safe_load(generate_example_config())
    assert "embedding" in data
    assert "vector" in data
    assert "recall" in data


def test_mnemostack_config_env_points_to_file(isolated_env, tmp_path):
    cfg_path = tmp_path / "custom.yaml"
    cfg_path.write_text("llm:\n  provider: ollama\n")
    isolated_env.setenv("MNEMOSTACK_CONFIG", str(cfg_path))
    cfg = Config.load()
    assert cfg.llm.provider == "ollama"


def test_unknown_keys_ignored(isolated_env, tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
embedding:
  provider: ollama
  nonexistent_key: whatever

nonexistent_section:
  foo: bar
"""
    )
    cfg = Config.load(cfg_path)
    assert cfg.embedding.provider == "ollama"  # known key applied
    assert not hasattr(cfg.embedding, "nonexistent_key")


def test_token_budget_default_is_none(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = Config.load()
    assert cfg.recall.token_budget is None


def test_token_budget_from_yaml(isolated_env, tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("recall:\n  token_budget: 2000\n")
    cfg = Config.load(p)
    assert cfg.recall.token_budget == 2000


def test_token_budget_env_override(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    isolated_env.setenv("MNEMOSTACK_TOKEN_BUDGET", "1500")
    cfg = Config.load()
    assert cfg.recall.token_budget == 1500


def test_token_budget_zero_in_yaml_means_no_budget(isolated_env, tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("recall:\n  token_budget: 0\n")
    cfg = Config.load(p)
    assert cfg.recall.token_budget is None


def test_token_budget_negative_in_yaml_means_no_budget(isolated_env, tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("recall:\n  token_budget: -5\n")
    cfg = Config.load(p)
    assert cfg.recall.token_budget is None


def test_token_budget_zero_env_means_no_budget(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    isolated_env.setenv("MNEMOSTACK_TOKEN_BUDGET", "0")
    cfg = Config.load()
    assert cfg.recall.token_budget is None
