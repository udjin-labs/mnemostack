import asyncio
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Barrier
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from mnemostack import stats
from mnemostack.stats import HourlyStats


@pytest.fixture
def clock(monkeypatch):
    now = [datetime(2026, 12, 10, 13, 59, 59, tzinfo=timezone.utc)]
    monkeypatch.setattr(stats, "_now", lambda: now[0])
    return now


def test_unset_is_noop(monkeypatch):
    monkeypatch.delenv("MNEMOSTACK_STATS_FILE", raising=False)

    def unexpected_connection(*args, **kwargs):
        pytest.fail("unconfigured stats tried to open SQLite")

    monkeypatch.setattr(stats.sqlite3, "connect", unexpected_connection)
    rollup = HourlyStats(stats.stats_file_from_env())
    rollup.record_recall(None, 10, ["failed"])
    rollup.record_embedding(None, 100)
    assert rollup.read_series(None, 24) == []
    assert rollup.read_summary(None, 24)["history"] is False


@pytest.mark.parametrize("tenant", ["alpha", None])
def test_remote_window_embedding_is_recorded(tmp_path, clock, monkeypatch, tenant):
    from mnemostack import remote_windows
    from mnemostack.ingest import IngestItem, RemoteMemoryResult

    store = Mock()
    items = [IngestItem(text=text, source="notes", offset=i) for i, text in enumerate(["hi", "bye"])]
    members = [
        SimpleNamespace(id=str(i), payload={
            "text": item.text, "source": item.source, "offset": i, "tenant_id": tenant,
        })
        for i, item in enumerate(items)
    ]
    store.scroll.return_value = members
    store.client.retrieve.return_value = members
    ingestor = Mock(batch_size=2)
    ingestor._flush.side_effect = lambda batch, totals: totals.ids.extend(
        point_id for point_id, _ in batch
    )
    monkeypatch.setattr(remote_windows, "Ingestor", Mock(return_value=ingestor))
    rollup = HourlyStats(tmp_path / "stats.sqlite")
    result = remote_windows.sync_written(
        Mock(), store, items, [RemoteMemoryResult(member.id, "stored") for member in members],
        tenant=tenant, window_size=2, max_points=None, text_key="text", rollup=rollup,
    )

    assert result.complete and result.created == 1
    assert rollup.read_summary(tenant, 1)["embedded_chars"] == len("hi\nbye")
    assert rollup.read_summary("other", 1)["embedded_chars"] == 0


def test_utc_hour_boundary(tmp_path, clock):
    rollup = HourlyStats(tmp_path / "stats.sqlite")
    rollup.record_recall("alpha", 10, [])
    clock[0] += timedelta(seconds=1)
    rollup.record_recall("alpha", 10, ["failed", "failed"])
    assert rollup.read_series("alpha", 3) == [
        {"hour": "2026-12-10T12", "searches": 0, "degraded": 0},
        {"hour": "2026-12-10T13", "searches": 1, "degraded": 0},
        {"hour": "2026-12-10T14", "searches": 1, "degraded": 1},
    ]
    assert rollup.read_summary("alpha", 1)["degraded_tags"] == [{"tag": "failed", "count": 1}]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_new_stats_database_and_sidecar_modes(tmp_path, monkeypatch):
    parent = tmp_path / "metrics" / "private"
    path = parent / "stats.sqlite"
    enable_wal = stats._enable_wal
    checked = Mock()

    def check_sidecars(db):
        enable_wal(db)
        db.execute("BEGIN IMMEDIATE")
        try:
            for suffix in ("", "-wal", "-shm"):
                mode = path.with_name(path.name + suffix).stat().st_mode & 0o777
                assert mode & ~0o640 == 0
                assert mode & 0o600 == 0o600
            checked()
        finally:
            db.rollback()

    monkeypatch.setattr(stats, "_enable_wal", check_sidecars)
    # Exercise creation with a permissive umask, including the parent chain.
    previous = os.umask(0)
    try:
        HourlyStats(path).record_recall(None, 30, [])
    finally:
        os.umask(previous)
    checked.assert_called_once()
    assert parent.stat().st_mode & 0o777 == 0o750
    assert parent.parent.stat().st_mode & 0o777 == 0o750


def test_concurrent_writers(tmp_path, clock):
    path = tmp_path / "stats.sqlite"
    ready = Barrier(2)

    def write():
        rollup = HourlyStats(path)
        ready.wait(timeout=5)
        for _ in range(15):
            rollup.record_recall("alpha", 25, ["failed"])
            rollup.record_embedding("alpha", 100)

    with ThreadPoolExecutor(max_workers=2) as pool:
        writers = [pool.submit(write) for _ in range(2)]
        for writer in writers:
            writer.result()

    summary = HourlyStats(path).read_summary("alpha", 1)
    assert summary["totals"] == {"searches": 30, "degraded": 30}
    assert summary["degraded_tags"] == [{"tag": "failed", "count": 30}]
    assert summary["embedded_chars"] == 3000


def test_retention(tmp_path, clock):
    rollup = HourlyStats(tmp_path / "stats.sqlite")
    rollup.record_recall(None, 1000, ["expired"])
    clock[0] += timedelta(hours=1)
    rollup.record_recall(None, 25, ["boundary"])
    clock[0] += timedelta(days=90)
    rollup.record_embedding(None, 100)
    summary = rollup.read_summary(None, 90 * 24 + 2)
    assert summary["totals"] == {"searches": 1, "degraded": 1}
    assert summary["p95_latency_ms_estimate"] == 25
    assert summary["degraded_tags"] == [{"tag": "boundary", "count": 1}]


def test_percentiles_across_hours_and_tenants(tmp_path, clock):
    rollup = HourlyStats(tmp_path / "stats.sqlite")
    for _ in range(10):
        rollup.record_recall("alpha", 50, [])
    clock[0] += timedelta(hours=1)
    for _ in range(8):
        rollup.record_recall("beta", 85, [])
    rollup.record_recall("beta", 300, [])
    rollup.record_recall("beta", 10000, [])
    summary = rollup.read_summary(None, 2)
    assert summary["p50_latency_ms_estimate"] == 50
    assert summary["p95_latency_ms_estimate"] == 400
    assert rollup.read_summary("beta", 2)["p95_latency_ms_estimate"] == 6400
    assert rollup.read_summary("missing", 2)["p50_latency_ms_estimate"] is None


def test_unwritable_path_isolated(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(stats, "_warned", False)
    HourlyStats(tmp_path / "missing" / "stats.sqlite").record_recall(None, 30, [])
    rollup = HourlyStats(tmp_path)
    rollup.record_embedding(None, 100)
    assert rollup.read_summary(None, 24)["history"] is False
    warnings = [record for record in caplog.records if record.name == stats.__name__]
    assert len(warnings) == 1
    assert warnings[0].levelname == "WARNING"


def test_overview_reports_read_error(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from mnemostack import inspector, server

    path = tmp_path / "stats.sqlite"
    cfg = server.ServerConfig(stats_file=str(path))
    monkeypatch.setattr(inspector, "VectorStore", Mock())
    monkeypatch.setattr(inspector, "_make_probe_client", Mock())
    monkeypatch.setenv("MNEMOSTACK_EMBED_PRICE_PER_MTOK", "1")
    app = inspector.build_inspector_app(cfg)
    overview = next(
        route.endpoint for route in app.routes if route.path == "/api/console/overview"
    )
    absent = overview(_p=None)
    assert absent["history"] is False
    assert "history_error" not in absent

    path.touch()
    failure = "attempt to write a readonly database"
    monkeypatch.setattr(stats, "_warned", False)
    monkeypatch.setattr(
        stats.sqlite3, "connect", Mock(side_effect=stats.sqlite3.OperationalError(failure)),
    )
    unreadable = overview(_p=None)
    assert unreadable["history"] is False
    assert unreadable["history_error"] == failure
    assert "embedding_cost_estimate" not in unreadable


def test_public_recall_and_answer_record_access_and_console_does_not(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from test_server import _patched_app

    from mnemostack import inspector, server

    access = Mock()
    learning = Mock()

    async def inline_worker(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", inline_worker)
    monkeypatch.setattr(inspector, "run_in_threadpool", inline_worker)
    monkeypatch.setattr(server, "record_access", access)
    monkeypatch.setattr(server, "record_recall_events", learning)
    cfg = server.ServerConfig(
        provider_name="fake", llm_name="fake", graph_uri=None, record_access=True,
        auto_record_ior=True, stats_file=str(tmp_path / "stats.sqlite"),
    )
    app, _ = _patched_app(monkeypatch, config=cfg)
    routes = {route.path: route.endpoint for route in app.routes}
    monkeypatch.setattr(inspector, "build_app", lambda _: app)
    monkeypatch.setattr(inspector, "VectorStore", Mock())
    monkeypatch.setattr(inspector, "_make_probe_client", Mock())
    console_app = inspector.build_inspector_app(cfg)
    console_answer = next(
        route.endpoint for route in console_app.routes if route.path == "/api/console/answer"
    )
    for model in (server.RecallRequest, server.AnswerRequest):
        assert "record" not in model.model_json_schema()["properties"]
    recall = server.RecallRequest.model_validate({"query": "example", "record": False})
    answer = server.AnswerRequest.model_validate({"query": "example", "record": False})

    async def call_routes():
        await routes["/recall"](recall, principal=None)
        await routes["/answer"](answer, principal=None)
        assert access.call_count == learning.call_count == 2
        await app.state.console.recall(recall, None, record=False, record_stats=False)
        response = await console_answer(inspector._ConsoleQuery(query="example"), _p=None)
        assert response.answer == "42"

    asyncio.run(call_routes())
    assert HourlyStats(cfg.stats_file).read_summary(None, 24)["totals"]["searches"] == 2
    assert access.call_count == learning.call_count == 2


def test_http_recall_counts_execution_errors(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException
    from pydantic import ValidationError
    from test_server import _patched_app

    from mnemostack import auth, server

    cfg = server.ServerConfig(
        provider_name="fake", llm_name="fake", graph_uri=None,
        stats_file=str(tmp_path / "stats.sqlite"), auth_enabled=True,
        keys_file=str(tmp_path / "keys.json"), quotas_file=str(tmp_path / "quotas.json"),
    )
    app, _ = _patched_app(monkeypatch, config=cfg)
    route = next(route for route in app.routes if route.path == "/recall")
    async def inline_worker(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", inline_worker)
    flow = Mock(side_effect=RuntimeError("retrieval failed"))
    monkeypatch.setattr(server, "recall_flow", flow)
    req = server.RecallRequest(query="example")

    authorize = route.dependant.dependencies[0].call
    request = Mock(scope={"route": route}, method="POST")
    with pytest.raises(HTTPException) as rejected:
        authorize(request, authorization=None, x_api_key=None)
    assert rejected.value.status_code == 401
    with pytest.raises(ValidationError):
        server.RecallRequest(query="example", filters={"x": {"unsupported": 1}})
    flow.assert_not_called()

    _, key = auth.FileKeyStore(cfg.keys_file).issue("alpha", ["read"])
    principal = authorize(request, authorization=None, x_api_key=key)
    with pytest.raises(HTTPException) as failed:
        asyncio.run(route.endpoint(req, principal=principal))
    assert failed.value.status_code == 500
    summary = HourlyStats(cfg.stats_file).read_summary("alpha", 24)
    assert summary["totals"] == {"searches": 1, "degraded": 1}
    assert summary["degraded_tags"] == [{"tag": "recall:error", "count": 1}]


def test_mcp_recall_counts_execution_errors(tmp_path, monkeypatch):
    from mnemostack import mcp

    path = tmp_path / "stats.sqlite"
    monkeypatch.setenv("MNEMOSTACK_STATS_FILE", str(path))
    provider = Mock(side_effect=RuntimeError("embedding provider unavailable"))
    tools = {}

    def register(function):
        tools[function.__name__] = function
        return function

    fake_mcp = Mock()
    fake_mcp.tool.return_value = register
    # Load the real tool handlers with an isolated fake SDK.
    sdk = ModuleType("fastmcp")
    sdk.FastMCP = Mock(return_value=fake_mcp)
    spec = spec_from_file_location(
        "mnemostack.mcp._stats_test_server", Path(mcp.__file__).with_name("server.py"),
    )
    server = module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "fastmcp", sdk)
        spec.loader.exec_module(server)
    monkeypatch.setattr(server, "get_provider", provider)
    server.build_server(collection="test", embedding_provider="ollama")

    search = tools["mnemostack_search"]
    assert search("example", filters={"x": {"unsupported": 1}})["ok"] is False
    provider.assert_not_called()
    assert search("example")["ok"] is False
    provider.assert_called_once()
    summary = HourlyStats(path).read_summary(None, 24)
    assert summary["totals"] == {"searches": 1, "degraded": 1}
    assert summary["degraded_tags"] == [{"tag": "recall:error", "count": 1}]
