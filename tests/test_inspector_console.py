"""Inspector console routes backed by the real server and in-memory Qdrant."""

from __future__ import annotations

from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from test_inspector import _FakeProvider, _seeded_store  # noqa: E402

import mnemostack.inspector as inspector  # noqa: E402
import mnemostack.server as server  # noqa: E402
from mnemostack import cli, jobs  # noqa: E402
from mnemostack.auth import FileKeyStore, KeyStoreError  # noqa: E402
from mnemostack.graph.store import GraphStore  # noqa: E402
from mnemostack.quotas import FileQuotaStore  # noqa: E402
from mnemostack.stats import HourlyStats  # noqa: E402
from mnemostack.vector.patch import PayloadPatch  # noqa: E402


@pytest.fixture
def console(monkeypatch, tmp_path):
    store = _seeded_store()
    for module in (inspector, server):
        monkeypatch.setattr(module, "VectorStore", lambda **_: store)
        monkeypatch.setattr(module, "_make_probe_client", lambda *a, **k: store.client)
    alias_client = Mock()
    alias_client.get_aliases.side_effect = store.client.get_aliases
    monkeypatch.setattr(jobs, "QdrantClient", Mock(return_value=alias_client))
    monkeypatch.setattr(server, "get_provider", lambda *a, **k: _FakeProvider())
    monkeypatch.setenv("MNEMOSTACK_AUDIT_FILE", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("MNEMOSTACK_JOBS_FILE", str(tmp_path / "jobs.sqlite"))
    keys = FileKeyStore(tmp_path / "keys.json")
    admin_id, admin_key = keys.issue("ops", ["admin"])
    _, read_key = keys.issue("alpha", ["read"])

    def client(*, auth=True, **overrides):
        config = server.ServerConfig(
            provider_name="fake",
            llm_name="none",
            collection="mt",
            graph_uri=None,
            auth_enabled=auth,
            default_tenant="alpha",
            keys_file=str(tmp_path / "keys.json"),
            quotas_file=str(tmp_path / "quotas.json"),
            state_path=str(tmp_path / "state.json"),
            record_access=True,
            auto_record_ior=True,
        )
        return TestClient(inspector.build_inspector_app(replace(config, **overrides)))

    return client, admin_id, {"X-API-Key": admin_key}, {"X-API-Key": read_key}


def test_inspect_cli_disables_llm_reranker(console, monkeypatch, tmp_path):
    uvicorn = pytest.importorskip("uvicorn")
    monkeypatch.setenv("MNEMOSTACK_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("MNEMOSTACK_RERANKER_BACKEND", "llm")
    monkeypatch.setattr(uvicorn, "run", Mock())
    build_app = Mock(wraps=server.build_app)
    get_llm = Mock(wraps=server.get_llm)
    reranker = Mock()
    monkeypatch.setattr(inspector, "build_inspector_app", build_app)
    monkeypatch.setattr(server, "get_llm", get_llm)
    monkeypatch.setattr(server, "Reranker", reranker)
    args = cli.build_parser().parse_args([
        "inspect", "--auth", "--llm", "none", "--llm-model", "test-model",
        "--keys-file", str(tmp_path / "keys.json"),
        "--quotas-file", str(tmp_path / "quotas.json"),
        "--state-path", str(tmp_path / "state.json"),
    ])
    assert cli.cmd_inspect(args) == 0
    (cfg,) = build_app.call_args.args
    assert cfg.llm_name == "none"
    assert cfg.llm_model == "test-model"
    assert get_llm.call_args.args == ("none",)
    assert not uvicorn.run.call_args.args[0].state.console.answer_available
    reranker.assert_not_called()


def test_console_new_tenant(console, tmp_path):
    make_client, admin_id, admin, reader = console
    client = make_client()
    route = "/api/console/tenants"
    body = {"tenant": "  gamma ", "scopes": ["read"], "label": "first", "max_points": 30}
    assert make_client(auth=False).post(route, json=body).status_code == 403
    assert client.post(route, headers=reader, json=body).status_code == 403
    assert client.post(route, headers=admin, json={**body, "burst": 0}).status_code == 400
    response = client.post(route, headers=admin, json=body)
    assert response.status_code == 201
    created = response.json()
    assert created["tenant"] == "gamma"
    assert created["quota"]["max_points"] == 30

    store = FileKeyStore(tmp_path / "keys.json")
    principal = store.verify(created["key"])
    assert principal is not None and principal.tenant == "gamma"
    keys = client.get("/api/keys", headers=admin).json()["keys"]
    record = next(key for key in keys if key["id"] == created["id"])
    assert record["last_used_at"].endswith("+00:00")
    assert "key" not in record and "hash" not in record

    assert client.post(route, headers=admin, json={**body, "max_points": 40}).status_code == 409
    quotas = client.get("/api/quotas", headers=admin).json()["quotas"]
    assert [quota["max_points"] for quota in quotas if quota["tenant"] == "gamma"] == [30]
    response = client.post(route, headers=admin, json={"tenant": "delta", "scopes": ["read"]})
    assert response.status_code == 201 and response.json()["quota"] is None

    events = client.get("/api/audit", headers=admin).json()["events"]
    changes = [e for e in events if e["tenant"] == "gamma"]
    assert {(e["action"], e["actor"]) for e in changes} == {
        ("keys.issue", f"key:{admin_id}"),
        ("quota.set", f"key:{admin_id}"),
    }
    assert len(changes) == 2
    assert created["key"] not in str(events)


@pytest.mark.parametrize("existing", [False, True])
def test_console_new_tenant_restores_quota_after_key_failure(
    console, monkeypatch, tmp_path, existing,
):
    make_client, _, admin, _ = console
    quotas = FileQuotaStore(tmp_path / "quotas.json")
    original = quotas.set("new", max_points=10, max_rps=2) if existing else None
    save = FileKeyStore._save

    def fail_provision(self, records):
        if any(record["tenant"] == "new" for record in records):
            assert quotas.get("new").max_points == 30
            raise KeyStoreError("cannot write key")
        save(self, records)

    monkeypatch.setattr(FileKeyStore, "_save", fail_provision)
    response = make_client().post("/api/console/tenants", headers=admin, json={
        "tenant": "new", "scopes": ["read"], "max_points": 30,
    })
    assert response.status_code == 503
    assert quotas.get("new") == original


def test_console_all_tenant_overview_requires_admin(console):
    make_client, _, admin, reader = console
    path = "/api/overview?all_tenants=true"
    assert make_client(auth=False).get(path).status_code == 403
    client = make_client()
    assert client.get(path, headers=reader).status_code == 403
    response = client.get(path, headers=admin)
    assert response.status_code == 200
    assert response.json()["points"] == 3
    assert response.json()["invalidated"] == 1
    legacy = client.get("/api/overview", headers=admin)
    assert legacy.json()["points"] == 0
    assert legacy.json()["invalidated"] == 0


def test_console_jobs_unavailable_does_not_block_inspector(console, monkeypatch, tmp_path):
    make_client, _, admin, _ = console
    monkeypatch.setenv("MNEMOSTACK_JOBS_FILE", str(tmp_path))
    client = make_client()
    assert client.get("/api/overview", headers=admin).status_code == 200
    for response in (
        client.get("/api/console/jobs", headers=admin),
        client.post("/api/console/jobs", headers=admin, json={"kind": "snapshot"}),
        client.post("/api/console/jobs/example/cancel", headers=admin),
    ):
        assert response.status_code == 503
        assert "MNEMOSTACK_JOBS_FILE" in response.json()["detail"]


def test_console_jobs_routes(console, monkeypatch):
    make_client, admin_id, admin, reader = console
    store = Mock()
    entered, release, finished = Event(), Event(), Event()

    def backfill(*, on_batch):
        entered.set()
        assert release.wait(5)
        on_batch(10)
        return 10

    store.backfill_sparse_text.side_effect = backfill
    monkeypatch.setattr(cli, "VectorStore", Mock(return_value=store))
    audit = jobs._audit

    def record(action, job, **kwargs):
        audit(action, job, **kwargs)
        if action == "job.finish":
            finished.set()

    monkeypatch.setattr(jobs, "_audit", record)
    client = make_client()
    route = "/api/console/jobs"
    body = {"kind": "sparse_backfill", "options": {}}
    public = make_client(auth=False)
    for method, path, kwargs in [
        ("GET", route, {}),
        ("POST", route, {"json": body}),
        ("POST", f"{route}/missing/cancel", {}),
    ]:
        assert public.request(method, path, **kwargs).status_code == 403
        assert client.request(method, path, headers=reader, **kwargs).status_code == 403
    assert client.post(f"{route}/missing/cancel", headers=admin).status_code == 404
    response = client.post(route, json=body, headers=admin)
    assert response.status_code == 202
    job_id = response.json()["id"]
    try:
        assert entered.wait(5)
        assert client.post(route, json=body, headers=admin).status_code == 409
        assert client.post(f"{route}/{job_id}/cancel", headers=admin).status_code == 202
    finally:
        release.set()
        assert finished.wait(5)

    job, = client.get(route, headers=admin).json()["jobs"]
    assert (job["id"], job["status"], job["actor"]) == (job_id, "cancelled", f"key:{admin_id}")
    events = client.get("/api/audit", headers=admin).json()["events"]
    assert {e["action"] for e in events if e["details"].get("id") == job_id} == {
        "job.start", "job.cancel", "job.finish",
    }


def test_reembed_and_alias_routes_require_admin(console):
    make_client, _, admin, reader = console
    client = make_client()
    public = make_client(auth=False)
    prefix = "/api/console"
    compare_body = {"questions": ["one"], "target": "next", "provider": "ollama"}
    for method, route, kwargs in [
        ("GET", "/reembed/estimate", {}),
        ("POST", "/reembed/compare", {"json": compare_body}),
        ("GET", "/aliases", {}),
        ("POST", "/aliases", {"json": {"alias": "live", "collection": "mt"}}),
        ("POST", "/jobs", {"json": {"kind": "reembed", "options": {
            "target": "next", "provider": "ollama",
        }}}),
    ]:
        assert public.request(method, prefix + route, **kwargs).status_code == 403
        assert client.request(method, prefix + route, headers=reader, **kwargs).status_code == 403
        assert client.request(method, prefix + route, **kwargs).status_code == 401

    response = client.post(
        prefix + "/reembed/compare", headers=admin,
        json={**compare_body, "questions": ["one"] * 21},
    )
    assert response.status_code == 422
    response = client.get(
        prefix + "/reembed/estimate", headers=admin, params={"tokens_per_minute": 2},
    )
    assert response.status_code == 200
    assert response.json()["points_per_tenant"] == {"alpha": 2, "beta": 1}
    assert response.json()["minutes"] == 3.25


def test_console_alias_set_audits_admin(console):
    make_client, admin_id, admin, _ = console
    client = make_client()
    route = "/api/console/aliases"
    body = {"alias": "live", "collection": "mt"}
    response = client.post(route, headers=admin, json=body)
    assert response.status_code == 200
    assert response.json() == body
    assert client.get(route, headers=admin).json() == {"aliases": {"live": "mt"}}
    events = client.get("/api/audit", headers=admin).json()["events"]
    event, = [event for event in events if event["action"] == "collection.alias"]
    assert event["details"] == {**body, "allow_dimension_change": False, "allow_incomplete": False}
    assert event["actor"] == f"key:{admin_id}"


def test_console_reembed_job_reports_progress_and_cancels(console, monkeypatch):
    make_client, _, admin, _ = console
    entered, release, finished = Event(), Event(), Event()
    monkeypatch.setattr(jobs, "VectorStore", Mock())
    monkeypatch.setattr(jobs, "get_provider", Mock())

    def run(source, target, provider, *, text_key, batch_size, progress, cancel, jobs_path):
        progress(1, 3)
        entered.set()
        assert release.wait(5)
        assert cancel.is_set()
        return jobs.reembed.ReembedResult(1, 0)

    monkeypatch.setattr(jobs.reembed, "run", run)
    audit = jobs._audit

    def record(action, job, **kwargs):
        audit(action, job, **kwargs)
        if action == "collection.reembed":
            finished.set()

    monkeypatch.setattr(jobs, "_audit", record)
    client = make_client()
    route = "/api/console/jobs"
    response = client.post(route, headers=admin, json={
        "kind": "reembed", "options": {"target": "next", "provider": "ollama"},
    })
    assert response.status_code == 202
    job_id = response.json()["id"]
    try:
        assert entered.wait(5)
        job, = client.get(route, headers=admin).json()["jobs"]
        assert (job["status"], job["progress"], job["collection"]) == ("running", 1 / 3, "next")
        assert client.post(f"{route}/{job_id}/cancel", headers=admin).status_code == 202
    finally:
        release.set()
        assert finished.wait(5)
    job, = client.get(route, headers=admin).json()["jobs"]
    assert (job["status"], job["progress"]) == ("cancelled", 1 / 3)
    events = client.get("/api/audit", headers=admin).json()["events"]
    event, = [event for event in events if event["action"] == "collection.reembed"]
    assert event["outcome"] == "aborted"
    assert event["details"]["source"] == "mt"


def test_static_files_and_security_headers(console):
    client = console[0](auth=False)
    page = client.get("/")
    assert page.status_code == 200
    assert '<script src="/static/app.js">' in page.text
    assert 'href="/static/app.css"' in page.text
    assert "<style>" not in page.text
    assert " style=" not in page.text
    assert "<script>" not in page.text
    assert client.get("/static/index.html").text == page.text
    js = client.get("/static/app.js")
    css = client.get("/static/app.css")
    assert js.status_code == css.status_code == 200
    assert "addEventListener" in js.text
    assert "#filters" in css.text
    missing = client.get("/static/missing")
    assert missing.status_code == 404
    denied = client.post("/api/console/recall", json={"query": "one"})
    assert denied.status_code == 403
    for response in (page, js, css, missing, denied, client.get("/healthz")):
        assert response.headers["Content-Security-Policy"] == (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; "
            "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Referrer-Policy"] == "no-referrer"
        assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/docs/oauth2-redirect", "/openapi.json"])
def test_documentation_security_headers(console, path):
    response = console[0]().get(path)
    assert response.status_code == 200
    assert "Content-Security-Policy" not in response.headers
    assert "X-Frame-Options" not in response.headers
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize(("method", "path", "kwargs"), [
    ("POST", "recall", {"json": {"query": "one"}}),
    ("POST", "answer", {"json": {"query": "one"}}),
    ("GET", "overview", {}),
    ("GET", "memory/1", {}),
    ("POST", "memory/1/invalidate", {}),
    ("DELETE", "memory/1", {}),
    ("POST", "feedback", {"json": {"hit_id": "1", "signal": "useful"}}),
])
def test_console_requires_admin(console, monkeypatch, method, path, kwargs):
    make_client, _, _, reader = console
    build = Mock(side_effect=AssertionError("backend should stay lazy"))
    monkeypatch.setattr(inspector, "build_app", build)
    endpoint = "/api/console/" + path
    assert make_client(auth=False).request(method, endpoint, **kwargs).status_code == 403
    client = make_client()
    assert client.request(method, endpoint, **kwargs).status_code == 401
    assert client.request(method, endpoint, headers=reader, **kwargs).status_code == 403
    build.assert_not_called()


@pytest.mark.parametrize("configured", [False, True])
def test_console_overview_without_history(console, monkeypatch, tmp_path, configured):
    make_client, _, admin, _ = console
    monkeypatch.delenv("MNEMOSTACK_EMBED_PRICE_PER_MTOK", raising=False)
    path = tmp_path / "never-created.sqlite"
    client = make_client(stats_file=str(path) if configured else None)
    response = client.get("/api/console/overview", headers=admin)
    assert response.status_code == 200
    assert response.json() == {
        "history": False,
        "series": [],
        "totals": {"searches": 0, "degraded": 0},
        "p50_latency_ms_estimate": None,
        "p95_latency_ms_estimate": None,
        "degraded_tags": [],
        "embedded_chars": 0,
    }
    assert not path.exists()


def test_console_overview_history_and_tenant(console, monkeypatch, tmp_path):
    make_client, _, admin, _ = console
    path = tmp_path / "stats #1.sqlite"
    monkeypatch.setenv("MNEMOSTACK_STATS_FILE", str(path))
    monkeypatch.setenv("MNEMOSTACK_EMBED_PRICE_PER_MTOK", "2")
    rollup = HourlyStats(path)
    rollup.record_recall("alpha", 30, ["failed"])
    rollup.record_recall("beta", 150, [])
    rollup.record_embedding("alpha", 2_000_000)
    client = make_client()
    route = "/api/console/overview"

    response = client.get(route, headers=admin, params={"tenant": "", "hours": 168})
    assert response.status_code == 200
    body = response.json()
    assert body["history"] is True
    assert len(body["series"]) == 168
    assert sum(row["searches"] for row in body["series"]) == 2
    assert body["totals"] == {"searches": 2, "degraded": 1}
    assert body["p50_latency_ms_estimate"] == 50
    assert body["p95_latency_ms_estimate"] == 200
    assert body["degraded_tags"] == [{"tag": "failed", "count": 1}]
    assert body["embedded_chars"] == 2_000_000
    assert body["embedding_cost_estimate"] == 1.0

    response = client.get(route, headers=admin, params={"tenant": "beta"})
    assert response.status_code == 200
    body = response.json()
    assert body["totals"] == {"searches": 1, "degraded": 0}
    assert body["degraded_tags"] == []
    assert body["embedded_chars"] == 0
    assert body["embedding_cost_estimate"] == 0.0
    assert client.get(route, headers=admin, params={"hours": 48}).status_code == 422


def test_console_recall_trace_validity_and_no_recording(console, monkeypatch):
    make_client, _, admin, _ = console
    access = Mock()
    learning = Mock()
    monkeypatch.setattr(server, "record_access", access)
    monkeypatch.setattr(server, "record_recall_events", learning)
    reranker = SimpleNamespace(rerank=lambda query, results: list(reversed(results)))
    monkeypatch.setattr(server, "build_decisions_reranker", lambda *args: reranker)
    client = make_client(reranker_backend="decisions")
    route = "/api/console/recall"
    response = client.post(route, headers=admin, json={"query": "memory", "compare": True})
    assert response.status_code == 200
    body = response.json()
    assert body["trace"]["retrievers"]
    assert body["degraded"] == body["trace"]["degraded"]
    assert body["notes"] == body["trace"]["notes"]
    assert {row["id"] for row in body["results"]} == {"1"}
    assert {row["id"] for row in body["without_reranker"]} == {"1"}
    with_stale = client.post(
        route, headers=admin,
        json={"query": "memory", "include_invalidated": True, "compare": True},
    ).json()
    ranked = [row["id"] for row in with_stale["results"]]
    baseline = [row["id"] for row in with_stale["without_reranker"]]
    assert set(ranked) == {"1", "2"}
    assert ranked == baseline[::-1]
    assert ranked != baseline
    access.assert_not_called()
    learning.assert_not_called()


def test_console_recall_compare_reports_baseline_degradation_and_notes(console, monkeypatch):
    make_client, _, admin, _ = console
    recall = AsyncMock(side_effect=[
        server.RecallResponse(query="memory", results=[], degraded=["reranker:fallback"]),
        server.RecallResponse(
            query="memory",
            results=[],
            degraded=["retriever:bm25:failed", "temporal:no_parse"],
            notes=["temporal:no_parse"],
        ),
    ])
    monkeypatch.setattr(
        inspector, "build_app", lambda cfg: SimpleNamespace(
            state=SimpleNamespace(console=SimpleNamespace(recall=recall)),
        ),
    )
    response = make_client().post(
        "/api/console/recall", headers=admin, json={"query": "memory", "compare": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["without_reranker_degraded"] == ["retriever:bm25:failed", "temporal:no_parse"]
    assert body["without_reranker_notes"] == ["temporal:no_parse"]


def test_console_memory_lookup_and_lifecycle_audit_without_recall_backend(console, monkeypatch):
    make_client, admin_id, admin, _ = console
    # Force the lazy _get_console backend construction to fail if requested.
    build = Mock(side_effect=RuntimeError("embedding credentials unavailable"))
    monkeypatch.setattr(inspector, "build_app", build)
    client = make_client()
    path = "/api/console/memory/003"
    assert client.get(path, params={"tenant": "alpha"}, headers=admin).status_code == 404
    assert client.delete(path, params={"tenant": "alpha"}, headers=admin).json()["deleted"] == 0
    scope = {"tenant": "beta"}
    record = client.get(path, params=scope, headers=admin).json()
    assert record["id"] == "3"
    assert record["text"] == "beta one"
    assert record["payload"]["text"] == "beta one"
    assert record["graph_facts"] == []
    assert record["graph_lookup_available"] is False
    assert record["invalidated_at"] is None
    response = client.post(
        path + "/invalidate", params=scope, headers=admin,
        json={"valid_until": "2025-01-01"},
    )
    assert response.status_code == 200 and response.json()["invalidated"] == 1
    record = client.get(path, params=scope, headers=admin).json()
    assert record["invalidated_at"]
    assert record["valid_until"] == "2025-01-01"
    response = client.delete(path, params=scope, headers=admin)
    assert response.status_code == 200 and response.json()["deleted"] == 1
    assert client.get(path, params=scope, headers=admin).status_code == 404
    events = client.get("/api/audit", headers=admin).json()["events"]
    assert [(e["action"], e["tenant"], e["actor"]) for e in events] == [
        ("memory.delete", "alpha", f"key:{admin_id}"),
        ("memory.invalidate", "beta", f"key:{admin_id}"),
        ("memory.delete", "beta", f"key:{admin_id}"),
    ]
    assert [e["details"]["id"] for e in events] == [3, 3, 3]
    assert all(e["outcome"] == "success" for e in events)
    build.assert_not_called()


def test_console_memory_large_id_without_recall_backend(console, monkeypatch):
    make_client, _, admin, _ = console
    point_id = 2**53 + 1
    store = inspector.VectorStore()
    store.upsert(
        point_id, [1.0, 0.0, 0.0, 0.0],
        {"content": "custom text", "text": "legacy text"}, tenant="alpha",
    )
    store.upsert(4, [1.0, 0.0, 0.0, 0.0], {"text": "fallback text"}, tenant="alpha")
    build = Mock(side_effect=AssertionError("memory lookup should use the inspector store"))
    monkeypatch.setattr(inspector, "build_app", build)
    client = make_client(text_key="content")
    response = client.get(f"/api/console/memory/{point_id}", headers=admin)
    assert response.status_code == 200
    assert response.json()["id"] == str(point_id)
    assert response.json()["text"] == "custom text"
    assert client.get("/api/console/memory/4", headers=admin).json()["text"] == "fallback text"
    build.assert_not_called()


def test_console_mutations_use_default_tenant(console, monkeypatch):
    make_client, admin_id, admin, _ = console
    feedback = Mock(wraps=server.apply_feedback)
    monkeypatch.setattr(server, "apply_feedback", feedback)
    client = make_client()
    assert client.post("/api/console/memory/1/invalidate", headers=admin).json()["invalidated"] == 1
    assert client.delete("/api/console/memory/1", headers=admin).json()["deleted"] == 1
    for scope, tenant in [({}, "alpha"), ({"tenant": "beta"}, "beta")]:
        response = client.post(
            "/api/console/feedback", headers=admin,
            json={"hit_id": "003", "signal": "useful", **scope},
        )
        assert response.status_code == 200
        assert response.json()["hit_id"] == "3"
        assert feedback.call_args.kwargs["tenant"] == tenant
    events = client.get("/api/audit", headers=admin).json()["events"]
    for event, tenant in zip(events[-2:], ["alpha", "beta"], strict=True):
        assert event["action"] == "memory.feedback"
        assert event["actor"] == f"key:{admin_id}"
        assert event["tenant"] == tenant
        assert event["outcome"] == "success"
        assert event["details"] == {"hit_id": 3, "signal": "useful"}


@pytest.mark.parametrize(("method", "path", "body", "action"), [
    ("GET", "memory/1", None, None),
    ("POST", "memory/1/invalidate", None, "memory.invalidate"),
    ("DELETE", "memory/1", None, "memory.delete"),
    ("POST", "feedback", {"hit_id": "1", "signal": "useful"}, "memory.feedback"),
])
def test_console_requires_tenant(console, monkeypatch, method, path, body, action):
    make_client, admin_id, admin, _ = console
    build = Mock(side_effect=AssertionError("missing tenant must fail before backend construction"))
    monkeypatch.setattr(inspector, "build_app", build)
    client = make_client(default_tenant=None)
    response = client.request(method, f"/api/console/{path}", headers=admin, json=body)
    assert response.status_code == 400
    assert response.json() == {"detail": "tenant is required"}
    build.assert_not_called()
    events = client.get("/api/audit", headers=admin).json()["events"]
    if action is None:
        assert events == []
    else:
        event, = events
        assert (event["action"], event["outcome"], event["tenant"], event["actor"]) == (
            action, "error", None, f"key:{admin_id}",
        )


@pytest.mark.parametrize(("method", "path", "body", "operation", "action", "details"), [
    ("POST", "memory/001/invalidate", None, "invalidate", "memory.invalidate", {"id": 1}),
    ("DELETE", "memory/001", None, "delete_points", "memory.delete", {"id": 1}),
    (
        "POST", "feedback", {"hit_id": "001", "signal": "clicked"},
        "apply_feedback", "memory.feedback", {"hit_id": 1, "signal": "clicked"},
    ),
])
def test_console_audits_backend_errors(
    console, monkeypatch, method, path, body, operation, action, details,
):
    make_client, admin_id, admin, _ = console
    target = server if operation == "apply_feedback" else inspector.VectorStore()
    monkeypatch.setattr(target, operation, Mock(side_effect=RuntimeError("backend failed")))
    client = make_client()
    response = client.request(method, f"/api/console/{path}", headers=admin, json=body)
    assert response.status_code == 500
    event, = client.get("/api/audit", headers=admin).json()["events"]
    assert (event["action"], event["outcome"], event["tenant"], event["actor"]) == (
        action, "error", "alpha", f"key:{admin_id}",
    )
    assert event["details"] == details


def test_console_answer_does_not_record(console, monkeypatch):
    make_client, _, admin, _ = console
    access = Mock()
    learning = Mock()
    generate = Mock(return_value=SimpleNamespace(text="A generated answer"))
    monkeypatch.setattr(server, "record_access", access)
    monkeypatch.setattr(server, "record_recall_events", learning)
    monkeypatch.setattr(server, "get_llm", lambda *args, **kwargs: object())
    monkeypatch.setattr(server, "AnswerGenerator", lambda **kwargs: SimpleNamespace(generate=generate))
    monkeypatch.setattr(server, "build_decisions_reranker", lambda *args: SimpleNamespace(
        rerank=lambda query, results: results,
    ))
    response = make_client(llm_name="ollama", reranker_backend="decisions").post(
        "/api/console/answer", headers=admin, json={"query": "one"},
    )
    assert response.status_code == 200
    assert response.json()["answer"] == "A generated answer"
    assert [hit["id"] for hit in response.json()["memories"]] == ["1"]
    generate.assert_called_once()
    access.assert_not_called()
    learning.assert_not_called()


def test_console_answer_unavailable(console):
    make_client, _, admin, _ = console
    response = make_client().post("/api/console/answer", headers=admin, json={"query": "one"})
    assert response.status_code == 501


def test_console_memory_graph_lookup(console, monkeypatch):
    make_client, _, admin, _ = console
    store = inspector.VectorStore()
    store.apply_payload_patches(
        [PayloadPatch(id=1, set_values={"source": "sub/a1.md", "index_root": "/notes"})],
        tenant="alpha",
    )
    facts = [
        {
            "subject": "sub/a1.md", "predicate": "TAGGED", "object": "notes", "direction": "outgoing",
            "valid_from": None, "valid_until": None,
        },
        {
            "subject": "other.md", "predicate": "LINKS_TO", "object": "sub/a1.md",
            "direction": "incoming", "valid_from": "2026-01-01", "valid_until": "current",
        },
    ]
    graph = SimpleNamespace(
        memory_file_facts=Mock(side_effect=[facts, [], RuntimeError("graph offline")]),
        close=Mock(),
    )
    factory = Mock(return_value=graph)
    monkeypatch.setattr(inspector, "make_graph_store", factory)
    with make_client(
        graph_uri="bolt://graph", graph_user="reader", graph_password="test-password",
        graph_database="notes", graph_timeout=2.0,
    ) as client:
        path = "/api/console/memory/001"
        assert client.get(path, headers=admin, params={"tenant": "beta"}).status_code == 404
        factory.assert_not_called()
        response = client.get(path, headers=admin)
        assert response.status_code == 200
        assert response.json()["graph_lookup_available"] is True
        assert response.json()["graph_facts"] == facts
        graph.memory_file_facts.assert_called_once_with(
            "1", path="sub/a1.md", index_root="/notes", tenant="alpha",
        )
        response = client.get(path, headers=admin)
        assert response.json()["graph_lookup_available"] is True
        assert response.json()["graph_facts"] == []
        response = client.get(path, headers=admin)
        assert response.status_code == 200
        assert response.json()["text"] == "alpha one"
        assert response.json()["graph_lookup_available"] is False
        assert response.json()["graph_facts"] == []
        assert response.json()["graph_error"] == "graph offline"
        factory.assert_called_once_with(
            "bolt://graph", user="reader", password="test-password",
            database="notes", timeout=2.0,
        )
    graph.close.assert_called_once_with()


@pytest.mark.parametrize("tenant", ["alpha", None])
def test_memory_file_facts_queries_markdown_key_with_tenant_scope(tenant):
    graph = GraphStore.__new__(GraphStore)
    graph.database = "notes"
    graph.driver = MagicMock()
    run = graph.driver.session.return_value.__enter__.return_value.run
    fact = {"subject": "sub/a.md", "predicate": "LINKS_TO", "object": "b.md"}
    run.return_value = [fact]

    assert graph.memory_file_facts(
        "1", path="sub/a.md", index_root="/notes", tenant=tenant,
    ) == [fact]
    (query,) = run.call_args.args
    assert "(f.name = $path AND f.index_root = $index_root)" in query
    assert (
        "WHEN f.point_id = $point_id THEN 0 "
        "WHEN $index_root IS NOT NULL AND f.name = $path "
        "AND f.index_root = $index_root THEN 1 ELSE 2 END LIMIT 1"
    ) in query
    params = {"point_id": "1", "path": "sub/a.md", "index_root": "/notes", "limit": 100}
    if tenant is None:
        for alias in ("f", "n", "r"):
            assert f"{alias}.tenant IS NULL" in query
    else:
        for alias in ("f", "n", "r"):
            assert f"{alias}.tenant = $tenant" in query
        params["tenant"] = tenant
    assert run.call_args.kwargs == params


def test_console_scoped_recall_skips_file_bm25(console, tmp_path):
    make_client, _, admin, _ = console
    corpus = tmp_path / "private.md"
    corpus.write_text("private lexical phrase", encoding="utf-8")
    response = make_client(text_search="bm25", bm25_paths=[str(corpus)]).post(
        "/api/console/recall", headers=admin,
        json={"query": "private lexical phrase", "tenant": "beta"},
    )
    assert response.status_code == 200
    body = response.json()
    assert {hit["id"] for hit in body["results"]} == {"3"}
    bm25, = [arm for arm in body["trace"]["retrievers"] if arm["name"] == "bm25"]
    assert bm25["ranked"] == []


def test_console_feedback_without_embedding_provider(console, monkeypatch, tmp_path):
    make_client, _, admin, _ = console
    provider = Mock(side_effect=RuntimeError("embedding credentials unavailable"))
    monkeypatch.setattr(server, "get_provider", provider)
    state_path = tmp_path / "feedback.json"
    response = make_client(state_path=str(state_path)).post(
        "/api/console/feedback", headers=admin,
        json={"hit_id": "1", "signal": "clicked", "source": "vector", "tenant": "alpha"},
    )
    assert response.status_code == 200
    assert response.json()["ior_recorded"] is True
    assert response.json()["q_learning_updates"] == 1
    assert state_path.exists()
    provider.assert_not_called()


@pytest.mark.parametrize("route", ["recall", "answer"])
def test_console_rejects_impossible_as_of(console, route):
    make_client, _, admin, _ = console
    response = make_client().post(
        f"/api/console/{route}", headers=admin,
        json={"query": "one", "as_of": "2026-02-31"},
    )
    assert response.status_code == 422
    error, = response.json()["detail"]
    assert error["loc"] == ["body", "as_of"]
    assert "valid ISO-8601 date or datetime" in error["msg"]
