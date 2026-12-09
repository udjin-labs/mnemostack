"""Maintenance jobs with fake Qdrant operations."""

import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from threading import Event
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest

from mnemostack import auth, jobs
from mnemostack.audit import FileAuditLog


@pytest.fixture
def runner(monkeypatch, tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("MNEMOSTACK_AUDIT_FILE", str(audit_path))
    monkeypatch.delenv("MNEMOSTACK_JOBS_FILE", raising=False)
    client = Mock()
    client.get_aliases.return_value.aliases = []
    client.create_snapshot.return_value = SimpleNamespace(name="backup.snapshot")
    monkeypatch.setattr(jobs, "QdrantClient", Mock(return_value=client))
    path = jobs.default_jobs_path()
    assert path == tmp_path / "jobs.sqlite"
    return jobs.JobRunner(path, collection="main", qdrant="http://qdrant.test", text_key="body")


@pytest.fixture
def finishes(monkeypatch):
    finished = Event()
    audit = jobs._audit

    def record(action, job, **kwargs):
        audit(action, job, **kwargs)
        if action == "job.finish":
            finished.set()

    monkeypatch.setattr(jobs, "_audit", record)
    return finished


def test_jobs_one_per_collection_and_snapshot(runner, finishes, monkeypatch):
    entered = Event()
    release = Event()

    def take_snapshot(*, collection_name, wait):
        assert collection_name == "main"
        assert wait
        entered.set()
        assert release.wait(5)
        return SimpleNamespace(name="backup.snapshot")

    client = Mock()
    client.create_snapshot.side_effect = take_snapshot
    aliases_client = jobs.QdrantClient.return_value
    aliases_client.get_aliases.return_value.aliases = [
        SimpleNamespace(alias_name="live", collection_name="main"),
    ]
    client_factory = Mock(side_effect=lambda **kw: client if "timeout" in kw else aliases_client)
    monkeypatch.setattr(jobs, "QdrantClient", client_factory)
    store = Mock()
    monkeypatch.setattr(jobs.cli, "VectorStore", Mock(return_value=store))
    first = runner.start("snapshot", {"collection": "live"}, actor="key:first")
    assert first["collection"] == "main"
    try:
        assert entered.wait(5)
        assert runner.list_jobs()[0]["status"] == "running"
        with pytest.raises(jobs.JobConflictError, match="already has an active job"):
            runner.start("text_index", {}, actor="key:first")
        with pytest.raises(jobs.JobConflictError, match="cannot be interrupted"):
            runner.cancel(first["id"], actor="key:first")
        other = runner.start("text_index", {"collection": "other"}, actor="key:first")
        assert finishes.wait(5)
        finishes.clear()
        assert runner.list_jobs()[0]["id"] == other["id"]
        assert runner.list_jobs()[0]["status"] == "succeeded"
        store.ensure_text_index.assert_called_once_with("body", scoring=True)
    finally:
        release.set()
        assert finishes.wait(5)

    job = runner.list_jobs()[1]
    assert job["status"] == "succeeded"
    assert job["message"] == "backup.snapshot"
    assert job["started_at"] and job["finished_at"]
    assert job["progress"] == 1
    client.close.assert_called_once()
    client_factory.assert_any_call(url=runner.qdrant, timeout=600)


def test_restart_fails_all_interrupted_jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("MNEMOSTACK_AUDIT_FILE", str(tmp_path / "audit.jsonl"))
    path = tmp_path / "jobs.sqlite"
    register = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(jobs.atexit, "register", register)
        previous = jobs.JobRunner(path, collection="main", qdrant="http://qdrant.test")
    with previous._db() as db:
        db.executemany("""
            INSERT INTO jobs (id, kind, collection, status, actor, host, pid)
            VALUES (?, 'snapshot', ?, ?, 'key:ops', ?, ?)
        """, [
            ("same-pid", "main", "running", "old-host", os.getpid()),
            ("legacy", "other", "queued", None, None),
            ("done", "main", "succeeded", None, None),
        ])
    close_lock, = register.call_args.args
    close_lock()

    restarted = jobs.JobRunner(path, collection="main", qdrant=previous.qdrant)
    by_id = {job["id"]: job for job in restarted.list_jobs()}
    assert by_id["done"]["status"] == "succeeded"
    for job_id in ("same-pid", "legacy"):
        job = by_id[job_id]
        assert job["status"] == "failed"
        assert job["finished_at"]
        assert job["error"] == "interrupted by restart"
    events, _ = FileAuditLog(path.with_name("audit.jsonl")).tail()
    assert [event["action"] for event in events] == ["job.finish", "job.finish"]
    assert all(event["outcome"] == "error" for event in events)


def test_busy_job_file_returns_503(runner, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from mnemostack import inspector, server

    monkeypatch.setenv("MNEMOSTACK_JOBS_FILE", str(runner.path))
    with pytest.raises(jobs.JobLockError, match="jobs are run by another inspector"):
        jobs.JobRunner(runner.path, collection="other", qdrant=runner.qdrant)
    monkeypatch.setattr(inspector, "VectorStore", Mock())
    monkeypatch.setattr(inspector, "_make_probe_client", Mock())
    app = inspector.build_inspector_app(server.ServerConfig(
        auth_enabled=True, collection="other", graph_uri=None,
        keys_file=str(tmp_path / "keys.json"), quotas_file=str(tmp_path / "quotas.json"),
    ))
    routes = {(route.path, method): route.endpoint for route in app.routes
              for method in getattr(route, "methods", ())}
    with pytest.raises(HTTPException) as listed:
        routes["/api/console/jobs", "GET"](_p=None)
    with pytest.raises(HTTPException) as started:
        routes["/api/console/jobs", "POST"](inspector._JobCreate(kind="snapshot"), _p=None)
    with pytest.raises(HTTPException) as cancelled:
        routes["/api/console/jobs/{job_id}/cancel", "POST"]("example", _p=None)
    for error in (listed, started, cancelled):
        assert error.value.status_code == 503
        assert error.value.detail == f"jobs are run by another inspector using {runner.path}"


def test_windows_uses_nonblocking_byte_lock(monkeypatch):
    msvcrt = SimpleNamespace(locking=Mock(), LK_NBLCK=2)
    monkeypatch.setitem(sys.modules, "msvcrt", msvcrt)
    monkeypatch.setattr(jobs, "sys", SimpleNamespace(platform="win32"))
    jobs._lock_file(42)
    msvcrt.locking.assert_called_once_with(42, msvcrt.LK_NBLCK, 1)


def test_reembed_job_refuses_alias_destination(runner, monkeypatch):
    jobs.QdrantClient.return_value.get_aliases.return_value.aliases = [
        SimpleNamespace(alias_name="live", collection_name="other"),
    ]
    monkeypatch.setattr(jobs, "list_providers", lambda: ["fake"])
    with pytest.raises(ValueError, match="target must be a physical collection name"):
        runner.start("reembed", {"target": "live", "provider": "fake"}, actor="key:ops")
    assert runner.list_jobs() == []


def test_job_retries_final_write(runner, finishes, monkeypatch, caplog):
    finish = runner._finish
    persist = Mock(side_effect=[sqlite3.OperationalError("locked"), None])

    def finish_with_failure(*args, **kwargs):
        persist()
        finish(*args, **kwargs)

    monkeypatch.setattr(runner, "_finish", finish_with_failure)
    runner.start("snapshot", {}, actor="key:ops")
    assert finishes.wait(5)
    assert runner.list_jobs()[0]["status"] == "succeeded"
    assert persist.call_count == 2
    assert "retrying: locked" in caplog.text


def test_job_records_qdrant_error(runner, finishes, monkeypatch):
    store = Mock()
    store.ensure_payload_index.side_effect = RuntimeError("backend unavailable")
    construct = Mock(return_value=store)
    monkeypatch.setattr(jobs.cli, "VectorStore", construct)
    runner.start("payload_index", {"field": "tenant_id", "schema": "keyword"}, actor="key:ops")

    assert finishes.wait(5)
    job = runner.list_jobs()[0]
    assert job["status"] == "failed"
    assert job["error"] == "backend unavailable"
    assert job["finished_at"]
    store.ensure_payload_index.assert_called_once_with("tenant_id", "keyword")


def test_sparse_cancel_and_audit(runner, finishes, monkeypatch):
    entered_batch = Event()
    release = Event()
    second_batch = Mock()

    def backfill(*, on_batch):
        entered_batch.set()
        assert release.wait(5)
        on_batch(10)
        second_batch()
        return 20

    store = Mock()
    store.backfill_sparse_text.side_effect = backfill
    construct = Mock(return_value=store)
    monkeypatch.setattr(jobs.cli, "VectorStore", construct)
    started = runner.start("sparse_backfill", {}, actor="key:starter")
    try:
        assert entered_batch.wait(5)
        cancelled = runner.cancel(started["id"], actor="key:canceller")
        assert cancelled["message"] == "Cancellation requested"
    finally:
        release.set()
        assert finishes.wait(5)

    job = runner.list_jobs()[0]
    assert job["status"] == "cancelled"
    assert job["error"] is None
    assert construct.call_args.kwargs["text_key"] == "body"
    second_batch.assert_not_called()
    events, _ = FileAuditLog(runner.path.with_name("audit.jsonl")).tail()
    assert [(e["action"], e["actor"], e["outcome"]) for e in events] == [
        ("job.start", "key:starter", "success"),
        ("job.cancel", "key:canceller", "success"),
        ("job.finish", "key:starter", "aborted"),
    ]
    assert all(event["details"]["id"] == started["id"] for event in events)


def test_key_usage_throttle_and_write_failure(tmp_path, monkeypatch, caplog):
    store = auth.FileKeyStore(tmp_path / "keys.json")
    key_id, key = store.issue("tenant", ["read"])
    _, other_key = store.issue("other", ["read"])
    elapsed = 0
    initial = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return initial + timedelta(seconds=elapsed)

    monkeypatch.setattr(auth, "datetime", Clock)
    monkeypatch.setattr(auth, "monotonic", lambda: elapsed)
    save = Mock(wraps=store._save_usage)
    monkeypatch.setattr(store, "_save_usage", save)
    assert store.verify("unknown") is None
    save.assert_not_called()

    original = store.path.read_bytes()
    assert store.verify(key)
    elapsed = 59
    assert store.verify(key)
    auth.FileKeyStore(store.path).verify(key)
    save.assert_called_once()
    assert store.list_keys()[0]["last_used_at"] == initial.isoformat()
    assert store.verify(other_key)
    assert save.call_count == 2

    elapsed = 60
    assert store.verify(key)
    assert store._load_usage()[key_id] == (initial + timedelta(seconds=60)).isoformat()
    elapsed = 120
    save.side_effect = OSError("disk full")
    assert store.verify(key)
    assert store.verify(key)
    assert save.call_count == 4
    assert store.path.read_bytes() == original
    warning, = [r for r in caplog.records if "could not record key usage" in r.message]
    assert warning.levelname == "WARNING" and warning.exc_info is None


@pytest.mark.skipif(os.name != "posix", reason="uses POSIX symlinks and modes")
def test_key_usage_preserves_symlink_and_concurrent_revoke(tmp_path, monkeypatch):
    managed = auth.FileKeyStore(tmp_path / "managed.json")
    key_id, key = managed.issue("tenant", ["read"])
    link = tmp_path / "keys.json"
    link.symlink_to(managed.path)
    store = auth.FileKeyStore(link)
    # Without a real file lock, usage tracking is skipped entirely.
    monkeypatch.setitem(sys.modules, "fcntl", None)
    assert store.verify(key)
    assert not store.usage_path.exists()
    assert link.is_symlink()
    assert managed.revoke(key_id)
    assert store.list_keys() == []
    assert store.verify(key) is None


def test_reembed_job_reports_why_points_were_skipped(runner, finishes, monkeypatch):
    monkeypatch.setattr(jobs, "list_providers", lambda: ["ollama"])
    monkeypatch.setattr(jobs, "get_provider", Mock())
    monkeypatch.setattr(jobs, "VectorStore", Mock())
    run = Mock(return_value=jobs.reembed.ReembedResult(3, 2, 1, 2, 3))
    monkeypatch.setattr(jobs.reembed, "run", run)

    runner.start("reembed", {"target": "next", "provider": "ollama"}, actor="key:ops")
    assert finishes.wait(5)
    job, = runner.list_jobs()
    assert job["status"] == "succeeded"
    assert job["message"] == (
        "Processed 3 points, skipped 2 without usable text (missing, blank, or non-string). "
        "Reconciled: deleted 1, re-embedded 2, updated payloads for 3"
    )
    assert run.call_args.kwargs["jobs_path"] == runner.path


def test_alias_api_forwards_and_audits_overrides(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from mnemostack import inspector, server

    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("MNEMOSTACK_AUDIT_FILE", str(audit_path))
    store = Mock()
    monkeypatch.setattr(inspector, "VectorStore", Mock(return_value=store))
    monkeypatch.setattr(inspector, "_make_probe_client", Mock())
    switch = Mock()
    monkeypatch.setattr(jobs.reembed, "switch_alias", switch)
    app = inspector.build_inspector_app(server.ServerConfig(graph_uri=None))
    set_alias = next(
        route.endpoint for route in app.routes
        if route.path == "/api/console/aliases" and "POST" in route.methods
    )
    assert "force" not in inspector._AliasSet.model_fields
    for dimensions, incomplete in [(True, False), (False, True)]:
        body = inspector._AliasSet(
            alias="live", collection="next",
            allow_dimension_change=dimensions, allow_incomplete=incomplete,
        )
        assert set_alias(body, _p=None) == {"alias": "live", "collection": "next"}
        switch.assert_called_with(
            store.client, "live", "next", jobs_path=ANY,
            allow_dimension_change=dimensions, allow_incomplete=incomplete,
        )
        switch.side_effect = ValueError("rejected")
        with pytest.raises(HTTPException):
            set_alias(body, _p=None)
        switch.side_effect = None

    events, _ = FileAuditLog(audit_path).tail(limit=10)
    assert {
        (event["outcome"], event["details"]["allow_dimension_change"],
         event["details"]["allow_incomplete"])
        for event in events if event["action"] == "collection.alias"
    } == {("success", True, False), ("success", False, True),
          ("error", True, False), ("error", False, True)}
