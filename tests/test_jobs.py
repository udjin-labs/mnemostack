"""Maintenance jobs with fake Qdrant operations."""

from datetime import datetime, timedelta, timezone
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mnemostack import auth, jobs
from mnemostack.audit import FileAuditLog


@pytest.fixture
def runner(monkeypatch, tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("MNEMOSTACK_AUDIT_FILE", str(audit_path))
    path = jobs.default_jobs_path()
    assert path == tmp_path / "jobs.sqlite"
    return jobs.JobRunner(path, collection="main", qdrant="http://qdrant.test")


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
    monkeypatch.setattr(jobs, "QdrantClient", Mock(return_value=client))
    store = Mock()
    monkeypatch.setattr(jobs.cli, "VectorStore", Mock(return_value=store))
    first = runner.start("snapshot", {}, actor="key:first")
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
        store.ensure_text_index.assert_called_once()
    finally:
        release.set()
        assert finishes.wait(5)

    job = runner.list_jobs()[1]
    assert job["status"] == "succeeded"
    assert job["message"] == "backup.snapshot"
    assert job["started_at"] and job["finished_at"]
    assert job["progress"] == 1
    client.close.assert_called_once()


def test_restart_fails_running_and_queued_jobs(runner):
    with runner._db() as db:
        db.executemany("""
            INSERT INTO jobs (id, kind, collection, status, actor)
            VALUES (?, 'snapshot', ?, ?, 'key:ops')
        """, [("one", "main", "running"), ("two", "other", "queued")])
    restarted = jobs.JobRunner(runner.path, collection="main", qdrant=runner.qdrant)
    for job in restarted.list_jobs():
        assert job["status"] == "failed"
        assert job["finished_at"]
        assert job["error"] == "interrupted by restart"
    events, _ = FileAuditLog(runner.path.with_name("audit.jsonl")).tail()
    assert [event["action"] for event in events] == ["job.finish", "job.finish"]
    assert all(event["outcome"] == "error" for event in events)


def test_job_records_qdrant_error(runner, finishes, monkeypatch):
    store = Mock()
    store.ensure_payload_index.side_effect = RuntimeError("backend unavailable")
    monkeypatch.setattr(jobs.cli, "VectorStore", Mock(return_value=store))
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
    monkeypatch.setattr(jobs.cli, "VectorStore", Mock(return_value=store))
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
    second_batch.assert_not_called()
    events, _ = FileAuditLog(runner.path.with_name("audit.jsonl")).tail()
    assert [(e["action"], e["actor"], e["outcome"]) for e in events] == [
        ("job.start", "key:starter", "success"),
        ("job.cancel", "key:canceller", "success"),
        ("job.finish", "key:starter", "aborted"),
    ]
    assert all(event["details"]["id"] == started["id"] for event in events)


def test_key_last_used_throttle_and_write_failure(tmp_path, monkeypatch, caplog):
    store = auth.FileKeyStore(tmp_path / "keys.json")
    first_id, first = store.issue("first", ["read"])
    second_id, second = store.issue("second", ["read"])
    elapsed = 0
    initial = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return initial + timedelta(seconds=elapsed)

    monkeypatch.setattr(auth, "datetime", Clock)
    monkeypatch.setattr(auth, "monotonic", lambda: elapsed)
    save = Mock(wraps=store._save)
    monkeypatch.setattr(store, "_save", save)
    assert store.verify("unknown") is None
    save.assert_not_called()

    assert store.verify(first)
    elapsed = 59
    assert store.verify(first)
    assert store.verify(second)
    assert save.call_count == 2
    last_used = {key["id"]: key["last_used_at"] for key in store.list_keys()}
    assert last_used[first_id] == initial.isoformat()
    assert last_used[second_id] == (initial + timedelta(seconds=59)).isoformat()

    elapsed = 60
    assert store.verify(first)
    assert save.call_count == 3
    elapsed = 120
    save.side_effect = OSError("disk full")
    assert store.verify(first)
    assert store.verify(first)
    assert save.call_count == 4
    assert "could not record key usage" in caplog.text
