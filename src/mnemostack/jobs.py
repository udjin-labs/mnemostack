"""Persistent maintenance jobs for a single inspector process."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from mnemostack import cli, reembed
from mnemostack.audit import audit_log_from_env
from mnemostack.config import provider_kwargs
from mnemostack.embeddings import get_provider, list_providers
from mnemostack.vector import VectorStore

log = logging.getLogger(__name__)
_KINDS = frozenset({"text_index", "payload_index", "sparse_backfill", "snapshot", "reembed"})


class JobConflictError(RuntimeError):
    """The collection is busy or the job cannot be cancelled."""


class _Cancelled(Exception):
    """Raised at a cooperative checkpoint."""


def default_jobs_path() -> Path:
    if path := os.environ.get("MNEMOSTACK_JOBS_FILE"):
        return Path(path).expanduser()
    if audit := os.environ.get("MNEMOSTACK_AUDIT_FILE"):
        return Path(audit).expanduser().with_name("jobs.sqlite")
    return Path.home() / ".local" / "state" / "mnemostack" / "jobs.sqlite"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _audit(
    action: str, job: sqlite3.Row, *, actor: str | None = None, **details: Any,
) -> None:
    status = job["status"]
    audit_log_from_env().record(
        action,
        actor=job["actor"] if actor is None else actor,
        surface="inspector",
        outcome={"failed": "error", "cancelled": "aborted"}.get(status, "success"),
        details={
            "id": job["id"],
            "kind": job["kind"],
            "collection": job["collection"],
            "status": status,
            **details,
        },
    )


class JobRunner:
    def __init__(
        self, path: str | Path, *, collection: str, qdrant: str,
        text_key: str = "text", embedding_timeout: int | None = None,
    ):
        self.path = Path(path)
        self.collection = collection
        self.qdrant = qdrant
        self.text_key = text_key
        self.embedding_timeout = embedding_timeout
        self._lock = threading.Lock()
        self._active: dict[str, threading.Event] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL,
                    message TEXT,
                    started_at TEXT,
                    finished_at TEXT,
                    error TEXT,
                    actor TEXT NOT NULL
                )
            """)
            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS jobs_active_collection ON jobs(collection)
                WHERE status IN ('queued', 'running')
            """)
            interrupted = db.execute("""
                UPDATE jobs SET status = 'failed', finished_at = ?, error = ?
                WHERE status IN ('queued', 'running') RETURNING *
            """, (_now(), "interrupted by restart")).fetchall()
        for job in interrupted:
            _audit("job.finish", job)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._db() as db:
            return [dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY rowid DESC LIMIT 50")]

    def start(self, kind: str, options: dict[str, Any], *, actor: str) -> dict[str, Any]:
        if kind not in _KINDS:
            raise ValueError(f"unknown job kind: {kind}")
        allowed = {"collection", "field", "schema"} if kind == "payload_index" else {"collection"}
        if kind == "reembed":
            allowed = {"target", "provider", "model", "host"}
        if unknown := options.keys() - allowed:
            raise ValueError(f"unknown job options: {', '.join(sorted(unknown))}")
        collection = (
            options.get("target") if kind == "reembed" else
            options.get("collection", self.collection)
        )
        if not isinstance(collection, str) or not collection.strip():
            raise ValueError("collection must be a non-empty string")
        collection = collection.strip()
        if kind == "reembed":
            if collection == self.collection:
                raise ValueError("source and target must be different collections")
            provider = options.get("provider")
            if not isinstance(provider, str) or provider.lower() not in list_providers():
                raise ValueError("reembed requires a registered embedding provider")
            for key in ("model", "host"):
                value = options.get(key)
                if value is not None and (not isinstance(value, str) or not value.strip()):
                    raise ValueError(f"{key} must be a non-empty string")
        if kind == "payload_index":
            field = options.get("field")
            schema = options.get("schema")
            if not isinstance(field, str) or not field.strip():
                raise ValueError("payload_index requires a non-empty field")
            if not isinstance(schema, str) or schema not in VectorStore.PAYLOAD_INDEX_SCHEMAS:
                allowed_schemas = ", ".join(sorted(VectorStore.PAYLOAD_INDEX_SCHEMAS))
                raise ValueError(f"payload_index requires a schema from: {allowed_schemas}")

        job_id = uuid.uuid4().hex
        with self._lock:
            try:
                with self._db() as db:
                    job = db.execute("""
                        INSERT INTO jobs (id, kind, collection, status, actor)
                        VALUES (?, ?, ?, 'queued', ?) RETURNING *
                    """, (job_id, kind, collection, actor)).fetchone()
            except sqlite3.IntegrityError as e:
                raise JobConflictError(f"collection '{collection}' already has an active job") from e
            _audit("job.start", job)
            cancel = threading.Event()
            self._active[job_id] = cancel
            worker = threading.Thread(
                target=self._run, args=(job, dict(options), cancel), name=f"job-{job_id}", daemon=True,
            )
            try:
                worker.start()
            except RuntimeError as e:
                del self._active[job_id]
                self._finish(job_id, "failed", None, str(e))
                raise
        return dict(job)

    def cancel(self, job_id: str, *, actor: str) -> dict[str, Any]:
        with self._lock:
            with self._db() as db:
                job = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if job is None:
                    raise KeyError(job_id)
                cancel = self._active.get(job_id)
                if cancel is None:
                    raise JobConflictError("job is no longer active")
                if job["kind"] not in {"sparse_backfill", "reembed"}:
                    raise JobConflictError(f"{job['kind']} cannot be interrupted")
                if not cancel.is_set():
                    job = db.execute("""
                        UPDATE jobs SET message = 'Cancellation requested' WHERE id = ? RETURNING *
                    """, (job_id,)).fetchone()
            if not cancel.is_set():
                cancel.set()
                _audit("job.cancel", job, actor=actor)
            return dict(job)

    def _run(self, job: sqlite3.Row, options: dict[str, Any], cancel: threading.Event) -> None:
        job_id = job["id"]
        collection = job["collection"]
        kind = job["kind"]
        message = None
        error = None
        status = "succeeded"

        def checkpoint() -> None:
            if cancel.is_set():
                raise _Cancelled

        try:
            checkpoint()
            with self._db() as db:
                db.execute(
                    "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?",
                    (_now(), job_id),
                )
            if kind == "text_index":
                cli.ensure_text_indexes(collection, self.qdrant, cli._lexical_gate_fields())
            elif kind == "payload_index":
                message = cli.ensure_payload_index(
                    collection, self.qdrant, options["field"], options["schema"],
                )
            elif kind == "sparse_backfill":
                store = cli.prepare_sparse_backfill(collection, self.qdrant)
                checkpoint()
                updated = store.backfill_sparse_text(on_batch=lambda _: checkpoint())
                message = f"Updated {updated} points"
            elif kind == "reembed":
                processed = self._reembed(job_id, collection, options, cancel)
                message = f"Processed {processed} points"
            else:
                client = QdrantClient(url=self.qdrant)
                try:
                    snapshot = client.create_snapshot(collection_name=collection, wait=True)
                    if snapshot is None:
                        raise RuntimeError("Qdrant returned no snapshot")
                    message = snapshot.name
                finally:
                    client.close()
        except _Cancelled:
            status = "cancelled"
        except Exception as e:  # noqa: BLE001 — persist worker failures for the operator
            status = "failed"
            error = str(e) or type(e).__name__
        with self._lock:
            if status == "succeeded" and cancel.is_set():
                status = "cancelled"
            if status == "cancelled":
                message = "Cancelled"
            try:
                self._finish(
                    job_id, status, message, error,
                    reembed_details={"source": self.collection, "provider": options["provider"]}
                    if kind == "reembed" else None,
                )
            except sqlite3.Error:
                log.exception("could not persist completion of job %s", job_id)
            finally:
                del self._active[job_id]

    def _reembed(
        self, job_id: str, collection: str, options: dict[str, Any], cancel: threading.Event,
    ) -> int:
        def progress(done: int, total: int) -> None:
            with self._db() as db:
                db.execute(
                    "UPDATE jobs SET progress = ? WHERE id = ?",
                    (min(done / total, 1.0) if total else 0.0, job_id),
                )

        name = options["provider"]
        provider = get_provider(name, **provider_kwargs(
            name, model=options.get("model"), ollama_host=options.get("host"),
            timeout=self.embedding_timeout,
        ))
        with ExitStack() as stack:
            source = VectorStore(self.collection, dimension=1, host=self.qdrant)
            stack.callback(source.client.close)
            target = VectorStore(collection, dimension=1, host=self.qdrant)
            stack.callback(target.client.close)
            return reembed.run(
                source, target, provider, text_key=self.text_key, batch_size=64,
                progress=progress, cancel=cancel,
            )

    def _finish(
        self, job_id: str, status: str, message: str | None, error: str | None,
        *, reembed_details: dict[str, Any] | None = None,
    ) -> None:
        with self._db() as db:
            job = db.execute("""
                UPDATE jobs SET status = ?, progress = COALESCE(?, progress),
                    message = ?, finished_at = ?, error = ?
                WHERE id = ? RETURNING *
            """, (status, 1.0 if status == "succeeded" else None, message, _now(), error, job_id)
            ).fetchone()
        _audit("job.finish", job)
        if reembed_details is not None:
            _audit("collection.reembed", job, **reembed_details)
