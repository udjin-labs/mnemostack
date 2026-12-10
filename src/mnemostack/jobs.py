"""Persistent maintenance jobs for a single inspector process."""

from __future__ import annotations

import atexit
import errno
import logging
import os
import sqlite3
import sys
import threading
import time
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


class JobLockError(RuntimeError):
    """Another inspector holds the jobs file lock."""


class _Cancelled(Exception):
    """Raised at a cooperative checkpoint."""


def default_jobs_path() -> Path:
    if path := os.environ.get("MNEMOSTACK_JOBS_FILE"):
        return Path(path).expanduser()
    name = "jobs.sqlite"
    if audit := os.environ.get("MNEMOSTACK_AUDIT_FILE"):
        return Path(audit).expanduser().with_name(name)
    return Path.home() / ".local" / "state" / "mnemostack" / name


def _lock_file(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def has_reembed_job(collection: str, path: Path | None = None) -> bool:
    database = (path if path is not None else default_jobs_path()).resolve()
    if not database.is_file():
        return False
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='jobs'").fetchone():
            return db.execute(
                "SELECT 1 FROM jobs WHERE kind='reembed' AND collection=? LIMIT 1", (collection,),
            ).fetchone() is not None
    return False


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
        ollama_host: str | None = None, snapshot_timeout: int = 600,
    ):
        self.path = Path(path)
        self.collection = collection
        self.qdrant = qdrant
        self.text_key = text_key
        self.embedding_timeout = embedding_timeout
        self.ollama_host = ollama_host
        self.snapshot_timeout = snapshot_timeout
        self._lock = threading.Lock()
        self._active: dict[str, threading.Event] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        database = self.path.resolve()
        lock_path = database.with_name(database.name + ".lock")
        lock_file = lock_path.open("a+b")
        try:
            try:
                _lock_file(lock_file.fileno())
            except OSError as e:
                if e.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise JobLockError(f"jobs are run by another inspector using {self.path}") from e
                raise
            self._initialize()
        except BaseException:
            lock_file.close()
            raise
        # Keep the descriptor alive even if the inspector app is discarded.
        atexit.register(lock_file.close)

    def _initialize(self) -> None:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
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
                    actor TEXT NOT NULL,
                    host TEXT,
                    pid INTEGER
                )
            """)
            interrupted = db.execute("""
                UPDATE jobs SET status = 'failed', finished_at = ?, error = ?
                WHERE status IN ('queued', 'running') RETURNING *
            """, (_now(), "interrupted by restart")).fetchall()
            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS jobs_active_collection ON jobs(collection)
                WHERE status IN ('queued', 'running')
            """)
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

        with closing(QdrantClient(url=self.qdrant)) as client:
            aliases = reembed.aliases(client)
        if kind == "reembed":
            if collection in aliases:
                raise ValueError("target must be a physical collection name")
            source = aliases.get(self.collection, self.collection)
            if collection == source:
                raise ValueError("source and target must be different collections")
            options = {**options, "source": source}
        else:
            collection = aliases.get(collection, collection)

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
                cli.ensure_text_indexes(collection, self.qdrant, [self.text_key])
            elif kind == "payload_index":
                message = cli.ensure_payload_index(
                    collection, self.qdrant, options["field"], options["schema"],
                )
            elif kind == "sparse_backfill":
                store = cli.prepare_sparse_backfill(collection, self.qdrant, text_key=self.text_key)
                checkpoint()
                updated = store.backfill_sparse_text(on_batch=lambda _: checkpoint())
                message = f"Updated {updated} points"
            elif kind == "reembed":
                result = self._reembed(job_id, collection, options, cancel)
                message = (
                    f"Processed {result.processed} points, skipped {result.skipped} "
                    "without usable text (missing, blank, or non-string). "
                    f"Reconciled: deleted {result.deleted}, re-embedded {result.reembedded}, "
                    f"updated payloads for {result.payload_updated}"
                )
            else:
                client = QdrantClient(url=self.qdrant, timeout=self.snapshot_timeout)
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
        retry_delay = 0.1
        while True:
            with self._lock:
                if status == "succeeded" and cancel.is_set():
                    status = "cancelled"
                final_message = message
                if status == "cancelled":
                    final_message = f"Cancelled. {message}" if message else "Cancelled"
                try:
                    self._finish(
                        job_id, status, final_message, error,
                        reembed_details={"source": options["source"], "provider": options["provider"]}
                        if kind == "reembed" else None,
                    )
                except (OSError, sqlite3.Error) as exc:
                    log.warning("could not persist completion of job %s; retrying: %s", job_id, exc)
                else:
                    del self._active[job_id]
                    break
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 30)

    def _reembed(
        self, job_id: str, collection: str, options: dict[str, Any], cancel: threading.Event,
    ) -> reembed.ReembedResult:
        def progress(done: int, total: int) -> None:
            with self._db() as db:
                db.execute(
                    "UPDATE jobs SET progress = ? WHERE id = ?",
                    (min(done / total, 1.0) if total else 0.0, job_id),
                )

        name = options["provider"]
        provider = get_provider(name, **provider_kwargs(
            name, model=options.get("model"), ollama_host=options.get("host") or self.ollama_host,
            timeout=self.embedding_timeout,
        ))
        with ExitStack() as stack:
            source = VectorStore(options["source"], dimension=1, host=self.qdrant)
            stack.callback(source.client.close)
            target = VectorStore(collection, dimension=1, host=self.qdrant)
            stack.callback(target.client.close)
            return reembed.run(
                source, target, provider, text_key=self.text_key, batch_size=64,
                progress=progress, cancel=cancel, jobs_path=self.path,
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
