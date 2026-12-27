"""Best-effort, hourly operational counters shared by HTTP and MCP servers."""

from __future__ import annotations

import logging
import math
import os
import sqlite3
import time
from bisect import bisect_left
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Any

log = logging.getLogger(__name__)
LATENCY_EDGES_MS = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400)
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS hourly (
        hour TEXT, tenant TEXT, searches INTEGER, degraded INTEGER, embedded_chars INTEGER,
        PRIMARY KEY (hour, tenant)
    ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS latency (
        hour TEXT, tenant TEXT, bucket INTEGER, count INTEGER,
        PRIMARY KEY (hour, tenant, bucket)
    ) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS degraded_tags (
        hour TEXT, tenant TEXT, tag TEXT, count INTEGER,
        PRIMARY KEY (hour, tenant, tag)
    ) WITHOUT ROWID""",
)
_LOCK = Lock()
_last_prune: dict[Path, str] = {}
_warned = False


def stats_file_from_env() -> str | None:
    return (os.environ.get("MNEMOSTACK_STATS_FILE") or "").strip() or None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hour(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H")


def _warn(exc: sqlite3.Error | OSError) -> None:
    global _warned
    with _LOCK:
        if _warned:
            return
        _warned = True
    log.warning("Hourly stats unavailable: %s", exc)


def _make_stats_directory(path: Path) -> None:
    try:
        path.mkdir(mode=0o750, exist_ok=True)
    except FileNotFoundError:
        _make_stats_directory(path.parent)
        path.mkdir(mode=0o750, exist_ok=True)


def _enable_wal(db: sqlite3.Connection) -> None:
    # On a new file, concurrent attempts to switch journal modes can return
    # SQLITE_BUSY immediately, even with a busy handler installed.
    deadline = time.monotonic() + 2
    while True:
        try:
            if db.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
                return
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal":
                return
            raise sqlite3.OperationalError("could not enable WAL for hourly stats")
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", None)
            if code is None or code != sqlite3.SQLITE_BUSY:
                # Python 3.10 does not expose SQLite's error code.
                if str(exc) != "database is locked":
                    raise
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def _percentile(histogram: list[tuple[int, int]], fraction: float) -> int | None:
    rank = math.ceil(sum(count for _, count in histogram) * fraction)
    for bucket, count in histogram:
        rank -= count
        if rank <= 0:
            # The overflow bucket is reported at the highest finite edge.
            return LATENCY_EDGES_MS[min(bucket, len(LATENCY_EDGES_MS) - 1)]
    return None


class HourlyStats:
    """A lazy SQLite rollup. With no path, writes and reads are no-ops."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser().absolute() if path else None

    def record_recall(
        self, tenant: str | None, latency_ms: float, degraded_tags: Iterable[str]
    ) -> None:
        if self.path is not None:
            self._record(tenant, 0, bisect_left(LATENCY_EDGES_MS, latency_ms), set(degraded_tags))

    def record_embedding(self, tenant: str | None, chars: int) -> None:
        if self.path is not None:
            self._record(tenant, chars, None, set())

    def _record(
        self, tenant: str | None, chars: int, bucket: int | None, tags: set[str]
    ) -> None:
        path = self.path
        assert path is not None
        now = _now()
        hour = _hour(now)
        scope = tenant or ""
        try:
            _make_stats_directory(path.parent)
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)
            except FileExistsError:
                pass
            else:
                # SQLite bases WAL and shared-memory file permissions on the database.
                os.close(fd)
            with closing(sqlite3.connect(path, timeout=2)) as db:
                _enable_wal(db)
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    for statement in _SCHEMA:
                        db.execute(statement)
                    db.execute(
                        """INSERT INTO hourly VALUES (?, ?, ?, ?, ?)
                           ON CONFLICT(hour, tenant) DO UPDATE SET
                               searches = searches + excluded.searches,
                               degraded = degraded + excluded.degraded,
                               embedded_chars = embedded_chars + excluded.embedded_chars""",
                        (hour, scope, int(bucket is not None), int(bool(tags)), chars),
                    )
                    if bucket is not None:
                        db.execute(
                            """INSERT INTO latency VALUES (?, ?, ?, 1)
                               ON CONFLICT(hour, tenant, bucket) DO UPDATE SET count = count + 1""",
                            (hour, scope, bucket),
                        )
                    db.executemany(
                        """INSERT INTO degraded_tags VALUES (?, ?, ?, 1)
                           ON CONFLICT(hour, tenant, tag) DO UPDATE SET count = count + 1""",
                        ((hour, scope, tag) for tag in tags),
                    )
                    with _LOCK:
                        prune = hour > _last_prune.get(path, "")
                        if prune:
                            _last_prune[path] = hour
                    if prune:
                        cutoff = _hour(now - timedelta(days=90))
                        db.execute("DELETE FROM hourly WHERE hour < ?", (cutoff,))
                        db.execute("DELETE FROM latency WHERE hour < ?", (cutoff,))
                        db.execute("DELETE FROM degraded_tags WHERE hour < ?", (cutoff,))
        except (sqlite3.Error, OSError) as exc:
            _warn(exc)

    def read_series(self, tenant: str | None, hours: int) -> list[dict[str, Any]]:
        return self.read_summary(tenant, hours)["series"]

    def read_summary(self, tenant: str | None, hours: int) -> dict[str, Any]:
        """Read the requested UTC hours, including the current partial hour."""
        summary: dict[str, Any] = {
            "history": False,
            "series": [],
            "totals": {"searches": 0, "degraded": 0},
            "p50_latency_ms_estimate": None,
            "p95_latency_ms_estimate": None,
            "degraded_tags": [],
            "embedded_chars": 0,
        }
        path = self.path
        if path is None:
            return summary
        try:
            try:
                path.stat()
            except FileNotFoundError:
                return summary
            now = _now()
            start = now - timedelta(hours=hours - 1)
            scope = "hour BETWEEN ? AND ?"
            params: tuple[str, ...] = (_hour(start), _hour(now))
            if tenant is not None:
                scope += " AND tenant = ?"
                params += (tenant,)
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
                with db:
                    db.execute("BEGIN")
                    rows = db.execute(
                        f"""SELECT hour, SUM(searches), SUM(degraded), SUM(embedded_chars)
                            FROM hourly WHERE {scope} GROUP BY hour""",
                        params,
                    ).fetchall()
                    histogram = db.execute(
                        f"""SELECT bucket, SUM(count) FROM latency WHERE {scope}
                            GROUP BY bucket ORDER BY bucket""",
                        params,
                    ).fetchall()
                    tags = db.execute(
                        f"""SELECT tag, SUM(count) AS total FROM degraded_tags WHERE {scope}
                            GROUP BY tag ORDER BY total DESC, tag LIMIT 10""",
                        params,
                    ).fetchall()
        except (sqlite3.Error, OSError) as exc:
            _warn(exc)
            summary["history_error"] = str(exc)
            return summary

        by_hour = {hour: (searches, degraded) for hour, searches, degraded, _ in rows}
        for offset in range(hours):
            hour = _hour(start + timedelta(hours=offset))
            searches, degraded = by_hour.get(hour, (0, 0))
            summary["series"].append({"hour": hour, "searches": searches, "degraded": degraded})
        summary.update(
            history=True,
            totals={
                "searches": sum(row[1] for row in rows),
                "degraded": sum(row[2] for row in rows),
            },
            p50_latency_ms_estimate=_percentile(histogram, 0.50),
            p95_latency_ms_estimate=_percentile(histogram, 0.95),
            degraded_tags=[{"tag": tag, "count": count} for tag, count in tags],
            embedded_chars=sum(row[3] for row in rows),
        )
        return summary
