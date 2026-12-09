from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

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
