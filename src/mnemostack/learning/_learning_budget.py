"""Opt-in daily cap on background Learning API calls, shared by local clients of one owner.

Adapted from ReflexioAI/reflexio at edeba1e87b15c7b16f914d69749156bf714b4cb1,
reflexio/server/services/local_offline_tuner/gates.py (Apache-2.0).
Modified for Mnemostack: stdlib locks in place of ``filelock``, one owner-wide
counter in place of per-tuner caps, caller-set limit in place of fixed values,
denial counts in the ledger, and no idle, rate-limit pause or Codex allowance
gate. See integrations/learning-development/BUDGET.md.

Inactive unless both MNEMOSTACK_LEARNING_BUDGET_PATH (absolute path of a
private ledger file) and MNEMOSTACK_LEARNING_DAILY_CALLS (1..100000) are set.
A call is charged when it is reserved, before any network request, whatever it
returns. The ledger holds only the UTC day and counts. An unreadable or unsafe
ledger refuses background calls (fail closed) and never blocks user work.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:  # POSIX
    msvcrt = None  # type: ignore[assignment]

PATH_ENV = "MNEMOSTACK_LEARNING_BUDGET_PATH"
LIMIT_ENV = "MNEMOSTACK_LEARNING_DAILY_CALLS"
_SCHEMA = "mnemostack-learning-budget/1"
_MAX_LIMIT = 100_000
_LOCK_SECONDS = 10.0
_SPENT = -1  # Unreadable ledger: today counts as spent.
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

# Fixed, content-free denial reasons.
DENIALS = {
    "daily_cap_reached": "Today's shared background Learning call budget is spent; retry after the UTC rollover.",
    "budget_unavailable": "The budget ledger is unreadable, unsafe or locked; background calls wait.",
    "budget_misconfigured": "The budget environment is set but invalid; background calls wait.",
}


@dataclass(frozen=True)
class Reservation:
    granted: bool
    reason: str  # "ok" or a DENIALS key
    retry_after: str  # ISO UTC time of the next rollover for daily_cap_reached, else ""


def _utc_day(now: float) -> str:
    return datetime.fromtimestamp(now, tz=timezone.utc).date().isoformat()


def _next_rollover(now: float) -> str:
    day = datetime.fromtimestamp(now, tz=timezone.utc).date() + timedelta(days=1)
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc).isoformat()


def _config() -> tuple[Path, int] | str | None:
    """(path, limit), None when not opted in, or "budget_misconfigured"."""
    raw_path, raw_limit = os.environ.get(PATH_ENV, ""), os.environ.get(LIMIT_ENV, "")
    if not raw_path and not raw_limit:
        return None
    path = Path(raw_path)
    if not (raw_path and path.is_absolute() and raw_limit.isascii() and raw_limit.isdigit()
            and 1 <= int(raw_limit) <= _MAX_LIMIT and path.parent.is_dir()):
        return "budget_misconfigured"
    return path, int(raw_limit)


def _private(fd: int) -> bool:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        return False
    if os.name != "posix":
        return True  # Windows ACLs are not checked here.
    return info.st_uid == os.geteuid() and not info.st_mode & 0o077


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    fd = os.open(f"{path}.lock", os.O_RDWR | os.O_CREAT | _NOFOLLOW, 0o600)
    try:
        if not _private(fd):
            raise PermissionError
        deadline = time.monotonic() + _LOCK_SECONDS
        while True:
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError from None
                time.sleep(0.01)
        yield  # The lock is released when the descriptor closes.
    finally:
        os.close(fd)


def _parse(raw: bytes) -> dict[str, Any]:
    data = json.loads(raw.decode("utf-8"))
    day, reserved, denied = data["day"], data["reserved"], data["denied"]
    if data["schema"] != _SCHEMA or not isinstance(day, str) or date.fromisoformat(day).isoformat() != day:
        raise ValueError
    for count in (reserved, denied):
        if not isinstance(count, int) or isinstance(count, bool):
            raise ValueError
    if reserved < _SPENT or denied < 0:
        raise ValueError
    return dict(schema=_SCHEMA, day=day, reserved=reserved, denied=denied)


def _read(path: Path, day: str) -> dict[str, Any]:
    fresh: dict[str, Any] = dict(schema=_SCHEMA, day=day, reserved=0, denied=0)
    try:
        fd = os.open(path, os.O_RDONLY | _NOFOLLOW)
    except FileNotFoundError:
        return fresh
    try:
        if not _private(fd):
            raise PermissionError
        raw = os.read(fd, 4096)
    finally:
        os.close(fd)
    try:
        ledger = _parse(raw)
    except (ValueError, KeyError, TypeError, AttributeError):
        return dict(fresh, reserved=_SPENT)  # Fail closed for the rest of this UTC day.
    return ledger if ledger["day"] == day else fresh  # UTC rollover


def _write(path: Path, ledger: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(ledger, handle, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def reserve(*, clock: Callable[[], float] = time.time) -> Reservation | None:
    """Charge one background call before it is sent. None when not opted in; never raises."""
    config = _config()
    if config is None:
        return None
    if isinstance(config, str):
        return Reservation(False, config, "")
    path, limit = config
    try:
        with _locked(path):
            now = clock()
            ledger = _read(path, _utc_day(now))
            if ledger["reserved"] == _SPENT or ledger["reserved"] >= limit:
                ledger["denied"] += 1
                _write(path, ledger)
                return Reservation(False, "daily_cap_reached", _next_rollover(now))
            ledger["reserved"] += 1
            _write(path, ledger)
            return Reservation(True, "ok", "")
    except (OSError, ValueError):
        return Reservation(False, "budget_unavailable", "")


def status(*, clock: Callable[[], float] = time.time) -> dict[str, Any]:
    """Content-free status: limit, reserved, remaining and denials for the current UTC day."""
    config = _config()
    if config is None:
        return dict(active=False)
    if isinstance(config, str):
        return dict(active=True, state=config)
    path, limit = config
    try:
        with _locked(path):
            now = clock()
            ledger = _read(path, _utc_day(now))
    except (OSError, ValueError):
        return dict(active=True, state="budget_unavailable", limit=limit)
    spent = ledger["reserved"] == _SPENT
    reserved = limit if spent else ledger["reserved"]
    return dict(active=True, state="ledger_unreadable" if spent else "ok", day=ledger["day"], limit=limit,
                reserved=reserved, remaining=max(0, limit - reserved), denied=ledger["denied"],
                next_rollover=_next_rollover(now))


if __name__ == "__main__":
    json.dump(status(), sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
