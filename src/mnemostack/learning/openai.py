"""Explicit OpenAI Responses callback; one bounded request, no stored responses."""

from __future__ import annotations

import errno
import http.client
import ipaddress
import json
import os
import queue
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from . import _learning_budget
from ._analysis import _bytes, _integer, _require
from ._bounded_http import _HTTPStatus, _read_response, _remaining

_HOST = "api.openai.com"
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_KEY = re.compile(r"[!-~]{1,512}")
_RESOLVING = threading.BoundedSemaphore()
_Address = tuple[int, tuple[Any, ...]]
_TRANSIENT_CONNECT = {errno.EAGAIN, errno.EINTR, errno.ETIMEDOUT, errno.ECONNREFUSED,
                      errno.ECONNRESET, errno.ECONNABORTED, errno.ENETUNREACH, errno.EHOSTUNREACH}
_USAGE_LIMIT = 1_000_000
# Interactive application: one stage deadline, at most one extra attempt.
_INTERACTIVE_SECONDS = 15.0
_RETRY_STATUS = frozenset({502, 503, 504})
_RETRY_REASONS = frozenset({"connect_transient", "http_retryable"})


# Content-free transport timings: per phase, started attempts, failed attempts and cumulative monotonic ms.
_PHASES = ("dns", "connect", "tls", "write", "read")
_PHASE_KEYS = tuple(f"{phase}_{kind}" for phase in _PHASES for kind in ("attempts", "failures", "ms"))


@contextmanager
def _phase(timing: dict[str, int] | None, name: str) -> Iterator[None]:
    """Count one started phase and its elapsed whole ms; a raised exception also counts as a failure."""
    if timing is None:
        yield
        return
    started = time.monotonic()
    timing[f"{name}_attempts"] = timing.get(f"{name}_attempts", 0) + 1
    try:
        yield
    except BaseException:
        timing[f"{name}_failures"] = timing.get(f"{name}_failures", 0) + 1
        raise
    finally:
        timing[f"{name}_ms"] = timing.get(f"{name}_ms", 0) + max(0, int((time.monotonic() - started) * 1000))


def _empty_diagnostics() -> dict[str, int]:
    return dict(cached_input_tokens=0, missing_usage_calls=0, http_write_attempts=0,
                http_writes_missing_usage=0, http_writes_with_cached_input_count=0)


def _valid_format(text_format: Any) -> bool:
    """A caller-supplied strict Responses ``json_schema`` text format (bounded, JSON-serialisable)."""
    if not (isinstance(text_format, dict) and set(text_format) == {"type", "name", "strict", "schema"}
            and text_format["type"] == "json_schema" and text_format["strict"] is True
            and isinstance(text_format["name"], str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", text_format["name"])
            and isinstance(text_format["schema"], dict)):
        return False
    try:
        return len(json.dumps(text_format, ensure_ascii=False)) <= 16 * 1024
    except (TypeError, ValueError, RecursionError):
        return False


class _RetryableConnect(OSError):
    """A transient DNS or TCP-connect failure before any HTTP request."""


def _failure_reason(error: BaseException) -> str:
    """A fixed, content-free code for one failed attempt."""
    if isinstance(error, _HTTPStatus):
        status = error.status
        if status in _RETRY_STATUS:
            return "http_retryable"
        if status in (401, 403):
            return "http_auth"
        if status == 429:
            return "http_rate_limited"
        if 400 <= status < 500:
            return "http_client"
        return "http_server" if status >= 500 else "http_status"
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, ssl.SSLError):
        return "tls"
    if isinstance(error, OSError):
        return "transport"
    if isinstance(error, http.client.HTTPException):
        return "http_protocol"
    return "malformed"


def _resolve(deadline: float) -> _Address:
    # The OS resolver can block beyond socket timeouts. Keep the caller
    # bounded and permit at most one outstanding lookup per process.
    _remaining(deadline)
    result: queue.Queue[tuple[_Address | None, bool]] = queue.Queue(maxsize=1)
    if not _RESOLVING.acquire(timeout=_remaining(deadline)):
        raise TimeoutError

    def lookup() -> None:
        address = None
        transient = False
        try:
            _remaining(deadline)
            records = socket.getaddrinfo(_HOST, 443, type=socket.SOCK_STREAM)
            if records:
                family, _, _, _, target = records[0]
                if family in (socket.AF_INET, socket.AF_INET6) and ipaddress.ip_address(target[0]).is_global:
                    address = (family, target)
        except socket.gaierror as error:
            transient = error.errno == socket.EAI_AGAIN
        except (OSError, ValueError):
            pass
        finally:
            _RESOLVING.release()
            result.put_nowait((address, transient))

    try:
        threading.Thread(target=lookup, daemon=True).start()
    except RuntimeError:
        _RESOLVING.release()
        raise OSError from None
    try:
        answer, transient = result.get(timeout=_remaining(deadline))
    except queue.Empty:
        raise TimeoutError from None
    if answer is None:
        if transient:
            raise _RetryableConnect
        raise OSError
    return answer


def _context() -> ssl.SSLContext:
    # PROTOCOL_TLS_CLIENT requires certificate and hostname verification.
    # Use the system bundle/paths, not SSL_CERT_FILE, SSL_CERT_DIR or SSLKEYLOGFILE.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    paths = ssl.get_default_verify_paths()
    cafile = paths.openssl_cafile if os.path.isfile(paths.openssl_cafile) else None
    capath = paths.openssl_capath if os.path.isdir(paths.openssl_capath) else None
    if cafile is None and capath is None:
        raise OSError
    context.load_verify_locations(cafile=cafile, capath=capath)
    return context


@dataclass
class _ReportedUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    attempted_write: bool = False
    timing: dict[str, int] = field(default_factory=dict)  # see _phase; never content

    def receive(self, reply: dict[str, Any]) -> None:
        usage = reply.get("usage")
        if not isinstance(usage, dict):
            return
        incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
        self.input_tokens = incoming if _integer(incoming, 0, _USAGE_LIMIT) else None
        self.output_tokens = outgoing if _integer(outgoing, 0, _USAGE_LIMIT) else None
        details = usage.get("input_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        self.cached_input_tokens = (
            cached if self.input_tokens is not None and _integer(cached, 0, self.input_tokens) else None
        )


# Additional consent boundary for one local worker context. Independent of the existing call budget.
_local_write_guard: ContextVar[Callable[[], None] | None] = ContextVar("local_write_guard", default=None)


def _post(payload: bytes, key: str, deadline: float, *, before_write: Callable[[], None] | None = None,
          observation: _ReportedUsage | None = None) -> dict[str, Any]:
    headers = ("POST /v1/responses HTTP/1.1\r\n"
               f"Host: {_HOST}\r\n"
               f"Authorization: Bearer {key}\r\n"
               "Content-Type: application/json\r\n"
               "Accept: application/json\r\n"
               "Connection: close\r\n"
               f"Content-Length: {len(payload)}\r\n\r\n").encode("ascii")
    context = _context()
    timing = observation.timing if observation is not None else None
    with _phase(timing, "dns"):
        family, address = _resolve(deadline)
    with socket.socket(family, socket.SOCK_STREAM) as connection:
        connection.settimeout(_remaining(deadline))
        with _phase(timing, "connect"):
            try:
                connection.connect(address)
            except OSError as error:
                if (isinstance(error, (TimeoutError, ConnectionRefusedError, ConnectionResetError,
                                       ConnectionAbortedError))
                        or error.errno in _TRANSIENT_CONNECT):
                    raise _RetryableConnect from None
                raise
        request = headers + payload
        with context.wrap_socket(connection, server_hostname=_HOST, do_handshake_on_connect=False) as tls:
            tls.settimeout(_remaining(deadline))
            with _phase(timing, "tls"):
                tls.do_handshake()
            tls.settimeout(_remaining(deadline))
            if before_write is not None:
                _remaining(deadline)
                before_write()
                _remaining(deadline)
            if guard := _local_write_guard.get():
                guard()
                _remaining(deadline)
            if observation is None:
                tls.sendall(request)
                return _read_response(tls, deadline)
            try:
                with _phase(timing, "write"):
                    tls.sendall(request)
            finally:
                observation.attempted_write = True
            with _phase(timing, "read"):
                return _read_response(tls, deadline, on_reply=observation.receive)


def _assistant_text(reply: dict[str, Any]) -> str:
    if reply.get("status") != "completed" or reply.get("error") is not None or reply.get("incomplete_details") is not None:
        return ""
    output = reply.get("output")
    if not isinstance(output, list) or len(output) != 1 or not isinstance(message := output[0], dict):
        return ""
    if (message.get("type") != "message" or message.get("role") != "assistant"
            or message.get("status") != "completed" or message.get("tool_calls", []) != []):
        return ""
    content = message.get("content")
    if not isinstance(content, list) or len(content) != 1 or not isinstance(item := content[0], dict):
        return ""
    text = item.get("text")
    return text if item.get("type") == "output_text" and _bytes(text, 12 * 1024) and text.strip() else ""


class OpenAIResponsesEvaluator:
    """Use OPENAI_API_KEY only at call time and return empty text on failure."""

    def __init__(self, model: str, *, max_output_tokens: int, timeout: float = 30.0,
                 track_usage: bool = False) -> None:
        _require(isinstance(model, str) and len(model) <= 128 and bool(_MODEL.fullmatch(model)), "invalid OpenAI model")
        _require(_integer(max_output_tokens, 1, 1024), "invalid OpenAI output cap")
        _require(type(timeout) in (int, float) and 0 < timeout <= 120, "invalid OpenAI deadline")
        _require(type(track_usage) is bool, "invalid OpenAI usage flag")
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._timeout = timeout
        self._usage = dict(calls=0, successes=0, failures=0, input_tokens=0, output_tokens=0) if track_usage else None
        self._diagnostics = _empty_diagnostics()
        self._phases = dict.fromkeys(_PHASE_KEYS, 0)
        self._local_usage = threading.local()
        self._lock = threading.Lock()

    def usage(self) -> dict[str, int] | None:
        with self._lock:
            return dict(self._usage) if self._usage is not None else None

    def usage_diagnostics(self) -> dict[str, int] | None:
        """Return optional aggregate reporting diagnostics, not billing measurements."""
        with self._lock:
            return dict(self._diagnostics) if self._usage is not None else None

    def _phase_diagnostics(self) -> dict[str, int] | None:
        """Internal: cumulative transport phase counters and ms of tracked calls, retries included; never content."""
        with self._lock:
            return dict(self._phases) if self._usage is not None else None

    def _thread_tokens(self) -> tuple[int, int]:
        totals: tuple[int, int] = getattr(self._local_usage, "tokens", (0, 0))
        return totals

    def _thread_diagnostics(self) -> dict[str, int]:
        totals: dict[str, int] = getattr(self._local_usage, "diagnostics", {})
        return dict(totals)

    def _account(self, observation: _ReportedUsage, *, accepted: bool) -> None:
        assert self._usage is not None
        incoming, outgoing = observation.input_tokens or 0, observation.output_tokens or 0
        missing = observation.input_tokens is None or observation.output_tokens is None
        wrote = observation.attempted_write
        diagnostics = dict(
            cached_input_tokens=observation.cached_input_tokens or 0,
            missing_usage_calls=int(missing),
            http_write_attempts=int(wrote),
            http_writes_missing_usage=int(wrote and missing),
            http_writes_with_cached_input_count=int(wrote and observation.cached_input_tokens is not None),
        )
        with self._lock:
            self._usage["calls"] += 1
            self._usage["successes" if accepted else "failures"] += 1
            self._usage["input_tokens"] += incoming
            self._usage["output_tokens"] += outgoing
            for key, count in diagnostics.items():
                self._diagnostics[key] += count
            for key in _PHASE_KEYS:
                self._phases[key] += observation.timing.get(key, 0)
        previous_in, previous_out = self._thread_tokens()
        self._local_usage.tokens = (previous_in + incoming, previous_out + outgoing)
        before = self._thread_diagnostics()
        self._local_usage.diagnostics = {key: before.get(key, 0) + count for key, count in diagnostics.items()}

    def __call__(self, prompt: str) -> str:
        return self._evaluate(prompt, time.monotonic() + self._timeout, report_connect=False)

    def _worker_call(self, prompt: str, *, deadline: float, before_write: Callable[[], None] | None = None) -> str:
        return self._evaluate(prompt, min(deadline, time.monotonic() + self._timeout), report_connect=True,
                              before_write=before_write)

    def interactive(self, prompt: str, *, seconds: float = _INTERACTIVE_SECONDS,
                    text_format: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        """Opt-in for interactive application; never raises.

        The whole stage shares one deadline, min(timeout, seconds). One extra attempt follows only a
        transient DNS/TCP-connect failure before any write, or a complete HTTP 502/503/504 status line.
        ``text_format`` optionally requests one strict ``json_schema`` structured output; an invalid one is
        refused as ``invalid_input`` without a request.
        Returns the text ("" on failure) and dict(attempts=<started attempts>, reason=<fixed code>).
        """
        deadline = time.monotonic() + min(self._timeout, seconds)
        attempts, reason, output = 0, "internal", ""
        try:
            while True:
                attempts += 1
                outcome: list[str] = []
                output = self._evaluate(prompt, deadline, report_connect=False, outcome=outcome,
                                        text_format=text_format, background=False)
                reason = outcome[-1] if outcome else "internal"
                if output or attempts >= 2 or reason not in _RETRY_REASONS or time.monotonic() >= deadline:
                    break
        except Exception:  # noqa: BLE001 - interactive use is fail-open
            output, reason = "", "internal"
        return output, dict(attempts=attempts, reason=reason)

    def accepted(self, prompt: str) -> tuple[str, dict[str, Any]]:
        """Background learning of a user instruction; one deadline, the evaluator timeout, for the whole call.

        Same request and daily budget as ``__call__``. One extra attempt follows only a transient DNS/TCP-connect
        failure before any write, or a complete HTTP 502/503/504 status line, and only before the deadline.
        Returns the text ("" on failure) and dict(attempts=<started attempts>, reason=<fixed code>).
        """
        deadline = time.monotonic() + self._timeout
        attempts, reason, output = 0, "internal", ""
        while True:
            attempts += 1
            outcome: list[str] = []
            output = self._evaluate(prompt, deadline, report_connect=False, outcome=outcome)
            reason = outcome[-1] if outcome else "internal"
            if output or attempts >= 2 or reason not in _RETRY_REASONS or time.monotonic() >= deadline:
                return output, dict(attempts=attempts, reason=reason)

    def _evaluate(self, prompt: str, deadline: float, *, report_connect: bool,
                  before_write: Callable[[], None] | None = None, outcome: list[str] | None = None,
                  text_format: dict[str, Any] | None = None, background: bool = True) -> str:
        output = ""
        observation = _ReportedUsage() if self._usage is not None else None
        retryable = False
        reason = "invalid_input"
        key = os.environ.get("OPENAI_API_KEY")
        try:
            if (key and len(key) <= 512 and _KEY.fullmatch(key) and _bytes(prompt, 32 * 1024) and prompt.strip()
                    and (text_format is None or _valid_format(text_format))):
                request: dict[str, Any] = {
                    "model": self._model, "input": prompt, "max_output_tokens": self._max_output_tokens,
                    "store": False, "tools": [], "reasoning": {"effort": "none"},
                }
                if text_format is not None:
                    request["text"] = {"format": text_format}
                payload = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                # Opt-in shared daily cap; interactive application is never charged or refused.
                budget = _learning_budget.reserve() if background and len(payload) <= 64 * 1024 else None
                if budget is not None and not budget.granted:
                    reason = budget.reason
                elif len(payload) <= 64 * 1024:
                    if before_write is None and observation is None:
                        reply = _post(payload, key, deadline)
                    else:
                        reply = _post(payload, key, deadline, before_write=before_write, observation=observation)
                    if observation is not None:
                        # _post also reports a decoded reply if its final deadline check rejects it.
                        observation.receive(reply)
                    text = _assistant_text(reply)
                    _remaining(deadline)
                    output = text
                    reason = "ok" if output else "unusable_reply"
                else:
                    reason = "too_large"
            elif not (key and len(key) <= 512 and _KEY.fullmatch(key)):
                reason = "no_key"
        except _RetryableConnect:
            retryable = True
            reason = "connect_transient"
        except (OSError, http.client.HTTPException, ValueError, RecursionError) as error:
            reason = _failure_reason(error)
        finally:
            if observation is not None:
                self._account(observation, accepted=bool(output))
            if outcome is not None:
                outcome.append(reason)
        if retryable and report_connect:
            raise _RetryableConnect
        return output
