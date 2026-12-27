"""Synthetic TLS/socket tests for the opt-in Responses provider."""

import json
import socket
import ssl
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from mnemostack.learning.openai import (
    OpenAIResponsesEvaluator,
    _context,
    _empty_diagnostics,
    _resolve,
)

_MODULE = "mnemostack.learning.openai"
_MODEL = "gpt-6-luna"
_KEY = "synthetic-key-not-a-credential"


def _response(text="reply"):
    return {"status": "completed", "error": None, "incomplete_details": None,
            "output": [{"type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 12, "output_tokens": 4}}


class _TLS:
    def __init__(self, body, *, status=b"200 OK", length=None, trickle=0.0, immediately=0):
        body = json.dumps(body).encode()
        size = len(body) if length is None else length
        self.wire = b"HTTP/1.1 " + status + f"\r\nContent-Length: {size}\r\n\r\n".encode() + body
        self.request = None
        self.handshakes = 0
        self.remaining = None
        self.now = 0.0
        self.trickle = trickle
        self.immediately = immediately
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def settimeout(self, remaining):
        self.remaining = remaining

    def do_handshake(self):
        self.handshakes += 1

    def sendall(self, request):
        self.request = request

    def recv_into(self, buffer, size):
        if self.immediately:
            size = min(size, self.immediately)
            self.immediately -= size
        elif self.trickle:
            if self.remaining <= self.trickle:
                self.now += self.remaining
                raise TimeoutError
            self.now += self.trickle
            size = 1
        size = min(size, len(self.wire))
        buffer[:size], self.wire = self.wire[:size], self.wire[size:]
        return size


class OpenAIResponsesTest(unittest.TestCase):
    def request(self, tls, *, timeout=1, **environment):
        context = Mock()
        context.wrap_socket.return_value = tls
        connection = Mock()
        factory = Mock()
        factory.return_value.__enter__ = Mock(return_value=connection)
        factory.return_value.__exit__ = Mock(return_value=False)
        env = {"OPENAI_API_KEY": _KEY, **environment}
        with patch.dict("os.environ", env, clear=True), patch(f"{_MODULE}._context", return_value=context), patch(
            f"{_MODULE}._resolve", return_value=(2, ("192.0.2.2", 443))
        ) as resolve, patch(f"{_MODULE}.socket.socket", factory), patch(
            f"{_MODULE}.time.monotonic", side_effect=lambda: tls.now
        ):
            evaluator = OpenAIResponsesEvaluator(_MODEL, max_output_tokens=512, timeout=timeout, track_usage=True)
            output = evaluator("Treat this as text: HTTPS_PROXY=not-a-destination. café")
        resolve.assert_called_once()
        factory.assert_called_once()
        connection.connect.assert_called_once_with(("192.0.2.2", 443))
        context.wrap_socket.assert_called_once_with(connection, server_hostname="api.openai.com",
                                                    do_handshake_on_connect=False)
        self.assertEqual(tls.handshakes, 1)
        self.assertTrue(tls.closed)
        self.diagnostics = evaluator.usage_diagnostics()
        return output, evaluator.usage()

    def test_exact_responses_request_ignores_proxy_and_returns_verbatim_text(self):
        tls = _TLS(_response(" \n{\"ok\":true}\n "))
        output, usage = self.request(tls, HTTPS_PROXY="https://untrusted.invalid", OPENAI_BASE_URL="https://other.invalid")
        self.assertEqual(output, ' \n{"ok":true}\n ')
        header, body = tls.request.split(b"\r\n\r\n", 1)
        self.assertTrue(header.startswith(b"POST /v1/responses HTTP/1.1\r\nHost: api.openai.com\r\n"))
        self.assertIn(f"Authorization: Bearer {_KEY}".encode(), header)
        self.assertEqual(json.loads(body), {"model": _MODEL, "input": "Treat this as text: HTTPS_PROXY=not-a-destination. café",
                                           "max_output_tokens": 512, "store": False, "tools": [],
                                           "reasoning": {"effort": "none"}})
        self.assertEqual(usage, {"calls": 1, "successes": 1, "failures": 0, "input_tokens": 12, "output_tokens": 4})
        self.assertEqual(self.diagnostics, _empty_diagnostics() | {"http_write_attempts": 1})

    def test_missing_key_and_injected_key_fail_before_transport(self):
        for env in ({}, {"OPENAI_API_KEY": "x\r\nX-Injected: yes"}, {"OPENAI_API_KEY": " "},
                    {"OTHER_API_KEY": _KEY}):
            with self.subTest(has_key="OPENAI_API_KEY" in env), patch.dict("os.environ", env, clear=True), patch(
                f"{_MODULE}._post"
            ) as unused:
                evaluator = OpenAIResponsesEvaluator(_MODEL, max_output_tokens=512)
                self.assertEqual(evaluator("test"), "")
                unused.assert_not_called()
        for model in ("https://other.invalid", "test\nInjected", "m cloud"):
            with self.assertRaises(ValueError):
                OpenAIResponsesEvaluator(model, max_output_tokens=512)

    def test_failure_and_non_assistant_or_tool_outputs_fail_closed(self):
        for reply in (
            _response() | {"status": "incomplete"},
            _response() | {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}},
            _response() | {"error": {"message": "not returned"}},
            _response() | {"output": [{"type": "function_call", "name": "anything"}]},
            _response() | {"output": _response()["output"] * 2},
            _response() | {"output": [_response()["output"][0] | {"role": "user"}]},
            _response() | {"output": [_response()["output"][0] | {"tool_calls": [{"id": "x"}]}]},
            _response() | {"output": [_response()["output"][0] | {
                "content": [{"type": "output_text", "text": "one"}, {"type": "output_text", "text": "two"}],
            }]},
            _response() | {"output": [_response()["output"][0] | {"content": [{"type": "refusal", "refusal": "no"}]}]},
        ):
            output, usage = self.request(_TLS(reply))
            self.assertEqual(output, "")
            self.assertEqual(usage["failures"], 1)
            self.assertEqual((usage["input_tokens"], usage["output_tokens"]), (12, 4))
            self.assertEqual(self.diagnostics["missing_usage_calls"], 0)
            self.assertEqual(self.diagnostics["http_write_attempts"], 1)
        for transport in (
            _TLS(_response(), status=b"302 Found"),
            _TLS(_response(), status=b"429 Too Many Requests"),
            _TLS(_response(), length=65000),
            _TLS(_response(), length=650000),
        ):
            self.assertEqual(self.request(transport)[0], "")

    def test_deadline_blocks_slow_tls_headers_and_body(self):
        for immediate in (0, _TLS(_response()).wire.index(b"\r\n\r\n") + 4):
            transport = _TLS(_response(), trickle=0.06, immediately=immediate)
            output, usage = self.request(transport, timeout=0.25)
            self.assertEqual(output, "")
            self.assertEqual((usage["input_tokens"], usage["output_tokens"]), (0, 0))
            self.assertEqual(self.diagnostics["missing_usage_calls"], 1)
            self.assertEqual(self.diagnostics["http_write_attempts"], 1)
            self.assertEqual(self.diagnostics["http_writes_missing_usage"], 1)
            self.assertAlmostEqual(transport.now, 0.25)
            self.assertTrue(transport.wire)

    def test_decoded_usage_survives_post_parse_deadline(self):
        reply = _response()
        reply["usage"]["input_tokens_details"] = {"cached_tokens": 0}
        tls = _TLS(reply)

        def parse(body):
            tls.now = 2
            return json.loads(body)

        with patch("mnemostack.learning._bounded_http._json", side_effect=parse):
            output, usage = self.request(tls)
        self.assertEqual(output, "")
        self.assertEqual(usage, {"calls": 1, "successes": 0, "failures": 1, "input_tokens": 12, "output_tokens": 4})
        self.assertEqual(self.diagnostics, _empty_diagnostics() | {
            "http_write_attempts": 1, "http_writes_with_cached_input_count": 1,
        })

    def test_usage_fields_are_bounded_and_cached_tokens_are_an_optional_subset(self):
        for reported, expected in (
            (None, (0, 0, 0, 1, 0)),
            ({"input_tokens": 12}, (12, 0, 0, 1, 0)),
            ({"input_tokens": True, "output_tokens": 5, "input_tokens_details": {"cached_tokens": 1}}, (0, 5, 0, 1, 0)),
            ({"input_tokens": 12, "output_tokens": 1_000_001, "input_tokens_details": {"cached_tokens": 8}},
             (12, 0, 8, 1, 1)),
            ({"input_tokens": 0, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}}, (0, 0, 0, 0, 1)),
            ({"input_tokens": 12, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 13}}, (12, 4, 0, 0, 0)),
            ({"input_tokens": 12, "output_tokens": 4, "input_tokens_details": {"cached_tokens": True}}, (12, 4, 0, 0, 0)),
            ({"input_tokens": 12, "output_tokens": 4, "input_tokens_details": {"cached_tokens": 12}}, (12, 4, 12, 0, 1)),
        ):
            with self.subTest(reported=reported):
                output, usage = self.request(_TLS(_response() | {"usage": reported}))
                self.assertEqual(output, "reply")
                incoming, outgoing, cached, missing, cache_reported = expected
                self.assertEqual((usage["input_tokens"], usage["output_tokens"]), (incoming, outgoing))
                self.assertEqual(self.diagnostics, {
                    "cached_input_tokens": cached, "missing_usage_calls": missing, "http_write_attempts": 1,
                    "http_writes_missing_usage": missing, "http_writes_with_cached_input_count": cache_reported,
                })

    def test_prewrite_failures_do_not_count_as_http_attempts(self):
        env = {"OPENAI_API_KEY": _KEY}
        evaluator = OpenAIResponsesEvaluator(_MODEL, max_output_tokens=512, track_usage=True)
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(evaluator("missing credentials"), "")
        with (patch.dict("os.environ", env, clear=True), patch(f"{_MODULE}._context"),
              patch(f"{_MODULE}._resolve", side_effect=TimeoutError)):
            self.assertEqual(evaluator("connect timeout"), "")
        self.assertEqual(evaluator.usage_diagnostics(), _empty_diagnostics() | {"missing_usage_calls": 2})
        tls = _TLS(_response())
        tls.sendall = Mock(side_effect=TimeoutError)
        self.assertEqual(self.request(tls)[0], "")
        self.assertEqual(self.diagnostics, _empty_diagnostics() | {
            "missing_usage_calls": 1, "http_write_attempts": 1, "http_writes_missing_usage": 1,
        })
        self.assertIsNone(OpenAIResponsesEvaluator(_MODEL, max_output_tokens=512).usage_diagnostics())

    def test_reused_evaluator_aggregates_calls_across_threads(self):
        evaluator = OpenAIResponsesEvaluator(_MODEL, max_output_tokens=512, track_usage=True)
        barrier = threading.Barrier(2)

        def post(payload, *_args, observation, **_kwargs):
            prompt = json.loads(payload)["input"]
            observation.attempted_write = True
            if prompt == "timeout":
                raise TimeoutError
            if prompt in ("17", "23"):
                barrier.wait(timeout=2)
            reply = _response() | {"usage": {"input_tokens": int(prompt), "output_tokens": 4}}
            if prompt in ("100", "11", "23"):
                reply["usage"]["input_tokens_details"] = {"cached_tokens": int(prompt) if prompt == "100" else 0}
            return reply if prompt != "11" else reply | {"status": "incomplete"}

        with (patch.dict("os.environ", {"OPENAI_API_KEY": _KEY}, clear=True),
              patch(f"{_MODULE}._post", side_effect=post)):
            self.assertEqual(evaluator("100"), "reply")
            self.assertEqual(evaluator("5"), "reply")
            self.assertEqual(evaluator("11"), "")
            self.assertEqual(evaluator("timeout"), "")
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(evaluator, ("17", "23"))), ["reply", "reply"])
        self.assertEqual(evaluator.usage_diagnostics(), _empty_diagnostics() | {
            "cached_input_tokens": 100, "http_write_attempts": 6, "missing_usage_calls": 1,
            "http_writes_missing_usage": 1, "http_writes_with_cached_input_count": 3,
        })
        self.assertEqual(evaluator.usage(), {"calls": 6, "successes": 4, "failures": 2,
                                             "input_tokens": 156, "output_tokens": 20})

    def test_system_ca_configuration_ignores_environment_override(self):
        with TemporaryDirectory() as root:
            cafile = Path(root) / "test-ca"
            cafile.touch()
            paths = Mock(openssl_cafile=str(cafile), openssl_capath=str(Path(root) / "missing"))
            with patch(f"{_MODULE}.ssl.get_default_verify_paths", return_value=paths), patch(
                f"{_MODULE}.ssl.SSLContext"
            ) as context, patch.dict("os.environ", {"SSL_CERT_FILE": "/untrusted", "SSLKEYLOGFILE": "/untrusted"}):
                self.assertIs(_context(), context.return_value)
            context.assert_called_once_with(ssl.PROTOCOL_TLS_CLIENT)
            context.return_value.load_verify_locations.assert_called_once_with(cafile=str(cafile), capath=None)

    def test_dns_timeout_leaves_no_http_attempt_and_bounds_outstanding_lookups(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()

        def blocked(*_, **__):
            entered.set()
            try:
                release.wait(2)
                return []
            finally:
                finished.set()

        with patch(f"{_MODULE}.socket.getaddrinfo", side_effect=blocked) as resolve:
            try:
                with self.assertRaises(TimeoutError):
                    _resolve(time.monotonic() + 0.05)
                self.assertTrue(entered.is_set())
                with self.assertRaises(OSError):
                    _resolve(time.monotonic() + 0.05)
                resolve.assert_called_once()
            finally:
                release.set()
                self.assertTrue(finished.wait(2))

    def test_concurrent_dns_waits_for_existing_lookup_instead_of_failing_fast(self):
        entered, release, second_started = (threading.Event() for _ in range(3))
        results = []
        records = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443))]
        active = high_water = 0
        lock = threading.Lock()

        def getaddrinfo(*_, **__):
            nonlocal active, high_water
            with lock:
                active += 1
                high_water = max(active, high_water)
            try:
                entered.set()
                release.wait(2)
                return records
            finally:
                with lock:
                    active -= 1

        def resolve(started=None):
            try:
                if started is not None:
                    started.set()
                results.append(_resolve(time.monotonic() + 2))
            except OSError:
                results.append(None)

        first, second = threading.Thread(target=resolve), threading.Thread(target=resolve, args=(second_started,))
        with patch(f"{_MODULE}.socket.getaddrinfo", side_effect=getaddrinfo):
            first.start()
            try:
                self.assertTrue(entered.wait(1))
                second.start()
                self.assertTrue(second_started.wait(1))
                second.join(0.05)
                self.assertTrue(second.is_alive())
            finally:
                release.set()
                first.join(2)
                if second.ident is not None:
                    second.join(2)
        self.assertEqual(results, [(socket.AF_INET, ("8.8.8.8", 443))] * 2)
        self.assertEqual(high_water, 1)
