"""Offline checks for the interactive apply stage: transient recovery, no ambiguous retry, one deadline."""

import json
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mnemostack.learning import _universal
from mnemostack.learning._bounded_http import _HTTPStatus
from mnemostack.learning.openai import OpenAIResponsesEvaluator, _RetryableConnect

_MODULE = "mnemostack.learning.openai"
_KEY = "synthetic-key-not-a-credential"


def _response(text="reply"):
    return {"status": "completed", "error": None, "incomplete_details": None,
            "output": [{"type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 3, "output_tokens": 2}}


_BASE_KEYS = {"ts", "engine", "phase", "elapsed_ms", "calls", "successes", "failures", "input_tokens",
              "output_tokens", "attempts", "reason"}


def _assert_counts(case, values):
    """Content-free nested counters: allowlisted names only, each a plain bounded nonnegative integer."""
    case.assertTrue(set(values) <= {*_universal._DIAGNOSTIC_KEYS, *_universal._TIMING_KEYS})
    case.assertTrue(all(type(value) is int and 0 <= value <= _universal._DIAGNOSTIC_MAX for value in values.values()))


def _evaluator(timeout=120.0):
    return OpenAIResponsesEvaluator("gpt-6-luna", max_output_tokens=64, timeout=timeout, track_usage=True)


@patch.dict(os.environ, {"OPENAI_API_KEY": _KEY})
class InteractiveApplyTests(unittest.TestCase):
    def test_transient_failures_recover_with_one_extra_attempt(self):
        for first in (_RetryableConnect(), _HTTPStatus(502), _HTTPStatus(503), _HTTPStatus(504)):
            evaluator = _evaluator()
            with patch(f"{_MODULE}._post", side_effect=[first, _response("ok text")]) as post:
                text, stage = evaluator.interactive("prompt")
            self.assertEqual((text, stage), ("ok text", {"attempts": 2, "reason": "ok"}))
            self.assertEqual(post.call_count, 2)
            self.assertEqual(evaluator.usage()["calls"], 2)

    def test_at_most_one_extra_attempt(self):
        evaluator = _evaluator()
        with patch(f"{_MODULE}._post", side_effect=[_RetryableConnect(), _HTTPStatus(503), _response()]) as post:
            self.assertEqual(evaluator.interactive("prompt"), ("", {"attempts": 2, "reason": "http_retryable"}))
        self.assertEqual(post.call_count, 2)

    def test_no_retry_after_ambiguous_or_permanent_failure(self):
        cases = [(TimeoutError(), "timeout"), (ConnectionResetError(), "transport"), (_HTTPStatus(500), "http_server"),
                 (_HTTPStatus(401), "http_auth"), (_HTTPStatus(429), "http_rate_limited"),
                 (_HTTPStatus(400), "http_client"), (ValueError(), "malformed"), ({"status": "failed"}, "unusable_reply")]
        for failure, reason in cases:
            with patch(f"{_MODULE}._post", side_effect=[failure, _response()]) as post:
                self.assertEqual(_evaluator().interactive("prompt"), ("", {"attempts": 1, "reason": reason}))
            self.assertEqual(post.call_count, 1, reason)

    def test_one_stage_deadline_bounds_both_attempts(self):
        deadlines = []

        def post(payload, key, deadline, **_):
            deadlines.append(deadline)
            raise _RetryableConnect

        with patch(f"{_MODULE}._post", side_effect=post):
            _evaluator(timeout=120.0).interactive("prompt")
        finished = time.monotonic()
        self.assertEqual(len(set(deadlines)), 1)
        self.assertLessEqual(deadlines[0], finished + 15.0)  # min(120 s timeout, 15 s stage)
        self.assertGreater(deadlines[0], finished + 14.0)

        def slow(payload, key, deadline, **_):
            time.sleep(0.2)
            raise _RetryableConnect

        with patch(f"{_MODULE}._post", side_effect=slow) as post:
            text, stage = _evaluator().interactive("prompt", seconds=0.1)
        self.assertEqual((text, stage, post.call_count), ("", {"attempts": 1, "reason": "connect_transient"}, 1))

    def test_apply_usage_record_is_content_free_and_fails_open(self):
        config = dict(model="gpt-6-luna", max_output_tokens=64, timeout=120.0)
        with TemporaryDirectory() as tmp, patch(f"{_MODULE}._post", side_effect=_HTTPStatus(401)):
            directory = Path(tmp)
            with self.assertRaises(_universal._Refusal) as refused:
                _universal._ask(directory, config, None, "apply", _universal._APPLY,
                                dict(task="SECRET-TASK-TEXT", practices=[]))
            self.assertEqual(refused.exception.reason, "judge_unavailable")
            line = (directory / "usage.jsonl").read_text()
            record = json.loads(line)
        # No transport phase ran (the transport itself is replaced), so no "timings"; the reporting counters say
        # one call without usage and no write.
        self.assertEqual(set(record), _BASE_KEYS | {"diagnostics"})
        self.assertEqual((record["phase"], record["attempts"], record["reason"], record["calls"]),
                         ("apply", 1, "http_auth", 1))
        self.assertEqual(record["diagnostics"], dict(cached_input_tokens=0, missing_usage_calls=1,
                                                     http_write_attempts=0, http_writes_missing_usage=0,
                                                     http_writes_with_cached_input_count=0))
        _assert_counts(self, record["diagnostics"])
        self.assertNotIn("SECRET-TASK-TEXT", line)
        self.assertNotIn(tmp, line)

    def test_apply_usage_record_times_started_phases_only(self):
        config = dict(model="gpt-6-luna", max_output_tokens=64, timeout=120.0)
        with TemporaryDirectory() as tmp, patch(f"{_MODULE}._resolve", side_effect=TimeoutError):
            directory = Path(tmp)
            with self.assertRaises(_universal._Refusal):
                _universal._ask(directory, config, None, "apply", _universal._APPLY,
                                dict(task="SECRET-TASK-TEXT", practices=[]))
            line = (directory / "usage.jsonl").read_text()
            record = json.loads(line)
        self.assertEqual(set(record), _BASE_KEYS | {"diagnostics", "timings"})
        self.assertEqual(set(record["timings"]), set(_universal._TIMING_KEYS))
        _assert_counts(self, record["timings"])
        self.assertEqual((record["timings"]["dns_attempts"], record["timings"]["dns_failures"]), (1, 1))
        self.assertTrue(all(record["timings"][f"{phase}_{kind}"] == 0 for phase in ("connect", "tls", "write", "read")
                            for kind in ("attempts", "failures", "ms")))
        self.assertNotIn("SECRET-TASK-TEXT", line)
        self.assertNotIn(tmp, line)

    def test_usage_record_keeps_only_allowlisted_counts(self):
        noise = dict(cached_input_tokens=-1, missing_usage_calls=True, http_write_attempts="3", endpoint=7,
                     http_writes_missing_usage=10**10, http_writes_with_cached_input_count=2)
        times = dict(dns_attempts=1, dns_failures=0, dns_ms=5, read_ms=1.5, tls_ms=None, connect_attempts=False,
                     status=200, host="x")
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _universal._record_usage(directory, "apply", 0.0, dict(calls=1), dict(attempts=1, reason="ok"),
                                     noise, times)
            _universal._record_usage(directory, "apply", 0.0, dict(calls=1), dict(attempts=1, reason="ok"),
                                     dict(endpoint=1), dict(dns_ms=3))
            first, second = (json.loads(line) for line in (directory / "usage.jsonl").read_text().splitlines())
        self.assertEqual(first["diagnostics"], {"http_writes_with_cached_input_count": 2})
        self.assertEqual(first["timings"], dict(dns_attempts=1, dns_failures=0, dns_ms=5))
        self.assertEqual(set(second), _BASE_KEYS)  # nothing allowlisted, or no phase started: no nested object


if __name__ == "__main__":
    unittest.main()
