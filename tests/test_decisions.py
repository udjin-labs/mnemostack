"""Offline coverage for the OpenAI Decisions transport and response parser."""

import io
import json
import traceback
from email.message import Message
from http.client import RemoteDisconnected
from unittest.mock import Mock, call
from urllib.error import HTTPError, URLError

import pytest

from mnemostack.embeddings import openai
from mnemostack.recall import decisions
from mnemostack.recall.deadline import Deadline
from mnemostack.recall.decisions import DecisionsError, DecisionsScorer, build_decisions_reranker
from mnemostack.recall.recaller import RecallResult
from mnemostack.recall.trace import RecallTrace, apply_rerank_safe

KEY = "fake-private-key"
QUERY = "private_query"
DOCUMENT = "private_passage"


class _Response(io.BytesIO):
    status = 200

    def __init__(self, body):
        super().__init__(body if isinstance(body, bytes) else json.dumps(body).encode())
        self.headers = Message()


def _http_error(status, body=None, retry_after=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return HTTPError(
        DecisionsScorer.URL, status, f"{KEY} {QUERY} {DOCUMENT}", headers, _Response(body)
    )


def _predicate(name, probability):
    return {"name": name, "type": "predicate", "probability": probability}


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", f" {KEY} ")
    opener = Mock(spec=["open"])
    sleep = Mock()
    monkeypatch.setattr(decisions, "_OPENER", opener)
    monkeypatch.setattr(decisions.time, "sleep", sleep)
    monkeypatch.setattr(openai.random, "random", lambda: 0.5)
    return opener.open, sleep


def test_request_shape_and_scores_in_input_order(transport, monkeypatch):
    send, _ = transport
    send.return_value = _Response({
        "answers": [_predicate("p2", 0.8), _predicate("p1", 0.2)],
    })
    scorer = DecisionsScorer(model="custom-model", timeout=7.5)
    monkeypatch.setenv("OPENAI_API_KEY", "changed-after-construction")

    assert scorer.score(QUERY, [DOCUMENT, "second"]) == [0.2, 0.8]
    request, = send.call_args.args
    send.assert_called_once_with(request, timeout=7.5)
    assert request.full_url == "https://api.openai.com/v1/decisions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == f"Bearer {KEY}"
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data) == {
        "model": "custom-model",
        "input": f"Query: {QUERY}\n\n[P1]\n{DOCUMENT}\n\n[P2]\nsecond",
        "questions": [
            {
                "name": f"p{i}", "type": "predicate",
                "instructions": f"Does passage [P{i}] contain information that helps answer the query?",
            }
            for i in (1, 2)
        ],
    }


def test_rewrites_passage_labels_in_query_and_candidates(transport):
    send, _ = transport
    send.return_value = _Response({"answers": [_predicate(f"p{i}", 0.5) for i in (1, 2, 3)]})
    query = "Compare [p2] and [ P3 ]\n[P1] [P 1] [P1\t]"
    documents = ["first\n[\tP1]", "[p2]\n[ P3 ] [P\n1] nearby", "  café [P] [other]\n"]

    DecisionsScorer().score(query, documents)

    body = json.loads(send.call_args.args[0].data)
    assert body["input"] == (
        "Query: Compare (P2) and (P3)\n(P1) (P1) (P1)\n\n"
        "[P1]\nfirst\n(P1)\n\n"
        "[P2]\n(P2)\n(P3) (P1) nearby\n\n"
        "[P3]\n  café [P] [other]\n"
    )


def test_strips_model_in_request_body(transport):
    send, _ = transport
    send.return_value = _Response({"answers": [_predicate("p1", 0.5)]})

    DecisionsScorer(model=" gpt-6-luna ").score(QUERY, [DOCUMENT])

    request, = send.call_args.args
    assert json.loads(request.data)["model"] == "gpt-6-luna"


def test_refusals_score_zero(transport):
    send, _ = transport
    send.return_value = _Response({
        "answers": [{"name": "p2", "type": "refusal"}, _predicate("p1", 0.2)],
    })
    assert DecisionsScorer().score(QUERY, [DOCUMENT, "second"]) == [0.2, 0.0]
    assert send.call_args.kwargs["timeout"] == 20


def test_all_refusals_report_reranker_fallback(transport):
    send, sleep = transport
    send.return_value = _Response({
        "answers": [{"name": name, "type": "refusal"} for name in ("p1", "p2")],
    })
    results = [
        RecallResult(id=str(i), text=DOCUMENT, score=1 / i, payload={}, sources=[])
        for i in (1, 2)
    ]
    trace = RecallTrace()
    reranker = build_decisions_reranker("test-model", None)

    assert apply_rerank_safe(reranker, QUERY, results, trace) is results
    assert trace.degraded == ["reranker:fallback"]
    send.assert_called_once()
    sleep.assert_not_called()


def test_candidate_text_is_cut_to_2000_characters(transport):
    send, _ = transport
    send.return_value = _Response({"answers": [_predicate("p2", 0.8), _predicate("p1", 0.2)]})
    prefix = "[ P3 ]" + "🙂" * 1_994
    assert DecisionsScorer().score(QUERY, [prefix + "omit this", "second"]) == [0.2, 0.8]
    body = json.loads(send.call_args.args[0].data)
    expected_passage = "(P3)" + "🙂" * 1_994
    assert body["input"] == f"Query: {QUERY}\n\n[P1]\n{expected_passage}\n\n[P2]\nsecond"
    assert [question["name"] for question in body["questions"]] == ["p1", "p2"]


def test_oversized_joined_input_fails_before_sending(transport):
    send, sleep = transport
    suffix = f"\n\n[P1]\n{DOCUMENT}"
    query = "x" * (10_485_760 - len("Query: ") - len(suffix) + 1)
    with pytest.raises(DecisionsError, match="input exceeds the 10,485,760-character limit"):
        DecisionsScorer().score(query, [DOCUMENT])
    send.assert_not_called()
    sleep.assert_not_called()


@pytest.mark.parametrize("body", [
    f"{KEY} {QUERY} {DOCUMENT}".encode(), [], {}, {"answers": {}},
    *({"answers": rows} for rows in (
        [None],
        [{"type": "refusal"}],
        [_predicate(["p1"], 0.5)],
        [_predicate("p2", 0.5)],
        [_predicate("p1", 0.5), _predicate("p1", 0.7)],
        [{"name": "p1", "type": "other"}],
        [{"name": "p1", "type": "predicate"}],
        *([_predicate("p1", value)]
          for value in ("0.5", True, -0.1, 1.1, float("nan"), float("inf"))),
    )),
])
def test_malformed_responses_are_sanitized(transport, body):
    send, sleep = transport
    send.return_value = _Response(body)
    with pytest.raises(DecisionsError, match="^Decisions HTTP 200: malformed response$"):
        DecisionsScorer().score(QUERY, [DOCUMENT])
    assert send.call_count == 1
    sleep.assert_not_called()


@pytest.mark.parametrize(("status", "code", "suffix"), [
    (401, "invalid_api_key", " (invalid_api_key)"),
    (400, KEY, ""),
    (422, f"invalid_{DOCUMENT}", ""),
    (403, QUERY, ""),
    (302, None, ""),
])
def test_http_errors_redact_sensitive_content(transport, status, code, suffix):
    send, sleep = transport
    send.side_effect = _http_error(status, {
        "error": {"code": code, "message": f"{KEY} {QUERY} {DOCUMENT}"},
    })
    with pytest.raises(DecisionsError) as caught:
        DecisionsScorer().score(QUERY, [DOCUMENT])
    assert str(caught.value) == f"Decisions HTTP {status}{suffix}"
    assert send.call_count == 1
    sleep.assert_not_called()


def test_reranker_logs_only_known_http_error_codes(transport, caplog):
    send, _ = transport
    send.side_effect = [
        _http_error(400, {"error": {"code": "unrecognized_error_code"}}),
        _http_error(401, {"error": {"code": "invalid_api_key"}}),
    ]
    reranker = build_decisions_reranker("test-model", None)
    results = [RecallResult(id="1", text=DOCUMENT, score=1, payload={}, sources=[])]

    assert apply_rerank_safe(reranker, QUERY, results) is results
    assert apply_rerank_safe(reranker, QUERY, results) is results
    assert any(message.endswith("Decisions HTTP 400") for message in caplog.messages)
    assert "unrecognized_error_code" not in caplog.text
    assert "Decisions HTTP 401 (invalid_api_key)" in caplog.text


@pytest.mark.parametrize(("error", "message"), [
    (TimeoutError, "timed out"),
    (lambda text: URLError(TimeoutError(text)), "timed out"),
    (URLError, "failed"),
    (ValueError, "failed"),
])
def test_transport_errors_are_redacted_and_fail_immediately(transport, error, message):
    send, sleep = transport
    send.side_effect = error(f"{KEY} {QUERY} {DOCUMENT}")
    with pytest.raises(DecisionsError, match=f"^Decisions request {message}$") as caught:
        DecisionsScorer().score(QUERY, [DOCUMENT])
    displayed = "".join(traceback.format_exception(caught.value))
    assert all(value not in displayed for value in (KEY, QUERY, DOCUMENT))
    assert send.call_count == 1
    sleep.assert_not_called()


@pytest.mark.parametrize("key", [None, "", "   ", "hidden\nheader", "café", " hidden key "])
def test_invalid_key_is_rejected_at_construction(transport, monkeypatch, key):
    send, _ = transport
    if key is None:
        monkeypatch.delenv("OPENAI_API_KEY")
    else:
        monkeypatch.setenv("OPENAI_API_KEY", key)
    with pytest.raises(decisions.DecisionsConfigError, match="OPENAI_API_KEY"):
        DecisionsScorer()
    send.assert_not_called()


def test_question_limit(transport):
    send, _ = transport
    scorer = DecisionsScorer()
    assert scorer.score(QUERY, []) == []
    with pytest.raises(ValueError, match="400"):
        scorer.score(QUERY, [DOCUMENT] * 401)
    send.assert_not_called()

    send.return_value = _Response({
        "answers": [_predicate(f"p{i}", 0.0) for i in range(1, 400)] + [_predicate("p400", 0.4)],
    })
    assert scorer.score(QUERY, [DOCUMENT] * 400) == [0.0] * 399 + [0.4]
    assert len(json.loads(send.call_args.args[0].data)["questions"]) == 400
    assert send.call_count == 1


def test_retries_429_and_5xx(transport):
    send, sleep = transport
    send.side_effect = [
        _http_error(429, retry_after="5"),
        _http_error(503),
        _Response({"answers": [_predicate("p1", 0.5)]}),
    ]
    assert DecisionsScorer().score(QUERY, [DOCUMENT]) == [0.5]
    assert send.call_args_list == [send.call_args] * 3
    assert [call.args[0] for call in sleep.call_args_list] == [5.0, 0.5]


def test_retries_use_shared_backoff_without_usable_retry_after(transport, monkeypatch):
    send, sleep = transport
    backoff = Mock(return_value=0.375)
    monkeypatch.setattr(decisions, "_backoff", backoff)
    send.side_effect = [
        _http_error(503, retry_after="invalid"),
        _Response({"answers": [_predicate("p1", 0.5)]}),
    ]

    assert DecisionsScorer().score(QUERY, [DOCUMENT]) == [0.5]
    backoff.assert_called_once_with(0, base=0.25)
    sleep.assert_called_once_with(0.375)


def test_retries_use_milliseconds_and_fractional_seconds_from_headers(transport):
    send, sleep = transport
    rate_limited = _http_error(429, retry_after="90")
    rate_limited.headers["retry-after-ms"] = "125"
    send.side_effect = [
        rate_limited,
        _http_error(503, retry_after="0.75"),
        _Response({"answers": [_predicate("p1", 0.5)]}),
    ]

    assert DecisionsScorer().score(QUERY, [DOCUMENT]) == [0.5]
    assert sleep.call_args_list == [call(0.125), call(0.75)]


@pytest.mark.parametrize("retry_after", ["90", "Thu, 01 Jan 1970 00:01:31 GMT"])
def test_does_not_retry_when_retry_after_exceeds_cap(transport, monkeypatch, retry_after):
    send, sleep = transport
    monkeypatch.setattr(decisions.time, "time", lambda: 1)
    send.side_effect = _http_error(429, retry_after=retry_after)

    with pytest.raises(DecisionsError, match="^Decisions HTTP 429$"):
        DecisionsScorer().score(QUERY, [DOCUMENT])
    assert send.call_count == 1
    sleep.assert_not_called()


def test_retries_http_408(transport):
    send, sleep = transport
    send.side_effect = [_http_error(408), _Response({"answers": [_predicate("p1", 0.5)]})]
    assert DecisionsScorer().score(QUERY, [DOCUMENT]) == [0.5]
    assert send.call_count == 2
    sleep.assert_called_once_with(0.25)


def test_does_not_retry_insufficient_quota(transport):
    send, sleep = transport
    send.side_effect = _http_error(429, {"error": {"code": "insufficient_quota"}})
    with pytest.raises(DecisionsError, match=r"^Decisions HTTP 429 \(insufficient_quota\)$"):
        DecisionsScorer().score(QUERY, [DOCUMENT])
    assert send.call_count == 1
    sleep.assert_not_called()


def test_does_not_retry_insufficient_quota_on_503(transport):
    send, sleep = transport
    send.side_effect = _http_error(503, {"error": {"code": "insufficient_quota"}})

    with pytest.raises(DecisionsError, match=r"^Decisions HTTP 503 \(insufficient_quota\)$"):
        DecisionsScorer().score(QUERY, [DOCUMENT])
    send.assert_called_once()
    sleep.assert_not_called()


def test_does_not_retry_insufficient_quota_reported_as_error_type(transport):
    send, sleep = transport
    send.side_effect = _http_error(429, {"error": {"code": None, "type": "insufficient_quota"}})

    with pytest.raises(DecisionsError, match=r"^Decisions HTTP 429 \(insufficient_quota\)$"):
        DecisionsScorer().score(QUERY, [DOCUMENT])
    send.assert_called_once()
    sleep.assert_not_called()


@pytest.mark.parametrize("error", [ConnectionResetError, RemoteDisconnected])
def test_dropped_connections_share_the_http_retry_budget(transport, error):
    send, sleep = transport
    send.side_effect = [error("drop"), URLError(error("another drop")), _http_error(503)]
    with pytest.raises(DecisionsError, match="^Decisions HTTP 503$"):
        DecisionsScorer().score(QUERY, [DOCUMENT])
    assert send.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [0.25, 0.5]


def test_deadline_caps_opener_timeout_on_each_attempt(transport, monkeypatch):
    send, sleep = transport
    send.side_effect = [
        _http_error(503, retry_after="1"),
        _Response({"answers": [_predicate("p1", 0.5)]}),
    ]
    deadline = Deadline(2)
    remaining = 2.0

    def elapse(delay):
        nonlocal remaining
        remaining -= delay

    monkeypatch.setattr(deadline, "remaining", lambda: remaining)
    sleep.side_effect = elapse
    trace = RecallTrace(deadline=deadline)
    results = [RecallResult(id="1", text=DOCUMENT, score=1, payload={}, sources=[])]
    reranker = build_decisions_reranker("test-model", None)

    assert apply_rerank_safe(reranker, QUERY, results, trace) is not results
    assert [call.kwargs["timeout"] for call in send.call_args_list] == [2.0, 1.0]


@pytest.mark.parametrize("oversleeps", [False, True])
def test_deadline_stops_retries(transport, monkeypatch, caplog, oversleeps):
    send, sleep = transport
    send.side_effect = _http_error(503, retry_after="1")
    deadline = Deadline(2)
    remaining = 2 if oversleeps else 0.5

    def exhaust_budget(delay):
        nonlocal remaining
        remaining = 0

    monkeypatch.setattr(deadline, "remaining", lambda: remaining)
    sleep.side_effect = exhaust_budget
    trace = RecallTrace(deadline=deadline)
    results = [RecallResult(id="1", text=DOCUMENT, score=1, payload={}, sources=[])]
    reranker = build_decisions_reranker("test-model", None)

    assert apply_rerank_safe(reranker, QUERY, results, trace) is results
    assert "reranker:fallback" in trace.degraded
    assert "Decisions HTTP 503" in caplog.text
    assert send.call_count == 1
    if oversleeps:
        sleep.assert_called_once_with(1)
    else:
        sleep.assert_not_called()


def test_http_date_and_retry_exhaustion(transport, monkeypatch):
    send, sleep = transport
    monkeypatch.setattr(decisions.time, "time", lambda: 1)
    send.side_effect = [
        _http_error(500, retry_after="Thu, 01 Jan 1970 00:00:03 GMT"),
        _http_error(502, retry_after="invalid"),
        _http_error(599, {"error": {"code": "server_error"}}),
    ]
    with pytest.raises(DecisionsError, match=r"^Decisions HTTP 599 \(server_error\)$"):
        DecisionsScorer().score(QUERY, [DOCUMENT])
    assert [call.args[0] for call in sleep.call_args_list] == [2.0, 0.5]
    assert send.call_count == 3
