"""Relevance scoring with the OpenAI Decisions API."""

from __future__ import annotations

import json
import os
import re
import time
from http.client import IncompleteRead, RemoteDisconnected
from urllib.error import HTTPError, URLError
from urllib.request import Request

from ..config import DEFAULT_DECISIONS_MODEL
from ..embeddings.openai import (
    _OPENER,
    API_KEY_ENV,
    _backoff,
    _content_length,
    _error_code,
    _retry_delay,
)
from .deadline import rerank_deadline
from .scoring_reranker import ScoringReranker

MAX_QUESTIONS = 400
_MAX_CANDIDATE_CHARS = 2_000
_MAX_INPUT_CHARS = 10_485_760
_MAX_ATTEMPTS = 3
_MAX_RETRY_DELAY = 5.0
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_PASSAGE_LABEL = re.compile(r"\[\s*P\s*(\d+)\s*\]", re.IGNORECASE)


class DecisionsConfigError(ValueError):
    """An invalid Decisions credential at startup."""


class DecisionsError(RuntimeError):
    """A Decisions request failure safe for the reranker to log."""


def read_decisions_api_key() -> str:
    """Read and validate the Decisions API key locally."""
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise DecisionsConfigError(f"{API_KEY_ENV} is required for the Decisions reranker")
    if any(not " " <= char <= "~" for char in key):
        raise DecisionsConfigError(f"{API_KEY_ENV} must contain only printable ASCII characters")
    if " " in key:
        raise DecisionsConfigError(f"{API_KEY_ENV} must not contain internal whitespace")
    return key


class DecisionsScorer:
    """Score candidates together in input order, with one question per passage."""

    URL = "https://api.openai.com/v1/decisions"

    def __init__(self, model: str = DEFAULT_DECISIONS_MODEL, timeout: float = 20):
        self._api_key = read_decisions_api_key()
        self.model = model.strip()
        self.timeout = timeout

    def score(self, query: str, documents: list[str]) -> list[float]:
        if len(documents) > MAX_QUESTIONS:
            raise ValueError(f"Decisions accepts at most {MAX_QUESTIONS} documents")
        if not documents:
            return []

        safe_query = _PASSAGE_LABEL.sub(r"(P\1)", query)
        passages = [f"Query: {safe_query}"]
        questions = []
        for index, document in enumerate(documents, 1):
            label = f"[P{index}]"
            passage = _PASSAGE_LABEL.sub(r"(P\1)", document[:_MAX_CANDIDATE_CHARS])
            passages.append(f"{label}\n{passage}")
            questions.append({
                "type": "predicate",
                "name": f"p{index}",
                "instructions": (
                    f"Does passage {label} contain information that helps answer the query?"
                ),
            })
        input_text = "\n\n".join(passages)
        if len(input_text) > _MAX_INPUT_CHARS:
            raise DecisionsError(f"Decisions input exceeds the {_MAX_INPUT_CHARS:,}-character limit")
        body = json.dumps({
            "model": self.model,
            "input": input_text,
            "questions": questions,
        }).encode()
        request = Request(
            self.URL,
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        deadline = rerank_deadline.get()
        failure = "Decisions recall deadline expired"
        for attempt in range(_MAX_ATTEMPTS):
            timeout = self.timeout
            if deadline is not None:
                remaining = deadline.remaining()
                if remaining <= 0:
                    raise DecisionsError(failure) from None
                timeout = min(timeout, remaining)
            retry_after = None
            try:
                # The OpenAI opener refuses redirects to protect Authorization.
                with _OPENER.open(request, timeout=timeout) as response:
                    status = response.status
                    raw = response.read(_MAX_RESPONSE_BYTES + 1)
                    if len(raw) <= _MAX_RESPONSE_BYTES and len(raw) < _content_length(response.headers):
                        raise IncompleteRead(raw)
            except HTTPError as error:
                status = error.code
                code = _error_code(error)
                retry_after = _retry_delay(error.headers)
                failure = f"Decisions HTTP {status}"
                if code:
                    failure += f" ({code})"
                retryable = code != "insufficient_quota" and (
                    status in (408, 429) or 500 <= status < 600
                )
            except Exception as error:  # noqa: BLE001 — response and transport text may be sensitive
                cause = error.reason if isinstance(error, URLError) else error
                if isinstance(cause, TimeoutError):
                    raise DecisionsError("Decisions request timed out") from None
                failure = "Decisions request failed"
                retryable = isinstance(cause, (ConnectionResetError, RemoteDisconnected))
            else:
                return _scores(raw, status, [question["name"] for question in questions])
            if not retryable or attempt + 1 == _MAX_ATTEMPTS:
                break
            # The shared parser caps at 60 seconds, above the Decisions retry limit.
            delay = retry_after if retry_after is not None else _backoff(attempt, base=0.25)
            if delay > _MAX_RETRY_DELAY or (deadline is not None and deadline.remaining() <= delay):
                break
            time.sleep(delay)
        raise DecisionsError(failure) from None


def build_decisions_reranker(model: str, arm_depth: int | None) -> ScoringReranker:
    return ScoringReranker(
        DecisionsScorer(model=model),
        max_items=min(20 if arm_depth is None else arm_depth, MAX_QUESTIONS),
    )


def _scores(raw: bytes, status: int, names: list[str]) -> list[float]:
    malformed = f"Decisions HTTP {status}: malformed response"
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise DecisionsError(f"Decisions HTTP {status}: response too large")
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        raise DecisionsError(malformed) from None
    if not isinstance(body, dict) or not isinstance(body.get("answers"), list):
        raise DecisionsError(malformed)

    expected = set(names)
    scores: dict[str, float] = {}
    has_predicate = False
    for answer in body["answers"]:
        if not isinstance(answer, dict):
            raise DecisionsError(malformed)
        name = answer.get("name")
        if not isinstance(name, str) or name not in expected or name in scores:
            raise DecisionsError(malformed)
        if answer.get("type") == "refusal":
            scores[name] = 0.0
            continue
        probability = answer.get("probability")
        if (
            answer.get("type") != "predicate"
            or not isinstance(probability, (int, float))
            or isinstance(probability, bool)
            or not 0 <= probability <= 1
        ):
            raise DecisionsError(malformed)
        scores[name] = float(probability)
        has_predicate = True
    if len(scores) != len(expected):
        raise DecisionsError(malformed)
    if not has_predicate:
        raise DecisionsError(f"Decisions HTTP {status}: all questions refused")
    return [scores[name] for name in names]
