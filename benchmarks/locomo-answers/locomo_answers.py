"""Paired LoCoMo answer benchmark against the archived mnemostack v3.6.0."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import logging
import math
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
import warnings
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.error import HTTPError

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

import mnemostack
from mnemostack.chunking import MessagePairChunker
from mnemostack.embeddings import openai as embedding_api
from mnemostack.embeddings.profiles import EMBEDDING_SPACE_KEY
from mnemostack.llm import openai_compat as chat_api
from mnemostack.recall import (
    DEFAULT_ACCESS_BONUS_MAX,
    AnswerGenerator,
    QdrantNativeBM25Retriever,
    Recaller,
    RecallTrace,
    TemporalRetriever,
    VectorRetriever,
    build_full_pipeline,
    decisions,
    retrievers,
)
from mnemostack.recall.flow import recall_flow
from mnemostack.recall.pipeline import stages
from mnemostack.recall.pipeline.state import InMemoryStateStore
from mnemostack.recall.reranker import Reranker
from mnemostack.vector import VectorStore

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "src-3.6.0" / "src"
DATASET = ROOT.parents[1] / "benchmarks" / "datasets" / "locomo10.json"
VERSION = "3.6.0"
QUESTION_COUNT = 1540
PILOT_SAMPLE = "conv-30"
RECALL_LIMIT = 25
MAX_ATTEMPTS = 3
WINDOW = 3
HOST = "https://api.openai.com"
MODEL = "gpt-6-luna"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_OUTPUT = 2048
DECISIONS_OUTPUT = 8
DEPTHS = {"A": None, "B": 50}
DOLLAR = 10**9
HARD_CAP = 8 * DOLLAR
# Nanodollars per token. Integer arithmetic keeps reservations exact.
PRICES = {"chat": (100, 500), "decisions": (100, 500), "embeddings": (20, 0)}
REQUESTS = {
    f"{HOST}/v1/chat/completions": ("chat", chat_api.MAX_RESPONSE_BYTES),
    embedding_api.OpenAIProvider.URL: ("embeddings", embedding_api.MAX_RESPONSE_BYTES),
    decisions.DecisionsScorer.URL: ("decisions", decisions._MAX_RESPONSE_BYTES),
}


class RunError(Exception):
    """A fixed message safe to show to the operator."""


class QuestionError(Exception):
    """A fixed reason code for a failed pair."""


class CapRefused(ValueError):
    """A ValueError also prevents transport-retry loops in the embedder."""


def verify_archive():
    package_file = Path(mnemostack.__file__).resolve()
    if mnemostack.__version__ != VERSION or package_file != ARCHIVE / "mnemostack/__init__.py":
        raise RunError("wrong_product_version_or_import_path")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append_json(path, row):
    new_file = not path.exists()
    with path.open("ab") as stream:
        stream.write(json.dumps(row, allow_nan=False).encode() + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    if new_file:
        sync_directory(path.parent)


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                # A request can only follow a complete, fsynced reserve line.
                # A torn charge line leaves its reserve intact on replay.
                stream.truncate(stream.tell() - len(line))
                os.fsync(stream.fileno())
                break
            rows.append(json.loads(line))
    return rows


def write_json(path, row):
    temporary = path.with_suffix(".new")
    try:
        with temporary.open("w") as stream:
            json.dump(row, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def process_lock():
    with (ROOT / "run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RunError("another_process_holds_run_lock") from None
        yield


class Ledger:
    def __init__(self, path, cap):
        self.path = path
        self.cap = cap
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.refused = threading.Event()
        self.broken = threading.Event()
        self.pending = {}
        self.charges = []
        self.spent = 0
        self.reserved = 0
        self.next_id = 0
        for row in read_jsonl(path):
            request_id = row["id"]
            if row["event"] == "reserve":
                if request_id != self.next_id:
                    raise RunError("invalid_ledger")
                self.pending[request_id] = row
                self.next_id += 1
            elif row["event"] == "charge" and request_id in self.pending:
                reserve = self.pending.pop(request_id)
                self.charges.append({**reserve, **row})
            else:
                raise RunError("invalid_ledger")
        # Reconcile requests whose outcome was lost, before permitting new ones.
        for reserve in list(self.pending.values()):
            self.finish(reserve, None, None, recovering=True)
        self.spent = sum(row["cost_nano"] for row in self.charges)

    def _write(self, row):
        try:
            append_json(self.path, row)
        except Exception:
            self.broken.set()
            self.stopped.set()
            raise

    def reserve(self, endpoint, kind, scope, body_bytes, output_limit):
        input_price, output_price = PRICES[endpoint]
        cost = body_bytes * input_price + output_limit * output_price
        with self.lock:
            if self.stopped.is_set() or self.spent + self.reserved + cost > self.cap:
                if not self.broken.is_set():
                    self.refused.set()
                self.stopped.set()
                scope.refused.set()
                raise CapRefused("request_refused")
            row = {
                "event": "reserve", "id": self.next_id, "scope": scope.id,
                "sample": scope.sample, "qa_index": scope.index, "arm": scope.arm,
                "endpoint": endpoint, "kind": kind, "bound_input": body_bytes,
                "bound_output": output_limit, "bound_nano": cost,
            }
            self._write(row)
            self.next_id += 1
            self.pending[row["id"]] = row
            self.reserved += cost
            return row

    def finish(self, reserve, usage, status, *, recovering=False):
        endpoint = reserve["endpoint"]
        input_price, output_price = PRICES[endpoint]
        cost = reserve["bound_nano"]
        if usage is not None:
            cost = usage[0] * input_price + usage[1] * output_price
        row = {
            "event": "charge", "id": reserve["id"], "cost_nano": cost,
            "input_tokens": None if usage is None else usage[0],
            "output_tokens": None if usage is None else usage[1],
            "status": status, "missing_usage": usage is None,
        }
        with self.lock:
            self._write(row)
            del self.pending[reserve["id"]]
            self.charges.append({**reserve, **row})
            self.spent += cost
            if not recovering:
                self.reserved -= reserve["bound_nano"]
                if cost > reserve["bound_nano"]:
                    self.stopped.set()
                    self.refused.set()
        return row

    def question_charges(self, scope_id):
        with self.lock:
            return [row for row in self.charges if row["scope"] == scope_id]


def reported_usage(body, endpoint):
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        return None
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    for input_key, output_key in (
        ("prompt_tokens", "completion_tokens"), ("input_tokens", "output_tokens")
    ):
        input_tokens = usage.get(input_key)
        output_tokens = usage.get(output_key, 0 if endpoint == "embeddings" else None)
        if all(type(count) is int and count >= 0 for count in (input_tokens, output_tokens)):
            return input_tokens, output_tokens
    return None


@dataclass(frozen=True)
class RequestScope:
    id: str
    sample: str
    index: int | None
    arm: str
    refused: threading.Event

    def for_arm(self, arm):
        return RequestScope(self.id, self.sample, self.index, arm, self.refused)


REQUEST_SCOPE = ContextVar("request_scope", default=None)


@contextmanager
def request_context(scope, kind):
    token = REQUEST_SCOPE.set((scope, kind))
    try:
        yield
    finally:
        REQUEST_SCOPE.reset(token)


class BufferedResponse(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status = status
        self.headers = headers


class MeteredOpener:
    def __init__(self, opener, ledger):
        self.opener = opener
        self.ledger = ledger

    def open(self, request, *args, **kwargs):
        endpoint, max_bytes = REQUESTS[request.full_url]
        scope, kind = REQUEST_SCOPE.get()
        body = request.data
        output_limit = 0
        if endpoint == "chat":
            output_limit = CHAT_OUTPUT
        elif endpoint == "decisions":
            output_limit = DECISIONS_OUTPUT * len(json.loads(body)["questions"])
        reserve = self.ledger.reserve(endpoint, kind, scope, len(body), output_limit)
        usage = status = None
        try:
            try:
                with self.opener.open(request, *args, **kwargs) as response:
                    status, headers = response.status, response.headers
                    raw = response.read(max_bytes + 1)
            except HTTPError as error:
                status = error.code
                with error:
                    raw = error.read(max_bytes + 1)
                usage = reported_usage(raw, endpoint)
                # The product still gets status, Retry-After and its normal error reader.
                raise HTTPError(error.url, status, "request failed", error.headers, io.BytesIO(raw)) from None
            usage = reported_usage(raw, endpoint)
            return BufferedResponse(raw, status, headers)
        finally:
            charge = self.ledger.finish(reserve, usage, status)
            if charge["cost_nano"] > reserve["bound_nano"]:
                scope.refused.set()


def install_meter(ledger):
    for module in (chat_api, embedding_api, decisions):
        module._OPENER = MeteredOpener(module._OPENER, ledger)


@dataclass(frozen=True)
class Question:
    sample: str
    index: int
    category: int
    text: str
    truth: object

    @property
    def key(self):
        return self.sample, self.index


@dataclass
class Conversation:
    sample: str
    questions: list[Question]
    chunks: list
    now: datetime


def parse_date(text):
    try:
        return datetime.strptime(text, "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime(2023, 1, 1, tzinfo=timezone.utc)


def load_conversations(raw):
    conversations = []
    for sample in json.loads(raw):
        sample_id = sample["sample_id"]
        if not re.fullmatch(r"conv-[0-9]+", sample_id):
            raise RunError("invalid_sample_id")
        questions = [
            Question(sample_id, index, qa["category"], qa["question"], qa["answer"])
            for index, qa in enumerate(sample["qa"])
            if qa["category"] in (1, 2, 3, 4)
            and qa.get("answer") is not None and str(qa["answer"]).strip()
        ]
        conversation = sample["conversation"]
        sessions = sorted(
            (key for key, messages in conversation.items()
             if re.fullmatch(r"session_[0-9]+", key) and isinstance(messages, list)),
            key=lambda key: int(key.split("_")[1]),
        )
        texts, records, dates = [], [], []
        for session in sessions:
            date = parse_date(conversation.get(f"{session}_date_time", ""))
            dates.append(date)
            for message in conversation[session]:
                text = f"[{date:%Y-%m-%d}] {message['speaker']}: {message['text']}"
                if caption := (message.get("blip_caption") or "").strip():
                    text += f" [shared a photo: {caption}]"
                texts.append(text)
                records.append({
                    "source": f"{sample_id}/{session}", "session": session,
                    "timestamp": date.isoformat(), "speaker": message["speaker"],
                    "dia_id": message.get("dia_id", ""),
                })
        chunks = MessagePairChunker(window_size=WINDOW).chunk_messages(texts, records)
        conversations.append(Conversation(sample_id, questions, chunks, max(dates) + timedelta(days=1)))
    if sum(len(conv.questions) for conv in conversations) != QUESTION_COUNT:
        raise RunError("expected_1540_questions")
    samples = [conv.sample for conv in conversations]
    if len(samples) != len(set(samples)) or PILOT_SAMPLE not in samples:
        raise RunError("invalid_conversations")
    return conversations


def freeze_clock(instant):
    # Conversations never overlap. Product retriever threads see the same clock
    # as the ranking stages, without requiring thread-local context propagation.
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

    stages.datetime = Frozen
    retrievers.datetime = Frozen


def settings():
    return {
        "version": VERSION, "dataset": "benchmarks/datasets/locomo10.json",
        "categories": [1, 2, 3, 4], "window": WINDOW, "recall_limit": RECALL_LIMIT,
        "max_memories": RECALL_LIMIT, "depths": DEPTHS, "rerank_mode": "relevant_only",
        "retrievers": ["vector", "native_bm25", "temporal"], "pipeline": "full, fresh per arm/question",
        "clock": "last session + 1 day UTC", "query_expansion": False,
        "embedding": EMBEDDING_MODEL, "llm": MODEL, "host": HOST,
        "chat_output_limit": CHAT_OUTPUT, "decisions_output_per_question": DECISIONS_OUTPUT,
        "prices_nano_per_token": PRICES, "attempts": MAX_ATTEMPTS, "pilot": PILOT_SAMPLE,
        "hard_cap_usd": HARD_CAP / DOLLAR,
    }


def settings_hash(raw):
    material = {
        "settings": settings(), "script_sha256": digest(Path(__file__).read_bytes()),
        "dataset_sha256": digest(raw),
    }
    return digest(json.dumps(material, sort_keys=True).encode())


class History:
    def __init__(self, path, fingerprint, questions):
        self.path = path
        self.fingerprint = fingerprint
        self.questions = questions
        self.latest = {}
        self.records = []
        for row in read_jsonl(path):
            self._check(row)
            self._remember(row)

    def _check(self, row):
        if row["settings_hash"] != self.fingerprint:
            raise RunError("results_settings_hash_mismatch")
        key = tuple(row["key"])
        previous = self.latest.get(key)
        if (
            key not in self.questions or row["attempt"] != self.attempts(key) + 1
            or row["attempt"] > MAX_ATTEMPTS or (previous and previous["valid"])
        ):
            raise RunError("invalid_results_history")

    def _remember(self, row):
        self.records.append(row)
        self.latest[tuple(row["key"])] = row

    def attempts(self, key):
        return self.latest.get(key, {}).get("attempt", 0)

    def pending(self, key):
        return not self.latest.get(key, {}).get("valid") and self.attempts(key) < MAX_ATTEMPTS

    def append(self, row):
        row.update(settings_hash=self.fingerprint, attempt=self.attempts(tuple(row["key"])) + 1)
        self._check(row)
        append_json(self.path, row)
        self._remember(row)


class EmbeddingCache:
    def __init__(self, database):
        self.db = database
        self.db.execute("CREATE TABLE IF NOT EXISTS embeddings (id TEXT PRIMARY KEY, vector BLOB)")
        self.db.commit()
        self.lock = threading.Lock()
        self.inflight = {}

    def _get(self, key):
        row = self.db.execute("SELECT vector FROM embeddings WHERE id = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def _save(self, entries):
        with self.db:
            self.db.executemany(
                "INSERT INTO embeddings VALUES (?, ?)",
                [(key, json.dumps(vector, separators=(",", ":")).encode()) for key, vector in entries],
            )

    def one(self, text, embed):
        key = digest(text.encode())
        with self.lock:
            cached = self._get(key)
            if cached is not None:
                return cached
            future = self.inflight.get(key)
            if future is None:
                future = self.inflight[key] = Future()
                owner = True
            else:
                owner = False
        if not owner:
            return future.result()
        try:
            vector = embed(text)
            if not vector:
                raise QuestionError("query_embedding_failed")
            with self.lock:
                self._save([(key, vector)])
            future.set_result(vector)
            return vector
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.inflight[key]

    def missing(self, texts):
        # Only used between conversations, when no question can write.
        existing = {row[0] for row in self.db.execute("SELECT id FROM embeddings")}
        return [text for text in dict.fromkeys(texts) if digest(text.encode()) not in existing]

    def index(self, texts, provider, scope, ledger):
        missing = self.missing(texts)
        for group in batches(missing, provider.BATCH_SIZE):
            with request_context(scope, "indexing"):
                vectors = provider.embed_documents(group)
            if ledger.stopped.is_set():
                raise RunError("indexing_stopped")
            with self.lock:
                self._save(
                    (digest(text.encode()), vector)
                    for text, vector in zip(group, vectors, strict=True) if vector
                )
            if not all(vectors):
                raise RunError("index_embedding_failed")
        return [self._get(digest(text.encode())) for text in texts]


def batches(items, size):
    for offset in range(0, len(items), size):
        yield items[offset:offset + size]


class ScopedEmbedding(embedding_api.OpenAIProvider):
    # Vector and temporal retrievers run in their own threads. Both call the
    # provider with explicit scope here rather than inheriting caller context.
    def __init__(self, cache, scope):
        super().__init__(model=EMBEDDING_MODEL)
        self.cache = cache
        self.scope = scope

    def embed(self, text):
        with request_context(self.scope, "query_embedding"):
            return self.cache.one(text, super().embed)


class Collections:
    def __init__(self, path, host, sample_ids):
        self.path = path
        self.host = host
        self.host_hash = digest(host.encode())
        self.sample_ids = set(sample_ids)
        self.run_id = None
        self.names = {}
        if path.exists():
            registry = json.loads(path.read_bytes())
            self.run_id = registry["run_id"]
            self.names = registry["collections"]
            if registry["qdrant_sha256"] != self.host_hash:
                raise RunError("qdrant_url_changed")
            if not re.fullmatch(r"[a-f0-9]{32}", self.run_id) or any(
                sample not in self.sample_ids or name != self.name(sample)
                for sample, name in self.names.items()
            ):
                raise RunError("invalid_collection_registry")

    def name(self, sample):
        return f"locomo_answers_{sample}_{self.run_id}"

    def open(self, conversation, provider, cache, ledger):
        if self.run_id is None:
            self.run_id = uuid.uuid4().hex
        sample = conversation.sample
        name = self.name(sample)
        store = VectorStore(
            collection=name, dimension=provider.dimension, host=self.host,
            timestamp_index=("timestamp", "iso"),
        )
        try:
            if sample not in self.names:
                if store.collection_exists():
                    raise RunError("collection_name_collision")
                self.names[sample] = name
                write_json(self.path, {
                    "run_id": self.run_id, "collections": self.names,
                    "qdrant_sha256": self.host_hash,
                })
            store.ensure_collection()
            if not store.has_scored_text_index():
                raise RunError("native_bm25_index_missing")
            chunks = conversation.chunks
            count = store.client.count(collection_name=name, exact=True).count
            if count > len(chunks):
                raise RunError("unexpected_collection_point_count")
            if count != len(chunks):
                scope = RequestScope(uuid.uuid4().hex, sample, None, "shared", threading.Event())
                vectors = cache.index([chunk.text for chunk in chunks], provider, scope, ledger)
                fingerprint = provider.document_space_fingerprint()
                points = [
                    (number, vector, {"text": chunk.text, **chunk.metadata, EMBEDDING_SPACE_KEY: fingerprint})
                    for number, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True), 1)
                ]
                store.upsert_batch(points, batch_size=100)
                if store.client.count(collection_name=name, exact=True).count != len(chunks):
                    raise RunError("incomplete_collection_index")
            return store
        except BaseException:
            store.client.close()
            raise


def cleanup_collections(client, names):
    deleted = 0
    for name in names:
        try:
            if not client.collection_exists(name):
                continue
            if not client.delete_collection(name):
                raise RunError("collection_cleanup_failed")
            deleted += 1
        except UnexpectedResponse as exc:
            if exc.status_code != 404:
                raise
    return deleted


def cost_summary(charges):
    summary = {}
    for row in charges:
        totals = summary.setdefault(row["arm"], {}).setdefault(row["kind"], {
            "requests": 0, "missing_usage": 0, "input_tokens": 0, "output_tokens": 0, "cost_nano": 0,
        })
        totals["requests"] += 1
        totals["missing_usage"] += row["missing_usage"]
        totals["input_tokens"] += row["input_tokens"] or 0
        totals["output_tokens"] += row["output_tokens"] or 0
        totals["cost_nano"] += row["cost_nano"]
    return summary


def new_arm_record():
    return {
        "answer": None, "strict": None, "partial": None, "ranked_memory_ids": [],
        "degraded": [], "seconds": None, "requests": {},
    }


def run_arm(label, question, record, scope, store, cache, llm, ledger, secret):
    depth = DEPTHS[label]
    emb = ScopedEmbedding(cache, scope)
    recaller = Recaller(retrievers=[
        VectorRetriever(emb, store),
        QdrantNativeBM25Retriever(store, require_index=True),
        TemporalRetriever(emb, store),
    ])
    pipeline = build_full_pipeline(
        state_store=InMemoryStateStore(), access_bonus_max=DEFAULT_ACCESS_BONUS_MAX,
    )
    reranker = Reranker(llm, max_items=20) if label == "A" else decisions.build_decisions_reranker(MODEL, depth)
    args = {} if depth is None else {"vector_limit": depth, "bm25_limit": depth}
    trace = RecallTrace()
    with request_context(scope, "llm_reranker" if label == "A" else "decisions"):
        memories = recall_flow(
            recaller, question.text, limit=RECALL_LIMIT, pipeline=pipeline, reranker=reranker,
            trace=trace, **args,
        )
    record["degraded"] = list(trace.degraded)
    record["ranked_memory_ids"] = [memory.id for memory in memories]
    if any(tag.startswith("reranker") for tag in trace.degraded):
        return "reranker_degraded"
    kind = "llm_reranker" if label == "A" else "decisions"
    if len(memories) >= 2 and not any(
        request["arm"] == label and request["kind"] == kind
        and request["status"] is not None
        and (200 <= request["status"] < 300 if label == "A" else request["status"] == 200)
        for request in ledger.question_charges(scope.id)
    ):
        return "reranker_request_missing"
    generator = AnswerGenerator(llm, max_memories=RECALL_LIMIT, recaller=recaller, arm_depth=depth)
    with request_context(scope, "answer"):
        answer = generator.generate(question.text, memories)
    if not answer.ok or not answer.text.strip():
        return "answer_failed"
    if secret in answer.text:
        return "answer_failed"
    record["answer"] = answer.text
    return None


def reject_json_constant(_constant):
    raise ValueError("invalid JSON constant")


def judge_answer(question, answer, llm):
    prompt = (
        f"Evaluate factual answer. Query: {question.text}\nGround truth: {question.truth}\n"
        f"Predicted: {answer}\n\nRespond JSON only: "
        '{"correct": true|false, "partial": true|false, "reason": "..."}'
    )
    response = llm.generate(prompt, max_tokens=100)
    if not response.ok:
        raise QuestionError("judge_request_failed")
    raw = response.text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
    if raw.endswith("```"):
        raw = raw[:-3]
    try:
        result = json.loads(raw, parse_constant=reject_json_constant)
    except (ValueError, RecursionError):
        raise QuestionError("judge_invalid_json") from None
    if (
        not isinstance(result, dict) or type(result.get("correct")) is not bool
        or type(result.get("partial")) is not bool or not isinstance(result.get("reason"), str)
    ):
        raise QuestionError("judge_invalid_json")
    return {"strict": result["correct"], "partial": result["partial"]}


def judge_pair(arms, judge):
    # The arm is for local accounting only and never enters the judge prompt.
    if arms["A"]["answer"] == arms["B"]["answer"]:
        result = judge("shared", arms["A"]["answer"])
        for record in arms.values():
            record.update(result)
    else:
        for label, record in arms.items():
            record.update(judge(label, record["answer"]))


def run_question(question, store, cache, llm, ledger, secret):
    started = time.monotonic()
    scope = RequestScope(uuid.uuid4().hex, question.sample, question.index, "shared", threading.Event())
    arms = {label: new_arm_record() for label in DEPTHS}
    reason = None

    def judge(label, text):
        with request_context(scope.for_arm(label), "judge"):
            return judge_answer(question, text, llm)

    try:
        try:
            ScopedEmbedding(cache, scope).embed_query(question.text)
        except Exception:
            raise QuestionError("query_embedding_failed") from None
        for label, record in arms.items():
            begin = time.monotonic()
            try:
                arm_reason = run_arm(label, question, record, scope.for_arm(label), store, cache, llm, ledger, secret)
            except Exception:
                arm_reason = "arm_failed"
            finally:
                record["seconds"] = time.monotonic() - begin
            if arm_reason and reason is None:
                reason = f"{label}_{arm_reason}"
            if scope.refused.is_set():
                return None
        if reason is None:
            judge_pair(arms, judge)
    except QuestionError as failure:
        reason = str(failure)
    if scope.refused.is_set() or ledger.broken.is_set():
        return None
    charges = cost_summary(ledger.question_charges(scope.id))
    for label, record in arms.items():
        record["requests"] = charges.get(label, {})
    return {
        "key": list(question.key), "category": question.category,
        "valid": reason is None, "reason": reason, "arms": arms,
        "seconds": time.monotonic() - started, "shared_requests": charges.get("shared", {}),
    }


def run_questions(pending, store, cache, llm, ledger, secret, history, workers):
    questions = iter(pending)
    active = set()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit():
            if not ledger.stopped.is_set() and (question := next(questions, None)) is not None:
                active.add(pool.submit(run_question, question, store, cache, llm, ledger, secret))

        try:
            for _ in range(workers):
                submit()
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    row = future.result()
                    if row is not None:
                        history.append(row)
                for _ in done:
                    submit()
        except BaseException:
            ledger.stopped.set()
            raise


def dollars(nano):
    return f"${nano / DOLLAR:.6f}"


def latency(records):
    elapsed = sorted(row["seconds"] for row in records)
    if not elapsed:
        return {"mean": None, "p95": None}
    return {"mean": sum(elapsed) / len(elapsed), "p95": elapsed[math.ceil(len(elapsed) * 0.95) - 1]}


def estimated_indexing(conversations, history, cache, provider):
    texts = (
        chunk.text
        for conversation in conversations
        if any(history.pending(question.key) for question in conversation.questions)
        for chunk in conversation.chunks
    )
    missing = cache.missing(texts)
    # Use the byte-based input reservation as a conservative estimate.
    return PRICES["embeddings"][0] * sum(
        len(json.dumps({"model": EMBEDDING_MODEL, "input": group, "encoding_format": "float"}).encode())
        for group in batches(missing, provider.BATCH_SIZE)
    )


def build_pilot(history, ledger, index_estimate):
    keys = [key for key in history.questions if key[0] == PILOT_SAMPLE]
    records = [row for row in history.records if row["key"][0] == PILOT_SAMPLE]
    latest = [history.latest[key] for key in keys if key in history.latest]
    charges = [row for row in ledger.charges if row["sample"] == PILOT_SAMPLE]
    question_cost = sum(row["cost_nano"] for row in charges if row["kind"] != "indexing")
    remaining = sum(history.pending(key) for key in history.questions)
    projected = None
    if records:
        numerator = (question_cost * remaining + index_estimate * len(records)) * 115
        projected = ledger.spent + -(-numerator // (100 * len(records)))
    return {
        "settings_hash": history.fingerprint,
        "questions": len(keys), "attempted": len(latest), "attempts": len(records),
        "valid": sum(row["valid"] for row in latest),
        "failed": len([row for row in latest if not row["valid"]]),
        "failures_by_reason": dict(Counter(row["reason"] for row in latest if not row["valid"])),
        "seconds": latency(records), "cost_by_arm_and_kind": cost_summary(charges),
        # Failed requests carry no usage; they are charged their full reservation.
        "requests_without_usage": sum(
            row["missing_usage"] and row["status"] is not None and 200 <= row["status"] < 300
            for row in charges
        ),
        "spent_nano": ledger.spent, "remaining_questions": remaining,
        "estimated_remaining_indexing_nano": index_estimate,
        "projected_total_nano": projected,
    }


def print_pilot(report):
    print(f"Pilot {PILOT_SAMPLE}: {report['attempted']}/{report['questions']} attempted, "
          f"{report['valid']} valid, {report['failed']} failed ({report['attempts']} attempts)")
    for reason, count in sorted(report["failures_by_reason"].items()):
        print(f"  {reason}: {count}")
    times = report["seconds"]
    if times["mean"] is not None:
        print(f"Seconds per question attempt: mean {times['mean']:.2f}, p95 {times['p95']:.2f}")
    for arm, kinds in sorted(report["cost_by_arm_and_kind"].items()):
        for kind, totals in sorted(kinds.items()):
            print(f"  {arm} {kind}: {dollars(totals['cost_nano'])} ({totals['requests']} requests)")
    print(f"Requests without usage: {report['requests_without_usage']}")
    print(f"Spent: {dollars(report['spent_nano'])}")
    print(f"Estimated remaining indexing: {dollars(report['estimated_remaining_indexing_nano'])}")
    projection = report["projected_total_nano"]
    print(f"Projected total: {dollars(projection) if projection is not None else 'unavailable'}")


def require_pilot(path, history, cap):
    if not path.exists():
        raise RunError("pilot_required")
    report = json.loads(path.read_bytes())
    keys = [key for key in history.questions if key[0] == PILOT_SAMPLE]
    if report["settings_hash"] != history.fingerprint:
        raise RunError("pilot_settings_hash_mismatch")
    if report["questions"] != len(keys) or report["attempted"] != len(keys) or any(
        key not in history.latest for key in keys
    ):
        raise RunError("pilot_incomplete")
    if 100 * report["failed"] > 2 * len(keys):
        raise RunError("pilot_failure_rate_above_2_percent")
    if report["requests_without_usage"]:
        raise RunError("pilot_missing_usage")
    if report["projected_total_nano"] is None or report["projected_total_nano"] > cap:
        raise RunError("pilot_projection_exceeds_cap")


def mcnemar_exact(only_a, only_b):
    discordant = only_a + only_b
    k = min(only_a, only_b)
    return min(1.0, (2 * sum(math.comb(discordant, i) for i in range(k + 1))) / (1 << discordant))


def verdict(total, n, only_a, only_b, p_value):
    if 100 * (total - n) > 2 * total:
        return "INCONCLUSIVE"
    if n and 100 * (only_b - only_a) >= 2 * n and p_value < 0.05:
        return "PASS"
    return "FAIL"


def score_pairs(latest, total):
    valid = [row for row in latest if row["valid"]]
    strict = {arm: sum(row["arms"][arm]["strict"] for row in valid) for arm in DEPTHS}
    partial = {arm: sum(row["arms"][arm]["partial"] for row in valid) for arm in DEPTHS}
    paired = Counter((row["arms"]["A"]["strict"], row["arms"]["B"]["strict"]) for row in valid)
    only_a, only_b = paired[True, False], paired[False, True]
    p_value = mcnemar_exact(only_a, only_b)
    categories = {}
    for category in range(1, 5):
        rows = [row for row in valid if row["category"] == category]
        categories[category] = (
            len(rows), {arm: sum(row["arms"][arm]["strict"] for row in rows) for arm in DEPTHS},
        )
    return {
        "n": len(valid), "strict": strict, "partial": partial, "paired": paired,
        "p": p_value, "difference": 100 * (only_b - only_a) / len(valid) if valid else None,
        "categories": categories, "verdict": verdict(total, len(valid), only_a, only_b, p_value),
        "failures": Counter(row["reason"] for row in latest if not row["valid"]),
    }


def rate(correct, total):
    return f"{correct}/{total} ({100 * correct / total:.2f}%)" if total else "0/0 (unavailable)"


def write_score(history, ledger):
    if any(history.pending(key) for key in history.questions):
        raise RunError("score_requires_valid_or_exhausted_questions")
    total = len(history.questions)
    score = score_pairs(list(history.latest.values()), total)
    n = score["n"]
    difference = score["difference"]
    diff = f"{difference:+.4f} percentage points" if difference is not None else "unavailable"
    paired = score["paired"]
    lines = [
        "# Paired LoCoMo answer results", "", f"**{score['verdict']}**", "",
        f"Valid pairs **{n}/{total}**. Settings hash `{history.fingerprint}`.", "",
        "| Arm | Strictly correct | Partial |", "| --- | ---: | ---: |",
    ]
    for arm in DEPTHS:
        lines.append(f"| {arm} | {rate(score['strict'][arm], n)} | {rate(score['partial'][arm], n)} |")
    lines.extend([
        "", "| Both correct | Only A | Only B | Neither |", "| ---: | ---: | ---: | ---: |",
        f"| {paired[True, True]} | {paired[True, False]} | {paired[False, True]} | {paired[False, False]} |",
        "", f"Strict B − A **{diff}**. Exact two-sided McNemar p = **{score['p']:.12g}**.", "",
        "| Category | Valid pairs | A strictly correct | B strictly correct |",
        "| --- | ---: | ---: | ---: |",
    ])
    for category, (count, strict) in score["categories"].items():
        lines.append(f"| {category} | {count} | {rate(strict['A'], count)} | {rate(strict['B'], count)} |")
    lines.extend(["", "## Failures", "",
                  "| Reason | Questions without a valid result | Failed attempts |",
                  "| --- | ---: | ---: |"])
    attempt_reasons = Counter(row["reason"] for row in history.records if not row["valid"])
    for reason, count in sorted(attempt_reasons.items()):
        lines.append(f"| {reason} | {score['failures'][reason]} | {count} |")
    if not attempt_reasons:
        lines.append("| None | 0 | 0 |")
    lines.extend(["", "## Cost and time", "", f"Total metered spend **{dollars(ledger.spent)}**.", "",
                  "| Arm | Request kind | Requests | Missing usage | Input tokens | Output tokens | Cost |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm, kinds in sorted(cost_summary(ledger.charges).items()):
        for kind, values in sorted(kinds.items()):
            lines.append(
                f"| {arm} | {kind} | {values['requests']} | {values['missing_usage']} | "
                f"{values['input_tokens']} | {values['output_tokens']} | {dollars(values['cost_nano'])} |"
            )
    times = latency(history.records)
    total_seconds = sum(row["seconds"] for row in history.records)
    lines.extend([
        "", f"{len(history.records)} recorded attempts took {total_seconds:.2f} cumulative question "
        f"seconds across workers. Mean {times['mean']:.2f} s and p95 {times['p95']:.2f} s per attempt.",
    ])
    (ROOT / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_cap(value):
    try:
        cap = Decimal(value)
        if not cap.is_finite() or not 0 <= cap <= 8:
            raise ValueError
        return int(cap * DOLLAR)
    except (InvalidOperation, ValueError):
        raise argparse.ArgumentTypeError("cap must be between $0 and $8") from None


def print_plan(conversations, fingerprint, cap, workers):
    categories = Counter(q.category for conv in conversations for q in conv.questions)
    pilot = next(conv for conv in conversations if conv.sample == PILOT_SAMPLE)
    print(f"Plan: {QUESTION_COUNT} questions in {len(conversations)} conversations, "
          f"{sum(len(conv.chunks) for conv in conversations)} chunks")
    print("Categories: " + ", ".join(f"{key}={categories[key]}" for key in sorted(categories)))
    print(f"Pilot: {PILOT_SAMPLE}, {len(pilot.questions)} questions, {len(pilot.chunks)} chunks")
    print(f"Full beyond pilot: {QUESTION_COUNT - len(pilot.questions)} questions")
    print("Settings: " + json.dumps(settings(), sort_keys=True))
    print(f"Workers: {workers}. Cap: {dollars(cap)}")
    print(f"Settings hash: {fingerprint}")


def run_paid(args, conversations, history, ledger):
    pilot_path = ROOT / "pilot.json"
    if args.mode == "full":
        require_pilot(pilot_path, history, args.cap)
    if ledger.spent >= args.cap:
        raise CapRefused("cap_already_reached")

    host = os.environ.get("LOCOMO_QDRANT_URL", "").strip()
    secret = os.environ.get("OPENAI_API_KEY", "").strip()
    if not host or not secret or secret.lower() == "none":
        raise RunError("LOCOMO_QDRANT_URL_and_OPENAI_API_KEY_required")
    os.environ[chat_api.API_KEY_ENV] = secret
    provider = embedding_api.OpenAIProvider(model=EMBEDDING_MODEL)
    llm = chat_api.OpenAICompatLLM(
        model=MODEL, host=HOST, token_param="max_completion_tokens",
        options={"temperature": None, "max_completion_tokens": CHAT_OUTPUT},
    )
    registry = Collections(ROOT / "collections.json", host, [conv.sample for conv in conversations])
    manifest = ROOT / "experiment.json"
    if manifest.exists():
        if json.loads(manifest.read_bytes())["settings_hash"] != history.fingerprint:
            raise RunError("experiment_settings_hash_mismatch")
    else:
        write_json(manifest, {"settings_hash": history.fingerprint, "settings": settings()})

    install_meter(ledger)
    with closing(sqlite3.connect(ROOT / "embeddings.sqlite3", check_same_thread=False)) as database:
        cache = EmbeddingCache(database)
        try:
            for conversation in conversations:
                if ledger.stopped.is_set():
                    break
                if args.mode == "pilot" and conversation.sample != PILOT_SAMPLE:
                    continue
                pending = [q for q in conversation.questions if history.pending(q.key)]
                if not pending:
                    continue
                freeze_clock(conversation.now)
                store = registry.open(conversation, provider, cache, ledger)
                try:
                    run_questions(pending, store, cache, llm, ledger, secret, history, args.workers)
                finally:
                    store.client.close()
        except RunError:
            if not ledger.refused.is_set():
                raise
        if ledger.broken.is_set():
            raise RunError("ledger_write_failed")
        if args.mode == "pilot":
            estimate = estimated_indexing(conversations, history, cache, provider)
            report = build_pilot(history, ledger, estimate)
            write_json(pilot_path, report)
            print_pilot(report)
    if ledger.refused.is_set():
        raise CapRefused("cap_reached")
    if args.mode == "full":
        valid = sum(row["valid"] for row in history.latest.values())
        pending = sum(history.pending(key) for key in history.questions)
        print(f"Full: {valid} valid, {len(history.latest) - valid} failed, {pending} eligible for another attempt")
        print(f"Spent: {dollars(ledger.spent)}")


def execute(args):
    verify_archive()
    raw = DATASET.read_bytes()
    conversations = load_conversations(raw)
    fingerprint = settings_hash(raw)
    if args.mode == "plan":
        print_plan(conversations, fingerprint, args.cap, args.workers)
        return
    with process_lock():
        if args.mode == "cleanup":
            path = ROOT / "collections.json"
            if not path.exists():
                print("No recorded collections.")
                return
            host = os.environ.get("LOCOMO_QDRANT_URL", "").strip()
            if not host:
                raise RunError("LOCOMO_QDRANT_URL_required")
            registry = Collections(path, host, [conv.sample for conv in conversations])
            with closing(QdrantClient(url=host, timeout=30)) as client:
                deleted = cleanup_collections(client, registry.names.values())
            print(f"Deleted {deleted} recorded collections.")
            return
        questions = {q.key: q for conv in conversations for q in conv.questions}
        history = History(ROOT / "results.jsonl", fingerprint, questions)
        ledger = Ledger(ROOT / "ledger.jsonl", args.cap)
        if args.mode == "score":
            write_score(history, ledger)
            print(f"Wrote {ROOT / 'result.md'}")
        else:
            run_paid(args, conversations, history, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("plan", "pilot", "full", "score", "cleanup"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cap", type=parse_cap, default=HARD_CAP, metavar="USD")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    # Product fallbacks can log the provider's error text. Keep stdout/stderr
    # restricted to benchmark summaries and fixed error codes.
    logging.disable(sys.maxsize)
    warnings.simplefilter("ignore")
    try:
        execute(args)
    except CapRefused as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except RunError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception:
        print("run_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
