import io
import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call
from urllib.request import Request

import locomo_answers as harness
import pytest


@pytest.fixture
def output():
    with TemporaryDirectory(dir=harness.ROOT) as directory:
        yield Path(directory)


@pytest.fixture
def scope():
    return harness.RequestScope("attempt", "conv-30", 0, "A", threading.Event())


def chat_request():
    return Request(
        f"{harness.HOST}/v1/chat/completions",
        data=b'{"max_completion_tokens":2048}',
    )


def test_cap_refuses_before_transport(output, scope):
    ledger = harness.Ledger(output / "ledger.jsonl", 0)
    transport = Mock()
    opener = harness.MeteredOpener(transport, ledger)
    with harness.request_context(scope, "answer"), pytest.raises(harness.CapRefused):
        opener.open(chat_request())
    transport.open.assert_not_called()
    assert ledger.refused.is_set()
    assert scope.refused.is_set()
    assert ledger.spent == 0


def test_missing_usage_charges_full_reservation(output, scope):
    ledger = harness.Ledger(output / "ledger.jsonl", harness.HARD_CAP)
    response = io.BytesIO(b'{"choices":[]}')
    response.status = 200
    response.headers = {}
    transport = Mock()
    transport.open.return_value = response
    opener = harness.MeteredOpener(transport, ledger)
    request = chat_request()
    with harness.request_context(scope, "answer"), opener.open(request) as buffered:
        assert buffered.read() == b'{"choices":[]}'
        assert buffered.status == 200
    charge = ledger.charges[0]
    assert charge["missing_usage"] is True
    assert ledger.spent == len(request.data) * 100 + 2048 * 500
    assert ledger.reserved == 0


def test_ledger_restores_charges_and_counts_open_reservations_once(output, scope):
    path = output / "ledger.jsonl"
    ledger = harness.Ledger(path, harness.HARD_CAP)
    complete = ledger.reserve("chat", "answer", scope, 100, 2048)
    ledger.finish(complete, (10, 4), 200)
    pending = ledger.reserve("decisions", "decisions", scope, 120, 16)

    restored = harness.Ledger(path, harness.HARD_CAP)
    assert restored.spent == 10 * 100 + 4 * 500 + pending["bound_nano"]
    assert restored.reserved == 0
    assert restored.charges[1]["missing_usage"] is True
    assert restored.charges[1]["status"] is None
    assert harness.Ledger(path, harness.HARD_CAP).spent == restored.spent


@pytest.mark.parametrize(("endpoint", "usage", "expected"), [
    ("chat", {"prompt_tokens": 110, "completion_tokens": 12}, (110, 12)),
    ("decisions", {"input_tokens": 57, "output_tokens": 8}, (57, 8)),
    ("embeddings", {"prompt_tokens": 9, "total_tokens": 9}, (9, 0)),
])
def test_usage_naming_styles(endpoint, usage, expected):
    assert harness.reported_usage(json.dumps({"usage": usage}).encode(), endpoint) == expected


def test_exact_mcnemar():
    assert harness.mcnemar_exact(1, 6) == 0.125
    assert harness.mcnemar_exact(0, 6) == 0.03125
    assert harness.mcnemar_exact(0, 0) == 1


@pytest.mark.parametrize(("total", "valid", "a", "b", "p", "expected"), [
    (1000, 1000, 10, 30, 0.049, "PASS"),
    (1000, 1000, 10, 29, 0.049, "FAIL"),
    (1000, 1000, 10, 30, 0.05, "FAIL"),
    (1000, 980, 0, 20, 0.01, "PASS"),
    (1000, 979, 0, 20, 0.01, "INCONCLUSIVE"),
])
def test_verdict_thresholds(total, valid, a, b, p, expected):
    assert harness.verdict(total, valid, a, b, p) == expected


def test_failure_is_not_counted_as_wrong():
    valid = {
        "valid": True, "category": 1,
        "arms": {
            "A": {"strict": False, "partial": True},
            "B": {"strict": True, "partial": False},
        },
    }
    failed = {"valid": False, "category": 1, "reason": "judge_invalid_json"}
    score = harness.score_pairs([valid, failed], 2)
    assert score["n"] == 1
    assert score["strict"] == {"A": 0, "B": 1}
    assert score["partial"] == {"A": 1, "B": 0}
    assert score["paired"] == {(False, True): 1}
    assert score["failures"] == {"judge_invalid_json": 1}


def test_identical_answers_are_judged_once():
    arms = {"A": {"answer": "same"}, "B": {"answer": "same"}}
    judge = Mock(return_value={"strict": True, "partial": False})
    harness.judge_pair(arms, judge)
    judge.assert_called_once_with("shared", "same")
    expected = {"answer": "same", "strict": True, "partial": False}
    assert arms == {"A": expected, "B": expected}


def test_changed_hash_blocks_resume(output):
    path = output / "results.jsonl"
    questions = {("conv-30", 0): object()}
    history = harness.History(path, "original", questions)
    history.append({"key": ["conv-30", 0], "valid": False})
    with pytest.raises(harness.RunError, match="results_settings_hash_mismatch"):
        harness.History(path, "changed", questions)


def test_pilot_output_has_no_accuracy(output, capsys):
    questions = {("conv-30", 0): object()}
    history = harness.History(output / "results.jsonl", "hash", questions)
    history.append({
        "key": ["conv-30", 0], "valid": True, "seconds": 2,
        "arms": {"A": {"strict": True}, "B": {"strict": False}},
    })
    ledger = harness.Ledger(output / "ledger.jsonl", harness.HARD_CAP)
    report = harness.build_pilot(history, ledger, 0)
    harness.print_pilot(report)
    printed = capsys.readouterr().out
    assert "1 valid, 0 failed" in printed
    assert "mean 2.00, p95 2.00" in printed
    assert "Projected total" in printed
    assert all(word not in printed.lower() for word in ("accuracy", "correct", "strict", "partial", "%"))
    assert all(word not in json.dumps(report) for word in ("strict", "partial", "accuracy"))


def test_cleanup_only_touches_recorded_collections(output):
    path = output / "collections.json"
    host = "http://qdrant.invalid"
    run_id = "a" * 32
    saved = {sample: f"locomo_answers_{sample}_{run_id}" for sample in ("conv-30", "conv-31")}
    harness.write_json(path, {
        "run_id": run_id, "qdrant_sha256": harness.digest(host.encode()), "collections": saved,
    })
    registry = harness.Collections(path, host, ["conv-30", "conv-31", "conv-32"])
    client = Mock()
    client.collection_exists.side_effect = [True, False]
    client.delete_collection.return_value = True
    assert harness.cleanup_collections(client, registry.names.values()) == 1
    assert client.mock_calls == [
        call.collection_exists(saved["conv-30"]),
        call.delete_collection(saved["conv-30"]),
        call.collection_exists(saved["conv-31"]),
    ]
