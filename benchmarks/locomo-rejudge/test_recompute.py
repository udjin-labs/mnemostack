import gzip
import hashlib
import json

import export_evidence
import pytest
import recompute


def test_mcnemar_exact():
    assert recompute.mcnemar_exact(0, 0) == 1
    assert recompute.mcnemar_exact(2, 2) == 1
    assert recompute.mcnemar_exact(0, 3) == 0.25
    assert recompute.mcnemar_exact(3, 0) == 0.25


def test_sign_flip_exact():
    assert recompute.sign_flip_exact([]) == 1
    assert recompute.sign_flip_exact([1, 2, 0]) == 0.5
    assert recompute.sign_flip_exact([1, -2, 0]) == 1


@pytest.mark.parametrize(
    ("n", "n_only_b", "p_value", "expected"),
    [
        (1000, 20, 0.01, "PASS"),
        (1000, 19, 0.01, "FAIL"),
        (1000, 20, 0.049, "PASS"),
        (1000, 20, 0.05, "FAIL"),
        (980, 20, 0.01, "PASS"),
        (979, 20, 0.01, "INCONCLUSIVE"),
    ],
)
def test_verdict_limits(n, n_only_b, p_value, expected):
    assert recompute.verdict(1000, n, 0, n_only_b, p_value) == expected


def test_missing_verdict():
    rows = [
        {
            "correct": {"A": True, "B": None},
            "first_judge_strict": {"A": False, "B": False},
            "check_expected": False,
        },
        {
            "correct": {"A": False, "B": False},
            "first_judge_strict": {"A": True, "B": False},
            "check_expected": False,
        },
        {
            "correct": {"A": None, "B": True},
            "first_judge_strict": {"A": False, "B": True},
            "check_expected": True,
        },
    ]
    assert recompute.paired_counts(rows) == {(False, False): 1}
    assert recompute.check_lines(rows) == [
        "Check agreement 2/3",
        "Expected true agreement 1/1",
        "Expected false agreement 1/2",
    ]
    assert list(recompute.first_judge_lines(rows))[1:] == [
        "A | 0/2 (0.00%) | 1 | 1 | 1",
        "B | 2/2 (100.00%) | 0 | 0 | 1",
    ]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def private_run(tmp_path, monkeypatch):
    monkeypatch.setattr(export_evidence, "QUESTION_COUNT", 2)
    monkeypatch.setattr(export_evidence, "JOB_COUNT", 3)
    monkeypatch.setattr(export_evidence, "LABEL_COUNT", 1)

    first = tmp_path / "first.jsonl"
    private = tmp_path / "private"
    private.mkdir()
    answer = "planted answer café"
    reason = "planted reason"
    early, late = ["conv-26", 1], ["conv-26", 2]
    same_id = hashlib.sha256(b'[["conv-26", 2], "planted answer caf\xc3\xa9"]').hexdigest()
    distinct_id = hashlib.sha256(b'[["conv-26", 1], "other planted answer"]').hexdigest()
    write_jsonl(first, [
        {
            "key": late, "category": 2, "valid": True, "reason": reason,
            "arms": {"A": {"answer": answer, "strict": True}, "B": {"answer": answer, "strict": False}},
        },
        {
            "key": early, "category": 1, "valid": True,
            "arms": {
                "A": {"answer": answer, "strict": False},
                "B": {"answer": "other planted answer", "strict": True},
            },
        },
    ])
    (private / "labels.json").write_text(
        json.dumps([{"key": late, "expected_correct": False}]), encoding="utf-8"
    )

    def reserve(request_id, key, scope):
        return {
            "event": "reserve", "id": request_id, "sample": key[0], "qa_index": key[1],
            "scope": scope, "arm": "planted scope text",
        }

    charged = {"input_tokens": 5, "output_tokens": 2, "cost_nano": 30000}
    unmetered = {"input_tokens": None, "output_tokens": None, "cost_nano": 80000}
    scopes = [f"{same_id}:1", f"{distinct_id}:1", f"{same_id}:2"]
    ledger = [
        reserve(0, late, scopes[0]),
        reserve(1, early, scopes[1]),
        {"event": "charge", "id": 1, "status": 200, "missing_usage": False, **charged},
        {"event": "charge", "id": 0, "status": 503, "missing_usage": True, **unmetered},
        reserve(2, late, scopes[2]),
        {"event": "charge", "id": 2, "status": None, "missing_usage": False, **charged},
    ]
    write_jsonl(private / "ledger.jsonl", ledger)
    results = [
        {
            "key": early, "job_id": distinct_id, "attempt": 1, "valid": True,
            "correct": True, "reason": reason, "failure_code": None, **charged,
        },
        {
            "key": late, "job_id": same_id, "attempt": 1, "valid": False,
            "correct": None, "reason": None, "failure_code": "judge_request_failed", **unmetered,
        },
        {
            "key": late, "job_id": same_id, "attempt": 2, "valid": True,
            "correct": False, "reason": reason, "failure_code": None, **charged,
        },
    ]
    write_jsonl(private / "results.jsonl", results)
    secrets = [answer, "planted answer", reason, same_id, distinct_id, "planted scope text", *scopes]
    return private, first, ledger, results, secrets


def test_export_fields_and_determinism(tmp_path, private_run):
    private, first, _, _, secrets = private_run
    one, two = tmp_path / "one", tmp_path / "two"
    export_evidence.export_evidence(private, first, one)
    export_evidence.export_evidence(private, first, two)
    raw = (one / "verdicts.jsonl.gz").read_bytes()
    assert raw == (two / "verdicts.jsonl.gz").read_bytes()
    assert raw[4:8] == bytes(4)
    assert not raw[3] & 8
    decoded = gzip.decompress(raw).decode()
    assert all(secret not in decoded for secret in secrets)
    assert [json.loads(line) for line in decoded.splitlines()] == [
        {
            "key": ["conv-26", 1], "category": 1, "same_answer": False,
            "correct": {"A": None, "B": True}, "first_judge_strict": {"A": False, "B": True},
            "check_expected": None,
        },
        {
            "key": ["conv-26", 2], "category": 2, "same_answer": True,
            "correct": {"A": False, "B": False}, "first_judge_strict": {"A": True, "B": False},
            "check_expected": False,
        },
    ]


def test_export_usage_totals(tmp_path, private_run):
    private, first, ledger, results, secrets = private_run
    one, two = tmp_path / "one", tmp_path / "two"
    export_evidence.export_evidence(private, first, one)
    # Swap independent charges and move the other job's attempt after the retry.
    write_jsonl(private / "ledger.jsonl", [*ledger[:2], ledger[3], ledger[2], *ledger[4:]])
    write_jsonl(private / "results.jsonl", [*results[1:], results[0]])
    export_evidence.export_evidence(private, first, two)

    for directory in (one, two):
        assert {path.name for path in directory.iterdir()} == {"usage.json", "verdicts.jsonl.gz"}
    raw = (one / "usage.json").read_bytes()
    assert raw == (two / "usage.json").read_bytes()
    decoded = raw.decode()
    assert all(secret not in decoded for secret in secrets)
    expected = {
        "requests": 3,
        "missing_usage": 1,
        "input_tokens": 10,
        "output_tokens": 4,
        "cost_nano": 140000,
        "requests_by_status": {"200": 1, "503": 1, "none": 1},
        "failed_attempts_by_code": {"judge_request_failed": 1},
    }
    assert decoded == json.dumps(expected, sort_keys=True, indent=2) + "\n"
    assert list(recompute.request_lines(json.loads(decoded))) == [
        "Requests 3",
        "Failed attempts by code",
        "judge_request_failed | 1",
        "Requests without token counts 1",
        "Input tokens 10",
        "Output tokens 4",
        "Total cost $0.000140",
    ]


def test_export_rejects_wrong_job_count(tmp_path, monkeypatch, private_run):
    private, first, _, _, _ = private_run
    monkeypatch.setattr(export_evidence, "JOB_COUNT", 4)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="expected 4 jobs"):
        export_evidence.export_evidence(private, first, output)
    assert not output.exists()


def test_export_rejects_unmatched_charge(tmp_path, private_run):
    private, first, ledger, _, _ = private_run
    ledger[0]["scope"] = ledger[0]["scope"].replace(":1", ":3")
    write_jsonl(private / "ledger.jsonl", ledger)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="charge does not match a saved attempt"):
        export_evidence.export_evidence(private, first, output)
    assert not output.exists()


def test_export_rejects_reservation_without_charge(tmp_path, private_run):
    private, first, ledger, results, _ = private_run
    write_jsonl(private / "ledger.jsonl", ledger[:-1])
    write_jsonl(private / "results.jsonl", results[:-1])
    output = tmp_path / "output"
    with pytest.raises(export_evidence.ExportError, match="^incomplete private ledger$"):
        export_evidence.export_evidence(private, first, output)
    assert not output.exists()


def test_export_rejects_attempt_without_reservation_or_charge(tmp_path, private_run):
    private, first, ledger, _, _ = private_run
    write_jsonl(private / "ledger.jsonl", ledger[:-2])
    output = tmp_path / "output"
    with pytest.raises(export_evidence.ExportError, match="^incomplete private ledger$"):
        export_evidence.export_evidence(private, first, output)
    assert not output.exists()
