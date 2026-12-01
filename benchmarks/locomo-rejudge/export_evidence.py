"""Export the public evidence from the private LoCoMo rejudge files."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ARMS = ("A", "B")
QUESTION_COUNT = 1540
JOB_COUNT = 2212
LABEL_COUNT = 42
FAILURE_CODES = {
    "attempt_interrupted",
    "judge_invalid_json",
    "judge_invalid_reply",
    "judge_request_failed",
    "judge_secret_in_reply",
}
METER_FIELDS = ("input_tokens", "output_tokens", "cost_nano")


class ExportError(ValueError):
    """An evidence validation error safe to show on the command line."""


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load_questions(path):
    questions = {}
    jobs = {}
    by_key = {}
    for row in read_jsonl(path):
        if row["valid"] is not True:
            continue
        key = tuple(row["key"])
        conversation, index = key
        if (
            not re.fullmatch(r"conv-[0-9]+", conversation)
            or type(index) is not int
            or index < 0
            or type(row["category"]) is not int
            or key in questions
        ):
            raise ExportError("invalid saved question")
        questions[key] = row
        by_key[key] = {}
        for arm in ARMS:
            saved = row["arms"][arm]
            answer = saved["answer"]
            if not isinstance(answer, str) or type(saved["strict"]) is not bool:
                raise ExportError("invalid saved answer")
            # Match rejudge.py's make_jobs, including JSON spacing and UTF-8.
            job_id = hashlib.sha256(json.dumps([key, answer], ensure_ascii=False).encode()).hexdigest()
            jobs[job_id] = key
            by_key[key][arm] = job_id

    if len(questions) != QUESTION_COUNT:
        raise ExportError(f"expected {QUESTION_COUNT} questions")
    if len(jobs) != JOB_COUNT:
        raise ExportError(f"expected {JOB_COUNT} jobs")
    return questions, jobs, by_key


def load_labels(path, questions):
    labels = {}
    for row in json.loads(path.read_bytes()):
        key = tuple(row["key"])
        expected = row["expected_correct"]
        if key not in questions or key in labels or type(expected) is not bool:
            raise ExportError("invalid check label")
        labels[key] = expected
    if len(labels) != LABEL_COUNT:
        raise ExportError(f"expected {LABEL_COUNT} labels")
    return labels


def load_attempts(path, jobs):
    attempts = {}
    latest = {}
    for row in read_jsonl(path):
        job_id = row["job_id"]
        previous = latest.get(job_id)
        valid, correct, failure = row["valid"], row["correct"], row["failure_code"]
        if (
            jobs.get(job_id) != tuple(row["key"])
            or type(row["attempt"]) is not int
            or row["attempt"] != (previous["attempt"] + 1 if previous else 1)
            or (previous and previous["valid"])
            or type(valid) is not bool
            or (valid and (type(correct) is not bool or failure is not None))
            or (not valid and (correct is not None or failure not in FAILURE_CODES))
        ):
            raise ExportError("invalid saved attempt")
        attempts[job_id, row["attempt"]] = row
        latest[job_id] = row
    return attempts, {job_id: row["correct"] for job_id, row in latest.items()}


def load_usage(path, attempts):
    pending = {}
    next_id = 0
    matched = set()
    usage = {
        "requests": 0,
        "missing_usage": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_nano": 0,
        "requests_by_status": Counter(),
        "failed_attempts_by_code": Counter(),
    }
    for row in read_jsonl(path):
        request_id = row["id"]
        if row["event"] == "reserve" and request_id == next_id:
            pending[request_id] = row
            next_id += 1
            continue
        if row["event"] != "charge" or request_id not in pending:
            raise ExportError("invalid ledger event")

        reserve = pending.pop(request_id)
        job_id, _, attempt_text = reserve["scope"].partition(":")
        if not re.fullmatch(r"[1-9][0-9]*", attempt_text):
            raise ExportError("invalid ledger scope")
        attempt = int(attempt_text)
        key = (reserve["sample"], reserve["qa_index"])
        attempt_key = job_id, attempt
        saved = attempts.get(attempt_key)
        if (
            saved is None
            or attempt_key in matched
            or tuple(saved["key"]) != key
            or any(saved[field] != row[field] for field in METER_FIELDS)
        ):
            raise ExportError("charge does not match a saved attempt")
        if (
            (row["status"] is not None and type(row["status"]) is not int)
            or type(row["missing_usage"]) is not bool
            or type(row["cost_nano"]) is not int
            or any(row[field] is not None and type(row[field]) is not int for field in METER_FIELDS[:2])
        ):
            raise ExportError("invalid ledger charge")

        matched.add(attempt_key)
        usage["requests"] += 1
        usage["missing_usage"] += row["missing_usage"]
        for field in METER_FIELDS:
            usage[field] += row[field] or 0
        status = row["status"]
        usage["requests_by_status"]["none" if status is None else str(status)] += 1
        if saved["failure_code"] is not None:
            usage["failed_attempts_by_code"][saved["failure_code"]] += 1

    if pending or len(matched) != len(attempts):
        raise ExportError("incomplete private ledger")
    return usage


def write_gzip(path, rows):
    with path.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as zipped:
        for row in rows:
            zipped.write(json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n")


def export_evidence(private_dir, first_run_results, output_dir):
    questions, jobs, by_key = load_questions(first_run_results)
    labels = load_labels(private_dir / "labels.json", questions)
    attempts, correct = load_attempts(private_dir / "results.jsonl", jobs)
    usage = load_usage(private_dir / "ledger.jsonl", attempts)

    verdicts = []
    for key, row in sorted(questions.items()):
        ids = by_key[key]
        verdicts.append({
            "key": key,
            "category": row["category"],
            "same_answer": row["arms"]["A"]["answer"] == row["arms"]["B"]["answer"],
            "correct": {arm: correct.get(ids[arm]) for arm in ARMS},
            "first_judge_strict": {arm: row["arms"][arm]["strict"] for arm in ARMS},
            "check_expected": labels.get(key),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    write_gzip(output_dir / "verdicts.jsonl.gz", verdicts)
    (output_dir / "usage.json").write_bytes(json.dumps(usage, sort_keys=True, indent=2).encode() + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_dir", type=Path)
    parser.add_argument("first_run_results", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        export_evidence(args.private_dir, args.first_run_results, args.output_dir)
    except ExportError as error:
        parser.exit(1, f"Export failed: {error}\n")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Export failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
