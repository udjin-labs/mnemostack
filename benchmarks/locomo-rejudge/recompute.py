"""Recompute the LoCoMo second-judge report from public evidence."""

import gzip
import itertools
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ARMS = ("A", "B")


def mcnemar_exact(only_a, only_b):
    discordant = only_a + only_b
    tail = sum(math.comb(discordant, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, (2 * tail) / (1 << discordant))


def sign_flip_exact(differences):
    observed = abs(sum(differences))
    extreme = sum(
        abs(sum(sign * value for sign, value in zip(signs, differences, strict=True))) >= observed
        for signs in itertools.product((-1, 1), repeat=len(differences))
    )
    return extreme / (1 << len(differences))


def verdict(total, n, only_a, only_b, p_value):
    if 100 * (total - n) > 2 * total:
        return "INCONCLUSIVE"
    if n and 100 * (only_b - only_a) >= 2 * n and p_value < 0.05:
        return "PASS"
    return "FAIL"


def paired_counts(rows):
    counts = Counter()
    for row in rows:
        a, b = (row["correct"][arm] for arm in ARMS)
        if a is not None and b is not None:
            counts[a, b] += 1
    return counts


def paired_summary(counts):
    both = counts[True, True]
    only_a, only_b = counts[True, False], counts[False, True]
    return counts.total(), both + only_a, both + only_b, only_b - only_a


def rate(count, total):
    return f"{count}/{total} ({100 * count / total:.2f}%)" if total else "0/0 (unavailable)"


def points(delta, n):
    return f"{100 * delta / n:+.4f}" if n else "unavailable"


def check_lines(rows):
    n = Counter()
    agreed = Counter()
    for row in rows:
        expected = row["check_expected"]
        if expected is not None:
            n[expected] += 1
            agreed[expected] += row["correct"]["B"] is expected
    return [
        f"Check agreement {agreed.total()}/{n.total()}",
        f"Expected true agreement {agreed[True]}/{n[True]}",
        f"Expected false agreement {agreed[False]}/{n[False]}",
    ]


def first_judge_lines(rows):
    yield "Setup | Agreement on available verdicts | Strict false to true | Strict true to false | Missing"
    for arm in ARMS:
        counts = Counter(
            (row["first_judge_strict"][arm], row["correct"][arm])
            for row in rows if row["correct"][arm] is not None
        )
        available = counts.total()
        agreed = counts[True, True] + counts[False, False]
        yield (
            f"{arm} | {rate(agreed, available)} | {counts[False, True]} | "
            f"{counts[True, False]} | {len(rows) - available}"
        )


def request_lines(usage):
    failed = usage["failed_attempts_by_code"]
    cost = Decimal(usage["cost_nano"]).scaleb(-9)
    yield f"Requests {usage['requests']}"
    yield "Failed attempts by code"
    yield from (f"{code} | {count}" for code, count in sorted(failed.items()))
    if not failed:
        yield "None | 0"
    yield f"Requests without token counts {usage['missing_usage']}"
    yield f"Input tokens {usage['input_tokens']:,}"
    yield f"Output tokens {usage['output_tokens']:,}"
    yield f"Total cost ${cost:.6f}"


def report_lines(rows, usage):
    yield from check_lines(rows)
    counts = paired_counts(rows)
    n, a, b, delta = paired_summary(counts)
    only_a, only_b = counts[True, False], counts[False, True]
    p_value = mcnemar_exact(only_a, only_b)
    yield f"n = {n}/{len(rows)}"
    yield f"A correct {rate(a, n)}"
    yield f"B correct {rate(b, n)}"
    yield "Both correct | Only A | Only B | Neither correct"
    yield f"{counts[True, True]} | {only_a} | {only_b} | {counts[False, False]}"
    yield f"B - A {points(delta, n)} percentage points"
    yield f"Exact two-sided McNemar p = {p_value:.12g}"
    yield verdict(len(rows), n, only_a, only_b, p_value)

    conversation_deltas = []
    for heading in ("Category", "Conversation"):
        groups = defaultdict(list)
        for row in rows:
            group = row["category"] if heading == "Category" else row["key"][0]
            groups[group].append(row)
        yield f"{heading} | Valid pairs | A correct | B correct | B - A (points)"
        for group, members in sorted(groups.items()):
            count, a, b, delta = paired_summary(paired_counts(members))
            yield f"{group} | {count}/{len(members)} | {rate(a, count)} | {rate(b, count)} | {points(delta, count)}"
            if heading == "Conversation":
                conversation_deltas.append(delta)
    yield f"Descriptive exact two-sided sign-flip p = {sign_flip_exact(conversation_deltas):.12g}"

    yield from first_judge_lines(rows)
    yield from request_lines(usage)


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main():
    directory = Path(__file__).resolve().parent
    verdicts = read_gzip(directory / "verdicts.jsonl.gz")
    usage = json.loads((directory / "usage.json").read_bytes())
    print("\n".join(report_lines(verdicts, usage)))


if __name__ == "__main__":
    main()
