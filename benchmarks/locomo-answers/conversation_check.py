"""Compare the two setups by whole conversation (a check added after the run).

Reads results.jsonl.gz next to this file. It uses only the standard library
and needs no dataset. The exact sign-flip test swaps A and B in whole
conversations, so it does not treat questions from one conversation as
independent.
"""

import gzip
import itertools
import json
from pathlib import Path

latest = {}
with gzip.open(Path(__file__).with_name("results.jsonl.gz"), "rt", encoding="utf-8") as lines:
    for line in lines:
        row = json.loads(line)
        latest[tuple(row["key"])] = row

counts = {}
for (conversation, _), row in latest.items():
    if row["valid"]:
        a, b = row["arms"]["A"]["strict"], row["arms"]["B"]["strict"]
        count = counts.setdefault(conversation, [0, 0, 0])
        count[0] += 1
        count[1] += a and not b
        count[2] += b and not a

print("| Conversation | Questions | Only A | Only B | B - A (points) |")
print("|---|---:|---:|---:|---:|")
for conversation, (total, only_a, only_b) in sorted(counts.items()):
    print(f"| {conversation} | {total} | {only_a} | {only_b} | {100 * (only_b - only_a) / total:+.2f} |")

differences = [only_b - only_a for _, only_a, only_b in counts.values()]
observed = abs(sum(differences))
flips = [
    abs(sum(sign * difference for sign, difference in zip(signs, differences, strict=True)))
    for signs in itertools.product((1, -1), repeat=len(differences))
]
p_value = sum(flip >= observed for flip in flips) / len(flips)
print(f"\nExact two-sided sign-flip test over {len(flips)} assignments: p = {p_value:.4f}")
