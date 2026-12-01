# Paired LoCoMo answer test: default reranker against Decisions

This test asks whether Decisions reranking with depth 50 gives better answers
than the default depth and reranker, with up to 25 memories for the answer. It
ran on 2026-12-01 with mnemostack 3.6.0.

The hypothesis, the pass rule, the question set and the spending cap were
fixed before the pilot. They were recorded in a private file, so readers cannot
check when they were set. The pilot printed no accuracy numbers.

## Result: PASS by the preset rule, with weaker support by conversation

| | A: default | B: Decisions, depth 50 |
|---|---:|---:|
| Strictly correct | 1,042 / 1,540 (67.66%) | 1,077 / 1,540 (69.94%) |
| Only this one correct | 58 | 93 |
| Reranking cost per question | $0.0003 | $0.0013 |

B is 2.27 percentage points better. The exact two-sided McNemar test gives
p = 0.0055. The rule for a pass was at least 2.0 points and p < 0.05. The gain
is close to that threshold. All 1,540 questions have a valid result in both
setups, and no request failed. The whole test cost $3.70. `result.md` has the
results per category, the token counts and the costs.

### Check by conversation, added after the run

McNemar treats the 1,540 questions as independent, but they come from 10
conversations. This check was added during review, after the result was known.
It is not part of the pass rule. An exact two-sided sign-flip test over whole
conversations gives p = 0.0547, just above 0.05. B is better in 6
conversations, worse in 3 and equal in 1. Three conversations (`conv-26`,
`conv-41` and `conv-42`) give 28 of the net 35 questions. The evidence for a
gain on other conversations is therefore suggestive, not conclusive.

| Conversation | Questions | Only A | Only B | B - A (points) |
|---|---:|---:|---:|---:|
| conv-26 | 152 | 3 | 14 | +7.24 |
| conv-30 | 81 | 2 | 2 | +0.00 |
| conv-41 | 152 | 2 | 9 | +4.61 |
| conv-42 | 199 | 7 | 17 | +5.03 |
| conv-43 | 178 | 11 | 10 | -0.56 |
| conv-44 | 123 | 5 | 9 | +3.25 |
| conv-47 | 150 | 7 | 5 | -1.33 |
| conv-48 | 191 | 6 | 5 | -0.52 |
| conv-49 | 156 | 10 | 12 | +1.28 |
| conv-50 | 158 | 5 | 10 | +3.16 |

## Setup

| | A | B |
|---|---|---|
| Candidates per retrieval arm | 20 (default) | 50 |
| Reranker | LLM reranker, up to 20 candidates | Decisions, up to 50 candidates |

Both setups use:

- the search and answer code of mnemostack 3.6.0, with the vector, native BM25
  and temporal arms and the full ranking pipeline;
- `text-embedding-3-small` embeddings, with each text embedded once for both;
- 3-message windows and the photo captions;
- up to 25 memories for the answer model (the product default is 15). In A, 4
  questions had 23 or 24;
- `gpt-6-luna` for the answers, the judge and the LLM reranker. Decisions also
  uses it;
- no query expansion.

The clock is set to one day after the last session of each conversation, so
that freshness works as it would at that time.

The judge uses the rubric of `locomo_single.py` and does not know which setup
wrote an answer. When both setups give the same answer, it is judged once and
the verdict counts for both (868 questions). Failed requests are never counted
as wrong answers.

The questions are the 1,540 LoCoMo questions of categories 1 to 4 with a
reference answer. The pilot used `conv-30` (81 questions). Its results count
in the total, because no setting covered by the settings hash changed after it. The number of
workers is not part of the hash.

## Files

| File | Content |
|---|---|
| `locomo_answers.py` | The script that produced the results, unchanged. The settings hash in every record covers it. |
| `test_locomo_answers.py` | Its offline tests |
| `experiment.json` | The settings and their hash |
| `pilot.json` | The pilot report that allowed the full run |
| `results.jsonl.gz` | One record per question: the verdicts, memory ids, timing, and tokens and costs per request kind. The generated answers are removed. |
| `ledger.jsonl.gz` | Every request with its reserved cost, tokens, final cost and HTTP status |
| `result.md` | The output of `--mode score` |
| `conversation_check.py` | The check by conversation. It needs only Python and `results.jsonl.gz`. |

`locomo10.json` is not included. The script used the file with SHA-256
`79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`. The
[LoCoMo repository](https://github.com/snap-research/locomo) has a CC BY-NC 4.0
licence file. For this reason the dataset text and the generated answers are
not published here. Questions are named by their conversation and their index
in its `qa` list.

## Recompute the statistics (free)

Run this from the repository root, in a Python environment with mnemostack
installed. It needs no API key and no Qdrant.

```bash
bash benchmarks/download_locomo.sh
echo "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  benchmarks/datasets/locomo10.json" | sha256sum -c -
```

Stop if the check does not print `OK`. On macOS without `sha256sum`, use
`shasum -a 256 -c -`. The download script gets the latest
upstream file and keeps an existing one, so the dataset can differ.

```bash
cd benchmarks/locomo-answers
gunzip -k results.jsonl.gz ledger.jsonl.gz
mkdir -p src-3.6.0
git -C ../.. archive v3.6.0 src | tar -x -C src-3.6.0
PYTHONPATH=src-3.6.0/src python -B locomo_answers.py --mode score
git diff --exit-code result.md
python -B conversation_check.py
```

`git diff` prints nothing when the result is the same. The last command prints
the table and the p value of the check by conversation.

## Run the test again (paid)

Start again from the repository root. Use an empty directory next to this one, so that the saved results and the
saved spending do not count. Set `OPENAI_API_KEY`, and set `LOCOMO_QDRANT_URL`
to a Qdrant 1.20 or newer server. The script creates its own collections, and
`--mode cleanup` deletes only those. It refuses any request that could take
the total above $8 at the prices in the script. Check the current prices first:
if they are higher, the real cost can be above $8.

```bash
bash benchmarks/download_locomo.sh
echo "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  benchmarks/datasets/locomo10.json" | sha256sum -c -
```

Stop here if the check does not print `OK`. With another dataset, the paid run
is not a repeat of this test.

```bash
mkdir -p benchmarks/locomo-answers-rerun/src-3.6.0
cp benchmarks/locomo-answers/locomo_answers.py benchmarks/locomo-answers-rerun/
cd benchmarks/locomo-answers-rerun
git -C ../.. archive v3.6.0 src | tar -x -C src-3.6.0
export PYTHONPATH=src-3.6.0/src
python -B locomo_answers.py --mode pilot
# Repeat until it prints "0 eligible for another attempt".
python -B locomo_answers.py --mode full --workers 16
python -B locomo_answers.py --mode score
python -B locomo_answers.py --mode cleanup
```

If something fails:

- Each run of `pilot` or `full` tries a pending question once, and each question
  has at most 3 attempts in total. Run the same mode again to retry failed
  questions. `score` refuses to run while a question has attempts left.
- `full` starts only when every pilot question was tried, at most 2% of them
  failed, every successful pilot request reported its token usage, and the
  projected total is within the cap. If token usage is missing, running the
  pilot again does not help.
- Exit code 3 means that the script stopped to protect the cap: a request could
  go above it, the cap was already reached, or a request cost more than its
  reserved amount. If the total is still below the cap, you can run the same mode
  again. While questions have attempts left, there is no score.
- Run `--mode cleanup` when you stop for any reason. Do not delete
  `collections.json` before that, because it names the collections to delete.

Model output can change between runs, so the numbers can differ. The published
pilot used 8 workers, and the full run used 16.

## Limits

- Each setup answered each question once. The answers and verdicts were not
  repeated, so the p values do not measure how much the models vary between runs.
- The questions come from only 10 conversations (see the check above).
- `gpt-6-luna` is not a dated model version, so it can change over time.
- Both setups gave the answer model up to 25 memories. The gain with the product
  default of 15, or with another request limit, was not measured.
- The test changes the depth and the reranker together. It does not show how
  much each one adds.
- A [second judge](../locomo-rejudge/README.md) gave almost the same gain on the
  same answers. It does not change this result.
- The same model wrote and judged the answers. This can affect the scores and
  the comparison.
- LoCoMo is public, so the models may have seen it in training.
- The test is in English only. It has no unanswerable questions (category 5).
- The judge's reasons and full replies were not saved. Without the generated
  answers, nobody can check the verdicts by judging the same answers again.
- The script rejects an answer when the reranker fails, but not when a retriever
  fails and the search continues without it. In the 3,080 main searches (1,540
  questions in two setups), `degraded` has no failure tag. Its only tag is
  `temporal:no_parse`, which means that the temporal retriever found no time
  expression in the question. This does not prove that every retriever worked:
  - The temporal retriever of 3.6.0 catches its own store errors and only logs
    them, and the script turned logging off. The records cannot rule out such
    errors in the 289 questions per setup without this tag.
  - The script does not track searches that the answer generator starts itself.
  The script is not changed, because its hash is part of every record. In a new
  run, the `degraded` tags cannot show these errors either. To see the
  errors of the temporal retriever, turn logging on in the script. This changes
  the settings hash. The logs can contain error text from the model provider, so
  check them before you share them.
- The partial counts in `result.md` include 2 answers per setup that the judge
  also marked as correct. Without them, the counts are 361 for A and 350 for B.
  This does not affect the strict counts, the p values or the result.
- The per-arm times in the records are not a fair speed comparison. A always
  ran before B, and the questions ran in parallel.
- The result cannot be compared with the 82.9% in the main README. That run
  used other embeddings, another answer model and another judge. This test
  gives no evidence for it.
