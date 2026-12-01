# LoCoMo answers judged again by a stronger model

In the [first LoCoMo answer test](../locomo-answers/README.md), the same model,
`gpt-6-luna`, wrote and judged the answers. Here `gpt-6.2-sol` judges the same
saved answers with another rule. There is no new search, and there are no new
answers. The judging ran on 2026-12-01. The first result stays as published.

The question, the rules, the labels and the $15 cap were fixed before any paid
request of this test, but after the result of the first test was known. They
were recorded in a private file, so readers cannot check when they were set.

## Result: PASS

| Judge | A: default depth, LLM reranker | B: Decisions, depth 50 | B - A | McNemar p |
|---|---:|---:|---:|---:|
| `gpt-6-luna` (first test) | 67.66% | 69.94% | +2.27 points | 0.0055 |
| `gpt-6.2-sol` (this test) | 68.83% | 71.04% | +2.21 points | 0.0048 |

- The rule for a pass was the same as in the first test: at least 2.0 points and
  p < 0.05. The gain is close to that limit. All 1,540 questions have a verdict
  for both setups.
- The comparison by whole conversation is descriptive and not part of the rule.
  Its exact sign-flip test gives p = 0.0547. B is better in 7 conversations and
  worse in 3.
- The two judges agree on about 89% of the verdicts in each setup.
- The test cost $1.31. Two requests failed and worked on the next attempt. They
  have no token counts, so the total includes their full reserved cost.

This result no longer depends on one model that judges its own answers. Both
judges rated the same answers to the same questions, so this is not a new sample
of conversations. The evidence for other conversations is still suggestive, not
conclusive.

## How it was judged

- The judge sees the question, the reference answer and the answer. It does not
  see the setup. Identical answers to one question are judged once, which makes
  2,212 requests for 3,080 answers.
- An answer is correct if it includes every fact in the reference answer and
  does not contradict any of them. Extra details are allowed if they do not
  contradict the reference. The exact prompt is in `rejudge.py` and
  `settings.json`.
- The judge was first checked on 42 answers of setup B. One reader had labelled
  21 of them "judge too strict" (expected correct) and 21 "missing facts"
  (expected not correct). The full run needed agreement on at least 34. The judge
  agreed on 39: 18 of 21 and 21 of 21.

## Why some verdicts changed from correct to not correct

The second judge changed 74 verdicts in A and 75 in B from correct to not
correct, and 92 in each setup from not correct to correct. After the result was
known, one reader read all 64 distinct answers of the first kind in five of the
ten conversations. The reader used the question, the reference, the answer and
the judge's reason, but not the conversations. This analysis is exploratory and
does not change the result.

| Main cause | Answers |
|---|---:|
| A small difference in wording, emphasis or certainty | 27 (42%) |
| The reference adds a reason or context that the question does not ask for | 18 (28%) |
| A requested fact or detail is missing or different | 17 (27%) |
| The reference lists possible alternatives, and the judge required all of them | 2 (3%) |

- The judge applied "every fact in the reference answer" literally, also to
  facts that the question does not ask for. Category 3 (reasoning) was affected
  most: among its 146 distinct answers, 25 changed to not correct and none
  changed to correct.
- The check of 42 answers could not find this. The first judge had marked none
  of them as correct, so the check did not test whether the new judge rejects
  correct answers. It also had no answers from category 3, which was affected
  most (9 from category 1, 3 from category 2 and 30 from category 4).
- The total numbers of these changes are almost equal for A and B. In the five
  conversations that were read, there were more in B (42) than in A (34). The
  answers that changed to correct were not read.
- Do not use 68.83% and 71.04% as exact measures of answer quality. A later test
  should ask only for the facts that the question needs, accept a valid
  alternative, and check the judge on answers that the first judge accepted and
  rejected, from all categories. These answers should not be judged again with
  a changed rule to look for a better result.

## Recompute the statistics (free)

You need Python 3.10 or newer, and no packages, API key or dataset. Run this
from the repository root:

```bash
python -B benchmarks/locomo-rejudge/recompute.py
```

All numbers in the output match `result.md`, which also has some details of the
run.

You cannot run the judge again from this repository. `rejudge.py` needs the
generated answers of the first test, and they are not published. A new run of
the first test gives other answers, and they do not fit the fixed labels and
number of requests.

## Files

| File | Content |
|---|---|
| `rejudge.py` | The script that made the requests, unchanged. Its hash is part of the settings hash. |
| `test_rejudge.py` | Its offline tests. They need the 3.6.0 source snapshot that the README of the first test describes. |
| `settings.json` | The settings, the prompt and the settings hash |
| `labels.json` | The 42 labels of the check (question keys and expected verdicts). `rejudge.py` checks their SHA-256. |
| `check.json` | The result of the check |
| `verdicts.jsonl.gz` | One record per question: the verdicts of both judges for both setups, whether the answers are the same, and the label |
| `usage.json` | Totals only: requests, HTTP statuses, failed attempts, tokens and cost |
| `result.md` | The output of the original scoring step |
| `recompute.py` | Recomputes the result from the two data files |
| `export_evidence.py` | Made the two data files from the private run. It needs the private files. |
| `test_recompute.py` | Offline tests for the last two scripts |

The generated answers, the dataset text and the judge's reasons are not
published. The [LoCoMo repository](https://github.com/snap-research/locomo) has a
CC BY-NC 4.0 licence file, and answers and reasons can repeat dataset text. The
private request log is also left out. Its ids are hashes of the answers, its
order follows these hashes, and its token counts show the answer lengths.
Together, they could help to guess short answers. Readers can check the
statistics of the verdicts and see the total cost, but they cannot check single
requests or judge the same answers again.

## Limits

- Both judges are OpenAI models, and `gpt-6.2-sol` is not a dated model version.
- The test uses the same 10 public English conversations, and it has no
  unanswerable questions. The models may have seen LoCoMo in training.
- Each answer was judged successfully once. The p values do not measure how much
  the judge varies.
- The judge does not see the conversations. It cannot check extra details, and
  it cannot correct wrong reference answers.
- One person wrote the labels of the check and the causes above. Some causes are
  close calls, and the shares can differ in the five conversations that were
  not read.
- The other limits of the first test also apply. The depth and the reranker
  changed together, and errors in the temporal retriever cannot be ruled out.
