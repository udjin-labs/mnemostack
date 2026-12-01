# LoCoMo answers rejudged

Settings hash `6cf00de60611e30fddf8dd3c010559804058d87307ca1ed832ba121a1bce8cc8`.

## Check

Attempted 42/42 jobs in 42 attempts. Valid verdicts 42/42.
Agreement 39/42.
Expected true agreement 18/21.
Expected false agreement 21/21.
Failures by code {}.
Successful requests without usage 0.
Cumulative attempt seconds 108.94. Attempts without timing 0.
Check cost $0.024468. Spent $0.024468.
Projected total $1.478275.

## Paired comparison

**PASS**. Verdicts for both setups on **1540/1540** questions.

A correct **1060/1540 (68.83%)**. B correct **1094/1540 (71.04%)**.

| Both correct | Only A | Only B | Neither correct |
| ---: | ---: | ---: | ---: |
| 1008 | 52 | 86 | 394 |

B − A **+2.2078** percentage points. Exact two-sided McNemar p = **0.004786266356**.

### By category

| Category | Valid pairs | A correct | B correct | B − A (points) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 282/282 | 105/282 (37.23%) | 120/282 (42.55%) | +5.3191 |
| 2 | 321/321 | 247/321 (76.95%) | 250/321 (77.88%) | +0.9346 |
| 3 | 96/96 | 33/96 (34.38%) | 32/96 (33.33%) | -1.0417 |
| 4 | 841/841 | 675/841 (80.26%) | 692/841 (82.28%) | +2.0214 |

### By conversation

| Conversation | Valid pairs | A correct | B correct | B − A (points) |
| --- | ---: | ---: | ---: | ---: |
| conv-26 | 152/152 | 103/152 (67.76%) | 113/152 (74.34%) | +6.5789 |
| conv-30 | 81/81 | 57/81 (70.37%) | 60/81 (74.07%) | +3.7037 |
| conv-41 | 152/152 | 108/152 (71.05%) | 115/152 (75.66%) | +4.6053 |
| conv-42 | 199/199 | 127/199 (63.82%) | 136/199 (68.34%) | +4.5226 |
| conv-43 | 178/178 | 119/178 (66.85%) | 116/178 (65.17%) | -1.6854 |
| conv-44 | 123/123 | 88/123 (71.54%) | 91/123 (73.98%) | +2.4390 |
| conv-47 | 150/150 | 115/150 (76.67%) | 113/150 (75.33%) | -1.3333 |
| conv-48 | 191/191 | 143/191 (74.87%) | 146/191 (76.44%) | +1.5707 |
| conv-49 | 156/156 | 97/156 (62.18%) | 95/156 (60.90%) | -1.2821 |
| conv-50 | 158/158 | 103/158 (65.19%) | 109/158 (68.99%) | +3.7975 |

Descriptive exact two-sided sign-flip p = **0.0546875** over conversation-level differences in correct counts.

## Agreement with the first judge

| Setup | Agreement on available verdicts | Strict false → true | Strict true → false | Missing |
| --- | ---: | ---: | ---: | ---: |
| A | 1374/1540 (89.22%) | 92 | 74 | 0 |
| B | 1373/1540 (89.16%) | 92 | 75 | 0 |

## Failures and spending

| Code | Failed attempts | Jobs without a verdict (last code) |
| --- | ---: | ---: |
| judge_request_failed | 2 | 0 |

Metered spending **$1.305996** across 2214 requests. Reported tokens 329,485 input and 60,272 output. Requests without token counts 2.

2214 attempts took 5145.56 cumulative seconds across workers. Attempts without timing 0.
