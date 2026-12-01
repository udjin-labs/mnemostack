# Paired LoCoMo answer results

**PASS**

Valid pairs **1540/1540**. Settings hash `c14956a951338675d2ab9382c805b4b4f928c035f8b775a77384f4823ff41d39`.

| Arm | Strictly correct | Partial |
| --- | ---: | ---: |
| A | 1042/1540 (67.66%) | 363/1540 (23.57%) |
| B | 1077/1540 (69.94%) | 352/1540 (22.86%) |

| Both correct | Only A | Only B | Neither |
| ---: | ---: | ---: | ---: |
| 984 | 58 | 93 | 405 |

Strict B − A **+2.2727 percentage points**. Exact two-sided McNemar p = **0.00548246878576**.

| Category | Valid pairs | A strictly correct | B strictly correct |
| --- | ---: | ---: | ---: |
| 1 | 282 | 98/282 (34.75%) | 116/282 (41.13%) |
| 2 | 321 | 249/321 (77.57%) | 254/321 (79.13%) |
| 3 | 96 | 48/96 (50.00%) | 48/96 (50.00%) |
| 4 | 841 | 647/841 (76.93%) | 659/841 (78.36%) |

## Failures

| Reason | Questions without a valid result | Failed attempts |
| --- | ---: | ---: |
| None | 0 | 0 |

## Cost and time

Total metered spend **$3.698442**.

| Arm | Request kind | Requests | Missing usage | Input tokens | Output tokens | Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | answer | 1575 | 0 | 4855776 | 127196 | $0.549176 |
| A | judge | 672 | 0 | 49104 | 74208 | $0.042014 |
| A | llm_reranker | 1540 | 0 | 2335436 | 444238 | $0.455663 |
| B | answer | 1574 | 0 | 4953852 | 129708 | $0.560239 |
| B | decisions | 1540 | 0 | 19907904 | 0 | $1.990790 |
| B | judge | 672 | 0 | 49483 | 74754 | $0.042325 |
| shared | indexing | 51 | 0 | 992627 | 0 | $0.019853 |
| shared | judge | 868 | 0 | 55625 | 64910 | $0.038018 |
| shared | query_embedding | 1529 | 0 | 18243 | 0 | $0.000365 |

1540 recorded attempts took 18019.23 cumulative question seconds across workers. Mean 11.70 s and p95 16.32 s per attempt.
