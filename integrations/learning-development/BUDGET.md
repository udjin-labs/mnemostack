# Shared background Learning call budget

Opt-in daily cap on background Learning API calls, shared by all local clients and processes of one owner
that point at the same ledger file. Code: `src/mnemostack/learning/_learning_budget.py`, used by
`src/mnemostack/learning/openai.py`.

## Usage

Set both variables in the environment of every client that should share the cap:

- `MNEMOSTACK_LEARNING_BUDGET_PATH`: absolute path of a private ledger file in an existing directory owned by
  the user. A `<path>.lock` file is created next to it. Both files are created with mode 0600.
- `MNEMOSTACK_LEARNING_DAILY_CALLS`: calls per UTC day, 1 to 100000.

With neither set the budget is inactive and nothing changes. There is no default limit.

Status: `python -m mnemostack.learning._learning_budget` prints JSON with `active`, `state`, `day`, `limit`,
`reserved`, `remaining`, `denied` and `next_rollover`. It never prints keys, prompts or replies.

## Behaviour

- Each background OpenAI Responses request (`OpenAIResponsesEvaluator.__call__` and `_worker_call`) reserves
  one call under an exclusive file lock before any network connection. The reservation is charged whatever
  the request returns, including connect failures. A caller-level retry reserves again.
- Interactive prompt-time application (`OpenAIResponsesEvaluator.interactive`) is never charged or refused.
- Denied requests make no network request and return empty text, like other failures. The usage outcome
  carries a fixed reason:
  - `daily_cap_reached`: the day's limit is spent; the denial count is recorded in the ledger.
  - `budget_unavailable`: the ledger or lock is unsafe (not a regular file, wrong owner, group or other
    permissions), locked for more than 10 s, or not writable.
  - `budget_misconfigured`: only one variable is set, the path is relative or its directory is missing, or the
    limit is out of range.
- The ledger holds only `schema`, the UTC `day`, `reserved` and `denied`. A new UTC day starts from zero. An
  unreadable ledger counts as a spent day until the UTC rollover (fail closed).
- User tasks are not blocked: callers already treat an empty background reply as a held or skipped attempt.

## Boundaries

- Only the OpenAI Responses evaluator is capped. Ollama and other evaluators are not.
- The cap counts calls, not tokens or money. Subscription and API calls are not separated.
- No caller requeues on `daily_cap_reached` specifically. Queued work is retried only where a caller already
  retries empty or held attempts; `next_rollover` tells the owner when the budget returns.
- Not included from upstream: per-tuner caps, the idle-user gate, the five-hour rate-limit pause, the Codex
  allowance gate and the single in-flight call lock. Each needs data or provider handling that Mnemostack does
  not have in this path.
- Windows uses `msvcrt` byte locking and skips the owner and mode check. Only Linux (WSL) was checked.
- Verified by one offline check: 8 processes, 80 reservations, limit 25, exactly 25 granted and 55 denials
  recorded; a denied background call made no request; an interactive call was not charged; rollover to a new
  UTC day restarts the count. No real model request was made.

## Attribution

Adapted from [ReflexioAI/reflexio](https://github.com/ReflexioAI/reflexio) at revision
`edeba1e87b15c7b16f914d69749156bf714b4cb1`, file
`reflexio/server/services/local_offline_tuner/gates.py`. Licence: Apache-2.0, checked from the repository
LICENSE at that revision; no NOTICE file at that revision. Mnemostack is Apache-2.0.

Reused design and code shape: a JSON ledger of charged calls per UTC day, charged at dispatch, written
atomically under a file lock, shared across processes, with strict parsing and a spent day on any unreadable
ledger; an advisory status read separate from the guaranteed charge.

Modifications: the third-party `filelock` package is replaced with stdlib `fcntl` and `msvcrt`; per-tuner
counters and fixed caps (10 subscription, 50 API) are replaced with one owner-wide counter and an explicit
limit from the environment; the ledger lives at an explicit private path instead of beside a SQLite database;
denial counts are added; the pause, idle, allowance and call-lock gates and the logging are removed.
Dependency check: stdlib only, no new dependency, Python 3.10+.
