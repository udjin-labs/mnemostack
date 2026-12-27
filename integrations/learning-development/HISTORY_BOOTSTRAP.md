# History bootstrap

`history_bootstrap.py` lets a fresh agent start from corrections the user already
made, so they need not be explained again. It replays a bounded, chronological
file of earlier human correction exchanges for ONE Codex project that is already
enrolled (`setup_universal.py enable`). Each row goes through the ordinary
`learn_from_exchange` path: the same extraction, personal scope gates,
revisions, withdrawals and secret screening as a live correction. There is no
lesson-specific filtering. It learns only into a NEW private sandbox, and the
live store is only read. A complete result can then be adopted into a fresh
live profile, after you approve its digest ([Adoption](#adoption-into-a-fresh-live-profile-opt-in)).

## One command

For a fresh enrolled Codex project, the whole flow takes one command and two yes/no answers. You find no
paths and copy no digests. It composes `rollout_history.py` (discovery) and the `apply`/`adopt` commands
below, and adds no learning logic:

```sh
RT='/ABS/RUNTIME'; L="$RT/integrations/learning-development"
# Preview (default): local counts only. No writes, network or model calls.
"$RT/venv/bin/python" -IB "$L/onboard_history.py" --bridge '/ABS/STATE/bridge.json' [--since 2026-11-01] [--limit 20]
# Interactive, on a real terminal, through your secret runner:
'/ABS/RUN_WITH_KEY' "$RT/venv/bin/python" -IB "$L/onboard_history.py" --bridge '/ABS/STATE/bridge.json' \
  --interactive [--since ...] [--limit ...] [--max-calls 200]
```

What `--interactive` does, in order:
1. Discovers the sessions (see ROLLOUT_HISTORY.md). It refuses before any spending unless the live
   project is a fresh adoption target (same checks as `adopt`) and there are rows to evaluate.
2. Explains the selected coverage, what was left out, the model and call cap, and exactly which masked
   fields are sent. Then it asks `[y/N]`. Anything but `y`/`yes`, including Enter or end of input,
   stops with nothing sent or written.
3. On yes, it checks the discovery token again, writes the rows to a private temporary file, and runs
   `apply` into a new sandbox. The rows file is removed when apply ends, even on failure. The sandbox
   goes in `${XDG_STATE_HOME:-~/.local/state}/mnemostack-bootstrap/` (`0700`) and is kept for review and restore.
4. Shows the row results, refusal counts and model calls, then each resulting active practice
   (scope and statement only, with non-printable characters blanked). It never shows evidence.
5. If the run is complete, it shows the adoption plan and asks `[y/N]` once for the whole plan. There
   are no per-rule approvals. On yes it runs `adopt` with that plan's digest and prints the `restore`
   command for the kept sandbox.

A long history can give more than 200 rows. The command then refuses before asking anything. Add
`--newest-rows N` to keep only the newest N rows; the left-out rows are counted
([ROLLOUT_HISTORY.md, Long histories](ROLLOUT_HISTORY.md#long-histories)).

Mixed histories (queued, `exec`, delegated or machine turns between yours) are refused by default.
`--direct-segments` uses only adjacent direct turns after the last excluded turn
([ROLLOUT_HISTORY.md](ROLLOUT_HISTORY.md#what-is-accepted)). Both confirmations restate that scope.
If no direct pair follows the last excluded turn, the command says why. It then takes three answers in one run:
1. `[y/N]` to analyze. Before any call, it plans the newest window of direct pairs within the 200-row limit,
   `--newest-rows` (an upper bound) and the whole run's `--max-calls`. The plan estimates about 1.5 calls per
   analyzed pair and keeps room for about 10 declarations at 3 calls each. With 279 pairs and the default cap
   of 200, it selects the newest 113 (about 170 calls for the analysis, 30 kept) and says that a rerun with
   `--max-calls 330` would cover the newest 200.

   It states the effective window, the older pairs not sent and why, the excluded turns (never sent), the
   model, the sent fields and these estimates with their risk: if the analysis needs more calls, fewer remain
   for declarations, and that step shows the real remainder and a resume command. It never sends more pairs
   than stated. If the cap leaves no room for even one pair, it stops before any call. The preview (without
   `--interactive`) shows the same `analysis_plan` and sends nothing.
2. One line of labels to declare practices (below). The analysis result itself is shown but never adopted.
3. `[y/N]` to adopt the resulting declarations, after you see their exact scopes.

`--max-calls` is one budget for the whole run. The declarations get what the analysis left, and every step
reports the calls spent.

### Reviewing an analysis: declare practices you still want today

An analysis sandbox is never adopted. Its practices come from direct pairs that excluded turns may have reversed.
You can still give a new agent the ones you want today by declaring them yourself:

```sh
'/ABS/RUN_WITH_KEY' "$RT/venv/bin/python" -IB "$L/onboard_history.py" --bridge '/ABS/STATE/bridge.json' \
  --interactive --review-analysis '/ABS/STATE_HOME/mnemostack-bootstrap/<analysis sandbox>' [--max-calls 200]
```

The analysis run continues into this step directly; the command above resumes it later.
1. The analysis sandbox must be your own complete `--direct-segments analysis` run of this project, with the
   same user scope and engine version (after an engine change, run a new analysis first). Its evidence logs must be byte-identical to its receipt: any later change
   refuses the review. The live project must be a fresh adoption target, and the bridge must have `learn_opening`.
2. Offered: only active, unrevised, unsuppressed practices with plain safe text, in two separate lists:
   - Project practices, declared only for this project.
   - Personal practices you explicitly declared for all your projects. The engine's own `origin` record
     must say `declared`. Inferred or unknown origin is never offered (`personal_not_explicitly_declared`).
     They keep that scope: never narrowed to the project, and a project practice is never promoted.

   Everything else is counted under `Not offered` by reason. Each offered practice is printed in full:
   statement, applies when, check, scope and exceptions (only those in the statement). No evidence is shown.
3. Each candidate shows the exact declaration that would be sent. Project ones read `From now on, in this
   project: <statement> Applies when: <conditions>.`; personal ones read `From now on, in all my projects:
   ...`. The fixed wording adds no lesson content and uses one closing mark per sentence. The list also shows
   the recipient model and the remaining call cap. Project candidates are labeled `P1`, `P2`, and
   all-project ones `A1`, `A2`.
4. One answer of labels (e.g. `P1,P3-4,A1`) selects them. Typing labels authorizes sending ONLY those exact
   declarations to your configured model and starting their checks. Nothing is selected by default. Enter or
   end of input declines; an unknown or out-of-range label declines. In both cases nothing is sent and the
   resume command is printed. If the selection needs more calls than remain, it stops before sending and
   prints the resume command with a sufficient `--max-calls`.
5. Just before sending, the review is checked again: a digest binds the verified analysis logs and receipt,
   every displayed field and scope, the exclusions and the exact live baseline. Any change refuses.
6. Each declaration goes through the engine's standard opening gates. An all-project declaration also goes
   through the engine's independent scope check. Each is learned into a NEW clean sandbox seeded from the fresh
   live baseline. Nothing from the analysis logs is imported.
7. Adoption is offered only when every change in the new sandbox is one of your declarations, learned in exactly
   the approved scope. That includes the engine's explicit-declaration `origin` in the personal log. If, for
   example, the scope check does not confirm all projects and the engine keeps a declaration project-only, the
   sandbox is kept and not adoptable. One `[y/N]` then adopts through the normal digest-bound `adopt`, and
   `restore` can undo it. Adopted personal practices go to your personal store, which every project bound to
   the same user scope reads. The analysis sandbox stays unadoptable.

`--interactive` needs a terminal on stdin and stdout, and `OPENAI_API_KEY` from your secret runner. The
lower-level `preview`, `apply`, `verify`, `adopt` and `restore` commands below are unchanged.

## Input

A UTF-8 JSONL file, at most 2 MiB and 200 non-blank rows, oldest first. Each row
has exactly these string keys. These are the `Exchange` fields plus `project`
and `ts`:

```json
{"project": "PROJECT_ID", "ts": "2026-11-02T10:00:00+00:00", "session_id": "SESSION", "turn_id": "TURN",
 "task": "previous user request", "action": "agent action", "outcome": "outcome", "correction": "user's correction",
 "author": "user"}
```

Opening rows: a session's first user request, only when the bridge has
`learn_opening` enabled (otherwise the file is refused). They go through the
engine's own `learn_from_opening`, in file order with the other rows. There is no action or outcome,
because nothing preceded the request:

```json
{"kind": "opening", "project": "PROJECT_ID", "ts": "2026-11-02T10:00:00+00:00", "session_id": "SESSION",
 "turn_id": "TURN", "task": "user's first request", "author": "user"}
```

Files without opening rows are read exactly as before. The engine keeps one
opening per session. A row whose turn is already in the live log is skipped as `already_recorded`.
Results for openings are counted as `opening_<status>`.

A row may carry `"segment": "tail"` or `"segment": "analysis"` (from `rollout_history.py
--direct-segments`). `apply` records the counts in the receipt. `adopt` refuses a sandbox with any
`analysis` row and shows `segmented_tail_rows` in its preview, which the approval digest covers.

The whole file is refused (exit 2, row number and reason only) for any of:
invalid JSON or keys, a non-string value, a `project` other than the bridge's
(foreign project), `author` other than `user`, an empty correction, an invalid
`session_id`/`turn_id`, a `ts` without a UTC offset, or a `ts` earlier than the
previous row. A repeated `(session_id, turn_id)` row is skipped and counted.
The engine still refuses oversized or secret-shaped rows individually.

## Usage

```sh
PY='/ABS/PYTHON'   # the interpreter that imports mnemostack
HB='/ABS/REPO/integrations/learning-development/history_bootstrap.py'
# From a package_runtime.py snapshot (README.md, "Private runtime snapshot"):
#   PY='/ABS/RUNTIME/venv/bin/python'
#   HB='/ABS/RUNTIME/integrations/learning-development/history_bootstrap.py'
# 1. Preview (default step): validation and counts only. No model call, no network, no write.
"$PY" -IB "$HB" preview --bridge '/ABS/STATE/bridge.json' --history '/ABS/history.jsonl'
# 2. Learn into a new sandbox (parent must exist, be yours and not writable by others).
'/ABS/RUN_WITH_KEY' "$PY" -IB "$HB" apply --bridge '/ABS/STATE/bridge.json' --history '/ABS/history.jsonl' \
  --sandbox '/ABS/PRIVATE/bootstrap-1' --learn-into-sandbox --max-calls 200
# 3. First-action availability: the engine's before_action for one unseen task, in the sandbox.
'/ABS/RUN_WITH_KEY' "$PY" -IB "$HB" verify --sandbox '/ABS/PRIVATE/bootstrap-1' --task-file '/ABS/task.txt' \
  [--arm control] [--show]
```

- `apply` needs the explicit `--learn-into-sandbox` flag and `OPENAI_API_KEY`
  in its environment. Use your secret runner. The key never goes into a file or argument.
  The judge is always the project's configured OpenAI model (`model`, token and
  timeout limits from the live engine config).
- Sandbox: `--sandbox` must not exist and must not overlap the engine root, the
  project or the bridge state. It gets `0700`, a copy of the live project's
  evidence log (and of the bound personal store's log), and the same
  `model`/`user_scope`/`infer_personal`/`adjudicator_model` settings. Trials stay off.
  Delete it yourself when done.
- Duplicates: rows whose turn is already in the live log are skipped
  (`already_recorded`) without a call. Existing practices are visible to the
  extraction, so a repeat is classified as a repeat or a revision, not a new practice.
- Withdrawals: the live store is authoritative. Each practice version learned
  in the sandbox is screened against every withdrawal in the live log with the
  engine's own re-admission prompt (16 pairs per call, 160 pairs at most). Unless
  every pair is judged `distinct`, it is withdrawn in the sandbox
  (`revival_blocked`). An unclear reply, an unscreened pair or an unavailable judge has the same effect.
- Cost bound: `--max-calls` (default 200, at most 1000) caps judge calls for
  learning and screening together. Each call is bounded by the engine's input limits
  and the configured `max_output_tokens`. When the budget runs out, the engine
  refuses the current row with no change, later rows are `not_processed`, and
  unscreened candidates are withdrawn.
- Output: JSON with counts per engine status, refusal reason codes, judge
  calls, token usage, and practice counts by scope and status. `verify` prints
  status and practice ids. It prints guidance text only with `--show`. No row
  content is printed or logged. The engine's own sandbox log holds the evidence, as in a live store.
- Exit codes: 0 done, 2 refused. A failure after the sandbox was created
  leaves it in place for inspection.

## Adoption into a fresh live profile (opt-in)

A finished `apply` writes `SANDBOX/receipt.json` (`0600`). It contains digests and counts only, with no text and no
plain user scope. It records:
- the project, the owner uid and a digest of the user scope;
- the bridge and the engine root;
- the engine fingerprint;
- the baseline, meaning digests of the live logs, config and `setups.json` exactly as copied;
- the resulting sandbox logs (size and digest);
- per-status counts and `complete`.

`complete` is false if the budget ran out, a row was not processed, the project was disabled, or a refusal was
an engine error (`judge_unavailable`, `judge_unparseable`, `store_busy`, `stale`, `invalid_input`, `turn_conflict`).

```sh
"$PY" -IB "$HB" adopt --bridge '/ABS/STATE/bridge.json' --sandbox '/ABS/PRIVATE/bootstrap-1'   # preview: digest
"$PY" -IB "$HB" adopt --bridge '/ABS/STATE/bridge.json' --sandbox '/ABS/PRIVATE/bootstrap-1' --approve DIGEST
"$PY" -IB "$HB" restore --bridge ... --sandbox ...            # preview: digest
"$PY" -IB "$HB" restore --bridge ... --sandbox ... --approve DIGEST
```

The preview is read only and makes no model call. It shows the event types and the byte counts that would
be appended. You approve the whole plan by its digest, never per lesson. Adoption is refused unless all of
these hold:
- The receipt is complete. Its project, bridge, engine root, owner and scope match the bridge, and the engine
  fingerprint is unchanged.
- The live profile is fresh and unchanged:
  - The live project log is empty or holds only the engine's `opening_seen` markers. An ordinary session writes
    one before anything is learned. It carries ids and digests, never a lesson, and no practice depends on it.
    Any other row (a practice, one-off, trial, withdrawal, decision or unknown row) refuses.
  - No learning is queued or running, and the newest marker is older than any learning worker can live (150
    seconds). Until then the command says to retry.
  - The personal log holds only `member` events binding this project.
  - `setups.json`, if present, enrolls exactly one project for the same scope.
  - The project config, `setups.json` and the personal log match the receipt baseline byte for byte. The
    project log begins with its baseline bytes and may only have gained markers since the run, from sessions that
    are not in the sandbox.
- Each sandbox log, up to the size in the receipt, matches the receipt digest and begins with the exact
  baseline bytes. Every appended event is engine-written (`engine` stamp), its `seq` numbers continue without gaps, and
  none is a `member` event. A `verify` run after `apply` is outside the receipt bound and is not adopted.

On approval, the plan is checked again under the engine's own project and personal locks. `adoption.json` is then
written in the sandbox, which allows one attempt per sandbox, and only the sandbox's appended
events are added to the live logs. Markers recorded since the run keep their bytes and place; the added events
follow them with `seq` continued, and nothing else in them changes. The approved digest covers these final bytes,
so a marker that arrives after the preview needs a new preview and a new approval. The project log goes first, as in the engine, and each log is fsynced and
verified. If any step fails, both logs are truncated back to their recorded sizes and verified. Configs,
bindings and enrollment are never written. Versions and withdrawals arrive exactly as the engine recorded
them in the sandbox.

`restore` undoes an adoption exactly, by truncating to the recorded sizes under the same locks. It works only
while the live logs are still exactly what the adoption produced. After any later recorded session, withdraw adopted
practices with the existing owner `revoke_practice` instead.

Adoption limits:
- Only profiles without experience. There is no merge into an existing history.
- If the lock or the second check fails, nothing is written and the sandbox stays usable: preview again.
- The two logs are not one atomic file write. Failure is handled by verified truncation under the lock.
  A crash between the two appends leaves `adoption.json` and partly extended logs. Stop the hooks and run
  `restore`, which refuses unless the logs are exactly the adopted bytes. Otherwise, inspect them using the
  sizes recorded in `adoption.json`.
- Diagnostics in the sandbox (`usage`, `refusals`) are not adopted.

## Limits

- To build the file from selected Codex CLI rollouts, see [ROLLOUT_HISTORY.md](ROLLOUT_HISTORY.md).
- `verify` shows that guidance is available. It does not show learning. Learning is shown only
  by the first relevant action on unseen tasks against a control (`--arm control`),
  with the implementation frozen first.
