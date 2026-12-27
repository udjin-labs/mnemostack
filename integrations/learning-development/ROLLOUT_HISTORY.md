# Rollout history adapter

`rollout_history.py` builds the `history_bootstrap.py` input file from Codex CLI
rollouts that you select explicitly, so you do not prepare it by hand. It is
local only. It makes no model call and no network access, and it never writes
to the engine, the project or the Codex profile.

## Usage

```sh
PY='/ABS/PYTHON'
RH='/ABS/REPO/integrations/learning-development/rollout_history.py'
# From a package_runtime.py snapshot (README.md, "Private runtime snapshot"):
#   PY='/ABS/RUNTIME/venv/bin/python'
#   RH='/ABS/RUNTIME/integrations/learning-development/rollout_history.py'
# Preview (default): counts and per-file reason codes only.
"$PY" -IB "$RH" preview --bridge '/ABS/STATE/bridge.json' \
  --rollout '/ABS/CODEX_HOME/sessions/YYYY/MM/DD/rollout-...-SESSION.jsonl' [--rollout ...]
# Write: only on request, to a new 0600 file in a private (0700) directory outside the project and live data.
"$PY" -IB "$RH" write --bridge '/ABS/STATE/bridge.json' --rollout '...' --output '/ABS/PRIVATE/history.jsonl'
# Then continue with HISTORY_BOOTSTRAP.md: preview, then apply into a sandbox.
```

Exit codes: 0 done; 2 when any file is rejected, nothing is exportable, or a
limit or path is refused. A rejected file refuses the whole selection, and
nothing is written.

## Discovery: no paths to find (packaged runtime)

With a runtime from `package_runtime.py`, the whole path from Codex history to a
learned sandbox takes four commands. You copy one token and type no rollout paths:

```sh
RT='/ABS/RUNTIME'; PY="$RT/venv/bin/python"; L="$RT/integrations/learning-development"
B='/ABS/STATE/bridge.json'
# 1. Find the newest eligible sessions of this project. Read only; prints counts and a selection token.
"$PY" -IB "$L/rollout_history.py" discover --bridge "$B" [--since 2026-11-01] [--limit 20]
# 2. Write that exact batch (same --since/--limit). Refused if any selected file changed since step 1.
"$PY" -IB "$L/rollout_history.py" write --bridge "$B" --selection TOKEN [--since ...] [--limit ...] \
  --output '/ABS/PRIVATE/history.jsonl'
# 3-4. history_bootstrap.py preview, then apply into a sandbox (HISTORY_BOOTSTRAP.md).
```

`preview --selection TOKEN` shows the same rows without writing. Explicit
`--rollout` paths still work as before. Use either `--rollout` or `--selection`, not both.

How discovery works:
- It reads only `CODEX_HOME/sessions/YYYY/MM/DD` of the bridge's own Codex home.
  The sessions directory must be yours, not shared and not a symlink. Day folders
  and files are entered only when they are real (never symlinks). Only names of
  the form `rollout-<time>-<uuid>.jsonl` are considered.
- It scans newest first. `--since` stops at older day folders. The date is compared with the
  folder date, which is a day-level filter. At most 5000 headers are screened (`scan_capped`).
- Each file's first line is screened by the bridge's interactive-origin check
  before any body is read. That check requires `source` `cli`, `originator` `codex-tui`, a
  `cwd` inside the project, and an owned single rollout of its session.
  Other sessions are only counted (`screened_out`). Their bodies are never read.
- Eligible files are parsed by the same reader as explicit paths (all checks
  above). The newest `--limit` (at most 20) accepted files are selected.
- Every omission is counted, never listed by content: `other_entries`
  (symlinks, other names), `screened_out`, `body_rejected` (by reason code) and
  `eligible_not_selected` (older than the selection). The output also shows
  `sessions_days_scanned`, `oldest_day_scanned`, and, per selected file, the day,
  turn count and size. `rows` gives the candidate row counts the batch would produce.
- The token is a digest of the project, the bridge, `--since`, `--limit`, and
  each selected file's relative path and content digest. Nothing is stored.
  `write`/`preview --selection` run the discovery again and require the same
  token. `rows` also checks each file's digest again. A session still in use changes
  its file and so its token: finish it, or narrow the selection with `--since`/`--limit`.
- No writes, network, model calls or engine access. Exit 2 when nothing eligible is selected.

## What is accepted

- Bridge: the enrolled Codex `bridge.json`, enabled, with `human_attribution`
  and `interactive_cli_only`. Without these the human attribution is ambiguous, so the run is refused.
- File: at most 20 absolute rollout paths, each at most 2 GiB, read as a stream (see
  [Long histories](#long-histories)). Each must be the single
  rollout of its session under the bridge's `CODEX_HOME/sessions/YYYY/MM/DD`,
  private and owned by you. Each session may appear only once.
- Origin and scope, from trusted metadata (the bridge's own
  `_interactive_cli` check): `session_meta` must have `source` `cli`,
  `originator` `codex-tui` and a `cwd` inside the project root. Every
  `turn_context` and repeated `session_meta` must stay inside it (otherwise
  `mixed_scope`). `codex exec`, IDE and subagent sessions and other projects are rejected.
- Turn origin. The session header alone does not prove that each turn is yours: a resumed session can
  contain queued, `exec`, delegated or agent-started turns. When a session carries native origin metadata
  (`task_started.turn_attribution`), a turn counts as yours only if all of these hold:
  - `turn_trigger` is `user`;
  - its `turn_id` and `root_turn_id` (in the attribution, `task_started` and `task_complete`) equal the
    turn's own id;
  - `parent_turn_id` and `initiating_agent_path` are null.

  Every other turn is excluded, with a reason code:
  - `trigger_queue`, `trigger_exec`, `trigger_missing`, `trigger_unknown` (an unknown value is never
    accepted);
  - `delegated_turn`, `root_mismatch`, `attribution_malformed`;
  - `attribution_missing`, for a turn without metadata in a session that has it.

  User text that the bridge treats as machine input (a whole-message markup envelope, the host's own
  notices) excludes its whole turn as `machine_input`, in native and legacy sessions alike. Neither
  `client_id` nor any message wording is used to decide origin.
- A session with any excluded turn is blocked whole as `mixed_origin`. None of its rows are exported or
  learned from. Text after an excluded turn often depends on it, and a withdrawal inside it must not be
  learned without its context. Blocking the session avoids silent mislearning. For your diagnosis,
  the report adds counts only:
  - the excluded turns by reason;
  - the eligible turns, and the strictly isolated runs of eligible user turns (`isolated_segments`,
    `longest_segment`, `pairs_within_segments`). A run breaks at every excluded or empty turn in both
    directions, and a later run never becomes a session opening (`opening_at_session_start`).

  With `--rollout`, the counts appear under the file's `origin`. `discover` sums them in `origin_diagnostics`
  and counts the session in `body_rejected`. The default never exports any part of a mixed session.
- Owner opt-in `--direct-segments [tail|analysis]` (on `discover`, `preview` and `write`; `onboard_history.py`
  has `--direct-segments`). It recovers only provable owner experience from attributed mixed sessions:
  - Only pairs of two adjacent direct turns are exported (task and answer of the first, then the second
    message). Every excluded turn breaks pairing on both sides. A mixed session gives no opening request, and
    a turn after an excluded turn is never promoted to one.
  - Legacy mixed sessions without origin metadata stay blocked (`mixed_origin_unattributed`). Cross-project,
    header and attribution-type checks are unchanged. A non-string trigger or root id is
    `attribution_malformed`, never accepted.
  - `tail` (the default when the flag is given) keeps only rows after the last excluded turn of the whole
    selection. No excluded turn, such as a queued message that withdraws a rule, can follow them, so no
    reversal is missed. Rows are marked `"segment": "tail"`, and adoption stays possible after your
    review and digest approval.
  - `analysis` keeps every direct pair, marked `"segment": "analysis"`. `history_bootstrap.py` learns it
    only into a sandbox and `adopt` always refuses that sandbox. Use it when the tail is empty, to see what
    the direct pairs would teach.
  - The report's `direct_segments` gives `excluded_turns` by reason, `last_excluded_at` and its reason,
    `tail_rows`, `older_direct_rows` (direct pairs not used in `tail` mode), `excluded_after_older_pairs`
    (excluded turns that could reverse those older pairs) and `tail_empty_reason`. The mode is part of the
    selection token, so a token from a default discovery is refused with `--direct-segments`, and the other way round.
- Legacy rollouts without origin metadata keep their existing guarantees: the interactive header,
  project cwd and the bridge's human attribution.

## What is exported

Two formats are read, and both may appear together:
- Native: `event_msg` `item_completed` with `item.type` `UserMessage`, bound to
  the turn by `turn_id` and to the session by `thread_id`. Its content must be
  `text` blocks with no `text_elements`. Any other content rejects the file as
  `unsupported_user_content`.
- Legacy: `event_msg` `user_message`.

When a turn has both, they must match exactly (`conflicting_attribution`), and one copy is used.
A native item bound to another turn or thread rejects the file as `unbound_event`. The final
assistant text is `task_complete.last_agent_message`. When that is missing, it is the native
`AgentMessage` with phase `final_answer`. `response_item` records, including
user-role messages, are never trusted as user text. Tool calls and output,
reasoning, commentary and injected instructions are not read. A file with turns
but no readable user text is rejected as `no_user_text`. A selection with no
candidate rows exits 2 with a `refused` message. For each user turn after the first in a
file, one candidate row is written:

| Field | Source |
|---|---|
| `task` | previous turn's user text (masked, 4000 chars) |
| `action` | previous turn's final assistant text (masked, 1500 chars) |
| `outcome` | `previous turn completed`, `aborted` or `interrupted` |
| `correction` | this turn's user text (masked; over 4000 chars it is marked truncated and the engine refuses it) |
| `session_id`, `turn_id`, `ts` | the rollout's ids and the `task_started` timestamp |

When the bridge has `learn_opening` enabled, the session's first user turn
is also exported as an opening row (`kind` `opening`, its masked text as `task`, no
action or outcome). The same attribution, scope and masking rules apply.
Without the flag it is only counted. Only the true first request of a session becomes an opening.
After a turn with no user text, the next turn starts a new pairing but is not an opening.

A row is a candidate only. The field name `correction` is the engine's input
name. Whether the message is a lasting practice, a one-off, a revision, an
exception or nothing is decided only by the engine during `apply`. Rows across
files are sorted by time. Later corrections and exceptions keep their order, so the
engine replays revisions and withdrawals as they happened. Several messages in one
turn are joined in order.

## Counts (no content)

The report counts what is not exported, so nothing is dropped silently.
- `opening_turns`: the session's first user turn. `opening_rows` counts those exported
  (only with `learn_opening`); `openings_enabled` shows the flag.
- `unpaired_turns`: a user turn after an empty turn. It has no prior exchange and gives no row.
- `empty_turns`: turns with no user text.
- `multi_message_turns`, `aborted_or_interrupted_prior`, `masked_messages`.
- `oversized_corrections`: exported anyway. The engine refuses them and `apply` reports the reason.

## Long histories

A long-running development session can produce a rollout of hundreds of MB, mostly tool output.
- Rollouts are streamed. Each file is read once, line by line, up to its size when opened, and its sha256 is
  computed while reading. Each record is parsed once. Memory holds one record plus the user and final assistant
  texts of the turns, not the file. Within one `discover`, `write --selection` or `preview
  --selection` command, a file is parsed once: the rows reuse the parse whose digest matched the selection.
- Bounds per file, each rejecting the whole file with a reason code: `too_large` (over 2 GiB),
  `line_too_large` (one record over 32 MiB), `too_many_turns` (over 50000),
  `unterminated_last_line` (a session still being written; finish it and run again).
- Rows: a long session can give more than the 200 rows one bootstrap accepts (the model budget is
  unchanged). Without an option this is refused, with the counts. `--newest-rows N` (on `discover`,
  `preview`, `write` and `onboard_history.py`) keeps only the newest N rows across the selection,
  as one contiguous chronological suffix, and reports `rows_total`, `rows_omitted_older`,
  `openings_omitted_older` and `window_from`. Why the newest suffix: it keeps the most recent corrections in
  order, together with any later revision or withdrawal of them. Older rows are left out, never shortened. The
  trade-off: a session's opening request is usually older than the window, and a lesson taught only in the
  left-out part is not learned. A revision in the window whose original is left out is judged on its own, like
  a new practice. To cover older history, run another bootstrap with `--since`/`--limit`; adoption needs a
  fresh profile, so the newest window is usually the one to adopt.

## Limits

- The bootstrap limits apply to the result: at most 200 rows and 2 MiB. If the
  selection exceeds them, it is refused, not truncated. Select fewer sessions, or
  keep only the newest rows explicitly with `--newest-rows N` ([Long histories](#long-histories)).
- The written file is validated with `history_bootstrap.read_history`.
- Rollouts are trusted only as far as their metadata. The bridge flags are your
  declaration that only you type in this profile ([Human attribution](UNIVERSAL.md#human-attribution-trust-boundary)).
- The reader expects the documented rollout format. Preview the selected
  turns before importing from a different client version.
