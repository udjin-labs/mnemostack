# Codex hook bridge for universal practice learning

`universal_hook.py` connects an installed Codex CLI to
`mnemostack.learning.universal`. It is opt-in and holds no lesson content: it
captures events, bounds and masks evidence, and calls the engine through one
boundary (`_engine`). Nothing is installed or enabled by default.

For automatic enrollment of new projects under an approved directory, use the
[Codex workspace router](ROUTER.md) instead of installing the single-project
setup below in that profile. Existing default-profile Learning hooks can block
installation. Review [migration and rollback](ROUTER.md#switching-from-older-hooks)
first.

## What it does

| Codex event | Bridge action |
|---|---|
| `UserPromptSubmit` | `before_action` on the masked prompt, synchronously. In the `treatment` arm, the rendered guidance is returned as `additionalContext`, so it arrives before the first action. The engine's same semantic call detects an explicit revision or revocation in the prompt and withholds the targeted practice. On a trusted opening or an eligible standalone change after expiry, `turn_id` and `defer_changes=True` are also passed: the engine withholds the targeted practice at once and records the decision as deferred, and the hook queues a `change` job. Its worker runs `apply_deferred_change` outside the hook deadline, bound to that decision's session, turn, exact text and the practice versions it judged; a target changed or withdrawn meanwhile refuses it as `stale`, so an older job never overrides a later change or revives a withdrawn practice. A worker never starts a `change` job with less than 95 s left: it hands the queue to a fresh worker of the same entry point instead. The direct engine API stays synchronous unless `defer_changes=True`. After `before_action`, if the previous trusted turn of the same session completed within 12 hours, the new prompt is queued as a candidate correction for `learn_from_exchange`, with that turn's task, actions and outcome, in a detached worker. |
| `Stop` | Reads the latest turn once from the session's own rollout (`_codex_edit.stop_rollout`). An ordered, bounded trace of the turn's recorded steps (commands, edits, tool calls, then the final answer) goes to `observe_action` in a detached worker. The judge selects the first relevant step. Both arms get the same trace. The trace becomes the previous turn's action for the next prompt. |
| `SessionStart` (`source` `compact` only) | Codex drops hook context when it compacts, also in the middle of a turn whose agent keeps acting. For the session's open turn (a prompt not yet followed by Stop, and shown still open by the session's own rollout through the same bounded reader as Stop: its latest started turn, neither complete nor aborted) the bridge re-sends the host notice and that turn's learned guidance. The guidance is re-sent only while the practice state is unchanged since delivery: any new version, revision, withdrawal, override or suppression drops it for the rest of the turn, and the next prompt selects afresh. No model call, no new decision, no learning. A turn interrupted or finished without Stop is closed for good; an unreadable rollout sends nothing. Between turns, other sessions and other `source` values get nothing. `enable` registers the group with matcher `compact`; a Codex build that ignored the matcher would only start the scope gate, which drops other starts before any secret runner. One content-free line per admitted compaction goes to `compactions.jsonl`, also when nothing is re-sent: the arm, a fixed `reason` (`no_pending`, `closed`, `expired`, `ended`, `unprovable`, `disabled` or `open`) and counts or flags only; no text, ID or path, and no model call. Installations made before this event existed get it by running `enable` again, and it must be trusted in `/hooks` like the others. |

Observed natively with Codex CLI 0.179.0: a manual `/compact` between turns
sent `SessionStart` with `source` `compact` at the next user turn, before its
`UserPromptSubmit`; the previous turn had completed, so nothing was re-sent
(reason `no_pending`). A compaction in the middle of a turn was not
confirmed. A `SessionStart` or `PreToolUse` event rewrites the session state
file only when its handler changed that state.

Learning from a prompt (the opening change, the `learn` job, and at Stop the
`observe` and `outcome` jobs and the previous turn) happens only for a
trusted prompt; see Human attribution. Otherwise the bridge gives guidance
only.

Last check: after `before_action` returns, the bridge makes its existing
`enabled` call (the one that gates the notice). If it answers false or not at
all (project disabled during the call, engine unavailable), the reply is
stale: no guidance or notice is delivered, and the turn keeps no decision, so
nothing is observed, replayed after compaction or offered to PreToolUse. The
turn is also not trusted or measured: its Stop queues no outcome and keeps no
previous turn, so the next prompt is never paired with it. Learning of the
prior exchange, already queued before the check, is kept. Its
`prompts.jsonl` row has `lost_after_reply: true` (a clean empty selection has
`false`); `report` counts it per arm in `foreground_prompts`. Limit: the engine has already recorded the decision as made, so engine counts
(`summary()`, the Inspector, `report`'s `summary`) still include it as
delivered; only the hook's own `prompts.jsonl` row shows that it was not.

After a trusted Codex CLI turn expires (over 12 hours after its completed
Stop), a direct user prompt in that session can still explicitly revise or
withdraw an existing rule. This requires a matching treatment Stop and a
complete, unmasked new prompt. Validation uses the new message alone.
The expired exchange stays discarded. This does not reopen first-prompt
learning or authorize a new standalone lesson.

Previous request as context: when a prompt follows a trusted, still fresh
treatment turn of the same session, the bridge passes that one preceding user
request (already masked) to selection as `previous_task`. It helps with terse
follow-ups ("and the other one"). It is background only: never a source of a
change, withdrawal, exception or instruction, never an action or outcome, and
not stored again. When the engine links the decision to that prior turn, the
observer also gets the prior decision's own recorded request as background,
never as evidence. Control, untrusted, opening and stale turns get none. No
extra call. Claude Code and Antigravity do the same with a local engine; over
a remote engine it needs the client opt-in `previous_task_context` (see
[CLIENTS.md](CLIENTS.md#previous-task-as-selection-context) and
[REMOTE.md](REMOTE.md#previous-task-context-client-opt-in)).

Observation: the pending turn keeps the engine's `applicable` IDs and, when
the engine offers them, its `conditional` trial IDs in a separate list.
Delivery of a conditional offer is never recorded as applicability. Stop
queues at most one `observe` job: when a practice was applicable, or when
only a conditional offer was made and the turn has at least one recorded
edit or command step. The engine judges a conditional offer on those steps
alone (a command-only practice is shown by its runs and their status), so a
conditional-only turn without either queues nothing and adds no counts.
One exception: when a returned conditional guidance version carries a learned
decision check (a recurrent project version), the prompt keeps only the
boolean `decision_check` in the pending turn, and Stop also queues the
`observe` job when the turn recorded a substantive final answer (a letter
or digit left after masking, not withheld, cleared by the engine's secret screen; a screen
error clears nothing). The engine
judges the committed decision in that reply and returns `unknown` or
`not_applicable` when it shows none; the hook never reads the reply's meaning.
Without a recorded answer nothing is queued and no screen call is made. Older
engines, trials and ordinary conditional offers keep the edit or command gate.

## Human attribution (trust boundary)

Codex sends `UserPromptSubmit` for any prompt in the profile, including
prompts from scripts, automations and other agents. The bridge cannot prove
a human typed it. `"human_attribution": true` in the private `bridge.json`
declares that this Codex profile (`codex_home`) is a dedicated interactive
profile used only by its human owner. It is a trust boundary the operator
sets, not a proof. Default `false`: guidance and the notice only; no prompt
trains, revises or revokes, and no observation, outcome or previous turn is
recorded.

With it on, a prompt is trusted only when all of these hold:

- the session is in the `treatment` arm (control isolation is unchanged);
- the event carries no non-human origin field where Codex provides one
  (`agent_id`, `agent_type`, `subagent_id`, `parent_session_id`,
  `parent_agent_id`, or `is_subagent` other than `false`);
- the whole message is not one markup element (a machine envelope);
- it does not contain the host notice or guidance this bridge delivered in
  the session's last four deliveries (an echo of injected text).

These are generic shapes, never topics or phrases, so a plain developer
prompt is trusted. An untrusted prompt still gets guidance. It records no
opening change, does not open the session for the opening check, queues no
correction, and its turn queues no `observe` or `outcome` job and is not kept
as the previous turn, so it cannot shape the next prompt's attribution.

Enablement: run scripts, `codex exec`, automations and other agents in a
different `CODEX_HOME` without this hook, or in one whose `bridge.json` has
no `human_attribution`. Then add `"human_attribution": true` to the
interactive profile's `bridge.json` (mode `0600`). Rollback: remove the key
or set it to `false`; the config is read on every event, so the next prompt
is guidance only. Jobs already queued run within 150 s; to drop them, delete
`<state>/<digest>/jobs/*.json`. A practice learned from an unwanted prompt is
undone by an explicit revocation in a trusted session, or by restoring the
engine store from a copy taken before enablement.

### Interactive CLI only (optional source filter)

For a dedicated profile that also runs known automation (`codex exec`, IDE
sessions, subagents), add `"interactive_cli_only": true` next to
`"human_attribution": true` (setup: `--interactive-cli-only`, which needs
`--human-attribution`; default off). Without human attribution the bridge
config is rejected. On every event (`UserPromptSubmit`, `Stop`, compaction `SessionStart`) the bridge then does
nothing at all (no state written, no engine, judge or model call, no
guidance or notice) unless all of these hold:

- the session has exactly one rollout directly under
  `<codex_home>/sessions/YYYY/MM/DD`, a regular file with one link, owned by
  you and not writable by others, in directories with the same ownership;
- its first line is `session_meta` with `id` equal to the event's session,
  a `cwd` inside the project root and either the ordinary CLI signature
  (`source` exactly `"cli"`, `originator` exactly `"codex-tui"`) or the
  terminal resume proof below.

For Linux terminal resumes, the historical client label alone cannot
identify the current client. A different original client also qualifies
at prompt and Stop when the hook can prove a foreground native
`codex resume` terminal in the same project and profile. Direct launches
require that terminal as an ancestor. For a managed Codex app-server,
the hook verifies a single matching terminal connected to that server
through the owner's private Unix socket. This requires Linux `/proc` and
`/usr/bin/ss`. Missing or ambiguous peer evidence blocks this fallback.
An explicit session ID must match. The picker and `--last` instead require
a matching owner-controlled snapshot created within two minutes of launch.
The current turn must independently prove a direct user request.
Exec, automation, subagent, forked resume and missing or ambiguous
attribution do not qualify for this fallback. The check runs again at `Stop`, so a turn is
never attributed unless its session still qualifies. The existing
machine-input checks above still apply. A CLI origin does not prove a human:
a script driving the terminal UI is recorded the same way. Another Codex
version may record other values; then the filter fails closed. In a default
or shell-selected profile this mode is the only form of human attribution,
and only with an explicit acknowledgment; see Shared default profile.

### Several corrections in one follow-up

After a completed turn, an interactive Codex profile with human attribution
and CLI filtering, or a verified mapped learning channel, can learn two to
four independent standing instructions from one user message. Each must
have its own exact wording and scope. Only the correction supplies evidence.
The agent's previous work and current task cannot grant obligations.
This uses ordinary correction learning, independently of `--learn-opening`.
Direct API callers, imports and unattended jobs cannot opt in via a turn ID.

One extraction still handles single instructions and messages without a
lesson. A proposed group gets the same independent check and commit rules
as an opening. For known practices the checker also compares the user's
words with the screened prior task, action and outcome in that same call.
A direct correction of an evidenced miss can count alongside new rules
when the prior decision and active version match. Neutral restatements
add no miss. Unclear or unlinked misses leave repeat coverage incomplete.
Changes and exceptions take priority on the single-instruction path. When the checker
rejects a group with existing practices, one extra ordinary reading may
recover a revision or withdrawal subject to the usual confirmation checks.
No new item from a rejected group is kept.

After a linked user repeat, this project can recheck up to four of the
most recently missed active versions during ordinary selection. This
covers rules explicitly judged inapplicable or left in the shortlist
index. Existing mandatory pins and size limits take precedence. The
same judge decides applicability from the current task. A past miss
provides no evidence that the rule applies now, no permission and no
new condition. The cue adds no prior message or action to the call.
A repeat after delivery instead focuses the silent first-action check
on that rule when selected. Neither cue crosses projects or arms,
follows a changed version or survives confirmed later compliance.

### Learning a preference from the opening prompt

`--learn-opening` opts an interactive profile into checking the first
prompt seen in a new bridge session for a lasting preference. The option
defaults to off. It requires human attribution and interactive CLI filtering.
The trusted hook command and private `learn_opening` boolean must agree,
including before a secret runner starts. Reconfigure both together.

On treatment sessions only, an enabled project with a successful preflight
(including a project with no practices) may queue one background check.
The job supplies only the project binding, session and turn IDs and complete
screened prompt, trimmed at the edges. It adds no history, reply or file
contents. The configured judge may receive this prompt even if it contains
no lasting preference, which can incur charges. Masked, truncated, machine
or duplicate prompts, paired exchanges, withheld guidance and deferred
changes do not trigger this path. The engine validates scope and evidence
before saving anything. A queue entry is not confirmation of a saved rule.

An opening can contain one new standing instruction or **two to four**
independent ones. Each needs its own exact supporting text. Instructions
can concern the same work if each can be followed and revised separately.
A dependent, conflicting, incomplete or unsafe group can be rejected in
full. One-off requests, examples, changes and exceptions do not create
new standing rules through this path.

Scope is assessed separately for each instruction. A lasting instruction
defaults to the current project. A personal instruction requires a shared
owner binding, portable content and explicit permission in its own evidence
to apply it across all your projects. One instruction cannot grant scope
to another. Personal inference is a
[separate option](ROUTER.md#personal-practices-across-projects) and does
not run on a group. Each accepted rule has its own version and can be
[withdrawn separately](ROUTER.md#revoke-one-practice).

For a single instruction, if only wording fidelity fails and the scope
matches, the worker may request one rewrite and independently check a
changed proposal (up to two extra model calls). The source quotes and
scope are fixed. Unchanged or unconfirmed wording is never saved.

The first classification can cost one model call. A proposed group gets a
second call checking the complete message, proposals and prior practices
together. If you repeat a current preference alongside a new instruction,
the engine saves only the new instruction. The repeated preference must
match exactly one active, unsuppressed practice in the same scope, with
the same conditions and effect. Ambiguity or a change blocks the group.
This check does not reactivate withdrawn rules or promote project rules.
A single remaining instruction uses the ordinary one-rule record. The local project journal
`refusals.jsonl` can record several `opening_check` reasons for one
`opening` refusal, including `batch_not_independent` or a numbered scope
failure. Count the opening once. An already checked opening is not
automatically replayed. A session started before commitment may miss it.

The worker rechecks consent, project and session binding and freshness.
Stop alone does not cancel the receipt. A later prompt in that session
invalidates an unstarted opening check. This job shares the project's
ordered queue but does not block existing guidance in another session.
Only committed practices are available there. Existing revision and
withdrawal checks retain their priority.

Host notice: on every non-empty prompt in scope, when the engine has the
project enabled and is available (`before_action` returned, or guidance was
withheld only for pending learning), a constant English notice is returned as
`additionalContext` in both arms. It says that the host manages learned
preferences and that they must not be persisted to project instruction files
or other files unless the user explicitly asks for file edits for that purpose.
It holds no lesson content and is kept separate from learned guidance, which
follows it after a blank line in the `treatment` arm only. It is not sent when
the engine is disabled or unavailable, or the event is out of scope. Delivery
is recorded in the session state: `notice` (`turn_id`, `delivered`, `chars`,
kept across turns) and `notice_delivered`/`notice_chars` in the pending turn.

Change status: when an eligible standalone prompt carries a lasting preference
change that the engine detected and deferred, and its `change` job was written
and its worker started, that one prompt also gets a constant English status
after the notice: the change is queued for validation, the user's instruction
applies now, no separate save step is needed, and it is not yet confirmed as
saved. Nothing else gets it: ordinary turns, other jobs, a failed enqueue, a
reply lost at the final check, control or read-only turns. It is never stored
in the pending turn, replay or delivered guidance, so compaction does not
re-send it; it counts against the context limit, is not delivery, and an echo
of it is treated as injected text. `prompts.jsonl` records only
`change_queued`.

For Codex with `outcomes_enabled`, the notice also asks for separate tool calls
for independent checks and attempts where practical, even before the first
practice exists. Both arms get the same request. It adds context and may cost
extra tool calls and latency. Preserve user commands and shared state. No extra
attempt is requested. A compound command's exit code still cannot establish
the result of a constituent operation. Separate results alone do not establish
that a retry was comparable, successful or eligible for a trial.

Evidence rules:

- Sent: the current prompt and the one previous turn of the same session.
  Trace steps carry command text (shell wrapper removed), cwd and Codex's
  own command parse, edited paths relative to the project with change type,
  added and removed line counts and hunk start lines, MCP server and tool
  names, status and exit code. The first edit is marked. The final answer is
  labelled as the agent's own words. When the response itself is the requested
  deliverable, the final answer is direct evidence of it; a claim in it that an
  external action happened is not evidence of that action. No read or write
  label is inferred.
- The trace omits raw history, tool output, reasoning and commentary.
  Paths outside the project become `<outside>`.
- Trusted native Codex observation can sample long multiline commands
  only with patch excerpts enabled. Single-line commands and the default
  configuration retain the original bounded prefix. For commands over
  300 characters the sampling path withholds content above 4000 characters
  or on failure of whole-command masking, configured hash checks or the
  local engine screen. After allocating edit excerpts, the remaining
  turn budget can show numbered lines with marked gaps. Windows balance
  the beginning, end and, when space permits, the interior by position.
  Guidance words do not steer this sample. Recognized shell file writes stay
  on the edit path. Commands show requested actions and never establish
  individual effects inside a script. These observation windows do not
  enter the retained previous turn, outcome records or signal extraction.
- Patch excerpts (`"patch_excerpts": true`, default off): bounded excerpts of
  the hunks recorded in the rollout. [Named Codex capture](ROUTER.md#grant-codex-excerpts-for-named-projects)
  can also enable excerpts for eligible sessions. Limits: 30 lines and 1200 characters per
  edit, 2400 characters per turn, earlier edits first. A new file, or a
  file written by a shell heredoc, is screened whole for secrets first (a
  match omits all of it), then sampled: empty lines skipped, each shown line
  numbered as in the file. The default sample balances the beginning and
  end with up to two interior windows. It shows at most half the file's
  lines and always omits at least one substantive line when any exist.
  Headers count toward the limits and report coverage and gaps.
  A secret-shaped hunk or one containing a line over 240 characters is
  skipped. The trace marks omissions.

  Native Codex can focus the windows on a trusted treatment turn with
  patch excerpts enabled. The agent must receive the rendered guidance
  unchanged. Only the learned statement and applicability condition
  visible verbatim in that guidance supply keys. The hook extracts up to
  48 normalized words from those fields. It stores these keys in the
  local pending turn and includes them in the local outcome job if one
  is queued. The keys contain no raw source. Observation, the retained
  previous turn and outcome processing use the same sample.

  Lines sharing uncommon keys with the guidance receive priority for
  up to two windows, whether they support or contradict the practice.
  The same size and privacy limits apply. With masked, truncated,
  withheld or missing guidance, or without usable matches, sampling
  falls back to the default positions. Disabling patch excerpts omits
  both keys and excerpts. Selection adds no model calls or file reads.
  A sample can still omit evidence needed to judge the edit.
- The trace stays within 5500 characters. Over that, later excerpts are
  dropped first, then step text is shortened, then steps after the first edit
  and in the middle before it are dropped. Each reduction is noted.
- Each step, the answer and the whole trace pass the engine's own secret
  screen. A matching piece is replaced by `[withheld: secret-shaped]`. If the
  whole trace still matches, nothing is observed or stored for that turn.
- Secret-shaped values are masked before anything is stored or forwarded:
  key/value credentials, bearer and authorization headers, URLs with a login,
  private keys, known token prefixes and long mixed-case or hex tokens. Masks
  are `***`. The optional `secret_hashes` file adds exact SHA-256 matches of
  known secret values.
- A Stop is paired only with the prompt of the same `turn_id`. A turn whose
  rollout does not bind the session, the project and the turn yields nothing.
- Events from other projects (cwd outside `project_root`), other clients
  (`prompt_id` present) and malformed IDs are ignored.
- State is per project and per session, under a per-session lock, written
  atomically. One engine worker per project runs at a time.
- Fail open: any error, lock contention or the 25 s deadline gives `{}` and
  exit 0. Model calls for learning and observation never delay the client.

Ordering and stale advice:

- Background jobs (`opening`, `learn`, `change`, `measure`, `observe`, `outcome`) are queued per project as
  `jobs/<ns>-<pid>-<op>.json`. Workers drain the queue one job at a time
  under one project lock, oldest first. Two fast prompts, or a correction
  followed by a revocation, are applied in the order the user sent them.
- Before `before_action`, the hook waits up to 3 s for OLDER queued or
  running `learn` jobs of the project. The current prompt's own job is queued
  only after `before_action`, so it never blocks its own guidance. If older
  learning remains, `before_action` is skipped: no guidance, no decision and
  no observation for that turn, in either arm. The session state records
  `"withheld": true`. The current exchange is still queued, after the older
  jobs. Pending `observe` jobs do not block.
- Shared pending signal: older learning counts from every hook and remote
  server on the same canonical `engine_root` and `project`, whatever its own
  state directory. An accepted `learn` job writes one empty marker file under
  `<engine_root>/.learning-pending/<digest of project>/` before it is queued,
  and the worker removes it after the job completes, fails or is dropped. A
  `change` job is marked the same way, and a trusted opening prompt holds a
  marker from its `before_action` until any detected change is queued. A marker older than 150 s is ignored and removed. Markers
  hold no job content. Nothing is written when the engine root does not
  exist or the project is not enabled. The 3 s wait budget is unchanged.
- Personal scope: a project bound by `enable_project(..., user_scope=...)`
  writes the same marker also under `<engine_root>/.learning-pending/<digest
  of its personal store>/`, and every project bound to the same store on the
  same engine root reads it. A pending `learn` or `change` job in one of the
  user's projects then withholds guidance at prompt, post-compaction replay
  and PreToolUse in the others too. The key is opaque, the marker holds no
  content, and unbound, disabled or rebound projects and other users' stores
  neither write nor wait on it. Expiry and removal are as above.
- A job older than 150 s is treated as left by a dead worker and blocks
  nothing.
- Cost: no extra model calls. A prompt waits only when an earlier prompt's
  learning is still running, at most 3 s.

## Outcome learning (opt-in)

`"outcomes_enabled": true` in `bridge.json` (default `false`) lets the bridge
form hypotheses from verified outcomes of the agent's own actions, without a
user correction. The logic is in `mnemostack.learning.universal_outcomes`; the
bridge only queues and binds evidence.

- Trigger: at `Stop`, a turn queues an `outcome` job when it has a failed
  step or an edit. With trials enabled, a successful operation followed by
  a separate check of its target can also qualify. Another trigger is a
  successful command or tool step for an operation
  that already has recovery evidence with a recorded choice in the project's
  outcome store. That first run can show whether making the choice up front
  prevents the failure. The check uses the outcome module's own operation
  keys and rule. It reads nothing when there is no outcome history or no
  successful step, and caches the known operations in
  `<state>/<digest>/outcome_operations.json` by the store's modification
  time. The worker decides which evidence to keep.
- Completion: Codex sends `Stop` while the turn is still `open`, before it
  writes `task_complete`. The worker re-reads the turn from the same rollout
  with the same binding (session ID, project cwd, turn ID) for up to 20 s and
  continues only when the rollout itself records `task_complete`. An aborted,
  superseded, unbound or unfinished turn yields nothing. The Stop status and
  the assistant's answer are never taken as completion or success.
- Steps: the same bounded, masked steps as the trace. Each step also carries
  structured `status`, `exit`, Codex `parse` types and edited `paths`.
  Under a [named Codex grant](ROUTER.md#grant-codex-excerpts-for-named-projects),
  the Stop worker may reconstruct the original file locally from the
  edited file and confirmed diff. It checks for a unique match in earlier
  command outputs before including screened neighboring lines. It sends
  no terminal output.
- Signals, per failed step and the next step of the same operation: an
  identical retry with no successful acting step in between (read-only
  inspections do not count as a change) that fails again (repeated failure); a retry after a change that fails again (neutral); an
  identical retry that succeeds (counter evidence); a change followed by an
  observed success (recovery). A verified change needs a completed turn, an
  edit, and a later command that is relevant to it (the same operation also
  ran before the edit, or the command names an edited file), is not a
  read-only inspection by Codex's own parse, and whose last run exits 0.
  A supported client can also explicitly attest success without an exit
  code (see Claude Code below).
- Store: `<engine_root>/universal_outcomes/<project digest>/`, private, at
  most 500 episodes. Only turns with a signal are kept.
- Standard cross-session recovery review uses one batched call when a
  candidate has at least two independent sessions, more support than
  counter evidence and new data. The model comes from the project's
  engine; without an enabled engine nothing is called. Each call appends
  counts, tokens and elapsed time, never content, to `usage.jsonl`.
- Conditions: a recovery choice's condition is inferred from the observed
  change (what the choice does, what separates success from failure), never
  from what the tasks happen to share. Modes: `preventive` (choose before the
  first run; the condition is visible in the task), `conditional` (check the
  condition on what the task names before the first run, choose only if it
  holds) and `recovery_only` (after a failure). Conditional guidance needs
  repeated failures without the choice or the checked first attempts
  described below. For `conditional`, a first run without the
  choice that succeeded is not contrary (the condition was absent), and an
  independent witnessed incident (failed without the choice, recovered with
  it) supports it even when the request never mentions the condition.
- Result: inactive hypotheses with scope, limitations, a criterion and
  provenance, in `hypotheses.jsonl`. Nothing is delivered to the agent.
  Promotion goes through a separate activation gate
  (`gate_submission`, `record_gate_decision`).
- Order in one job, only for a turn that was stored (it has a signal) and an
  engine-enabled project with a model:
  0. `universal_success.check_methods`: at most one call that labels, blind
     to the check result, whether later edits apply a method hypothesis.
     It serves the method whose oldest pending edit is oldest, so methods
     sharing one check all progress. A further method of the same check is
     learned (step 4) only from successful edits that every known method,
     rejected ones included, was found not to apply; a blind probe of the
     known methods' held-out edits refuses duplicates and paraphrases.
  1. `universal_verification.verify_after_recording` classifies existing
     hypotheses against later independent evidence. Some routes allow
     separate tasks in a long session. Verification runs before fresh
     candidates are judged, so a hypothesis never confirms itself. Its
     conflict rules are the latest statements of the engine's user
     practices (`list_practices` entries of project or personal scope,
     status `active`, latest version not suppressed). Trials
     (`scope: "trial"`), revoked or ended practices are never rules.
     A later run of the same operation counts for or against a hypothesis
     only within its conditions: an explicit preflight decision of that
     session and turn on the trial (`applicable` or `not_applicable`), else
     one cached scope call that reads the task against `applies_when` and
     `scope`. Out of scope counts neither way; unclear never supports but a
     contrary result still counts. When neither is available (call failed,
     no model, beyond 8 episodes), a contrary result defers the whole
     verification (`scope_pending`, not logged) instead of ending a trial.
  2. With `"trial_enabled": true`, `universal.reconcile_trials(root,
     project)`. Re-admission after a withdrawal can require a model
     screen. Without enough time, the trial waits.
  3. `universal_outcomes.judge_candidates` considers recoveries first,
     then choices in successful commands. When neither takes the proposal
     call, it can assess a relationship between checked edits. With
     [local layout consent](#local-project-layout-for-assisted-repairs), a
     new layout proposal with independent prior evidence can receive a
     separate verification and trial decision in this job if time permits.
  4. `universal_success.judge_methods` for one verified-change candidate,
     only with room for two calls (100 s).
  Steps 0 and 3 make at most one model call each, step 1 at most two (a
  scope check and a judgment, within one 45 s budget), step 4 at most two,
  and only with enough evidence.
- Methods from verified changes (`universal_success`): needs
  `"patch_excerpts": true` to store new method examples. Per episode it
  keeps at most 40 excerpt lines and 1600 characters from the trace, screened
  again, in `success_evidence.jsonl` (at most 500 episodes). A candidate needs
  three independent sessions: up to three earlier ones for extraction, the
  latest held out. A separate call that is not told the check results
  labels the held-out edit and up to two failed-check edits of the same
  operation (at most four edits per call). A generic or tautological method,
  copied evidence text, shell syntax or secrets are refused. The method is
  proposed only if the held-out edit applies it and no failed-check edit
  does. Later, a method followed by a failed check is contrary evidence and
  ends a running trial. An edit without the method is not evidence. Without
  a judge nothing is labelled and nothing supports. Calls are logged in
  `usage.jsonl` as `success_extract` and `success_check`.
- Disabled paths: with `outcomes_enabled` off, Stop queues nothing and a
  leftover job does nothing. With the engine not enabled for the project,
  the job records nothing and calls no model. Events outside `project_root`
  are ignored before any of this, and the rollout must bind the project cwd.
- Budget: a worker lives 120 s. A model-backed step (verification,
  judging) starts only with at least 50 s left; otherwise it is skipped and
  the skip is logged. The wait for `task_complete` also ends at that deadline.
- Outcome model (`"outcome_model": "<model>"`, default unset): a stronger
  model for steps 0 to 4 only (check, verify, extract, judge). It applies
  only when the engine already has a model enabled; `before_action` and
  `learn` keep the engine model, so per-prompt cost and latency do not
  change. It is read only from the private `bridge.json`, never from a
  prompt or transcript, and must be a short identifier (letters, digits,
  `_.:-`, at most 64 characters); anything else disables the bridge. A
  slower model makes these background steps slower: a step still has to
  finish inside the evaluator timeout and the 120 s worker, so more steps
  may be skipped (see `skipped`). Unset, the behaviour is unchanged.
- Accounting: one line per outcome job in `<state>/<digest>/outcomes.jsonl`:
  time queued, worker lock wait, wait for `task_complete`, elapsed time,
  verification calls and tokens, trial reconcile time with started and
  ended counts, judge status, skipped steps and the model identifier used
  (`model`). No content. The judge's own calls are also in
  `usage.jsonl` of the outcome store.

### Methods from successful commands

With outcomes and trials enabled, the bridge can learn from work that
succeeded without a correction. This route needs no patch excerpts. A
completed turn must show a successful command and a separate successful
command on the same target. A judge checks whether the latter actually
tests the result. Listing or using the output alone is insufficient.

A proposal needs the same useful choice on at least three distinct targets
in independent, unguided sessions or separately requested tasks in one
session. The task must leave the choice open. Later independent evidence
must confirm it before a [project trial](#restricted-trials-opt-in).
The suggestion describes **part of a method**. Keep the project's own
requirements and check relevant ones during normal inspection before
acting. Success alone cannot establish necessity or grant permission.

A first action can match the suggestion and still fail validation. If the
same check fails between two runs of the same operation and then passes,
the engine withholds clean success when it can link both runs
to the same check operand. It compares the recorded check text exactly.
A retry alone establishes neither user intervention nor harm caused by
the practice. An unresolved failure with the choice can count against it.

In the [router owner summary](ROUTER.md#short-owner-summary), **verified
success** combines checked edits and commands. **Methods from successful
commands** appears for recorded judge rejections or local validation
refusals, counted separately. Older choice refusals may lack a specific
reason. A trial start counts activation only. Check the first-action and
repeat counts separately.

### Checked command procedures

If recurring literal choices are insufficient, the same proposal budget
can instead review an ordered procedure with varying values. This needs
at least three independent, unguided sessions with distinct tasks and
targets. Each must show the first run and a separate successful check
of the same target in a complete turn. A common command prefix alone
cannot establish that different arguments play the same role.

The engine derives the steps from two or three examples. A judge must
confirm that every example left the choice open and say what the check
actually tested. A separate example must fit the same steps with fresh
values without being shown to the judge. It cannot count again as later
verification. A failed matching run or check can block the proposal.
Missing results, ambiguous commands and incomplete checks cannot prove
success. A technical failure requires fresh independent evidence before
another attempt. A rejected choice does not get a second review here.

Later independent verification is still required before a project trial.
Treat numbered values as descriptions of observed relationships, never
as executable instructions or permission. Sharing a method with another
project requires [separate consent and review](ROUTER.md#share-reviewed-methods-across-projects).

### One recovery supported by successful first attempts

With outcome learning on, a project can also qualify for a conditional
hypothesis after one failed command and a successful retry that kept the
request. Two other independent sessions must make the same choice on
their first attempt, on distinct targets, with later checks of the result.
A linked check after the retry is shown when available. A check must test
the output. Merely reading it or seeing exit code zero is insufficient.
The choice must be autonomous, useful, reversible and free of conflicting
evidence. The condition for using it must be observable before acting.

If the operation has no complete recovery, a single
[partial recovery](CLIENTS.md#command-outcomes-opt-in) can fill the retry
role. Only arguments added to the failed command on retry can
qualify. The omitted history stays unknown. The client may attest the
retry's success without an exit code. Intervening commands, both first
uses and their checks still need recorded zero exits. All three examples
must be unguided. This route can propose only `conditional` guidance.
The partial turn never counts as a first use or later verification.

A rejection can leave a category in the private outcome store's
`judgements.jsonl`. For example, `condition_unclear` means the trigger
could not be established, `not_verified` means the evidence did not
establish a result check, and `prescribed` means the choice appeared
directed. Missing or unrecognized categories can read `unknown`. Even
an accepted hypothesis needs separate later evidence and verification
before [restricted project trials](#restricted-trials-opt-in) can offer it.

### Claude Code successful edits (`client_hook.py`, opt-in)

The Claude Code adapter (`client_hook.py`, see CLIENTS.md) can feed the same
outcome job with edits and their check, so `universal_success` gets patch
excerpts from ordinary Claude Code sessions. Off by default.

- Opt-in: `"patch_excerpts": true` in the adapter's private config, together
  with `"human_attribution": true` and `"outcomes_enabled": true`, client
  `claude-code`. For `engine_socket` the server must also authorize
  [successful edits](REMOTE.md#successful-edits-over-the-socket).
- Eligible turn: a completed, bound, attributed treatment turn whose calls are
  all direct, sequential (one call per assistant entry, each after the
  previous result) `Read`, `Edit`, `Write` or foreground `Bash` calls inside
  the project. Each result must be the single `tool_result` of its own call. An
  edit result needs no error flag, `userModified: false`, the same file path,
  the same `old_string`/`new_string`/`replace_all` (`Edit`) or content
  (`Write`), and a well-formed `structuredPatch` (empty only for a created
  file). A `Bash` result needs `is_error: false` and `interrupted: false`,
  with no `returnCodeInterpretation`. A `Read` needs only `file_path`,
  `offset` and `limit` (non-negative integers) as input, a result with no
  error flag, `type: "text"` and `file.filePath` equal to the call's path,
  and a later bound edit of the same file. Every result must succeed, and a
  `Bash` call must come after the last edit.
- A bound `Read` stays in the observation trace as before (`tool: Read`) and
  is left out of the outcome job. Its content is never looked at or stored.
- Refused, and nothing queued: a missing, failed, interrupted, denied,
  parallel, nested, background, user-modified or unmatched result, a read
  of a file that no later bound edit changes, a read with other arguments or
  a non-text result, any other tool (`MultiEdit`, `NotebookEdit`, subagents,
  MCP), a path outside the project, masked or screened step text, or a turn
  without a check after the last edit. The command-only outcome path is
  unchanged.
- Excerpts: built from the result record only (`structuredPatch` hunks, or a
  sample of a created file), with the bridge's own `_hunks` and `_excerpt`:
  the same bounds and secret screen as Codex excerpts above. Changed files are
  never read from disk. No transcript text is stored or forwarded: the job
  holds the task, the step facts and the excerpt lines only. The observation
  trace does not get the excerpts.
- Check result: Claude Code records no numeric exit code for a successful
  `Bash` call, only an affirmative result, sent as `tool_success: true` with
  no exit. `universal_outcomes._checks_after_edit` counts it as the last
  relevant check after an edit (`verified_change`) through
  `ActionRecord.attested_success`, never as exit 0. A record with any exit
  code, a failure, a status other than `completed`, a compound line, an
  inspection or withheld text is never attested. A successful retry can
  also be attested as described above. Attestation never supplies a
  numeric exit code or proves a first run.

### Learning which files change together

With `--outcomes --trials` enabled for the project and Codex CLI, keep
working normally. A later task can receive a suggestion to consider related
files before the first edit, including in a new session. The agent needs no
memory command. The suggestion stays in the project and grants no permission
to change another file. Current instructions and scope still apply.

- Normally, three independent, unguided sessions show the same relationship
  on disjoint paths. A later independent session must confirm it on new
  files. Codex can record separate edits or one grouped change.
  For a group, the task must name exactly one edited path as the
  starting point. File order within a patch cannot establish intent.
- Successful checks after the final edit must together name every edited
  path. A listed file, incomplete trace or shared exit status for several
  commands cannot establish that a check passed. Ordinary work may yield
  no usable example.
- In one long session, three separately requested, unguided tasks on
  disjoint paths can also establish a proposal. After that, two more
  independent, unguided tasks on fresh paths must confirm it. Both must
  come from the original session or each from a different new session.
  Retries, continuations and repeated requests do not count.
- A background judge assesses usefulness, safety, independence and check
  quality. Separate verification is required before a project trial.
  A missing companion with unclear scope defers verification. An in-scope
  omission or failed check can block or end a trial. Repeated success
  alone does not establish a requirement.

**What leaves the machine.** Codex can learn this relationship with patch
excerpts off. Local records still contain file paths and bounded action
metadata. The cloud proposal and verification use screened task text, path
patterns, check names and evidence identifiers. They omit the patch, command
lines and tool output for this evidence. Verification can also compare
existing practices. Project names or conventions can be apparent from these
fields. Other learning stages can send prompt, command and reply text even
when patch excerpts are off. Learning a method from edited code requires the
separate patch opt-in.

**Other clients.** [Claude Code and Antigravity CLI](CLIENTS.md#command-outcomes-opt-in)
can reuse an active trial with the same project binding and trial permission.
Their command outcomes alone supply no edited paths for this feature.
Reporting supported edits requires separate patch permission and, for
Antigravity, file verification. A [socket binding](REMOTE.md) also needs the
matching server grants. The grouped change rule above describes Codex.

## Restricted trials (opt-in)

In the Codex bridge, outcome-derived trials need all three opt-ins. The
[router setup](ROUTER.md#optional-learning-from-outcomes) configures these
together with `--outcomes --trials`.

1. Engine: `enable_project(root, project, model=..., trials=True)`.
   Re-enabling without `trials=True` turns trials off for the project.
2. Bridge: `"outcomes_enabled": true`.
3. Bridge: `"trial_enabled": true` (default `false`; ignored unless
   `outcomes_enabled` is also on).

With all three, the outcome job calls `universal.reconcile_trials` after
verification. It starts a trial only for a hypothesis whose latest
verification is `eligible_for_trial`, and ends one when that no longer holds.
A trial ended on contrary evidence resumes at most once, unchanged, and only
when a verification logged after the end is eligible with no contrary result
left and rests on a success of a session first seen after the end; never
when its text matches another withdrawn practice. Trials ended for any other
reason, revoked by the user or suppressed never return.
Every `before_action` call gets `trials=` set to the bridge's effective
`trial_enabled`, so with either bridge option off no trial guidance is
delivered and no trial is observed, whatever the engine setting. Trials have
the lowest priority and yield to any user practice.

The job runs in the same per-project queue. Later jobs wait for
`task_complete` or until a new turn in the same session ends the wait.

To pause trial guidance on an existing router, follow the
[offline reconfiguration guide](ROUTER.md#change-opening-learning-or-personal-inference)
with `--trials off`. Keep both opening settings at their current values.
Outcome learning can remain on. To withdraw a specific trial, check its
project and version and [revoke it](ROUTER.md#revoke-one-practice).
[Disabling routing](ROUTER.md#disable-and-restore) preserves the history.
For a [runtime rollback](ROUTER.md#coordinated-rollback-with-attached-clients),
stop writers and keep the latest journals, including withdrawals. Leave
writers stopped if the old release cannot honor them.

## Isolated setup

### Setup utility (POSIX)

`setup_universal.py` performs steps 1 to 4 below without hand edits. Run it
with the interpreter the hook should use (it must import mnemostack; its
path goes into the hook command). Arguments are absolute paths and IDs only:

```bash
S="<python> -IB <repo>/integrations/learning-development/setup_universal.py"
A="--codex-home $B/codex-home --project-root PROJECT --state $B/state --project NAME"
$S plan    $A --model <model> --secret-runner /abs/run-with-key   # default: prints, writes nothing
$S enable  $A --model <model> --secret-runner /abs/run-with-key [--human-attribution [--interactive-cli-only]] \
           [--patch-excerpts] [--outcomes [--trials]] [--outcome-model <model>]
# Shared personal scope, see Shared personal scope: one engine root for enrolled projects
$S enable  $A --model <model> --secret-runner /abs/run-with-key --user-scope USER --engine-root $E [--infer-personal]
# Add a new project to that scope from one enabled personal setup (profile, model and runner too)
$S enable  --inherit-personal-from $B/state --project-root PROJECT2 --state $B/state2 --project NAME2
# Opt-in bounded preselection before the applicability call, see Preselection (off by default)
$S enable  $A --model <model> --secret-runner /abs/run-with-key --preselect shadow|on [--preselect-limit N]
# Opt-in PreToolUse: content-free rows only, or read-only engine guidance; see PreToolUse observation and guidance
$S enable  $A --model <model> --secret-runner /abs/run-with-key --pretool-observe | --pretool-guidance
# Default profile, see Shared default profile: all four flags or refused
$S enable  $A --model <model> --secret-runner /abs/run-with-key --allow-default-profile --human-attribution \
           --interactive-cli-only --acknowledge-cli-origin-not-human
# Isolated control measurement (dedicated profile only), see Control measurement
$S enable  $A --model <model> --secret-runner /abs/run-with-key --human-attribution --control-share 0.5 \
           [--control-repeats]
$S status  $A        # setup, bridge options, registered hooks and Codex native trust
$S report  $A        # content-free counts and measured judge costs as JSON; --format text for key=value lines
$S disable $A        # add --dry-run to enable/disable to print only
```

- Secret runner: an executable regular file you own that runs its argv with
  `OPENAI_API_KEY` set, for example a two-line script
  `exec <secret-manager> run <secret-path> -- "$@"`. The utility never reads a
  secret and writes none; the hook command is
  `<python> -IB <hook> --gate-root <project root> --runner <runner> --config <state>/bridge.json`,
  shell-quoted; see Scope gate.
- Scope gate: the hook starts without any secret, reads the event (at most
  256 KiB) and admits it only when the bridge config is enabled and names
  the same canonical project root as `--gate-root`, the event is a
  well-formed `UserPromptSubmit`, `Stop` or `SessionStart` with `source` `compact` of Codex, its `cwd` resolves
  (symlinks followed) inside that root, and, with `interactive_cli_only`,
  the session passes the interactive CLI check. These are the bridge's own
  admission checks, so the gate never admits what the bridge would ignore.
  Only then does it run `<runner> <python> -IB <hook> --config <bridge>`
  with exactly the bytes it read on stdin, and exit with its status. Any
  other event, a disabled bridge or any error prints `{}`, exits 0 and
  starts no runner. The runner, interpreter, hook and root come only from
  the command Codex trusts; nothing from the event, the project or
  `bridge.json` selects what is executed. Editing `bridge.json` can only
  narrow the gate (a changed project root admits nothing). The bridge
  repeats every check, and its detached workers are started by the bridge
  as before, with the runner's environment. A setup made before the gate
  keeps its old command until the next `enable`, which replaces it, so
  Codex asks to review the changed command in `/hooks`; `status` and
  `disable` work with either form. The runner must be a single executable
  that runs its argv (a wrapper script), not a command with arguments.
- Every opt-in is off unless given: human attribution, patch excerpts,
  outcomes, trials (needs outcomes). `control_share` is `0.0` unless
  `--control-share` is given (see Control measurement). Without
  `--user-scope` the engine is enabled without a user scope in
  `<state>/engine`, so there is no cross-project inference; see Shared
  personal scope for the opt-in.
- Profile: `plan` and `enable` refuse the true default profile
  (`~/.codex` of `$HOME` and of the account's home), for a new setup the
  profile the current shell selects with `$CODEX_HOME`, and any setup whose
  `setup.json` records `default_profile`. Guidance-only use there needs
  `--allow-default-profile`. Human attribution there is refused unless the
  command also gives `--interactive-cli-only` and
  `--acknowledge-cli-origin-not-human`; see Shared default profile. The
  acknowledgment flag is refused in any other combination.
  `--state`, `--codex-home` and `--project-root` must not be equal or nested
  in one another, so private evidence never lands inside the project.
- `status` and `disable` first check that `setup.json` matches the given
  profile, project and project root, and only then read other files. They
  work with `$CODEX_HOME` exported and after the project directory was
  removed.
- Edits: `hooks.json` gets one `UserPromptSubmit`, one `Stop` and one `SessionStart` group (matcher `compact`),
  appended after existing ones; unrelated hooks and `config.toml` are not
  changed. Every write is an atomic replace, refused if the file changed
  since it was read. Repeating `enable` changes nothing. `setup.json` in the
  state directory records ownership; a state directory of another setup, or
  unmanaged state, is refused and not migrated. Another `universal_hook.py`
  or `client_hook.py` registration in the profile is refused, unless it is
  the hook command of another enabled setup of this utility for the same
  profile whose project root neither equals, contains nor lies inside this
  one (see Shared personal scope); other hooks that look like Learning
  hooks are reported, never changed.
- `disable` removes only this setup's hook entries (and event keys it
  created), sets `enabled: false` in `bridge.json` and calls
  `disable_project`. Evidence is kept; `enable` restores it. Codex keys hook
  trust by position, so a hook added after this setup's entries may ask for
  trust again after `disable`.
- `disable` when engine ownership is not confirmed: hooks and bridge are
  still disconnected and `setup.json` is marked `disabled` with
  `engine_disabled: false`; the engine is never touched. It exits 3
  (`--dry-run` too, writing nothing), and `status` prints
  `engine: disable incomplete`. Run `disable` again once ownership is
  restored: it disables the engine project, records `engine_disabled: true`
  and exits 0. Exit 0 = fully disabled, 3 = local only, 2 = refused.
- Trust: after `enable`, start Codex with that `CODEX_HOME`, sign in once if
  needed, and review the three hooks in the Codex hook UI. `status` shows each
  entry as pending, recorded or disabled from `config.toml`; it cannot
  check that a recorded trust hash matches the current command.
- `report` (read-only operator view): needs a `setup.json` that matches the
  given profile, project and project root, and whose recorded engine and
  bridge directories are the ones under `--state`; otherwise it is refused.
  Every directory and journal it reads must be owned by you, not a symlink
  and not writable by others; anything else is refused with exit code 2 and
  nothing is printed to stdout. It writes nothing and makes no model call.
  Output (JSON by default) holds no IDs, task or prompt text, lesson content
  or paths:
  - `summary`: every numeric field of the engine's `summary()`, nested
    groups included, read at run time, so fields added to the engine appear
    without a change here. Text, lists and keys that are not plain field
    names are dropped and counted in `summary_omitted_keys`. No history: the
    current state only.
  - `learning_state`: the latest state of each practice from the engine's
    `list_practices()`, so zero deliveries can be told apart: no practices
    means nothing was learned; `active` practices with zero deliveries mean
    something was learned but not offered. `by_scope` counts `project`,
    `personal` (only for a bound project) and `trial` practices by status:
    `active`, `suppressed` (active, but the latest version is suppressed),
    `revoked` (learned practices) and `ended` (trials); any other scope or
    status is counted as `other` and never echoed. `active` is not
    eligibility: whether a practice applies to a prompt is decided at
    selection time. `history` sets `practices` (current practices) against
    `versions` (all their recorded versions; a revision or restoration adds
    one) and `revised_practices` (more than one version); `invalid_entries`
    counts entries without usable versions. A `trial` practice is a trial
    activation, not gate acceptance. `hypotheses` counts outcome hypotheses
    by latest status (`proposed`, `submitted`, `gate_accepted`,
    `gate_rejected`, else `other`), replayed from the outcome store's
    `hypotheses.jsonl` with the engine's event semantics but without its
    `hypotheses()` reader, which creates the store directory. Each valid id
    counts once; a malformed row or a transition for an unknown id is
    counted in `invalid_rows`. `gate_accepted` is the separate gate's
    decision, not a trial. With `present: false` nothing is known.
  - `judge_costs`: calls, successes, failures, input and output tokens and
    elapsed ms per phase and in total, from the engine usage journal of the
    project and from the outcome store's usage journal. A phase outside the
    engine's known phases is counted under `other`; unparseable lines are
    counted.
  - `refusals`: the engine's `refusals.jsonl` for the project, counted by
    reason and by phase and reason. Only the engine's known reason codes
    (for example `ungrounded`, `judge_unparseable`, `conflict`) and phases
    are shown; any other label is counted as `other` and never echoed. A
    successful API call only means the model replied: the engine can still
    refuse the reply in validation, so `successes` can be high while no
    lesson is learned. These counts show why.
  - `foreground_selection`: the prompt-time `apply` stage from the engine
    usage journal. `stages` (all rows), their elapsed ms and tokens;
    `instrumented_stages` with the stage metadata (`attempts`, `reason`);
    `attempted_requests` (sum of attempts), `retried_stages` (two
    attempts), `failed_attempts` (attempts without a reply) and
    `failed_stages` (stages that ended without a reply, so the prompt got
    no decision); `stages_with_reply`; `final_reasons` by the evaluator's
    fixed codes (an unknown code is `other`). Rows written before the
    metadata existed are `uninstrumented_stages`, and rows with unusable
    metadata are `invalid_metadata_stages`; neither is counted as a success
    or a failure. A reply (`ok`) is not a selection: it can still be
    refused in validation (`refusals`, phase `apply`) or select nothing.
    `elapsed_ms_stage`: rows, max and nearest-rank `p50`, `p90` and `p95` of
    the actual stage time. `diagnostics`, from the evaluator's optional
    reporting counters per stage (allowlisted integers, cross-checked against
    the stage's calls, attempts and input tokens): `unreported_stages` (older
    rows or evaluators), `invalid_stages`, `no_write_stages`,
    `incomplete_stages` (a write without usage or without a cached-token
    field) and `covered_stages` (every write reported both). Cached input is
    given only for covered stages: `covered_cached_input_tokens` and
    `covered_noncached_input_tokens` add up to `covered_input_tokens`, which
    is part of `input_tokens` above, not extra; `covered_zero_cached_stages`
    is a reported zero, while other stages show no cached figure at all. Also
    the summed `http_write_attempts`, `http_writes_missing_usage` and
    `missing_usage_calls` of reported stages. Reporting counters, not billing.
  - `foreground_prompts`: per arm, from the bridge's own content-free
    `<state>/<digest>/prompts.jsonl` (one line per admitted new Codex prompt
    whose handler completed: arm, `withheld`, `offered`, `offered_chars`,
    `elapsed_ms`, `pending_wait_ms`, and whole-millisecond phases of
    `elapsed_ms`: `pre_ms` (config, source filter, state directories),
    `lock_wait_ms` (session lock), `before_ms` (the `before_action` call:
    the judge, whose own time is the engine's `apply` usage, plus the
    engine's store reads, lock and decision write), `queue_ms` (queuing
    background jobs), `notice_ms`, `snapshot_ms` (local practice-state
    reads) and `state_write_ms` (session state write), each present only
    when its step ran; the rest is markers and bookkeeping. The report
    does not aggregate the phases. No text, ID or path; appended best
    effort without fsync). `prompts`; `withheld` (no selection because older
    learning was still pending, so these prompts are absent from
    `foreground_selection`); `offered` and `offered_chars` (learned guidance
    the hook returned to Codex, in characters, the host notice excluded; not
    proof that the model saw or followed it; control is never offered
    guidance); `lost_after_reply` (selection dropped at the final check, see
    Last check; older rows without the key are `lost_after_reply_unknown`); `elapsed_ms` and `pending_wait_ms` as rows,
    total, max, p50 and p95. `elapsed_ms` is measured inside the hook process,
    so interpreter and secret-runner startup are excluded; the pending wait is
    part of it. A re-sent event of an already handled turn is not counted
    again. Missing or unusable values are counted as `unknown`, never `0`;
    prompts before the log existed, failed or timed-out handlers and
    `client_hook.py` clients have no row, and `present: false` means nothing
    is known. Scope: the Codex bridge only.
  - `background_coverage`: outcome jobs by result from the bridge's
    `outcomes.jsonl` (an unknown result is counted as `other`); verification
    calls, tokens and time, which are not in
    a usage journal, under `not_in_usage_journals`; and background steps
    skipped for lack of worker time (they made no call).
  - `arms`: `treatment` and `control` from the engine's
    `summary()["arms"]`, at the known keys only (`relevant_tasks`,
    `checked_tasks`, `unobserved_tasks`, `unobserved_followed`,
    `unobserved_terminal`, `repeated_correction_tasks`, `rate_per_100`,
    `rate_per_100_checked`). A `null` rate stays `null`; a key the engine did
    not report is listed in `missing_keys` and a value that is not a
    non-negative number in `invalid_keys`, never shown as `0`; other keys are
    only counted in `unknown_keys`. An arm the engine did not report is
    `present: false`. `setup` shows `control_share` and `control_repeats`.
  - `judge_costs` phase `measure` is the control repeat classification.
    A repair after an ungrounded first extraction is journaled by the engine
    as `learn_repair`, together with treatment repairs.
  - Repeated corrections in `summary` are repeats detected in this project's
    own recorded sessions. They are samples, not the prevalence of a
    practice in the field, and no number in the report is a causal lift.

#### Control measurement (opt-in, isolated profile only)

- `--control-share S` (a finite number from 0 to 1; `true`, `nan` and
  values outside the range are refused) writes `control_share` to
  `bridge.json`: about that share of sessions is in the `control` arm, gets
  no guidance and never feeds learning, so corrections there, including
  revisions and revocations, are dropped. `--control-repeats` (needs a
  positive share and `--human-attribution`) writes `control_repeats: true`.
  Bridge semantics: step 3 of the manual setup.
- Refused in the default profile, in a setup recorded as one, and in the
  profile the current shell selects with `$CODEX_HOME`, whatever was
  recorded. Use a dedicated profile with its own state directory.
- `plan` and `enable` print a warning for each: the control share drops
  learning from those sessions; control repeats send every human control
  prompt that follows a kept control turn, with that turn's task, trace and
  outcome, to the extraction judge (one call, two with a repair), which
  costs model calls and learns nothing.
- Kept on re-enable: without `--control-share`, `enable` keeps the recorded
  share and `control_repeats` (and says so); `--control-repeats` alone adds
  repeats to a recorded positive share. `--control-share 0` ends the
  experiment; giving a share without `--control-repeats` turns repeats off.
  A changed share reassigns the arms of existing sessions. `disable` only
  sets `enabled: false` and keeps both values; `status` prints them.

### Preselection (opt-in)

Off by default. `--preselect shadow` keeps judging every active practice and
records what a shortlist would have left out; `--preselect on` judges a
shortlist in full plus a bounded index of the rest, and the same call can
ask for the full set. `--preselect-limit N` (only with `shadow` or `on`) is
the number of practices judged in full; without it the engine default (12)
applies. Sets at or below the limit are always judged in full.

- `enable` calls `set_preselect` for this project after `enable_project`,
  because `enable_project` resets it. `setup.json` records `preselect`
  only when it is not off.
- A re-enable without `--preselect` keeps the recorded setting and prints
  a note; `--preselect off` removes it. `--preselect-limit` without
  `shadow` or `on` is refused. `--inherit-personal-from` never copies it:
  a new project starts off until you give `--preselect`.
- `status` prints the recorded mode and limit and the mode and limit the
  engine applies now. `report` adds `preselect`: those values and the
  engine's `preselect_report()` per mode at known count keys only, with
  fixed reason codes (see its note). Counts are proxies, not measured
  savings.
- Background call costs are capped separately, see [BUDGET.md](BUDGET.md).

### PreToolUse observation and guidance (opt-in)

Both off by default and never inherited. `--pretool-observe` writes
`"pretool_observe": true` and never delivers anything. `--pretool-guidance`
writes `"pretool_guidance": true` and may deliver. Either registers one
`PreToolUse` slot for the bridge command, matcher
`^(Bash|apply_patch|Edit|Write|NotebookEdit|mcp__.*)$` (a tool-name regex;
Codex CLI 0.179.0 was observed to send PreToolUse for a shell command; other
tools are not verified here).
Enabling again without both removes only that slot.

- Primary path: only with `--pretool-guidance`, the prompt's
  `before_action` gets `pretool=True`, and only when the engine accepts that
  argument; the engine then records unresolved tool hints. Nothing else in
  the primary decision changes.
- Scope: the exact enabled project root and session, the current open turn
  only (its prompt seen, no Stop, not older than 12 h). Denied for the turn,
  with one row and no engine call: `control`, `injected` (not a human
  prompt), `no_primary` (withheld or no decision), `primary_delivered`,
  `no_candidates` (no deliverable practice at the prompt). At a checked
  call, local checks deny `learning_pending`, `disabled`, `changed`
  (practice state differs from the prompt's) or `unknown`.
- Observe only: the first admitted tool call of the turn writes one
  `pretool.jsonl` row (`eligible` when not denied); later calls only bump a
  counter in session state.
- Guidance: the first tool call of each new coarse kind (`shell`, `edit`,
  `mcp`) in an eligible turn calls the engine's read-only
  `pretool_guidance(root, project, decision_id, session_id, turn_id, kind)`,
  until one delivery per turn. A kind seen before, an `other` tool
  (`unsupported_kind`) or a turn already served gets no call. The text is
  masked and bounded, the practice state is checked again after the call,
  and only then it is returned as PreToolUse `additionalContext`. An engine
  without the function gives `no_engine`, an empty answer `empty`; both
  deliver nothing.
- Never: a permission decision, a block, a deny or a change of tool input.
  Codex documents that PreToolUse `additionalContext` does not stop the
  pending command, so the guidance arrives after that call was chosen and
  can only shape later actions. It is not replayed after compaction.
- Content: only `tool_name`, mapped to `shell`, `edit`, `mcp` or `other`.
  Tool input, commands, paths, file contents and secrets are never read,
  sent or logged. Runs in the scope gate's process, without the secret
  runner and without any model call.
- Attribution: delivered text joins the session's injected texts, so an echo
  of it in a later prompt is machine input and never a human correction.
  Rows stay in `pretool.jsonl`, apart from prompt decisions and
  `prompts.jsonl`.
- `report` adds `pretool_observation` (`observe`, `guidance`, rows,
  `delivered`, `delivered_chars`, `by_reason`, `by_kind`), apart from
  `foreground_prompts`, `preselect` and outcomes. A delivery is not evidence
  that the pending call, the first action or the outcome changed.

Provenance: the tool-name dispatch and never-block shape are adapted from
ReflexioAI/claude-smart `e7d5213d12cc0b9260ded4953a9aab82b6361a16`,
`plugin/src/claude_smart/events/pre_tool.py` (`handle`) and
`plugin/src/claude_smart/query_compose.py` (`from_tool_call`), Apache-2.0
(`plugin/LICENSE`; no NOTICE file at that revision). Local file:
`universal_hook.py` (`_TOOL_KINDS`, `_tool_kind`, `_pretool`), marked as
modified there. Changes: no query from tool input, no search through
`context_inject` (guidance comes from the Mnemostack engine by coarse kind), no `ids.resolve_user_id`; identity,
scope, versions and withdrawal stay with Mnemostack. Left out as
incompatible: the snippet and command query (raw input to a provider), the
claude-smart search backend (a second store) and its project ID from the
folder path. No new dependencies: the adapted part uses the standard
library only.

### Shared personal scope (explicitly enrolled projects)

Default: each setup has its own engine under `<state>/engine` and shares
nothing. To share one user's personal practices across chosen projects,
enable each with the same `--user-scope USER` and `--engine-root E`, an
absolute private directory (`0700`, owned by you, created if its parent
exists) outside every state directory, profile and project root. The engine
binds each project to that user scope (`enable_project(E, NAME,
user_scope=USER)`; with `--infer-personal` also `infer_personal=True`), as
described in step 2 below. Each project keeps its own `--state` with its own
`bridge.json`, `bridge/` state and `setup.json`.

**Upgrade notice.** An enabled or inherited `--infer-personal` setting
also allows [one independently confirmed standing preference](ROUTER.md#personal-practices-across-projects)
to reach opted-in projects for this owner. If only two-project inference
was approved, keep the prior runtime or turn inference off before upgrading.
Review the plan for each project, including inherited settings.

- Enrollment: `E/setups.json` (`0600`, written by this utility only; the
  engine never lists its root) records the user scope and, per project ID,
  the state directory, project root and profile of the setup that enrolled
  it. Refused: an engine root of another user scope, a project ID enrolled
  by another setup (use another `--project`), engine state for the project
  without an enrollment, and a non-empty engine root without `setups.json`.
  Nothing is migrated.
- Only enrolled projects receive personal practices: a setup without
  `--user-scope` never uses a shared engine root, and a project that was
  never enrolled has no store there. `plan` lists the projects already
  enrolled before you enable. Project practices, raw evidence and bridge
  state stay per project.
- Recorded: `setup.json` records `personal` (user scope, engine root,
  inference). A later `enable` must give the same `--user-scope` and
  `--engine-root`; omitting them or giving others is refused, never a
  silent unbinding. `--infer-personal` may be turned on or off. To leave,
  `disable`; to start without the scope, use a new `--state`.
- New project from an existing one: `plan` or `enable` with
  `--inherit-personal-from S` (the absolute state directory of an enabled
  setup with a personal scope) plus `--project-root`, `--state` and a new
  `--project`. Only a source whose `setup.json` is enabled and well formed,
  whose engine root's `setups.json` confirms that it enrolled its project
  ID, whose `bridge.json` is enabled and matches the record, and whose
  project the engine has enabled and bound to the recorded user scope with
  the recorded inference is accepted. Ownership checks are those of every
  setup file (owned by you, not writable by others). From it come the user
  scope, the engine root and `infer_personal`; the model, adjudicator model
  and secret runner unless given; and, when `--codex-home` is omitted, the
  source's profile with its human attribution options. Explicit options
  still apply and are validated as usual; a different `--user-scope` or
  `--engine-root`, the source's project ID, or a project root or state
  directory overlapping the source's is refused, and so is any target the
  normal checks refuse (for example a state recorded without the scope).
  Not inherited: project practices, evidence and bridge state, patch
  excerpts, outcomes, trials, the outcome model, control settings and the
  default-profile acknowledgments. The source is only read: its records and
  opt-in stay as they are, and only the new project is enrolled.
- Same profile: several setups may share one `CODEX_HOME` when their
  project roots do not overlap. A registration counts as such a setup only
  when its `--config` points to a `bridge.json` whose `setup.json` records
  that exact command, the same profile and status `enabled`; anything else
  is refused as before. Overlapping roots are refused, so no event is
  processed by two bridges.
- Overhead: Codex starts every registered hook on every `UserPromptSubmit`
  and `Stop`, and on every compaction `SessionStart`. With N setups in one profile, each event starts N
  interpreters for the scope gate, but at most one secret runner: the
  others find the cwd outside their root and return `{}` without a secret
  fetch. Setups made before the gate fetch the secret on every event until
  they are enabled again.
- Trust: each setup appends its own three groups; existing slots and
  `config.toml` are never changed. `disable` of one setup removes only its
  own entries, so the groups of setups added after it move up one position.
  Codex keys trust by position, so their slots then hold another command's
  trust hash: Codex asks for review again in `/hooks`, and `status` reports
  those slots as unconfirmed.
- `status` shows the user scope, inference and enrolled projects (or that
  ownership is not confirmed) and the other setups in the profile. `report`
  adds `personal_scope` and `infer_personal`; its counts are this project's
  own (the engine summary may include personal practices in force).
- `disable` writes only this setup's hook entries, its `bridge.json`, its
  `setup.json` and `disable_project` for its own project ID, and only after
  `setups.json` confirms that this state directory enrolled that ID under
  the recorded user scope. Without that confirmation the engine is left
  unchanged, a note says so and `disable` exits 3 (see above). The enrollment and all evidence are kept,
  so the project ID stays reserved; other enrolled projects are not
  touched. `report` is refused without that confirmation.

### Shared default profile (interactive CLI only, explicit opt-in)

For habitual use of plain `codex` in its default profile. Without all four
of `--allow-default-profile`, `--human-attribution`, `--interactive-cli-only`
and `--acknowledge-cli-origin-not-human`, human attribution in that profile
is refused as before. The acknowledgment states what the operator accepts:
the interactive CLI origin (`source: "cli"`, `originator: "codex-tui"`)
cannot distinguish a human from a script, terminal multiplexer, `expect` or
another agent typing into the Codex terminal UI. Prompts from such input are
learned from as if the owner wrote them.

What stays constrained:

- Project scope: the bridge acts only on sessions whose rollout records a
  `cwd` inside `--project-root`; other projects in the same profile get
  nothing (no guidance, no state, no model call). The engine is enabled
  without a user scope, so nothing crosses projects. The project root must
  not contain the profile or the state directory, so `$HOME` cannot be the
  project root of the `~/.codex` profile.
- Sources: `codex exec`, IDE, subagent sessions and unreadable or ambiguous
  session metadata are excluded on every event (Interactive CLI only).
- Private state: the state directory, `engine/` and `bridge/` are `0700`,
  `bridge.json` and `setup.json` `0600`, outside the project and profile.
- `control_share` is `0.0`: every session is treatment, none is held out.
  `--control-share` and `--control-repeats` are refused here.
- Competing Learning hooks fail closed. Before anything is written, `plan`
  and `enable` scan the profile's `hooks.json` (except this setup's own
  entries) and `config.toml`, and the project's `.codex/hooks.json` and
  `.codex/config.toml`, for any string naming `universal_hook.py`,
  `client_hook.py`, `mnemostack.learning`, `mnemostack-learning`,
  `learning-development` or the legacy
  `mnemostack-learning-codex-project/<digest>/run.py`. A hit, or one of
  these files being unsafe or unreadable, refuses the whole setup and names
  the location (never the value). Nothing is disabled or removed: remove or
  move the other hook yourself (for the two older pairs: Detaching the
  older Codex learning hooks), then run again. Other hooks are kept.
- Recorded constraints: `setup.json` records `default_profile: true` and
  `cli_origin_acknowledged`. Every later `plan` or `enable` with that state
  is treated as the default profile in any environment (other `$HOME`,
  `$CODEX_HOME` unset or different, other interpreter), so it needs
  `--allow-default-profile` again, and human attribution needs all four
  flags again. A repeat that omits `--interactive-cli-only` or the
  acknowledgment is refused, never downgraded silently to unfiltered human
  attribution. A repeat without `--human-attribution` (guidance only) is
  accepted, because it removes attribution.

Trust UI: `enable` appends one `UserPromptSubmit`, one `Stop` and one `SessionStart` group to
the default `hooks.json`. The next plain `codex` start lists them as new
hooks in the Codex hook UI. They run only after you trust them there, and
Codex asks again when the command changes (for example after a re-enable
with another interpreter). `status` shows pending, recorded or disabled
trust and the recorded profile constraints.

Data: the same masked, bounded evidence as every setup (see Evidence rules):
the masked prompt, the previous turn of the same session, and a bounded
step trace (commands, project-relative edited paths, tool names, the final
answer), screened for secrets before it is stored or sent to the judge
model through the secret runner. Patch excerpts, outcomes and trials stay
off unless given. Tool output, raw history and reasoning are not sent.

Limitations: the CLI origin is not proof of a human (see above). The filter
relies on what Codex 0.177.4 records and fails closed on other values. The
scan finds competing hooks by name only, in the four files above; a hook
under another name, or one in a managed or system configuration layer, is
not found. `status` cannot check that a recorded trust hash matches the
current command.

Reversal: `disable` removes only this setup's hook entries from the default
`hooks.json`, sets `enabled: false` and disables the project in the engine;
evidence and the recorded constraints are kept. Learned practices are
reverted as described under Human attribution.

The manual steps below remain the reference for what the utility writes.

This uses a separate `CODEX_HOME`. The live `~/.codex` is not read or changed.
Replace `PROJECT` with the absolute project path and `NAME` with a project ID
(`[A-Za-z0-9_.:-]`). In JSON files, replace `<state>` with the absolute path of
`$B`, `<python>` with an interpreter that has mnemostack installed, and
`<repo>` with the repository checkout.

1. Private directories:

   ```bash
   B=~/.local/state/mnemostack-universal
   install -d -m 700 "$B" "$B/engine" "$B/bridge" "$B/codex-home"
   ```

2. Opt the project in to the engine (the model name is the judge model):

   ```bash
   <python> -IB -c \
     'import sys; from mnemostack.learning.universal import enable_project as e; e(sys.argv[1], sys.argv[2], model=sys.argv[3])' \
     "$B/engine" NAME <model>
   ```

   Optional personal scope: to share one user's personal practices across that
   user's projects, pass the same `user_scope` (a stable user ID) when enabling
   each of them, with the same engine root:

   ```bash
   <python> -IB -c \
     'import sys; from mnemostack.learning.universal import enable_project as e; e(sys.argv[1], sys.argv[2], model=sys.argv[3], user_scope=sys.argv[4])' \
     "$B/engine" NAME <model> USER
   ```

   Rules:

   - Opt-in only. A project enabled without `user_scope` stays project-only.
     Projects of another `user_scope`, or under another engine root, never see
     the personal practices. Enabling again with another or no `user_scope`
     unbinds the project.
   - A correction becomes personal only when the user's own text says it holds
     for all of their projects and the learned practice names nothing specific
     to the project or private to the user. A project convention is never
     personal. The personal store under `$B/engine/personal/` keeps only the
     generalised practice, its versions and verdict counts. Raw evidence stays
     in the log of the project where the user wrote it.
   - From any bound project the user can revise or withdraw a personal
     practice for all projects. Every bound project reads the one live copy.
   - A lasting exception for one project ("not in this project", "here use Y
     instead") becomes a local practice that overrides the personal one in
     that project only. The personal practice is not changed. The exception
     survives a later global withdrawal of the personal practice.
   - Every change to an existing practice, a local exception included, is
     recorded only when the prompt-time judge and the learning judge agree.
     When they disagree on a lasting revise or revoke of one project or trial
     practice, including an extraction of `none`, one tie-break call reads
     only the message and that practice, within 20 s of the engine call. Its
     model is `adjudicator_model` (`enable_project(..., adjudicator_model=...)`
     or `setup_universal.py --adjudicator-model`); omitted, the engine model.
     It records a change only when it agrees with the preflight or the
     extraction on the same id and intent, with an exact quote from the
     message. If the extraction names any other existing id, nothing is
     called and no practice changes. When it confirms a lasting change that no
     two judges agree on and no confirmed successor (below) replaces it, it
     stops delivering that version (`suppressed`, reason `contested_change`). A lone verdict or a one-off reading changes
     nothing. Personal practices are not adjudicated. Diagnostics:
     `usage.jsonl` phase `adjudicate` (calls, tokens, time) and
     `refusals.jsonl` phase `adjudicate` with a `<change>_<outcome>` or
     `target_conflict` code; the reply is never stored.
   - Withdrawal with a replacement: after a withdrawal of a project practice
     is accepted (both judges agree, or the tie-break corroborates it), or
     when the tie-break and the preflight agree that it is displaced for good
     but label it differently (revise against revoke), the
     engine checks whether the same message also requires a new lasting way
     of doing the same behaviour. The candidate is the extraction's own
     revision of that practice, or its new practice conflicting with that
     practice alone; otherwise one `replace` call (engine model) reads it. It
     needs an exact quote, valid fields and no secret, and one independent
     `replace_check` call (`adjudicator_model` when set) must confirm a lasting
     replacement for the same behaviour that is faithful and not broader. Then
     the change is recorded as a new version of the same practice
     (`practice_revised` with `replaces` and `withdrawal_quote`), never as a
     refinement, so no regression fallback and no trial restores the withdrawn
     text. Free choice, one-off, unrelated, unclear, unsafe or out-of-time
     readings leave a plain withdrawal. Ordinary turns make no extra call; a
     withdrawal makes at most two more, within the same 20 s. Practices with a
     personal scope and local overrides are only withdrawn. Diagnostics:
     `usage.jsonl` phases `replace` and `replace_check`, and `refusals.jsonl`
     phase `replace` with a fixed code (`accepted`, `none`, `free_choice`,
     `one_off`, `unrelated`, `unclear`, `unconfirmed`, `no_time`, ...).
   - Replacing a trial: a lasting user replacement of one active trial is
     recorded when both judges agree on it: a full `revise` of the trial (a
     partial one is refused as `trial_not_revisable`), or a withdrawal of it
     with a confirmed successor as above. When the prompt-time judge judged
     the trial's current version and proposed no change at all, but the
     extraction reads a grounded full replacement of it, one tie-break call
     (as above) decides: it records only an agreed revise, or a successor
     confirmed by `replace_check`; anything else changes nothing (no plain
     withdrawal, no suppression). A contrary prompt-time change, a partial
     replacement or a personal scope never takes this path, and ordinary
     turns make no extra call. The prompt-time judge decides `superseded`
     and `changes` before `check`, so a trial the task replaces for future
     work is not offered as conditional guidance. One locked append writes a new
     project practice from the user's words only (`practice_learned` with
     `replaces_trial`: trial id, version, hypothesis id) and revokes the trial
     (`practice_revoked` with `replaced_by`). The trial's events are kept; a
     revoked trial never resumes and screens later trials. Result: `learned`,
     reason `trial_replaced`. Ended trials cannot be replaced.
   - Precedence: an explicit request in the task, then local practices, then
     personal ones. One judge call covers both scopes per prompt.
   - Each engine refusal is logged locally to `refusals.jsonl` in the project's
     engine directory. Opening and exchange refusals include a project-specific
     turn hash where available, alongside the stage, time and reason. Opening
     abstentions use the separate reason `no_practice_requested`.
   - On POSIX in a private project directory, `opening-checks.jsonl` records
     single-rule check failures and recheck results locally. Match `turn` to
     `refusals.jsonl` and `opening_seq` to the `opening_seen` event sequence.
     The file records the attempt, verdict, scope, failed flags, and zero-based
     character offsets and lengths in the screened opening. Field and mismatch
     codes are evaluator labels, not explanations of its reasoning. Missing
     labels appear as `unspecified`. A verified recheck still needs the normal
     commit checks. Only screened descriptive fields from rejected direct,
     safe proposals may be retained. They may contain private project wording.
     No prompt, source quote or raw judge response is added. This owner-only
     file is best effort, resets before exceeding 256 KiB, and can be removed
     while idle. It is never used for learning or sent to the evaluator.
     Older refusals have no retrospective details.
   - A one-off request (`one_off`, result `instance_only`) learns nothing, so
     its `events.jsonl` row keeps no content: only `session_id`, `turn_id`
     and `correction_digest` (SHA-256 of the correction). A retry of the same
     turn returns `already_recorded`; a different message for that turn is
     refused as `turn_conflict`. Older `one_off` rows that still hold the task,
     action, outcome and correction are read as before and are not rewritten.
   - Optional inference (`infer_personal=True`, needs `user_scope`): a
     correction that the learning judge reads as the user's own portable way
     of working, not a project convention, stays a local practice and also
     becomes a candidate in the personal store. Normally a second opted-in
     project of the same user must support the same practice. Many sessions
     of one project count once. A new candidate can also qualify on one
     directly stated first-person standing preference in a single correction.
     An independent check must confirm the full portable obligation in context.
     Each supporting quote must occur exactly once. Different lengths are
     allowed when each longer quote contains the shorter verbatim. A stated conflict
     blocks the candidate. The personal store gets only the generalised
     practice and opaque per-project tokens. Inferred practices reach only
     opted-in projects and are skipped where the project has its own practice
     from the same candidate. Off by default.
     Each read checks for live support from bound, enabled projects opted in
     to inference. Ordinary promotion needs at least two such sources.
     Single-source promotion needs its original source. A local revision,
     replacement or revocation of a source project's own practice retracts
     that project's support, also after promotion; a one-off exception or a
     local override does not. With fewer supports the inferred version is
     withheld, not revoked: it is treated as suppressed by every delivery
     path, stays revisable and revocable, and returns when the basis does
     (a source re-enabled, re-bound or opted in again). A retracted support
     is not restored automatically; a later matching correction in that
     project does not re-support a promoted practice. Nothing is revoked on
     the user's behalf.
     Authority follows the current version, not lineage. A version the user
     set for all projects, or an explicit all-project revision judged a full
     replacement (it keeps nothing the user did not restate), is the user's:
     it reaches every bound project, also without inference, is never
     withheld, and in a source project meets that project's own practice by
     ordinary precedence (project practices first; nothing local is erased).
     Any other revision of an inferred version, a partial one included (and
     any reading that does not say full), still carries inferred content: it
     stays inference-gated and needs the basis above. A restore takes the
     authority of the version it restores. "Full" is judged independently of
     whether the new version keeps or strengthens the old rule.
     A trusted opening or eligible post-expiry prompt in a project where
     such a version is not delivered (inference off, its source project, or
     withheld) gets one extra change-only reading of those practices, only
     when one exists: at most four, ranked by the prompt's own words; one
     call without retries, limited to the time left in the interactive
     window and skipped when under three seconds remain; after the visible
     applicability call, so delivery is never delayed by it. A practice
     ranked out, or a skipped or failed reading, means no change from that
     prompt; a later correction can still change it. An explicit revision or revocation found there follows
     the normal opening path (immediate validation, or deferred and bound to
     the decision's recorded version); nothing else from that reading is used:
     the practice is never judged for applicability, delivered, offered or
     counted there. Control, untrusted and ordinary paired prompts never get it.
   - The bridge config is unchanged. `bridge.json` needs no new key.

3. Bridge config `$B/bridge.json`, mode `0600`:

   ```json
   {
     "schema": "learning-universal-hook/1",
     "enabled": true,
     "client": "codex",
     "project_root": "PROJECT",
     "project": "NAME",
     "engine_root": "<state>/engine",
     "state_directory": "<state>/bridge",
     "codex_home": "<state>/codex-home",
     "control_share": 0.0,
     "patch_excerpts": true,
     "human_attribution": true
   }
   ```

   `human_attribution` belongs only in a dedicated interactive profile; see
   Human attribution. Without it the bridge gives guidance only.
   `control_share` is the share of sessions in the `control` arm (no guidance,
   same applicability decision). Use `0.0` for normal use (the default; the
   behaviour is unchanged). A nonzero share is for an isolated evaluation
   only, never for a mixed-user experiment: a control session never feeds
   learning, so its corrections, including a legitimate revision or
   revocation, are dropped. The bridge fixes the session's arm before it
   queues anything, also when `before_action` is withheld or fails, and
   passes it to the engine; with a nonzero share an undeterminable arm is
   `control`. In a control session no `learn` job is queued, the opening
   prompt's change is not recorded, and Stop queues no `observe` or
   `outcome` job and keeps no previous turn, so nothing reaches practices,
   outcome hypotheses, verification, trials, promotion or suppression and
   fallback. A worker also skips any queued `learn` or `outcome` job of a
   control session. Measurement stays separate: the engine keeps the
   control applicability decision, and each control turn appends one
   content-free line (decision, applicable and conditional counts, withheld, status, step,
   failure and edit counts) to `<state>/<digest>/control.jsonl`.
   `"control_repeats": true` (optional, default `false`, needs
   `human_attribution`) measures repeated corrections in control. It sends
   each human control prompt that follows a kept control turn, with that
   turn's task, trace and outcome, to the same extraction call, validation
   and repair as treatment learning (usage phase `measure`). The pairing and
   input rules are the same as for `learn`. Only a message classified as no
   new practice that repeats an existing one is linked, by the treatment
   linking rules, to the previous control decision. The engine appends a
   content-free `repeat_check` and at most one `repeated_correction` with
   `"arm": "control"`. Nothing is learned, observed, delivered or
   versioned, and a session with a treatment decision is refused. Off, no
   control text leaves the bridge and control repeats are unmeasured.
   `summary()["arms"]` reports both arms with the same keys and rules:
   - `relevant_tasks`: distinct session and turn with an applicable
     practice (delivered in treatment, withheld in control), minus the
     prompts that were themselves repeats.
   - `checked_tasks`: relevant tasks whose next message in the session was
     classified successfully. Treatment `learn` jobs carry the previous
     turn ID and record a content-free `repeat_check` after a valid
     extraction, with no extra model call; control records it in
     `measure`. A failed or refused extraction records nothing. A linked
     repeat also counts as checked.
   - `unobserved_tasks` = `unobserved_followed` (a later message was
     recorded but never classified: opt-in off, untrusted or machine input,
     judge failure, a pairing older than the age limit, a job from before
     this field, or no turn ID) + `unobserved_terminal` (no later message
     recorded, so a repeat could not be seen).
   - `repeated_correction_tasks`: delivery misses among relevant tasks.
   - `rate_per_100`: over all relevant tasks; `null` while any task is
     unobserved, so it is usually `null` in the field.
     `rate_per_100_checked`: over checked tasks only; it leaves out the
     unobserved tasks, which may differ.
   Limits: a repeat is visible only in the next message of the same
   session. Selection misses are not in `arms`. The two arms come from
   different sessions, so the counts compare, they do not show a causal
   lift. Treatment data recorded before `repeat_check` existed shows as
   unobserved. The setup utility's `report` keeps `null` rates in `arms`
   and counts the `measure` phase in `judge_costs` (see Setup utility).
   `patch_excerpts` is optional and
   defaults to `false`. Set it identically for both arms. Optional:
   `"secret_hashes": "<absolute path>"` to a private file of SHA-256 hex
  digests, `"outcomes_enabled": true` (see Outcome learning) and
  `"trial_enabled": true` (see Restricted trials; it also needs
  `enable_project(..., trials=True)` in step 2) and `"outcome_model"`
  (see Outcome learning).

4. `$B/codex-home/hooks.json` (absolute paths, no `~`). The judge reads
   `OPENAI_API_KEY` from the environment. Only the hook command gets it:
   `<secret-runner>` is any secret manager command that fetches the key and
   runs the rest of the command line as a child with `OPENAI_API_KEY` set
   (for example a secret manager CLI's `run` subcommand). The detached
   learning workers inherit it from the hook. Codex itself never has it.

   ```json
   {
     "hooks": {
       "UserPromptSubmit": [{"hooks": [{"type": "command", "timeout": 30,
         "command": "<secret-runner> -- <python> -IB '<repo>/integrations/learning-development/universal_hook.py' --config <state>/bridge.json"}]}],
       "Stop": [{"hooks": [{"type": "command", "timeout": 30,
         "command": "<secret-runner> -- <python> -IB '<repo>/integrations/learning-development/universal_hook.py' --config <state>/bridge.json"}]}]
     }
   }
   ```

   The secret fetch runs on every hook call and counts toward the 30 s
   timeout. The setup utility writes a gated command instead (see Scope
   gate), which fetches it only for events of the project. Never put the key in `hooks.json`, `config.toml`, a file read by
   the hook, or the shell that starts Codex.

   Create an empty `$B/codex-home/config.toml`. Then sign in once in that
   home: `CODEX_HOME=$B/codex-home codex login`.

5. Start Codex in the project, without the key in its environment:

   ```bash
   cd PROJECT
   env -u OPENAI_API_KEY CODEX_HOME="$B/codex-home" codex
   ```

   On first start, review and trust the three hooks in the Codex hook UI.

6. Check: after one prompt and one Stop, `$B/bridge/<digest>/sessions/` holds
   one state file per session, and `list_practices("$B/engine", "NAME")`
   shows learned practices after a correction.

Removal: delete `$B`. Nothing else was changed.

### Detaching the older Codex learning hooks

`detach_legacy.py` removes only the two older pairs that `setup_universal.py`
refuses to run beside: `~/.local/share/mnemostack-learning-codex/dispatch
<event>` and `<abs>/python3 -IBS
~/.local/share/mnemostack-learning-codex-project/<digest>/run.py <event>`,
each for `UserPromptSubmit` and `Stop`. It is offline, never called by
`setup_universal.py`, and runs nothing it removes.

```bash
# Set PROFILE to the chosen Codex home and PRIVATE_DIR to a private backup directory.
D=(python3 -IB "$RUNTIME/integrations/learning-development/detach_legacy.py")
"${D[@]}" plan --hooks "$PROFILE/hooks.json"
```

Only after reviewing the plan, detach the recognized pairs before installing
the new setup. Keep the backup for rollback.

```bash
"${D[@]}" apply --hooks "$PROFILE/hooks.json" --backup "$PRIVATE_DIR/detach.json"
```

For rollback only, disable the new setup first and verify that its registrations
are gone. Then restore the same profile from the matching backup.

```bash
"${D[@]}" restore --hooks "$PROFILE/hooks.json" --backup "$PRIVATE_DIR/detach.json"
```

- Exact match only: canonical argv, the event of its slot, `--home`
  (default: your home), one digest per pair, hook keys `type`, `command`,
  `timeout`. Any other registration naming `mnemostack-learning-codex`, a
  duplicate, or half a pair refuses the whole run.
- `apply` first writes the exact original and the new content to a new
  `0600` backup (its directory is created or must be `0700`; an existing
  backup is refused), then replaces `hooks.json` atomically with its mode
  kept, refused if the file changed since it was read. It removes the
  matched hooks and any group they leave empty; event keys and all other
  hooks stay, re-serialized with a 2-space indent.
- `restore` writes the exact original bytes back only while `hooks.json` is
  unchanged since `apply`, byte for byte or as the same JSON (so a later
  `setup_universal.py enable` followed by `disable`, which re-serializes
  the file, still restores). Any other change is refused; the backup is
  kept.
- Trust: Codex keys trust by position. `config.toml` is not read or
  edited; entries of removed slots stay as stale records. `plan` lists
  every remaining hook that moves; a moved hook may land on a key recorded
  for another command, so check it in `/hooks`. Restore puts the legacy
  commands back at their old positions.
- Legacy files, `active` markers, configuration and registries are not
  touched: detaching stops the hooks from running, it deletes no data.

## Engine boundary

`_engine(config, op, **kwargs)` is the only code that imports the engine.
`before` maps to `assign_arm` and `before_action`, `observe` to
`observe_action`, `learn` to `learn_from_exchange` with `Exchange`, `outcome`
to `universal_outcomes.record_episode`, `universal_verification.verify_after_recording`,
`universal.reconcile_trials` and `universal_outcomes.judge_candidates`. To bind
another engine, replace this function only.

## Local project layout for assisted repairs

Off by default. Use the installed runtime's Python and scripts in WSL. This separate grant applies to one
already enrolled, enabled Codex project with shared enrollment, interactive CLI attribution, outcomes and trials.
For routed projects use the workspace router state and the exact immediate child directory. For a single
project use its setup state and root. The same command handles both. Review the plan before adding
`--apply`. No project IDs, hook changes or new agent instructions are required.

```sh
"$PY" -IB "$SCRIPTS/setup_router.py" layout-on --state "$STATE" --project-root "$ROOT"
"$PY" -IB "$SCRIPTS/setup_router.py" layout-on --state "$STATE" --project-root "$ROOT" --apply
"$PY" -IB "$SCRIPTS/setup_router.py" layout-off --state "$STATE" --project-root "$ROOT" --apply
```

Only a native interactive edit outcome queued after consent may use this access. The background worker
checks the current bridge generation, enrollment, project path and device/inode. It may consult bounded
directory names and metadata in the direct parents of the edited paths to corroborate an indirect correction.
Hidden entries are skipped. No file contents or recursive traversal are authorized. The existing filtered
model route can receive the filtered request, correction, artifact templates, check executable names,
applicable rules and aggregate evidence. Sibling names remain
local. A separate evaluation against independent evidence can run in the same worker if time permits.
This produces at most project trial guidance. It never performs the suggested edit itself.
The grant does not cover socket clients, remote projects, history import or other workspace children.
Removing the grant stops further lookups. An in-flight request can finish. Existing trials remain active
under normal expiry and withdrawal rules. Withdraw a practice
through the usual correction process. Reconfirm access if the project or bridge is replaced.
