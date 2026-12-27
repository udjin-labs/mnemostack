# Remote engine across machines

`client_hook.py` can run on one host (the client host, where Claude Code or
Antigravity runs) while the engine store stays on another (the engine host,
for example WSL). The two talk over one private Unix socket per binding,
carried by an OpenSSH remote Unix-socket forward that the owner starts. No
TCP port is opened, and nothing here installs or starts SSH.

## What crosses the socket

| Op | Request fields (exactly these) | Result |
|---|---|---|
| `enabled` | `v`, `op`, `account`, `client`, `project` | `true` or `false` |
| `eligible` (forwarded workspace only) | `v`, `op`, `account`, `client`, `project` (opaque alias) | Only literal `true` allows the client to proceed |
| `before` | the above plus `session_id`, `turn_id`, `task`, `opening`, `learn`; optional `learn_opening`, `trials`, `outcomes`, `patch_excerpts`, `decision_check`, `command_exits`, `prior_token`, `previous_task` | `decision_id`, `applicable`, `conditional`, `context`, `withheld`, `token`; `outcomes`, `patch_excerpts`, `decision_check`, `command_exits` only when requested |
| `learn` (learning only) | base plus `session_id`, `prior_token`, `token`, `task`, `action`, `outcome`, `correction` | `"queued"` |
| `observe` (learning only) | base plus `session_id`, `token`, `action`, `outcome` | `"queued"` |
| `outcome` (outcomes only) | base plus `session_id`, `token`, `task`, `steps`; optional `observation`, `partial` | `"queued"` |

- Protocol version 3: update both hosts together. `trials`, `outcomes`, `patch_excerpts`,
  `learn_opening`, `decision_check`, `command_exits`, `prior_token`, `previous_task`, `observation` and `partial`
  are the only optional fields. A client sends them only for an opted-in opening, trial, outcome or decision-check
  turn, or with `previous_task_context` (see Trials, Command outcomes,
  Decision checks judged on the reply, Previous task context), so without
  them the request is unchanged and older peers keep working.
- One JSON line each way, at most 128 KiB per request. The client sends the prompt already
  masked and bounded by its own secret patterns and hashes. Transcripts,
  secret hashes and the secret screen stay on the client host. The client
  host needs no API key.
- The engine host pins `engine_root`, `project`, `client` and `account` in its
  own private config. A request with an unknown or missing field, an unknown
  op, another binding, a session ID of another client, a malformed turn ID or
  task, or too many bytes is refused. Reported paths and commands are evidence only. The server
  never opens a reported file or executes a reported command. Only a peer with the server's own UID (`SO_PEERCRED`)
  is served. The server logs refusal codes only, never content.
- `before` runs `before_action` with `turn_id=None` and `record_turn_id`, as
  the local read-only path does, except for an opening change on a learning
  server (below). The arm comes from the server's
  `control_share`. A control session gets no guidance text.
- Read-only is the default: a server without `"learning": true` refuses
  `learn` and `observe`, issues no token and ignores `opening` and `learn`. A client
  config with `engine_socket` must not set a nonzero `control_share`.
- No cache and no fallback: if the socket is missing, unsafe, slow (22 s) or
  refuses, the turn gets `{}` and the client goes on without guidance.
- The client checks the socket before connecting: a socket owned by its user,
  mode without group or other bits, in a directory owned by its user with
  mode `0700`.

## Change status (no new field)

When a trusted opening turn's detected preference change is queued by the
server (`change` job written and its worker started), the server puts the
fixed host status constant (UNIVERSAL.md, Change status) in front of the
returned treatment `context`, followed by a blank line when guidance follows.
It is added only after the stale check and only with a token; control,
untrusted, non-opening and failed-enqueue turns never get it.

- A current client accepts only the exact constant at the very start (alone
  or followed by a blank line), and counts it only for its own opening
  request with this turn's token. It strips it before accounting, delivery and
  session state, then shows it after the host notice as in a local setup.
  Every engine render starts with a fixed English header, so learned text
  cannot produce the prefix; the constant elsewhere stays ordinary text.
- An older client shows it as part of the host text and keeps working. A
  current client with an older server gets no status. The protocol version,
  fields and calls are unchanged.

## Reverse learning (opt-in on both hosts)

Learning needs both `"human_attribution": true` in the client config (the
same trust boundary as CLIENTS.md, Learning) and `"learning": true` with a
private `"state_directory"` in the server config. A learning server needs
`control_share` 0: it is a dedicated non-control channel.

- Bilateral per turn: a token is issued only when the server has
  `"learning": true` and the client marks the turn `learn`. The client does
  that only with `"human_attribution": true` and only for an attributed
  turn (treatment arm, not injected, not an echo, not a whole-message markup
  envelope, a new turn's input). Any other turn, and every turn of a client
  without `human_attribution`, gets no token, so its Stop sends no action or
  outcome and it is never the previous turn of an exchange.
- The token is unguessable and bound to the session, the turn ID, the
  session's turn index and the digest of the task as received. The server
  counts every `before` of a session, with or without a token, so a token
  pair is adjacent only when no other turn came between them. Tokens and
  counts live in server memory only (newest 4096 each).
- A natural follow-up correction is the existing exchange of CLIENTS.md: the
  client keeps the previous turn's masked task, bounded step trace and
  outcome from its own Stop, and queues a `learn` job with the previous and
  the current token. The server accepts it only when both tokens belong to
  the request's session, the current turn directly follows the previous one,
  the task and the correction match the digests, neither token was used in
  that role, the previous turn is at most 12 h old and the engine's secret
  screen passes. It then queues `learn_from_exchange` with the turn ID from
  the token in its own queue.
- Opening revisions and revocations: the client sets `opening` on a
  session's first attributed prompt. The server passes `turn_id` to
  `before_action` only when it has not seen the session either. Later
  sessions revise or revoke through the same paths, so changes apply across
  sessions in the shared engine store.
- Observation: `observe` needs the turn's token, and the server uses the
  decision ID it stored for that token, once, only when the decision had
  applicable or conditional practices. For command outcomes and trials see
  below.
- Jobs: the client queues `learn` and `observe` in its existing queue. Its
  detached `--drain` worker sends them over the socket, so the hook never
  waits for a model. The server validates them and queues fixed jobs in its
  own queue. A detached `remote_engine.py drain` worker runs them with the
  existing `universal_hook` worker, in creation order. Guidance is withheld
  while older learning is pending in the client's queue or on the engine
  host (the shared pending signal of UNIVERSAL.md, which also covers local
  hooks on the same engine root and project). A socket client never writes
  that signal.
- Fail closed: an unknown, replayed, foreign or stale token, a server
  restart, a missing connection, a control session, an injected or machine
  input, and a missing token each drop the exchange or observation. Nothing
  is cached or retried.
- Opt-out: with `human_attribution` off, the client's `--drain` worker
  drops every queued `learn` or `observe` job instead of sending it, and the
  next Stop and prompt use no stored token.

## Standing instructions in the first message

Off by default. For a router-pinned server use `plan --learning --learn-opening` with the
usual private state directory. On the trusted interactive Claude Code or Antigravity
client also enable `--learn-opening` and install the matching hook command. Update both
peers first. Only the first attributed, complete treatment request may carry
`learn_opening: true` alongside `opening: true` and `learn: true`. The reply is unchanged.
If either side opts out, the additional classifier does not run.

After a clean preflight the server queues the prompt in its private state directory for
background classification. A proposed group of two to four independent
instructions gets a separate check in one additional call. The engine
[checks each scope](UNIVERSAL.md#learning-a-preference-from-the-opening-prompt)
before committing the group. This can send the first prompt to the model even with no
existing practices. Normal change handling stays separate. Masked, truncated, withheld
or change-bearing prompts are excluded. The server retains a session receipt without
prompt text across restarts. A later prompt invalidates a pending receipt. The worker
checks the age, live configuration pin, project and receipt again before classification.
Disabling this option does not withdraw rules already learned.

## Trials (opt-in on both hosts)

The remote client may receive a previously observed project symbol. It never receives the optional
prior-file hint from the local Codex hook. Only a trusted local treatment turn with patch excerpts
enabled can display that hint. It names a plain root-level file consistently inspected before independent
successful edits linked to the same symbol. Verify availability locally within the work already requested.
This is historical evidence only. It grants no permission to open files or run commands. The hint is
excluded from compaction replay. Ordinary task text or an edit can still mention filenames independently.

Reuse of already active outcome-derived trials needs `"trial_enabled": true`
in the client config (which needs `"human_attribution": true`) and in the
server config (which needs `"learning": true`).

- The client adds `"trials": true` to `before` only for an attributed
  learning turn. The server passes `trials=True` to `before_action` only for
  a trusted turn (server learning, client `learn`, treatment arm) and only
  with its own opt-in. Every other turn runs with trials off. The engine's
  own project `trials` flag still applies.
- No new op, call, raw data or cache. Observation stays token-bound, and
  only a trusted turn gets a token, so an untrusted turn never observes a
  trial. Withdrawal is the existing `learn` path.
- Fail closed on an older server: it refuses the unknown field, and that turn
  gets no guidance and no token. Nothing is retried without the field.

## Command outcomes (opt-in on both hosts)

Outcome learning from a turn's commands needs `"outcomes_enabled": true` in
the server config (which needs `"learning": true`) and the client's own
opt-in. `outcome_model` is optional and allowed only with `outcomes_enabled`;
it replaces the engine model for the background outcome steps only.

- The client adds `"outcomes": true` to `before` for an attributed learning
  turn. Only a trusted turn (server learning, client `learn`, treatment arm)
  on a server with `outcomes_enabled` gets a token bound to one outcome
  report. The server also records whether that turn had trials authorized
  on both sides.
- Consent acknowledgment: only when `before` carries `"outcomes": true`
  does its result add `"outcomes": true|false`, true exactly when the
  returned token is bound to one outcome report. Without the field the
  result is unchanged. Authorization lives only in the server's token
  entry: no field of a `before` without the acknowledgment (`learn`,
  `trials`, `opening`) and no field of `outcome` can grant it, so a token
  from a reply without `"outcomes": true` is refused for `outcome`. A client
  sends `outcome` only after it saw that acknowledgment for the same turn.
- `outcome` carries `session_id`, `token`, `task` (as sent in
  `before`, matched by digest) and `steps`, plus the base fields and
  optional `partial` or edit `observation`. No turn ID:
  the server uses the token's turn. By default `steps` holds 1 to 60 command steps,
  each exactly `{"text": str, "exit": int|null, "failed": bool,
  "tool_success": bool}`, with no output, excerpt or other field. `text` is
  the client's masked command line, at most 300 characters for Antigravity
  command-only reports and 400 for Claude Code.
- Only a positively known result is accepted. Antigravity: `exit` an integer
  (not a bool), `failed` true exactly when it is nonzero, `tool_success`
  false. Claude Code normally sends `exit` null and exactly one of `failed`
  and `tool_success` true. A pinned MCP command transport can report
  numeric exits for commands without edits only when the client opts in,
  the server authorizes the same tool name and `before` acknowledges
  `command_exits` for that turn. Unrecognized steps refuse the report.
- The server masks the task and the step texts again, applies the engine's
  secret screen, spends the token for `outcome` (once) and rebuilds
  canonical command steps. Its `drain` worker runs the existing background
  `outcome` engine job (`record_episode`, method evidence, verification,
  judging) in the existing queue, lock, arm check and deadlines, with the
  turn status `complete` (`partial` for a partial recovery), and appends one
  content-free stats line to `outcomes.jsonl` in the server state directory.
- `"partial": true` marks one bounded command recovery after a write
  (Claude Code or Antigravity CLI) or after a permission-mode denial
  (Claude Code only). The first step must have failed and every later
  one succeeded. The client omits the prefix and any edit. No patch
  grant is needed for these commands. A partial report cannot carry
  an edit or bundled observation. See [client restrictions](CLIENTS.md#command-outcomes-opt-in).
  The engine
  keeps it in `partial_recoveries.jsonl`, apart from the episodes, and only as
  a recovery from the first step to the last that kept the failed run's
  arguments. It is never a first run, a success-only lesson, or evidence for or
  against a hypothesis or trial. Where the complete episodes alone do not make
  a choice eligible, partial and complete recoveries of independent sessions
  may together produce a separate candidate. That candidate allows only
  "after this failure" (`recovery_only`), and it never replaces or blocks the
  candidate of the complete episodes. Its trial still needs a later complete
  session.
- Finish active exchanges and drain workers before upgrading. A restart
  invalidates outstanding tokens. Upgrade the engine host and its workers
  first, then the client hook together with its matching socket adapter.
  Review script and manifest pins on each host before restarting.
  Servers without partial support refuse the field. Claude-only partial
  readers refuse Antigravity partial reports. Neither case converts the
  report into a complete turn.
- Trials are reconciled in that job only when the engine's own `trials`
  flag, the server's `trial_enabled` and the client's `trials` for the
  token's turn all allow it. Without them nothing is promoted.
- Fail closed: a server without `outcomes_enabled` refuses `outcome`; a token
  issued without the client's `outcomes` is refused for it; an older server
  refuses the unknown `outcomes` field in `before`, and that turn gets no
  guidance and no token. Replayed, foreign, stale or unknown tokens and a
  task mismatch are refused.

## Successful edits over the socket

This is off by default. Enable `"patch_excerpts": true` and
`"outcomes_enabled": true` in both configurations, with client human
attribution and server learning. The Antigravity client additionally needs
`"verify_edit_files": true` locally to verify the edited file. An attributed
turn requests
`"patch_excerpts": true` together with `"outcomes": true` in `before`.
Only such a request gets a `patch_excerpts` boolean back. True requires a
trusted outcome token, a non-withheld turn and server consent. A false response leaves command
outcomes available. An older server refuses an unknown request field. Leave
the option off when updating peers separately.

An authorized `outcome` may mix command steps with edits within the same
60-step limit. Each edit contains exactly `text`, `detail`, `paths`, and
`"edit": true`. The one-element `paths` array repeats the project-relative
path in `text`. The server enforces the client-specific form. It cannot
inspect the original transcript or independently verify local file contents.

- Claude Code appends ` (Edit)` or ` (Write)` to the path. The client binds
  each edit to a successful direct tool result. Every command in an edit
  report requires `"tool_success": true` and `"exit": null`.
- Antigravity appends ` (edit_file)`. The client checks a full read, the
  edit result and the bounded resulting file. Only the changed lines cross
  the socket as complete zero-context diff hunks. The server checks hunk
  ranges and row counts. One edit may be followed by several successful
  sequential commands. One command may precede the edit. A baseline
  must recur unchanged after the edit. A simple read-only inspection
  may instead accompany the initial full read without repeating. It
  provides no baseline credit. In that case a standalone verified check
  after the edit must name the exact edited path as an argument, optionally
  prefixed with `./`. All commands require integer `"exit": 0` and
  `"tool_success": false`. The whole sequence is retained, including later
  inspection steps. For these edit reports only, each command may use up
  to the outcome record limit of 400 characters. Truncation is refused.

The recorded episode retains the edit label and the command's distinct
`exit_code` and `tool_success` fields. The method evidence keeps the edit
label in `edits[].files`. Use the episode to audit command provenance.

The path is limited to 200 characters. The excerpt has a matching path
header and bounded diff rows. Only Claude Code can send a sampled new file
or an excerpt-bound omission note.
Each edit must show added content. Up to 30 patch rows of 240 characters
each are allowed. The renderer counts each row plus six characters against
1,200 per edit and 2,400 per turn. A malformed, unsafe or secret-shaped
excerpt rejects the report. No command output or raw transcript is sent.
The private job queue and evidence store can contain source excerpts.
Method evaluation can send this evidence to the configured model.

At least one command after the final edit must qualify as a verified
change under the ordinary outcome rules. A later unrelated command does
not invalidate an earlier check. Recognized Antigravity inspections cannot
serve as checks. The server reconstructs and screens the steps before
queueing and in the worker. The same token cannot also report a second
outcome. The engine records verified changes and evaluates method evidence
through its existing pipeline. Trial activation still needs the separate
trial authorizations.

### Observing an already reported edit

When both peers opt into patch excerpts and the trusted turn has an observable
decision, the server can mark its opaque `before` token with `eo1.`. A client
may then include its ordinary `observation` object with exactly `action` and
`outcome` in the successful edit report. Older clients keep the token opaque
and send separate messages. Older servers never issue the marker. The marker
advertises support only. The server requires the complete stored token, matching
session and task, the original decision, both grants and both unused slots.
The report spends `observe` and `outcome` once.

One queued job validates the report again and observes before recording
the outcome. The server attaches the existing screened excerpts to the
matching edit lines only when the ordinary trace matches the ordered steps.
Read placeholders, earlier inspections, the first edit and the answer stay
in place. If matching or the combined privacy or size check fails, the
observer receives the original trace. A screened report that fails the
engine's relevance check can still supply the ordinary observation alone.
Malformed or unauthorized bundles are rejected. No patch field is added
to `learn` or `observe`, and no additional model call is scheduled. The
existing observer may see verified excerpts in its model input.

## Decision checks judged on the reply (client opt-in)

A conditional offer of a learned decision check (a recurrent project
version) may be committed in the reply alone, with no edit or command. The
local hooks then observe the turn on its recorded final answer (see
UNIVERSAL.md, Observation). Over the socket this needs the client setting
`"decision_check_replies": true` (only with `human_attribution` and
`engine_socket`; a local engine reports it itself). No server setting
changes.

- The client adds `"decision_check": true` to `before` only for an
  attributed learning turn, in the same single `before` call. Its result
  then adds `"decision_check": true|false`: true only when the server
  issued that turn's token and the decision recorded for it has such an
  offer. It is a boolean; no practice ID or text crosses for it, and the
  client never parses the guidance text.
- The client uses it only together with that turn's token. Stop then
  queues one `observe` when the client's own record of the turn exists and
  the final answer is substantive: a letter or digit left after masking, not withheld,
  and cleared by the local secret screen on the client host. A screen that
  errors or cannot load clears nothing (fail closed). The token binds the
  observation to the server's stored decision, once, as before; the server
  screens `action` and `outcome` again. No transcript crosses, only the
  bounded, masked trace.
- Without the setting the request and the reply keep their exact earlier
  shape, and a conditional-only turn still needs an edit step. An older
  server refuses the unknown field: that turn gets no guidance and no token.

## Previous task context (client opt-in)

With `"previous_task_context": true` (only with `human_attribution` and
`engine_socket`), a trusted turn that follows a kept trusted turn of the
same session adds `prior_token` (that turn's token) and `previous_task` (its
already masked task) to `before`. They are sent together or not at all.

- The server uses the text only as selection context, and only when the
  current turn is trusted on both sides (reverse learning on, treatment, the
  client's attribution), is not the session's opening, and the prior token
  is live, of the same session, issued for the immediately preceding turn,
  within the age limit, and its digest matches the text.
- Each prior token gives context once (`context`), apart from its one-shot
  learning use; learning still spends the token as before.
- Otherwise the pair is ignored and the turn is served as without it. A
  malformed pair is refused like any malformed field.
- Never an action or outcome; nothing is stored, no extra model call is
  made, and the reply is unchanged. A server restart loses the tokens, so
  the next turn gets no context.
- An older server refuses the extra fields: update the server first.

## One Claude Code profile across a forwarded workspace

Use this instead of the per-project setup below for an interactive Linux
Claude Code account on a second machine. Use your own SSH launcher
with the workspace layout described below. The owner approves one existing workspace on
the engine host and one client profile on the SSH host. Once connected,
an eligible new project can start in Claude before its first Codex session.
No hooks are written to repositories.

**Scope and consent.** Reserve this profile, socket and SSH account for
trusted interactive work. Check both user and project hook settings first.
Do not run older per-project Learning hooks or a local workspace hook on
the same events in the same projects. Save their configuration and remove
only the overlapping registrations or use a separate profile. Preserve
unrelated hooks. Neither installer edits native settings or grants trust.

The launcher uses the resolved WSL Git root (or resolved current directory
outside Git). It names the remote directory `local-` plus the first 16
lowercase hexadecimal characters of SHA-256 of the UTF-8 absolute root
string. The client accepts the exact direct child directory under the
approved remote parent. The engine matches that opaque name against direct
children of its own approved workspace. Start from the intended project
root. Unknown or ambiguous mappings, unrelated directories and nested
remote working directories are outside this binding. The identifier is
a routing key. Access depends on the private socket, owner and approved
roots. Use canonical paths and trusted directory writers on both hosts. If a remote
workspace is group-writable, every group member must be trusted.

**Before sharing content**, the workspace client sends an `eligible`
probe on each prompt and Stop. Only the protocol version, operation,
account, client and project alias cross the socket. It sends no project
path, session or turn ID, prompt, action or outcome until the server
returns literal `true`. A denial, timeout or unsupported operation stops
that event before client child or session creation. Detached learning
and observation jobs check again before sending content.

An alias cannot authenticate its sender. Use this forward only between
trusted accounts controlled by the same owner. The server checks the
binding and accepts a registered valid project or a child eligible for
automatic enrollment. The latter requires server learning permission and
an all-children router. The probe creates no project, grants no token and
calls no model. The subsequent `before` rechecks authorization. The
separate `enabled` query returns false for an unenrolled child.

The project path is not sent as a routing field. [Protocol 3](#what-crosses-the-socket)
can carry task text, session and turn identifiers, guidance and, for
authorized learning, actions, outcomes and corrections. These can contain
paths or other sensitive content. The engine may send filtered excerpts
to its model provider. Keep model credentials on the engine host only.
Human attribution and the interactive process check cannot prove who
typed the prompt. This mode does not enable trials, command outcomes or
patch excerpts. Use a separate setup for Antigravity or for a single
remote project.

### Engine host (WSL)

Use the approved [router](ROUTER.md#install-once) and its own packaged
runtime. Set `RUNTIME`, `STATE`, `WORKSPACE` and `OWNER_ID` to that
binding's exact values. Set `ACCOUNT` to the SSH login returned by
`id -un` on the client host. Use a new private directory `PRIVATE`
outside the workspace, Codex profile and router state. Choose short absolute socket
paths. Run the following in Bash.

```bash
umask 077
mkdir -m 700 "$PRIVATE"
server=("$RUNTIME/venv/bin/python" -IB "$RUNTIME/integrations/learning-development/remote_router.py")
options=(--router-state "$STATE" --workspace "$WORKSPACE" --user-scope "$OWNER_ID"
         --account "$ACCOUNT" --socket "$PRIVATE/engine.sock"
         --state-directory "$PRIVATE" --learning)
"${server[@]}" plan "${options[@]}"
```

This example authorizes reverse learning and enrollment on the first
eligible human prompt. If the first message is masked or truncated,
a later eligible prompt can enroll the project even in a resumed session.
Enrollment does not make a later prompt an opening instruction.
Omit `--learning` to serve only guidance for already enrolled projects.
Keep `--state-directory` in both modes. With `--enrolled-only`, enroll
the project on WSL first unless an approved tree covers it.
A status probe or Stop cannot enroll a child. With learning
enabled, Stop may report an observation for a previously admitted turn. To permit
[opening instructions](#standing-instructions-in-the-first-message),
also append `--learn-opening` to both hosts' options before planning.
The original router must already permit opening learning.

After reviewing the plan, save the approved server JSON to a **new**
file (0600). Start the foreground service using the approved credential
runner. The example assumes it accepts `--` followed by the command.

```bash
( set -C; "${server[@]}" plan "${options[@]}" > "$PRIVATE/server.json" ) &&
  "$RUNNER" -- "${server[@]}" serve --config "$PRIVATE/server.json"
```

### SSH transport and client host

On the client host, set `REMOTE_ROOT` to the existing launcher workspace
parent, typically `$HOME/remote-projects`. Prepare a separate private
directory `CLIENT_STATE` (mode 0700) outside that tree. Use a dedicated
socket path under that private directory, such as `$CLIENT_STATE/client.sock`. In a separate WSL terminal
set `CLIENT_SOCKET` to that **remote absolute path**, `HOST` to the SSH
destination and `ACCOUNT` and `PRIVATE` as above. Start the forward.

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -R "$CLIENT_SOCKET:$PRIVATE/engine.sock" "$ACCOUNT@$HOST"
```

Check that the forwarded Unix socket belongs to the client user and is
private. See [Setup step 4](#setup) for SSH forwarding requirements.
Do not reuse the launcher's other sockets. The forwarding process and
engine service must remain available.

On the client host set `DIR` to a trusted directory with matching copies
of `remote_client_router.py`, `client_hook.py`, `universal_hook.py`,
`remote_engine.py` and `interactive_launch.py`. Use the same client-side
socket path and the actual native Claude binary as `CLAUDE_BIN`. Review
the plan before enabling. Use Bash for these commands. This example
explicitly attributes prompts to the owner.

```bash
client=(/usr/bin/python3 -IB "$DIR/remote_client_router.py")
options=(--state "$CLIENT_STATE" --workspace "$REMOTE_ROOT"
         --engine-socket "$CLIENT_SOCKET" --interactive-executable "$CLAUDE_BIN"
         --human-attribution)
"${client[@]}" plan "${options[@]}"
"${client[@]}" enable "${options[@]}"
```

Register the printed `commands` once in that user's Claude Code profile
for `UserPromptSubmit` and `Stop`, using the [native hook shape](CLIENTS.md#setup).
Keep `--remote-workspace-pin` intact. Review both commands for trust.
Replacement of the pinned native executable requires fresh approval.
Disable the old client first, then use a new private state directory
and review the new commands.
Run your SSH launcher from a permitted WSL project. The process
must be interactive and the hook working directory must match the remote
project root in the event. Check the project
count with `setup_router.py status --state "$STATE"` on WSL after the first
eligible prompt. Enrollment alone establishes neither guidance delivery
nor a successful first action. The WSL router report excludes remote
prompt logs.

### Disable and rollback

Run `"${client[@]}" disable --state "$CLIENT_STATE"` on the client host.
Remove the two matching profile entries. Stop the dedicated SSH forward
and server, including their supervisors if configured. On WSL setting
`enabled` to false in the private workspace server config also invalidates
its child bindings. Treat any edit or replacement of this file as a binding
change. Restarting the server loses outstanding turn tokens. Keep the private
state for review. Disabling the WSL router or a project also blocks its
route and affects other attached clients. A model call already in progress
may finish. Disconnecting a client does not withdraw learned practices.
To revert to an older setup, restore only its saved registrations and
matching server and forward after the new ones are inactive. Review trust
again.

## Engine-side binding to a workspace router

Use this alternative to Setup step 1 for an existing direct child already
enrolled through the [Codex workspace router](ROUTER.md). You may
[enroll it before the first Codex session](ROUTER.md#enroll-before-the-first-codex-session).
Use the engine host's
original private runtime and canonical paths. Set `RUNTIME`, `STATE` (router
state), `PROJECT` (engine-side project root), `PRIVATE` (an existing private
directory outside the workspace, mode 0700), and `ACCOUNT` (the client's
account name returned by `remote_engine.account()` on the client host).

In Bash, preview the server configuration without writing files or opening a socket.

```bash
server=("$RUNTIME/venv/bin/python" -IB "$RUNTIME/integrations/learning-development/remote_engine.py")
options=(--router-state "$STATE" --project-root "$PROJECT" --client claude-code
         --account "$ACCOUNT" --socket "$PRIVATE/claude.sock")
"${server[@]}" plan "${options[@]}"
```

For Antigravity, use `--client antigravity` and a separate socket. For reverse
learning append `--learning --state-directory "$PRIVATE"` before planning.
Only when explicitly wanted, also add `--outcomes` or `--trials`. For either
client, add `--patch-excerpts` alongside `--learning --outcomes` to allow
successful edit evidence from an opted-in client. The existing
engine and client consent gates still apply. Nothing is inherited from the
Codex profile beyond its project binding. The default server only offers guidance.

Review the output and save that JSON to a new private server file (0600).
Continue at Setup step 2 using that file, its socket and its generated project ID
as `NAME`. Keep `router_state`, `source_root` and `router_pin` together on the engine
host. Neither paths nor the pin are client request fields. Transport setup
and client project checks remain separate. The proof validates the engine
directory, not the contents or identity of a checkout on another machine.

Requests and queued jobs recheck the owner, enrollment, enabled state and
directory identity. A changed server file invalidates the running binding.
Restart after reviewing changes. A changed configuration has a separate queue.
Disabling during an in-flight model call cannot cancel that call. The server
withholds responses if it detects a changed binding or stale guidance.

## Setup

`ACCOUNT@HOST` is the client host account, `NAME` the engine project ID,
`B=~/.local/state/mnemostack-learning` on both hosts.

1. Engine host: enable the project in the engine once (UNIVERSAL.md, step 2).
   Create `mkdir -m 700 -p $B/remote` and a server config, mode `0600`, for
   example `$B/remote-claude-NAME.json`:

   ```json
   {
     "schema": "learning-remote-engine/1",
     "enabled": true,
     "socket": "<engine home>/.local/state/mnemostack-learning/remote/claude-NAME.sock",
     "engine_root": "<engine state>/engine",
     "project": "NAME",
     "client": "claude-code",
     "account": "ACCOUNT",
     "control_share": 0.0
   }
   ```

   `control_share` is optional. Use one config, socket and server process per
   account, client and project. For reverse learning add
   `"learning": true` and `"state_directory": "<engine state>/remote"`, and
   keep `control_share` at 0. For trials add `"trial_enabled": true` on top.
   For command outcomes add `"outcomes_enabled": true` (and optionally
   `"outcome_model"`). For edit evidence also set `"patch_excerpts": true` on both hosts.
   On the Antigravity client, also set `"verify_edit_files": true`.

2. Engine host: start the server with the judge's key in its environment:

   ```sh
   <secret-runner> -- <python with mnemostack> -IB '<repo>/integrations/learning-development/remote_engine.py' serve --config $B/remote-claude-NAME.json
   ```

3. Client host: create `mkdir -m 700 -p $B` once, and keep copies of
   `client_hook.py`, `universal_hook.py` and `remote_engine.py` in one
   directory (`<dir>`). Include `interactive_launch.py` for launch checks.
   They need the Python standard library only. Client
   config, mode `0600`, `$B/claude-code.json`: as in CLIENTS.md, with
   `engine_socket` in place of `engine_root`. Add `"human_attribution": true`
   only for a dedicated interactive profile that should learn:

   ```json
   {
     "schema": "learning-client-hook/1",
     "enabled": true,
     "client": "claude-code",
     "project_root": "<client project path>",
     "project": "NAME",
     "state_directory": "<client home>/.local/state/mnemostack-learning/clients",
     "engine_socket": "<client home>/.local/state/mnemostack-learning/claude-NAME.sock"
   }
   ```

   The hook commands are those of CLIENTS.md step 2 or 3 without
   `<secret-runner>`: `python3 -IB '<dir>/client_hook.py' --config
   $B/claude-code.json --event UserPromptSubmit` (and `--event Stop`).

4. Engine host: forward the socket:

   ```sh
   ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
     -R '<client home>/.local/state/mnemostack-learning/claude-NAME.sock:<engine home>/.local/state/mnemostack-learning/remote/claude-NAME.sock' \
     ACCOUNT@HOST
   ```

   sshd creates the client socket with its `StreamLocalBindMask` (default
   `0177`, so mode `0600`) as `ACCOUNT`. sshd refuses to bind over a stale
   socket unless its `StreamLocalBindUnlink` is `yes`; otherwise remove the
   stale socket on the client host before reconnecting. The forward needs
   `AllowStreamLocalForwarding` (default `yes`) on the client host's sshd.

Removal: stop the forward and the server, delete the hook entries, the
configs and both state directories.

## Check

`<python with mnemostack> -IB '<repo>/integrations/learning-development/remote_smoke.py'`
runs the read-only main path and denials, then against an in-process
learning server whose job start is captured: a client without
`human_attribution` (prompt, Stop, correction: only `enabled` and `before`
reach the server, no token, no job, queued jobs not sent), the same flow
with a trusted client (one bound `learn` job), and token denials (replay,
other session, non-adjacent turns, an untrusted turn in between, task
mismatch, unknown token, observe without a decision, tokens after a
restart). It works in a temporary directory, uses `socat` as a stand-in for
the sshd relay when installed, calls no model and touches no real profile.

## Dependencies

- Client host: Python standard library and the bridge files above. Masking by the
  generic secret patterns and `secret_hashes` runs locally without
  mnemostack. The engine's own secret screen (`_flagged`) runs on the client
  only when mnemostack is importable there; without it the client relies on
  the local masking, and the server applies the engine screen before it
  queues anything.
- Engine host: mnemostack and the judge's key in the server's environment
  (inherited by its `drain` worker).

## Limits

- The shared pending signal covers `learn` and deferred opening `change`
  jobs (queued by the server's own worker). It does not cover `observe` and `outcome` jobs, changes made by
  other tools on the engine store, hooks of an older version, or another OS
  account. A queued job that waits longer than 150 s expires together with
  its marker, as before. The engine still refuses a result whose practices
  changed during the call.
- A server restart loses all tokens: the next correction of each open
  session is dropped, and a session it no longer knows may be treated as
  new for an opening change if the client also marks it opening.
- Human attribution is the client's trust boundary, not a proof.
- `account` is checked as a declared binding. Access is enforced by the
  socket mode on the client host and by the SSH login of that account, not by
  the field.
- One connection is served at a time. A second prompt waits for a running
  `before` or times out without guidance.
- Linux peers only (`SO_PEERCRED`). Not verified over a real SSH forward in
  the smoke; `socat` stands in for the relay.
