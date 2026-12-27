# Cross-client hook adapter

`client_hook.py` connects Claude Code and the Antigravity CLI to the same
project store as the Codex bridge (`universal_hook.py`, see
[UNIVERSAL.md](UNIVERSAL.md)). It reuses that bridge for masking, bounds,
state, the job queue and the single engine boundary (`_engine`), and the
public API of `mnemostack.learning.universal`. It holds no practice, topic,
keyword or client-specific lesson: everything learned lives in the engine
store. Nothing is installed or enabled by default.

## Events

| Client | Event | Adapter action |
|---|---|---|
| Claude Code | `UserPromptSubmit` (`prompt`, `session_id`, `cwd`) | `before_action` on the masked prompt. Output: `hookSpecificOutput` with `hookEventName: "UserPromptSubmit"` and `additionalContext`. |
| Claude Code | `Stop` (`last_assistant_message`, `transcript_path`) | Closes the turn. Steps come from Claude Code's own transcript (see Evidence). |
| Antigravity CLI | `PreInvocation` (`conversationId`, `cwd`, `lastUserInput`, `initialNumSteps`, `invocationNum`) | `before_action` on the masked `lastUserInput` once per turn. Output: `{"injectSteps": [{"userMessage": "..."}]}`. |
| Antigravity CLI | `Stop` (`conversationId`, `cwd`, `transcriptPath`, `fullyIdle`, `error`, `hookEventName`) | Closes the turn. Steps come from Antigravity's own transcript (see Evidence). |

The event comes from the `--event` argument of the hook entry. If the payload
also names an event (`hook_event_name` or `hookEventName`), the two must
match. Other events, other clients, events whose `cwd` is outside
`project_root` and malformed IDs give `{}`.

## Delivery, control and the notice

- The arm is assigned per session by `assign_arm` with `control_share`, fixed
  before anything is queued and passed to the engine. Both arms get the same
  applicability decision. Only `treatment` gets guidance.
- A control session is read-only: no `learn` or `observe` job and no opening
  change is recorded, whatever `human_attribution` says, so nothing reaches
  practices, trials, promotion or suppression and fallback. Each control turn
  appends one content-free line of counts to `control.jsonl` in the client
  state. A nonzero `control_share` is for an isolated evaluation only, never
  a mixed-user experiment: corrections in control sessions, including a
  legitimate revision or revocation, are dropped. The default `0.0` is
  unchanged.
- `"control_repeats": true` (optional, default `false`, needs
  `human_attribution`, local engine only) measures repeated corrections in
  control, as in the Codex bridge (UNIVERSAL.md). An attributed control
  prompt that follows a kept control turn of the same session is sent, with
  that turn's task, trace and outcome, to the same extraction call as
  treatment learning (`measure_repeat`). The input and pairing rules are those
  of Learning; an injected, machine-wrapped, unattributed, stale or unpaired
  prompt is not measured. Nothing is learned, observed, delivered or
  versioned. Off, no control text leaves the adapter, and a worker drops a
  queued `measure` job.
- The constant English host notice of the Codex bridge comes first in both
  arms whenever the engine has the project enabled. It tells the agent not to
  persist preferences to files unless the user asks for that. It holds no
  lesson content.
- The same change status follows the notice on the one prompt whose detected
  change was queued (UNIVERSAL.md, Change status). With `engine_socket` the
  server marks it in band (REMOTE.md, Change status); the client accepts it
  only as the exact leading constant, with this turn's token on an opening
  request, and removes it before accounting, delivery and session state.
- Antigravity: the text is injected as a user-role step, so it starts with
  `[Host-injected context. Not written by the user.]`. Its digest is kept in
  the session state, and a later input that carries it, the header or the
  notice is treated as injected. Such input gets no delivery, decision or
  learning.

## Prompt accounting (local, content-free)

Each new, non-empty prompt that is not an echo of injected text appends one
line to `prompts.jsonl` in this client's own state directory. Repeated
invocations of the same turn add nothing. Best effort, without fsync: a
failed write never changes the hook output. No extra engine call is made and
nothing on the wire changes.

- `client`, `engine` (`local` or `remote`).
- `before`: `ok` (a usable reply), `unavailable` (no usable reply: the engine
  failed, or the socket was unreachable, timed out or answered malformed),
  `withheld` (the remote server withheld guidance) or `skipped_pending`
  (local engine: older learning still pending, so no call was made), or
  `lost_after_reply` (a usable reply, but the existing `enabled` check after
  it answered false or not at all). An `ok` reply with nothing offered is "no
  guidance", not a failure.
- With `lost_after_reply` the reply is stale: no guidance or notice is
  delivered, the turn keeps no decision and, over the socket, no token, so
  nothing is observed for it. The turn is read-only: its Stop queues no
  outcome, trial or control measurement and keeps no previous turn, so the
  next prompt's correction of it is not sent for learning. Prior learning
  queued before the check is kept. Limit: the engine has already recorded the decision as made, so engine counts
(`summary()`, the Inspector, `report`'s `summary`) still include it as
delivered; only the hook's own `prompts.jsonl` row shows that it was not.
- `before_ms` (the `before` call alone) and `elapsed_ms` (the whole hook run
  in process, interpreter and secret-runner startup excluded).
- `withheld`, `offered` and `offered_chars` (guidance handed to the client,
  in characters, the notice excluded), `notice`, and the `applicable` and
  `conditional` counts of the reply.
- `arm`: the local arm, only with a local engine. With `engine_socket` the
  server owns the arm, so none is recorded.

No IDs, prompt text, guidance text or paths. `offered` means the hook
returned the guidance; it does not show that the client passed it to the
model or that the agent followed it.

## Repeated invocations

- Claude Code: the same prompt again before `Stop`, within 10 minutes, is
  the same turn and gets `{}`. Repeated `Stop` events (for example after
  another Stop hook continued the turn) update the stored turn but queue at
  most one observation.
- Antigravity starts at `invocationNum: 0`. Each continuation must advance
  that number by one in the same session. Both continuations and Stop can
  carry the exact original input or the exact host message injected by
  this turn's prompt hook. The pending record stores digests of the full
  inputs before masking or truncation. Earlier messages cannot authorize
  a turn. Stop checks the explicit request at its original step index and
  requires the single matching `SYSTEM_SDK` input immediately after it
  whenever the hook injected a message. An unverified injection cannot
  contribute to a later correction.
  `initialNumSteps` can grow after tools. It must never decrease. The
  adapter returns `{}` on continuations and preserves the original
  decision and attribution. A gap, expired turn or counter reset drops
  the original pending authority. A repeated input cannot upgrade it.

## Learning: read-only by default

Without `"human_attribution": true` the adapter is read-only: no exchange is
queued, and `before_action` gets no `turn_id`, so no revision or revocation in
a prompt is recorded. Delivery and observation still run.

With `"human_attribution": true`, the operator asserts that prompts of this
client in this project are typed by a person. Each next prompt is then a
candidate correction for `learn_from_exchange`, with the previous turn's
task, action and outcome and, with a local engine, its turn ID
(`prior_turn_id`), in a detached worker. The engine alone decides
whether it teaches anything. A prompt is excluded from exchange learning when any of
these holds:

- it carries injected text (see above);
- the whole message is one markup element (`<tag>...</tag>`), the generic
  shape of machine-generated messages;
- Antigravity: `lastUserInput` equals the previous turn's input, so no new
  human message is proven;
- the previous turn was not closed by `Stop`, is older than 12 hours, or was
  itself not attributed.

Assistant text, tool output and injected steps are never a correction.

## Learning from an opening prompt (optional)

Claude Code and Antigravity CLI can submit a first human prompt for a
background check for explicit instructions worth keeping. This can incur a
model request. It is off by default, even when Codex has permission. Only
enable it for the owner's own interactive client. A verified terminal
launch cannot establish who typed the prompt.

For a new local client config, add these options to the onboarding commands
before running both plan and enable. Set CLIENT_BIN to the trusted native
executable of the selected client.

```bash
options+=(--human-attribution --interactive-executable "$CLIENT_BIN" --learn-opening)
```

If you already use the interactive launcher, substitute
`--interactive-launch-only` for `--interactive-executable "$CLIENT_BIN"`.
Check for `"learn_opening": true` in the generated config and
`--learn-opening` in both printed hook commands. Register those exact
commands. An existing config is never overwritten. Review both hooks
again if changing consent. Commands with mismatched consent are rejected.

For a socket client, the same client options and command pin are required.
The engine host must independently authorize opening learning on a
router-bound learning channel. See [remote setup](REMOTE.md).
The opening check requires a new session, an admitted interactive human
prompt and a completed selection without a pending change. A later
prompt supersedes a queued opening. Control sessions do not train.

The shared engine can assess one standing instruction or two to four
independent instructions together. See [scope and confirmation](UNIVERSAL.md#learning-a-preference-from-the-opening-prompt).
A proposed group can add a second model call. Receiving guidance in a
client does not by itself enable opening learning there.

## Interactive launch only (opt-in, Linux)

`"human_attribution": true` covers every session of the config. When the same
project also runs automated sessions (`claude -p`, `agy -p`, scripts, agents
that start a client), add `"interactive_launch_only": true` (or
`setup_client.py --interactive-launch-only`, which needs
`--human-attribution`). All sessions still get guidance; only sessions
started through `interactive_launch.py` can learn.

Start the client by hand from a terminal:

    python3 -I <runtime>/integrations/learning-development/interactive_launch.py claude
    python3 -I <runtime>/integrations/learning-development/interactive_launch.py agy

The launcher refuses (exit 2, one line, nothing logged) unless stdin, stdout
and stderr are terminals, it runs in the terminal's foreground process group,
no non-interactive or scripted-input switch (listed under Interactive
executable) is given and no marker is inherited. It then sets `MNEMOSTACK_INTERACTIVE_LAUNCH` to its own
process ID and start time and replaces itself with the client (exec), so the
client is that exact process.

At each prompt the hook walks up from its parent, skipping shells (`sh`,
`bash`, `dash`, `zsh`) and its own first stage under a secret runner. The
first other process must be the stamped one, with the same start time, still
on a controlling terminal, in that terminal's foreground group, with a
terminal on stdin. Otherwise the turn is unattributed: nothing is learned,
measured or bound to a token, exactly as for a prompt that is not a new human
input. Stop, queued learn jobs and a remote server follow that turn's mode,
so nothing else needs the check. Arguments are inspected only by the
launcher and never stored; the hook reads `/proc` metadata and its own first
stage's command line, never the client's.

Fails read-only in these cases:

- the client was started without the launcher, including `-p`/`--print`,
  piped stdin or output, cron, CI and service starts;
- a client, script or worker started from inside an interactive session
  (it inherits the marker, but a non-shell process sits between the hook and
  the stamped process);
- the client delivers hooks from a non-shell child process, or does not pass
  its environment to hooks;
- the client command is a wrapper that starts the real client as a child
  instead of replacing itself (exec);
- any `/proc` entry cannot be read, or the session lost its terminal or
  foreground (a terminal that is closed or a client sent to the background).

Limits:

- It is an attribution boundary, not a security boundary: any program
  running as the same user can set the marker. It keeps honest automation out
  of learning; it does not stop deliberate forgery.
- Verify the process tree and environment forwarding in one isolated
  interactive session per client before relying on learning. Sessions
  stay read-only if the process or environment check fails.
- A person typing in a session started by the launcher is still the
  operator's assertion: the launcher proves an interactive start, not who
  types. Use it only for sessions a person drives.
- Linux only (`/proc`). Other systems are always read-only with this option.

## Interactive executable (opt-in, Linux, no launcher)

The same per-prompt guard for the normal, unchanged `claude` or `agy`
command. Set `"interactive_executable"` to the absolute path of the client's
own native binary (or `setup_client.py --interactive-executable PATH`, run with
the packaged runtime's own interpreter path, not a symlinked runtime path, which
needs `--human-attribution`, cannot be combined with
`--interactive-launch-only`, and refuses a path that is not an executable
native ELF file owned by you or root and not writable by others). The value
is part of the config, so a router pin covers it.

At each prompt the hook walks up from its parent, skipping shells (`sh`,
`bash`, `dash`, `zsh`) and its own first stage under a secret runner. The
first other process must:

- run exactly that binary (`/proc/<pid>/exe` equals the configured path's
  real path; a different, upgraded-and-deleted or wrapper process does not);
- belong to the hook's own user (all uids equal);
- be in the foreground process group of its controlling terminal and read
  stdin from that same terminal. Redirected, closed or other-terminal stdin
  is refused; stdout and stderr are not checked, because a TUI such as agy
  1.6.1 sends them to its own log files while still interactive;
- carry no non-interactive or scripted-input switch anywhere in its own
  command line, also when started over an SSH terminal: `-p` or `-i`, alone
  or in a short-option cluster (`-cp`, `-ci`, `-ifoo`), and any option that
  starts with `--print` or `--prompt` (`--print=...`, `--print-timeout`,
  `--prompt`, `--prompt=...`, `--prompt-interactive`) or with
  `--output-format` or `--input-format`. An interactive session started with
  a scripted first input is withheld as a whole: that input is not the
  user's typing, and the session cannot be split safely.

Otherwise the turn is unattributed, exactly as with the launcher option. The
client's command line is read in memory only and never logged or stored. The
launcher option and its marker keep working unchanged; its argument check uses
the same switch list.

Limits, in addition to those of the launcher option:

- A client binary that is a script (a `#!` file, or a package-manager shim)
  never matches, because `/proc/<pid>/exe` is its interpreter: point the
  option at the native binary itself. It was confirmed that `agy` hooks run
  as `sh` under `agy` and that `/usr/bin/claude` on the remote Linux host is
  a native ELF file; the full hook tree of each client must still be
  confirmed once in an interactive session before relying on learning.
- Automation that drives the client through a pseudo-terminal (`expect`,
  `script`, `tmux send-keys`, a PTY library) looks interactive and is
  attributed. Only non-interactive switches that the client itself accepts
  and that are listed above are recognised; any other batch mode of a
  client is attributed if it keeps a foreground terminal.
- A client started by another interactive program on the same terminal in
  the foreground (for example from an editor's terminal) is attributed when
  its own process passes the checks.
- Linux only. After a client upgrade that replaces the binary behind a
  versioned symlink, the configured path still resolves to the new binary;
  a rename of the path itself makes every session read-only until the
  config is updated.

## Trials (opt-in, default off)

`"trial_enabled": true` lets this client reuse outcome-derived trials that are
already active in the engine store (started by the Codex bridge, see
UNIVERSAL.md, Restricted trials). It needs `"human_attribution": true`; a
config with trials and without it is refused.

- Per turn, `before_action` gets `trials=True` only for an attributed
  treatment turn (the conditions of Learning above). Control, injected, echo,
  machine-wrapped and unattributed turns run with trials off.
- The engine still offers a trial only when the project was enabled with
  `trials=True`, through its own bounded conditional guidance.
- No new call and no cache: the flag rides on the existing `before_action`
  call, and each turn decides again.
- The adapter never starts or ends a trial on its own. Only an outcome job
  (see Command outcomes) runs the engine's `reconcile_trials`, and only when
  both `trial_enabled` and `outcomes_enabled` are set.
- Observation and withdrawal use the existing paths (one `observe` per turn,
  revision or revocation through `learn_from_exchange`). A decision made with
  trials off holds no trial, and observation judges only what the decision
  offered, so an unattributed turn cannot promote or suppress a trial.

## Command outcomes (opt-in)

`"outcomes_enabled": true` (default `false`) lets Antigravity and Claude Code
turns feed the outcome store of UNIVERSAL.md (Outcome learning) through the bridge's own
`outcome` engine op: `record_episode` (deterministic, no model call), then the
existing verification and judge steps where the engine has a model.
`"outcome_model"` (optional, needs outcomes) overrides that model for these
background steps only (local engine). Both need `"human_attribution": true`.
With `engine_socket`, `outcome_model` is refused (the server owns it); see
Remote reports below.
With `"trial_enabled": true` as well, the job then runs `reconcile_trials`
(the engine's own `trials` flag still applies). Delivery keeps deciding trials
per turn, so this never offers trials to an unattributed turn.

The following rules cover whole turns. A mixed turn may instead qualify
for one bounded command sequence below. Both paths require the same
human attribution and outcome permissions. Only one outcome is queued.

- it is an attributed treatment turn (see Learning; never control, injected,
  echo, machine-wrapped or a repeated input) and was bound and completed (see
  Evidence: idle, no error, all rows `DONE`, final answer reached);
- Antigravity: outside the verified edit case below, every step is one `run_command` call with its own explicit
  integer `exit_code`; each model response makes at most one call and each
  result follows its own call before the next one (parallel calls are
  dropped, no order is inferred);
- Claude Code (observed with 2.1.345): every step is a foreground `Bash`
  `tool_use` with a string `id`, `caller.type` `"direct"` and no
  `run_in_background`, alone in its assistant entry and made after the
  previous result. Each user entry in the turn is exactly one `tool_result`
  whose `tool_use_id` is the open call, with either `is_error` exactly `true`
  and a string `toolUseResult` (failure) or `is_error` exactly `false` and a
  `toolUseResult` object with `interrupted` exactly `false` (success).
  Assistant text closes the turn after the last result. Stop can arrive
  before that text is written; then the bound Stop's non-empty
  `last_assistant_message` (presence only, never parsed) closes it instead,
  only when the last call has a complete result and no later prompt follows.
  When only the last call's result is missing and an earlier call failed,
  the transcript is reread up to three times within 1 s; otherwise there is
  no wait, and a turn still open after that gives no outcome. Any other user entry
  (meta, interrupt), a denial or cancellation that ends the turn,
  `interrupted: true`, a `permissionDecision` on any entry, call or result
  that is not `"allow"` or an object with `decision: "accept"` (observed with
  2.1.345 as `{"decision": "accept", "source": "config", "reasonType":
  "classifier"}`), a `sourceToolAssistantUUID` that does not name the calling
  assistant entry, a missing or conflicting status, or a reused ID drops the
  turn. A failure counts only with that positive decision on its result
  entry, because a denial can look like a failure. Result contents are
  never read. There is no exit code: success is sent as `tool_success: true`
  with no exit, which the engine counts as the outcome of a retry after an
  explicit failure (`recovery`) or as the last check after an edit
  (`verified_change`, edits below), never as a first run;
- outside the Antigravity edit case below, no other tool ran in the turn (its effect, such as an edit, is not
  recorded, so it could fake a retry without change). Exception, Claude
  Code with `"patch_excerpts": true` (needs outcomes and, over a socket, the server grant below):
  bound `Edit`/`Write` calls and a bound `Read` of a file that a later
  bound edit changes, with a successful `Bash` check after the last edit
  and no failed result in the turn. The read is left out of the job, and
  each edit carries its bounded, screened patch excerpt. Exact rules:
  UNIVERSAL.md, "Claude Code successful edits";
- no command line or task was masked, cut or screened as secret-shaped, and
  no step went unrecorded;
- a command failed, the local engine has recovery evidence for the operation,
  the turn qualifies as a successful edit, or trials allow a clean command
  sequence with a later check to be considered for success evidence.

For mixed turns, the adapter first checks for a partial recovery after
a write (below). Otherwise it can use leading commands from the start
of the turn to the first write,
other concurrent call, background command or other call or result whose effect is
unknown. Read-only client tools (Claude Code `Read`, `Glob`, `Grep`;
Antigravity `read_file`) are passed over and never reported. Several of them in
one model response are passed over too, when each call has its own result
before the next response: they change nothing, so their order does not matter.
One foreground command may run beside them and is used as a command. Its result
must be provably its own: in Claude Code by the call ID; in Antigravity, where
results name no call, as the only result of the response with an `exit_code`,
with the same code in the client's own heading (compared locally, never sent).
The order of the results is not used. Any other second command, any other tool,
or a result that cannot be bound ends the evidence before that response.
A response whose commands are all plain usage requests (a program, at most one
sub-command word, then `--help`; or a program and `--version`), alone or beside
reads, is passed over in a mixed turn when each has its own finished result,
whatever its exit code. This follows the engine's rule that a usage request is no run, no
failure and no success; it is stricter: no other option, quote, variable,
operator, input, `-h` or background call. A repair after such a request can
still be joined to the failure before it. The request itself is not reported,
also not in a turn of commands alone, unless the turn has an edit. The rule
relies on the `--help` convention; a program that ignores it is not detected. A shell
command is never taken as a read, also not `ls` or `cat`. In mixed turns
Antigravity also accepts a complete sequence of plain `--help` calls for the
same executable by absolute or dot-relative path. Only semicolons may
separate them, optionally with intervening literal text printed by
`echo` in single or double quotes. No expansion, redirection or other operation is
permitted. The combined exit status is never evidence. Each used command
meets the result rules above. The job has the same fields and says nothing
about the other calls. No setting is needed beyond `outcomes_enabled`.

- Commands after that point are never joined to those before it, so an edit
  between a failure and a success never looks like a plain retry. A turn
  starting with an edit has no leading commands.
- The commands end before a changed retry of the same program that failed too:
  its recovery may come after the cut, and the engine would count it as
  contrary evidence.
- Nothing is reported when a used command succeeded and a left out run of the
  same program failed.
- A denial or interruption anywhere in a Claude Code turn drops the turn, with
  the one exception below. The record tells a denial from a missing result, but
  not that the denied call never ran (the client 2.1.345 also knows denials
  after a run).
- Recovery after a mode denial (Claude Code over a socket only). When every denial of the
  turn came from the permission mode alone (`toolDenialKind`
  `"permission-rule"`, decision `reject`, source `config`, `reasonType`
  `mode`), one recovery wholly after the last denial may be reported with
  `"partial": true`: an explicit failure, the next run of the same program,
  which kept every argument, added some and succeeded, and the commands
  between them, each bound as above. Both runs are plain command lines without
  shell operators. The turn may hold no other failed command, no other run of
  that program and no background call; usage requests are ignored. The denied
  call and everything before it are never sent, and nothing assumes that it did
  not run. A denial by a person or by a deny rule, a denial of another or
  unknown form, or an interruption still drops the turn. With a local engine
  nothing is reported.
- Recovery after a write (Claude Code and Antigravity CLI, local or
  socket). In a completed turn with paired calls and results, a project
  write (Claude `Edit` or `Write`, Antigravity `edit_file`) must precede
  the first failed command. The adapter keeps the sequence from that
  failure through the last command, a successful retry of the same
  operation that retains the original arguments and adds at least one.
  Intervening commands must succeed and use other programs. The retry
  must end the tool sequence. A second failure, parallel or background
  calls, mixed retry transports, shell operators, directory switches,
  or a recorded working directory outside the project exclude this path.
  Claude uses direct Bash or a separately pinned socket command tool.
  Antigravity requires a matching exit heading and numeric result.
- The write establishes a boundary only. This outcome needs no patch
  permission and includes no edit step, excerpt or tool output. Command
  text can still contain paths. Turning off excerpts alone leaves command
  outcomes enabled. Separate observation permissions still apply.
- Neither partial path establishes a first run or a successful edit.
  See [how partial evidence is used](REMOTE.md#command-outcomes-opt-in-on-both-hosts).

The job holds the session ID, a stable turn ID from the client's own record
(Antigravity `i<step_index of the user input>`, Claude Code `u<uuid of the
prompt entry>`), the masked task and, per command, only its masked line,
status, exit code (or none), `tool_success` and failed flag: no output,
answer or transcript path. Only an edit step of a `patch_excerpts` turn adds
its project-relative path and its bounded patch excerpt. A local job (either
client) also carries `attribution_turn_id`, the adapter's own prompt-level
turn ID (`t<n>`) that the turn's decision was recorded under; the native turn
ID stays the episode ID, and the worker passes the field to the engine's
`outcome` op only when its shape is valid. The remote report never carries it.
The worker checks the turn ID shape and
every step again and does not read the transcript. A second `Stop` of the
turn queues nothing, and `record_episode` is idempotent per session and turn.
Observation is unchanged by any of this, except that a local Claude Code turn queued as a
`patch_excerpts` success job shows each bound edit in its observation trace
with that same screened, bounded excerpt (no note "patch content not
included"). A rejected, unbound or mismatched edit, a control or untrusted
turn and every turn without the opt-in keep the note and no content.

Remote reports (`engine_socket`, needs the server's `outcomes_enabled`, see
REMOTE.md): a trusted turn's `before` adds `"outcomes": true`, so the server
may bind that turn's one-use token to one outcome report. The reply must then
carry the server's boolean `"outcomes"` acknowledgment. A report requires
`true` for that same turn. A command-only report requires a failed command
unless trials permit a whole clean sequence with a possible later check. The
detached worker sends `outcome` with the session ID, that token, the task as
sent in `before` and per command exactly `text`, `exit`, `failed` and
`tool_success`, plus `"partial": true` for a partial recovery only. No turn ID, model, output or transcript is sent, and there
is no extra call on the prompt path. Control and untrusted turns have no
token and send nothing. An older server refuses the `outcomes` field, so the
turn gets no guidance or token and nothing is reported; a server without
outcomes acknowledges `false`, and the report is withheld. After an opt-out the
worker drops queued reports.

For remote edits, explicitly enable `human_attribution`,
`outcomes_enabled` and `patch_excerpts` on the client. On the engine host use
`--learning --outcomes --patch-excerpts` (REMOTE.md). Each trusted prompt
requests `"patch_excerpts": true` alongside outcomes. Only requests with
this field expect the extra boolean reply. Missing or malformed replies
invalidate the turn's grant. Both acknowledgments must be true, with a
current treatment token and no withheld guidance. A false patch grant
leaves command-only reporting available.

Only the `outcome` report carries edit data. Each bound edit adds exactly
`text` (relative path and tool), `paths` (that single path), `detail` (the
screened excerpt) and `edit: true`. The client drops the report if an edit
lacks a safe excerpt with an added line. It rechecks the turn binding,
profile and transport limits before sending. The engine host verifies
the check's relevance to the edit and applies its own secret policy.
The standalone client uses the bridge's masking and optional secret hashes.
No read contents, tool output or transcript enter the report. Disable `patch_excerpts` and any
`verify_edit_files` setting to stop edit reports.

For a due observation on a qualifying edit, a capable server marks the
opaque token in its existing grant. The client then sends the ordinary
`action` and `outcome` strings in an `observation` field of that single
edit report and skips the separate `observe` job. The server can add
the verified excerpt to its matching edit line for observation only.
The client never adds excerpts to this pair, correction history or
previous-task context. A token without this capability keeps the separate
observation path. There is no negotiation request or retry of a submitted
observation. The capability grants no access by itself.

### Antigravity edit verification

The additional client setting `"verify_edit_files": true` permits a local
file comparison at Stop. It defaults to false and applies only to
Antigravity. This client needs both `patch_excerpts` and `verify_edit_files`
together, plus outcomes and human attribution. Remote turns require
the two acknowledgments and current token above before opening the file.

The supported sequence starts with one complete `read_file`, one
`edit_file` on the same absolute project path and a `run_command`.
Path, target, replacement and command arguments are read as the JSON
string literals the CLI records. Any other form yields no edit evidence.
Further commands and complete reads of the same verified result are
allowed. Each command must exit with integer zero. At least one command
must name the edited relative path or repeat an identical successful
baseline command from before the read. The engine checks relevance
independently. All commands stay in order. Only verified Antigravity
edit reports use the outcome engine's 400-character command bound.
The ordinary trace and command-only reports keep their 300-character
bound. A truncated command cannot establish edit evidence.
Step indices must be consecutive. Each call needs its own adjacent
completed result. One exception allows the initial full read alongside
a single supported read-only inspection. Both results must immediately
follow that response and finish before the edit. Exactly one carries
an exit code, so either result order is valid. The client keeps the
inspection command without inferring an order between it and the read.
It cannot serve as a baseline. Repeating it later makes the report
ambiguous and ineligible. A separate verified post-edit check must name
the edited file as a relative argument (optionally prefixed with `./`).
The local worker and socket server apply the same check. Multiple edits,
other parallel calls, partial reads and unfamiliar result formats yield
no edit evidence.

The CLI confirms the path, starting line and replacement counts. It
supplies no edit ID or authenticated postimage. The adapter requires
one literal target occurrence and compares the reconstructed bytes
with a regular user-owned file under the canonical project root. It
allows a single terminal LF omitted by the read renderer. The bound is
64 KiB. Links, unstable file identity, other whitespace differences and
unsafe content disqualify the report.

Only the screened, complete zero-context diff derived from the two edit
arguments can become evidence. The suffix ` (edit_file)` identifies this
verification method. The adapter never attaches file bytes, read output
or surrounding lines. Observation and correction history omit the patch.

## Evidence


- Claude Code: on `Stop`, the tail (8 MiB) of `transcript_path` is read. The
  path must be inside `transcript_root` (default
  `$CLAUDE_CONFIG_DIR/projects` or `~/.claude/projects`) and be a regular
  file owned by the user. The turn starts at the last plain user entry of the
  same `sessionId` (not meta, not sidechain, not a tool result) whose masked
  text equals the masked prompt, and whose `cwd` is inside the project. Steps
  are the `tool_use` blocks up to the next user message: `Bash` commands,
  edited paths of `Edit`, `Write`, `MultiEdit` and `NotebookEdit` relative to
  the project (no patch content, except bound `patch_excerpts` edits, see
  Command outcomes), other tool names, and the failed or
  completed status from the matching `tool_result`. Tool output is never
  forwarded. The trace and outcome are built and screened by the Codex
  bridge (`_trace`, `_outcome`, engine secret screen). If the turn cannot be
  bound, nothing is observed.
- Antigravity: on `Stop` with `fullyIdle: true` and no `error`, the tail
  (8 MiB) of `transcriptPath` is read. The path must be exactly
  `<transcript_root>/<conversationId>/.system_generated/logs/transcript.jsonl`
  or `.../transcript_full.jsonl` (default root
  `~/.gemini/antigravity-cli/brain`), with no symlink on the way, and a
  regular file owned by the user. Rows observed with CLI 1.5.31 carry
  `step_index`, `status`, `source` and `type`. The turn starts at the last
  `USER_EXPLICIT` `USER_INPUT` row; its single `<USER_REQUEST>` element
  (metadata may follow) must match the original prompt. The host message,
  when present, is bound separately as described under Repeated invocations. Steps are the
  `tool_calls` of `MODEL` `PLANNER_RESPONSE` rows: `run_command` with its
  decoded `CommandLine`, other tools by name only. A `MODEL` `GENERIC` row
  with `exit_code` gives the failed or completed status of the oldest open
  command. The final `MODEL` `PLANNER_RESPONSE` content is the answer.
  The bound `SYSTEM_SDK` input and `SYSTEM` `SYSTEM_MESSAGE` rows stay
  outside the action trace. The adapter never forwards thinking or tool
  results. The turn is not bound, and nothing is
  observed, when the client is not idle or reports an error, a row is not
  `DONE` (two exceptions below) or out of `step_index` order, another non-model
  row appears, a command lacks its result or a result its command, or the
  last row is not a final answer. A turn with an unverifiable injection is
  discarded.
  Without injection, an unbound turn can retain the task alone with
  no recorded steps.
  Exception, observed with CLI 1.6.1: a command that outlasts its wait becomes
  a background task, and its result row stays `RUNNING` after the task and the
  turn end. Such a row is accepted only as the client's own notice, naming a
  task of this conversation, in the place of an open command. That command's
  result stays unknown, the notice is never forwarded, outcome evidence ends
  before it, and no verified edit is taken from the turn. No success is
  reported for a program that also went to the background.
  Second exception, observed with CLI 1.6.1: a refused `read_file` (binary or
  missing file) ends as an `ERROR` row. Each read must have one uncoded
  result before the next response, and the row must repeat its own `error`
  text. At most one other call is allowed, a successful command with
  a single exit code confirmed by the client heading. A second heading,
  ambiguous group or missing result disqualifies the turn. The read stays
  unknown. Its text is never forwarded. No verified edit is taken from
  such a turn. Only in a group mixing a failed read and a command, if the
  last failure is followed immediately by a successful plain retry (same
  first two words, no later call to that program), evidence ends there to avoid
  counting later inspection as verification of an earlier command.
- Observation runs once per turn for a decision with applicable practices.
  Conditional offers alone require a recorded command or edit. Either
  client can supply a command. An Antigravity edit counts only after
  verification. Its client trace contains no patch excerpt. A socket
  server may use the verified report for observation as described above.
  Conditional IDs are kept apart from applicable ones. With a local
  engine, a conditional offer of a learned decision check is also observed
  on a substantive final answer when the client's record exists, as in the
  Codex bridge (see UNIVERSAL.md). With `engine_socket` this needs the
  opt-in `decision_check_replies` (with `human_attribution`); without it the
  wire is unchanged and remote clients keep the command or edit gate
  (see REMOTE.md). A reply alone also needs a successful local secret
  screen, which is unavailable on standalone hosts without the package.

## Previous task as selection context

On a fresh treatment exchange (`human_attribution`, an attributed prompt
after a kept trusted turn of the same session, within the age limit), the
selection call also gets that immediately preceding trusted user task as
background for a terse continuation, as in the Codex bridge. Never its
action, outcome or any file; nothing new is stored and no call is added.
Control, untrusted, read-only, dropped (`lost_after_reply`) and stale turns
keep no previous turn, so they never pass one. The engine screens it again
and drops it on an opening change.

- Local engine: automatic with `human_attribution`.
- `engine_socket`: only with the opt-in `"previous_task_context": true`
  (with `human_attribution`). The client then sends the previous task with
  that turn's own token, and the server uses it only after checking the
  token (see REMOTE.md, Previous task context). Without the opt-in the
  request is unchanged; an older server refuses the extra fields, so enable
  it only after updating the server.

## Storage

- Nothing raw is logged and no client transcript is copied verbatim.
  Session state holds the masked, bounded prompt of the open and the
  previous turn, the previous turn's bounded trace and outcome (only with
  `human_attribution`), digests, arm and decision metadata. Steps exist
  only in queued jobs until the worker hands them to the engine.
- State is isolated per client and project:
  `<state_directory>/<digest(client, project_root)>/`, mode `0700`. The
  engine root is shared, so all clients read and write one learned store.
  The engine locks its own store. Job order is kept per client only.
- The model never writes files for this. The notice tells it not to.

## One local client across an approved workspace

For local Linux or WSL interactive clients, start with an enabled
[workspace router](ROUTER.md#install-once) from the same private runtime.
The client can be the first to open a new child directory. There is no
need to open Codex there first. Use this only for a trusted workspace and
a profile reserved for the owner's interactive sessions. Learning can
send filtered task content to the configured model.

Set `CLIENT_BIN` to the native executable used by your normal terminal
command. Use `CLIENT=claude-code` or `CLIENT=antigravity`. For each
client, run the plan once and review the workspace, executable, runner
and enrollment mode before enabling.

```bash
setup=("$RUNTIME/venv/bin/python" -IB "$RUNTIME/integrations/learning-development/client_router.py")
scope=(--router-state "$STATE" --client "$CLIENT")
options=(--human-attribution --interactive-executable "$CLIENT_BIN")
"${setup[@]}" plan "${scope[@]}" "${options[@]}"
"${setup[@]}" enable "${scope[@]}" "${options[@]}"
```

Review the router's outcome and trial permissions first. This workspace
binding inherits both switches when enabled. It does not inherit patch
excerpts. The [one-project adapter](#onboarding-from-a-workspace-router)
has different defaults.

Optionally append `--learn-opening` to `options` before both calls if
the router already grants that permission. The default runner comes
from the router. Add `--secret-runner /absolute/trusted/runner` to
`options` if necessary. It must accept the client hook and preserve
interactive ancestry.

Register the two exact strings from `commands` once in the client's
user-level hook settings for the printed events. Use the native hook
shapes in [Setup](#setup) at profile scope, outside the repository.
Review trust in that client. The installer changes no native settings.
Start the usual CLI in a direct child or a directory inside it.
Scripted launches, nested repositories, symlink paths and other
workspaces are refused. If the approved native executable path changes,
review the binding before using the new binary.

A first eligible prompt can enroll the project and create the private
client config under router state. With `--enrolled-only`, the project
must already be enrolled or qualify through an
[approved repository tree](ROUTER.md#approve-a-parent-directory-once-for-terminal-codex).
A tree grant alone does not authorize a client. Stop and continuation events never enroll.
Disabled projects, replaced directories, changed approvals and existing
individual client configs are left alone. No settings are written into
project trees. Remote engines and client-specific overrides continue to
use separate onboarding.

To stop this workspace client, run
`"${setup[@]}" disable "${scope[@]}"` and remove the two native entries.
The private state remains. Re-enable with the original approved options
only. The command refuses a different binding.

## Onboarding from a workspace router

Use this option after the first interactive Codex prompt or [explicit
enrollment](ROUTER.md#enroll-before-the-first-codex-session). Use the same machine, user,
private packaged runtime and canonical direct child path. In Bash, set
`RUNTIME`, `STATE` (router state), and `PROJECT` to their absolute paths.

```bash
setup=("$RUNTIME/venv/bin/python" -IB "$RUNTIME/integrations/learning-development/setup_client.py")
options=(--router-state "$STATE" --project-root "$PROJECT" --client claude-code)
"${setup[@]}" plan "${options[@]}"
"${setup[@]}" enable "${options[@]}"
```

Review the plan before enabling. For Antigravity CLI use `--client antigravity`.
The recorded secret runner must accept the client hook command. If it only
accepts Codex, add `--secret-runner /absolute/trusted/runner` to both invocations.
Use the printed native commands exactly, including the configuration digest,
then review each hook in the client. The tool never registers or trusts hooks.
The outer process checks the event and live source before calling the runner.
No engine, owner, project, model, practice or Codex consent is copied or enrolled.
The client uses the existing local store for guidance and observation. To learn
from a trusted human's prompts, explicitly include `--human-attribution` in
both commands. Codex trials, outcome capture and patch excerpts stay off for
this client. Model use for selection and observation can still incur charges.

Each client config is fixed at `STATE/projects/<project-id>/<client>.json`,
with separate per-client state under the sibling `clients/` directory.
Custom config and state paths are unavailable in this mode. Modifying the
config invalidates the printed command. Disabling the router, disabling the
project, breaking its ownership binding or replacing the project directory
with a different inode prevents new events. Work already in progress may
finish. Router identity limitations also apply here. Remove the client hooks
to disconnect just that client. The router and its data stay in place.

## Onboarding from an enabled Codex setup

`setup_client.py` writes the client config of Setup step 1 from a local Codex
setup that `setup_universal.py enable` already made for the same project.
Run it with the interpreter of that setup's hook command:

```sh
<python> -IB '<repo>/integrations/learning-development/setup_client.py' plan \
  --client claude-code --state <state> --project-root PROJECT
```

`plan` (default) prints the config and the hook commands and writes nothing.
`enable` writes `<state>/<client>.json` (`0600`, `--config` to change) with
client state in `<state>/clients` (`--client-state` to change). It never
enables the engine again and never copies anything. `project`, the real
project root and `engine_root` come from `<state>/setup.json` and must match
`<state>/bridge.json`. The engine's own enabled record of the project gives
the model. The client therefore reads the same store as Codex, and a
correction or revocation recorded through any client applies to the next
prompt of every other client. The command refuses and writes nothing when
any of these holds:

- the setup is not an enabled local Codex setup, or its files disagree;
- `--project-root` is not the setup's root;
- the engine has not enabled the project;
- the client state overlaps the engine root or the Codex bridge state;
- the target file exists and is not identical to the generated config;
- the adapter's loader (`client_hook._load`) rejects the file.

The config is read-only (see Learning) unless `--human-attribution` is given.
`control_share` follows the Codex setup. These opt-ins are off by default and
are set only by their own flag, in both `plan` and `enable`:

| flag | config key | also needs |
|---|---|---|
| `--outcomes` | `outcomes_enabled` | `--human-attribution`; `outcomes_enabled` in the Codex setup |
| `--trials` | `trial_enabled` | `--human-attribution`; `trial_enabled` in the Codex setup |
| `--patch-excerpts` | `patch_excerpts` | `--outcomes`; `patch_excerpts` in the Codex setup; for Antigravity also `--verify-edit-files` |
| `--verify-edit-files` | `verify_edit_files` | Antigravity only, together with `--patch-excerpts` |

No flag implies another, and none is granted beyond what the Codex setup
itself recorded (`setup_universal.py --outcomes`, `--trials`,
`--patch-excerpts`). Any other combination is refused before anything is
written. Router clients (`--router-state`) refuse all four. The preview prints
one line per enabled option naming the fields it sends (see Trials and Command
outcomes); no content is shown. The hook commands do not change. Example, local
Antigravity with verified edit learning:

```sh
<python> -IB '<repo>/integrations/learning-development/setup_client.py' plan \
  --client antigravity --state <state> --project-root PROJECT --human-attribution \
  --outcomes --patch-excerpts --verify-edit-files
```

Other options (`secret_hashes`, `outcome_model`, `transcript_root`) are left
out. Add them to the config by hand, keeping the rules of Setup step 1.

An existing config is never rewritten. An identical one is kept, and any
other one, including one with options added by hand, is refused and left
unchanged. To reconfigure, edit that file by hand (the adapter reads it on
every event). To regenerate it, first move it aside, run `enable`, and copy
the options you want to keep back into the new file.

The remaining native step stays manual. Add the two printed commands to the
client in the shape of Setup steps 2 and 3, then review the hooks in the
client. The command does not change native settings, registration or trust.
By default the commands start `client_hook.py` through the Codex setup's
`--secret-runner`, on the assumption that this runner runs any argv. A
runner that admits only the exact `universal_hook.py` command cannot start
the client hook. Do not change that runner. Instead pass
`--secret-runner <absolute path>`, an executable regular file owned by you
or root and not writable by others. It is only named in the printed
commands. It is never run or changed.

Removal of one client: delete that client's own hook entries in its native
settings and its config file (`<state>/<client>.json`). Do not delete the
client state directory (`<state>/clients` by default). It is shared by all
clients of the setup, each in its own subdirectory. Project-wide stop:
`setup_universal.py disable` disables the project in the shared engine, so
it stops delivery and learning for Codex and for every onboarded client at
once. The client hooks stay registered but deliver and learn nothing until
the project is enabled again.

## Setup

Use the same `project` ID and `engine_root` as the Codex bridge for the same
project. Enable the project in the engine once (UNIVERSAL.md, step 2). The
config and directories belong to the user, need no elevated privileges, and
no global client configuration is edited. The adapter refuses to run as root.
For an engine on another host, see [REMOTE.md](REMOTE.md) (read-only by default, opt-in reverse learning).

1. Config, one per client, mode `0600`, for example
   `$B/claude-code.json`:

   ```json
   {
     "schema": "learning-client-hook/1",
     "enabled": true,
     "client": "claude-code",
     "project_root": "PROJECT",
     "project": "NAME",
     "engine_root": "<state>/engine",
     "state_directory": "<state>/clients",
     "control_share": 0.0,
     "human_attribution": false
   }
   ```

   `client` is `claude-code` or `antigravity`. Optional:
   `"control_share"` (default `0.0`), `"human_attribution"` (default
   `false`, see Learning), `"control_repeats"` (default `false`, local
   engine, see Delivery, control and the notice), `"trial_enabled"` (default
   `false`, see Trials),
   `"outcomes_enabled"` (both clients, local or socket, needs
   `human_attribution`), `"outcome_model"` (local engine only, needs
   outcomes), `"patch_excerpts"` (both clients, needs outcomes),
   `"verify_edit_files"` (Antigravity only, required together with
   `patch_excerpts`). These boolean options default to `false`. See
   Command outcomes for server permissions. Also available are
   `"secret_hashes"` (as in UNIVERSAL.md) and `"transcript_root"` (default
   per client, see Evidence).

2. Claude Code, in the project's local settings
   (`PROJECT/.claude/settings.local.json`, not the global settings):

   ```json
   {
     "hooks": {
       "UserPromptSubmit": [{"hooks": [{"type": "command", "timeout": 30,
         "command": "<secret-runner> -- <python> -IB '<repo>/integrations/learning-development/client_hook.py' --config <state>/claude-code.json --event UserPromptSubmit"}]}],
       "Stop": [{"hooks": [{"type": "command", "timeout": 30,
         "command": "<secret-runner> -- <python> -IB '<repo>/integrations/learning-development/client_hook.py' --config <state>/claude-code.json --event Stop"}]}]
     }
   }
   ```

3. Antigravity CLI: register the same command with `--event PreInvocation`
   (and `--event Stop` for `Stop`) and `<state>/antigravity.json` as config,
   in the user-level `~/.gemini/config/hooks.json` of an isolated `HOME`.
   The shape is a named hook set mapping events to a flat list of hooks:

   ```json
   {"ms-probe": {"PreInvocation": [{"type": "command", "command": "...", "timeout": 40}]}}
   ```

   Live observation with Antigravity CLI 1.5.31: this file and shape were
   loaded and the hook ran. A nested `"hooks"` array inside the event list
   (the Claude Code shape) failed to parse. A workspace `.agents/hooks.json`
   was not loaded in one `-p` run. A `Stop` entry of the same shape ran and
   its payload fields were observed.

`<secret-runner>` provides the judge's API key to the hook process only, as
in UNIVERSAL.md step 4. Removal: delete the hook entries and the client
state directory.

## Limits

- The Antigravity `PreInvocation` fields follow its hooks documentation (CLI
  tab). The `Stop` fields and the transcript row schema were observed with
  CLI 1.5.31; the transcript is not a public contract. If it changes, turns
  may stop binding. An observed CLI session echoed the injected message
  in both later `PreInvocation` calls and `Stop`. The adapter requires
  exact per-turn matches as described under Repeated invocations.
- Antigravity records commands with exit status and other tools by name.
  Verified edits additionally carry a relative path and a bounded diff in
  the outcome job. Multiple calls per response can be matched in order for
  observation. Only the initial read and inspection pair described above
  qualifies for edit evidence.
- Claude Code's transcript format is not a public contract. If it changes,
  turns stop binding and the adapter only delivers.
- Both clients support command outcomes and separately authorized edit
  outcomes locally and over a socket. The engine decides which verified
  evidence qualifies for learning. Only active trials can be reused.
- The stored task is masked and bounded at 4000 characters. Claude Code
  matches on this bounded text. Antigravity also compares a digest of
  the full original input to the explicit transcript request. A matching
  prefix alone is insufficient. A masked or truncated task cannot grant
  remote edit reporting or authorize Antigravity file verification.
- Fail open: any error, lock contention or the 25 s deadline gives `{}` and
  exit 0.
- Delivery alone is not evidence of learning. Compare the first relevant
  action on unseen tasks with and without guidance (`control_share`), with
  the implementation frozen before task selection.
