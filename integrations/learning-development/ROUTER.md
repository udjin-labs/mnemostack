# Codex workspace router (Linux and WSL)

By default, one opt-in binds a Codex profile to **all present and future non-hidden direct child directories** of one approved workspace. For a mixed workspace, use [explicit enrollment only](#explicit-enrollment-only) instead. Use a workspace whose contents and writers you trust. Each child gets a separate project on its first admitted interactive prompt. Its canonical path determines its project ID. A move to another child path creates a different project. The router also records the original directory device and inode in private state. If a replacement directory at the old path has a different device or inode, routing stops for that path. This check cannot detect in-place content replacement or inode reuse. A remount can change these identifiers and block routing. Use a fresh path for a different project. All children share one owner's personal practices. Use a new private state directory for another owner. Existing unbound pilots are not imported.

Only use a profile for your own interactive work. CLI origin does not establish that a human typed a prompt. Automation driving the TUI can be mistaken for you. Keep automated workers on other profiles. The router makes local state and can send filtered task and action excerpts to OpenAI for selection and learning with gpt-6.1-terra. Do not enable it for sensitive workspaces. No project commands are required. The launcher, runner and learning state must stay outside the approved workspace.

## Switching from older hooks

Check the target profile before enabling the router. Older Learning registrations in the default profile can cause a collision. Use the [offline detach procedure](UNIVERSAL.md#detaching-the-older-codex-learning-hooks) on that profile. Run `detach_legacy.py plan` first. If it finds recognized pairs, review the affected slots and use `apply` with a new private backup before enabling the router. Other integrations require their own disable procedure. No legacy learning data is imported.

To roll back, [disable the router](#disable-and-restore) with `--apply` and verify its groups are gone before running `detach_legacy.py restore` with that backup. Restore refuses unrelated edits. Preserve them and review the difference manually if refused. Check trust in `/hooks` after either transition.

## Enroll before the first Codex session

These commands need an installed router; see [Install once](#install-once).

### Approve a parent directory once for terminal Codex

Use the [optional helper](#this-project-from-its-own-directory) with an
[enrolled-only router](#explicit-enrollment-only). From the parent folder
containing your repositories, review the scope and the inherited settings.
Choose a parent where you trust all present and future projects.
You can also run these commands from the root of a single standalone
checkout to approve just that repository and its working subdirectories.
The approval pins its `.git` directory. Moving or replacing that directory
stops routing until you disable and review the grant again.

```bash
mnemostack-project --tree
mnemostack-project --tree --apply
```

Then work as usual in any eligible repository below the parent. The first
eligible interactive Codex prompt registers it automatically, even several
directories deep. Run `mnemostack-project --coverage` from a checkout to
check eligibility or local prompt records without sending a prompt.
The router checks the current path on demand. It does not walk the tree or
import previous sessions. Each project has its own history. Personal practices
are shared with the owner's other projects. Filtered requests and actions can
reach OpenAI as described in the preview. Local layout access, Claude Code
and Antigravity are separate permissions.

For repositories under another parent, repeat the two commands there.
Each approval covers one directory tree. Trees must be disjoint. A parent
can contain the original workspace.
Choose a non-hidden directory below the filesystem root with no
repository above it. It must be disjoint from the profile, private state, runtime
and runner locations. The repository must have its own
`.git` directory. Nested checkouts, Git pointer files, hidden path components
below the parent, local Codex hook overrides and overlapping project
registrations can prevent routing. Existing workspace approvals remain in
force, including disabled projects.

To stop tree coverage, return to the same parent. Review the first command
before running the second.

```bash
mnemostack-project --tree --disable
mnemostack-project --tree --disable --apply
```

This stops discovery and access through that tree only. Other approved trees,
prior history and independent workspace approvals remain in place. To stop just one enrolled project,
use `--disable` at that project's root and repeat with `--apply` after review.

### This project, from its own directory

`mnemostack-project` is an optional script in the source checkout. Neither pip
nor `package_runtime.py` installs it; without it, use the
[explicit paths](#explicit-paths). It works with an already installed router.
It finds the runtime, state and workspace through the router's hook command.
Review the file, then install it once from `integrations/learning-development`
in the checkout. `~/.local/bin` must exist and be on your `PATH`:

```bash
sha256sum --strict -c mnemostack-project.sha256 &&
  install -m 0700 mnemostack-project ~/.local/bin/mnemostack-project
```

Run it from the top directory of one direct child of the approved workspace:

```bash
mnemostack-project             # read-only preview of inherited settings and privacy
mnemostack-project --coverage  # current directory and local Codex prompt record presence, no paths or IDs
mnemostack-project --apply     # enroll this project only
mnemostack-project --disable   # preview stopping it, then repeat with --apply
mnemostack-project --restore   # preview restoring it, then repeat with --apply
mnemostack-project --layout-on  # preview layout checks, then repeat with --apply
mnemostack-project --layout-off # preview revocation, then repeat with --apply
```

For an active project, the ordinary preview and both layout previews show
whether a new turn can use the grant now. An unavailable status means
the installed runtime could not confirm its state.

Local layout checks are off by default. From an enrolled project root, review
`--layout-on` before running `mnemostack-project --layout-on --apply`.
This requires a router with layout support, interactive Codex, outcomes and trials.
It grants access only for new work in this project. After a checked user-assisted
repair, the worker may compare names and metadata in the edited files' parent
directories. It reads no file contents for this check. Sibling names stay local.
OpenAI can receive filtered request and correction text, check names, artifact
templates, applicable rules and counts to evaluate a conditional project trial.
The trial does not authorize extra edits. `mnemostack-project --layout-off --apply`
stops new checks. In-flight work may finish. Existing trials stay subject to
[normal withdrawal and expiry](UNIVERSAL.md#local-project-layout-for-assisted-repairs).
Older routers refuse these commands without an enrollment fallback.

A disabled project stays disabled until `--restore --apply`. Before running
the installed runtime, the command checks it against its `SHA256SUMS` and
refuses changed, missing or unlisted files. This detects a damaged or mixed
installation, not someone who controls your account. The runtime handles enrollment, consent checks and all writes. The command never installs a router, widens the workspace, changes
settings or imports history. For a dedicated profile pass
`--codex-home "$PROFILE"` with `CODEX_HOME` unset.

### Checking an ordinary session

From the same directory and profile, use `mnemostack-project --coverage`
if you installed the optional helper above. Run it before and after a
normal terminal task. A cold project is enrolled but has no local Codex
prompt records yet. A recorded project has at least one such record,
which could be older. Neither state proves that a rule was learned or
followed. For multiple repositories you can [approve a parent directory
once](#approve-a-parent-directory-once-for-terminal-codex). If coverage remains cold, check the selected profile
and the three exact commands in `/hooks`.

Without the helper, use the [workspace report](#read-only-workspace-report)
from the installed runtime. Compare prompt counts before and after in a
quiet workspace. The aggregate alone cannot identify the current directory.
An older pilot may lack newer helper options until updated separately.

### Explicit paths

After installing the workspace router, you can start with Claude Code or
Antigravity instead. Use the same packaged runtime on the engine host.
Set `PROJECT` to the canonical absolute path of **one direct child** in
the approved workspace, and `STATE` to the existing router state.

```bash
setup=("$RUNTIME/venv/bin/python" -IB "$RUNTIME/integrations/learning-development/setup_router.py")
child=(--state "$STATE" --project-root "$PROJECT")
"${setup[@]}" enroll "${child[@]}"
# Review the project and inherited router settings before applying.
"${setup[@]}" enroll "${child[@]}" --apply
```

The preview only reads local state. Applying the plan enrolls the child for
the existing owner using the router's Codex settings. It does not launch a
client, invoke the secret runner, contact a model, or change hooks or trust.
An already active registration is left unchanged. Follow the [local client
setup](CLIENTS.md#onboarding-from-a-workspace-router) or [remote server
setup](REMOTE.md#engine-side-binding-to-a-workspace-router) separately.

To stop this project's access across connected clients, preview
`"${setup[@]}" disable-project "${child[@]}"` and repeat with `--apply`.
This disables the engine project without deleting registration or history.
It does not revoke personal practices shared with other projects. Work in
progress may finish. Neither enrollment nor an ordinary prompt restores a
disabled project.

To restore a project disabled by this version of the router, first stop
active sessions and remote servers. Review the preview, then apply it.

```bash
"${setup[@]}" enable-project "${child[@]}"
"${setup[@]}" enable-project "${child[@]}" --apply
```

The private `disabled.json` receipt binds the disabled engine configuration
to the original registration and directory. Restore only changes the enabled
flag. Revocations, learning history and client approvals are preserved.
Restart remote servers with their reviewed configurations. Previous server
tokens and queued remote jobs cannot carry over. Pending local jobs or learning
markers block restoration. Inspect unfinished work before retrying. A missing
receipt, an external disable, a changed configuration or a replaced directory
requires separate review. Do not edit the receipt to bypass checks.

## Install once

You need Linux or WSL with Bash, Python 3.11 or newer, Codex CLI, a source checkout and an OpenAI API key in your own secret manager. The integration scripts are not part of the pip package.

### 1. Build a private runtime from source

```bash
umask 077
RUNTIME='/ABS/NEW/RUNTIME'   # must not exist; its parent must exist, outside the checkout
python3 -IB '/ABS/REPO/integrations/learning-development/package_runtime.py' "$RUNTIME" &&
  (cd "$RUNTIME" && sha256sum --strict --quiet -c SHA256SUMS)
```

If `python3` is older than 3.11, the build is refused; add `--python '/ABS/PYTHON3.11+'` after `"$RUNTIME"`. The build prints a `sha256sums` digest. Keep it to identify this build later. The hooks use this copy, so later edits to the checkout do not affect them.

### 2. Set the paths and the runner

Use absolute canonical paths without symlinks. The profile, runtime, runner, state and workspace must be disjoint.

```bash
PROFILE='/ABS/CODEX_HOME'      # existing Codex home that you own
WORKSPACE='/ABS/WORKSPACE'     # parent directory of your projects
STATE='/ABS/PRIVATE/STATE'     # empty 0700 directory, or a new path under an existing private parent
OWNER_ID='OPAQUE_STABLE_ID'    # any stable ID; not your name or email
RUNNER='/ABS/RUN_WITH_KEY'     # your executable, see below
```

The runner is an executable file that only you can change. It runs its arguments with `OPENAI_API_KEY` set, for example `exec <secret-manager> run <secret-path> -- "$@"` after a `#!/bin/sh` line. Do not write the key into it.

### 3. Choose what may be read and shared

Even with every option below off, the router sends filtered prompt and action excerpts to OpenAI to select and learn practices. Filtering can miss sensitive content. A correction that you say applies to all your projects can be shared between them.

| Decision | Default | Option |
|---|---|---|
| Which projects | Every present and future direct child, enrolled at its first prompt | [`--enrolled-only`](#explicit-enrollment-only): only projects you add |
| Learn from the first prompt of a session | Off | [`--learn-opening`](#optional-learning-from-the-opening-prompt) |
| Infer shared practices from matching projects or one confirmed standing preference | Off | [`--infer-personal`](#personal-practices-across-projects) |
| Learn from tool results and completed work | Off | [`--outcomes`](#optional-learning-from-outcomes) |
| Offer provisional guidance from those results | Off | `--trials`, needs `--outcomes` |
| Share independently reviewed methods across projects | Off | Separate [method-sharing consent](#share-reviewed-methods-across-projects) |
| Send excerpts of your source edits | Off | `--patch-excerpts`, needs `--outcomes` |
| Send excerpts of later edits in named projects only | Off | Separate [Codex excerpt grant](#grant-codex-excerpts-for-named-projects) |

`--enrolled-only` and `--patch-excerpts` are fixed for a binding. Changing them later needs a new state directory.

### 4. Plan

```bash
setup=("$RUNTIME/venv/bin/python" -IB "$RUNTIME/integrations/learning-development/setup_router.py")
bind=(enable --codex-home "$PROFILE" --workspace "$WORKSPACE" --state "$STATE"
      --user-scope "$OWNER_ID" --runner "$RUNNER")
# Add your choices, for example: bind+=(--enrolled-only)
"${setup[@]}" "${bind[@]}"
```

This prints a plan only. For the default or currently selected profile, explicitly append both `--allow-default-profile` and `--acknowledge-cli-origin-not-human` to the bind array before planning and applying. Known competing Learning hooks or unsafe configuration block activation. Review old registrations separately. The installer never removes competing integrations. Detection is limited to recognizable configuration and cannot identify arbitrary wrappers.

### 5. Apply and trust the hooks

After reviewing the command and workspace, apply and inspect registration.

```bash
"${setup[@]}" "${bind[@]}" --apply
"${setup[@]}" status --state "$STATE"
```

Start ordinary Codex in a child directory using the configured profile. In `/hooks` verify the exact planned command for UserPromptSubmit, Stop and SessionStart (compact). Approve only those reviewed entries. The installer never writes trust settings. A recorded trust hash alone cannot establish that Codex will run the command. Check status after your first prompt for the enrollment and bridge counts. Counts show registration only. Check actual first actions separately.

With `--enrolled-only`, first [enroll each project](#explicit-paths). To connect Claude Code or Antigravity CLI, continue with [client onboarding](CLIENTS.md#onboarding-from-a-workspace-router).

### Explicit enrollment only

For a workspace that also holds projects you do not want to route, append
`bind+=(--enrolled-only)` for a **new binding** and rerun the plan. The router
then serves the children you add with [`enroll`](#enroll-before-the-first-codex-session)
and eligible Git projects under any [separately approved parent](#approve-a-parent-directory-once-for-terminal-codex).
For any other child it refuses every event (prompt, Stop and compaction)
before admission, before reading the session record, and before creating
project state, starting the runner or calling a model. The hook then answers
`{}`.

- `enroll`, `disable-project`, `enable-project` and the shared personal scope
  work as usual. A disabled enrolled child stays disabled.
- The choice is pinned in the trusted hook command (`--enrolled-only`) and in
  the binding. Check `enrolled_only` in the plan, `status`, `enroll` and
  `report`. Verify the switch in each command in `/hooks`.
- It is fixed for the binding. To change it, disable the binding and plan a
  new one with a fresh private state directory. Existing bindings keep routing
  every child.

### Optional learning from the opening prompt

Opening-prompt learning is off by default. For a new binding on the owner's
interactive Codex profile, add `bind+=(--learn-opening)` before reviewing
the enable plan. An eligible first prompt can trigger a background model
request with filtered task text. Keep automated clients on another profile.
The router sets both `human_attribution` and `interactive_cli_only` on its
Codex bridges. A single-project setup with `setup_universal.py` requires
`--human-attribution --interactive-cli-only` for this option.

The engine can check one instruction or a group of two to four in the
same opening. See [scope, cost and refusal details](UNIVERSAL.md#learning-a-preference-from-the-opening-prompt).
Turning the option off stops future opening checks. To change a saved
preference, identify it and its scope in a correction or
[withdraw it individually](#revoke-one-practice).

Check `learn_opening` in the plan, status and report. The router pins consent
in the trusted command and the binding. Existing bindings retain their choice
until you [reconfigure](#change-opening-learning-or-personal-inference) them.
All-children mode uses the same registration and trust decision for future
direct children. With `--enrolled-only`, each new child still needs explicit
enrollment. Neither mode changes the owner's scope or enables personal
inference from repeated observations.

### Personal practices across projects

Every routed project is bound to the owner's personal store, so there are two
separate ways a practice can reach your other projects:

- **Explicit, independent of personal inference.** A correction that clearly says it applies to
  all your projects (or a stated broader scope) can become a personal practice
  at once. It needs a quoted scope and portable content, and costs one extra
  check call. Lasting wording alone does not grant global scope.
- **Inferred, opt-in.** Off by default. For a **new binding**, append
  `bind+=(--infer-personal)` and rerun the plan; every enrolled project is then
  enabled with `infer_personal`. A portable correction can create a candidate
  in your personal store. Normally, two distinct opted-in projects must
  support the same obligation. More sessions in one project count once.

A **new candidate** can now qualify from one correction after an action.
You must directly state a standing first-person preference independent
of this project. The supporting quotes must each occur exactly once in
your message. They can differ in length if the longer includes the shorter
verbatim. The independent check covers the whole message and the proposed
portable practice, including conditions and exceptions. It must confirm
the meaning without private or project-specific details. A one-off request,
local convention, conflict or uncertainty cannot use this route. Neither
can an opening prompt, a batch or a change to an existing practice.
The local rule stays local. Its generalised counterpart has inferred scope
and yields to the current request and local practices.

**Before upgrading**, check `infer_personal` in `status`. Off stays off.
An existing on setting enables both paths for new corrections without
another prompt. Existing candidates keep the ordinary two-project rule.
If you approved only repeated evidence, keep the prior release or
[turn inference off](#change-opening-learning-or-personal-inference) before
upgrading. There is no two-project-only switch. Turning inference off
also withholds previously inferred guidance. Explicit shared practices
remain available.

What to expect from inference:

- **Cost.** Beyond the usual learning call it can add bounded extra calls: one
  independent check of a proposed standing preference, one reading of a
  one-off correction, one matching call against open candidates
  of other projects, and checks against withdrawn personal rules before a
  promotion. Each runs only when needed and fails closed.
- **Effect.** A promoted practice is not delivered everywhere. Each project
  offers it only when selection finds the task applies. In a project that
  already has its own practice for it, the local practice, its revisions and
  its revocation win. Promotion can also not happen at all; nothing
  guarantees a change in behaviour. The new single-source route requires
  its source to remain enabled, bound to the same owner and opted in.
  Revising, replacing or revoking the source rule retracts its support.
- **Privacy.** No new destination: the same judge calls see the corrections.
  But generalised content from one child can reach every other enrolled child
  of this owner, in all connected clients. Only an opaque per-project token
  is kept as provenance. Do not enable it if lessons must stay in one child.
- `personal_practices` in `report` shows explicit and inferred practices
  separately. `personal_learning` covers inference only. In `--summary`,
  standing preference checks count decisions about scope. A positive check
  can still be blocked by a prior withdrawal. The promoted candidate count
  covers both inference routes and includes later withdrawals.

- Revoking a personal practice, for example in the Inspector, stops its
  delivery across this owner's projects. A separately learned project rule
  stays in that project until changed or revoked there.
  `disable-project` stops one project
  without revoking shared personal practices.
- The choice is pinned in the trusted hook command (`--infer-personal`) and
  the binding, and shown as `infer_personal` in the plan, `status`, `enroll`
  and `report`. Each enrolled child's engine setting must match it: a project
  whose engine `infer_personal` differs is refused at every event, `enroll`,
  `disable-project`, `enable-project` and client onboarding. It is never
  changed for you.

### Optional learning from outcomes

All three options default to off. For a new binding, append `bind+=(--outcomes)` or `bind+=(--outcomes --trials)` in Bash and rerun the plan before applying. The choice covers **every eligible project** in this workspace, including future children. Check the `outcomes`, `trials` and `patch_excerpts` fields in the plan and status.

- `--outcomes` lets the native Stop worker read the bound local rollout for eligible completed turns. Failed steps, edits and selected recoveries can yield project-local evidence and hypotheses. Background evaluation can send filtered excerpts to OpenAI, adding calls, token costs and worker time. Filtering cannot guarantee removal of all sensitive content.
- `--trials` requires `--outcomes`. It also lets the engine evaluate and offer provisional project guidance from qualifying evidence. Trials can add prompt context and change agent actions. A single success or failure does not guarantee learning. Incomplete turns, evidence gates, time limits and configured budgets can prevent processing.
- `--patch-excerpts` requires `--outcomes`. For a **new binding only**, use `bind+=(--outcomes --patch-excerpts)` and optionally add `--trials`. Verify the extra `--patch-excerpts` switch in each command in `/hooks`. Old bindings keep their original permissions.

With outcomes and trials on, Codex can [learn which files change together](UNIVERSAL.md#learning-which-files-change-together) without patch excerpts. The judge can receive screened task text, path patterns, check names and evidence IDs. Enable this only where sharing that metadata is acceptable.

**Code disclosure.** This switch permits the existing Codex bridge to include screened source edits in local evidence and OpenAI requests. Excerpts can reach ordinary correction learning and action observation even when no method is confirmed. A checked edit can also supply evidence for learning a reusable method. Screening can miss secrets or proprietary code. Use only where sharing code is permitted for every project in the workspace. Additional context and evaluation calls can increase token usage, latency and cost.

The bridge caps excerpts at 30 lines and 1,200 characters per edit step and 2,400 characters per turn. It can omit unsafe hunks and sample new files. With this switch off, only [separately authorized Codex sessions](#grant-codex-excerpts-for-named-projects) can contribute these excerpts. Code in prompts, commands or replies may still reach Learning. To opt out after enabling excerpts, disable the binding and start a fresh one without the switch. Prior evidence remains on disk.

**Fresh evidence in one long session.** If a complete review found only
insufficient evidence for an edit method, the worker can reconsider that
operation after at least three new eligible tasks with distinct edits.
This includes a proposal that merely restated the requirement
(`restates_requirement`). One blind-check refusal also permits a fresh
round. For a single proposed method, the held-out edit must show the
agent chose and applied it freely. The request must establish the need
but leave a prerequisite unclear, with no conflicting evidence or
reported difference in specifics. The refusal still counts under
`not_relevant` and supplies no support. A prescribed method, uncertain
choice or conflict blocks another round.

Each new round uses a separate identity for its training tasks and
held-out edit. Earlier examples and blind assessments stay excluded.
Repeated tasks, reused changes and assisted edits add no support.
The earlier review boundary must remain intact. Older refusals without
that record remain final. Each new group can incur additional model costs.

With `--outcomes`, the [Codex host notice](UNIVERSAL.md) asks for separate results for independent operations where practical. This can cost extra context, tool calls and time. Compound commands remain ineligible as proof of individual results.

Re-enabling a binding requires the same flags. An existing binding can turn `--outcomes` and `--trials` on or off without a new state directory and keeps its practices, exclusions, scope and withdrawals: see [reconfigure](#change-opening-learning-or-personal-inference). `--patch-excerpts` cannot be added later, and outcomes cannot be turned off while it is on. To change that, disable the old binding first and plan a new binding with a fresh private state directory. This keeps the old history separate and does not migrate practices. Disabling stops new routed events. Already queued jobs may finish.

### Share reviewed methods across projects

This optional grant covers this owner's eligible **current and future**
projects on this router. Personal corrections follow their own rules and do
not require method sharing. Learning an edit method locally does not
authorize sharing it. For cross-project review, first
enable `--infer-personal --outcomes --trials` and enroll at least one
project under the same owner. Use the Bash variables from setup.

```bash
share=(method-sharing --state "$STATE" --user-scope "$OWNER_ID")
"${setup[@]}" "${share[@]}" --mode on          # preview
"${setup[@]}" "${share[@]}" --mode on --apply  # grant after review
```

In the preview, `already_enabled` reports current consent and `enabled`
shows the requested state. To stop sharing while the binding is active,
preview and then apply the change.

```bash
"${setup[@]}" "${share[@]}" --mode off
"${setup[@]}" "${share[@]}" --mode off --apply
```

Off invalidates the grant and keeps learned data and withdrawals. Turning
sharing back on creates a fresh grant. Old approvals cannot be reused.
Applying on again to an unchanged active grant keeps it. After disabling,
rebinding or changing the router configuration, check consent again.

**Which methods qualify.** Two projects must independently support the
same method with active, unchanged first versions of their trials. They
cannot reuse sessions or work. A command trial cannot pair with an edit trial.

Either project can qualify from one long session. After the proposal,
verification must credit at least two distinct, independently requested
tasks completed without guidance in that session. Retries add no support.
The session counts once, even if it includes several qualifying tasks.
Each project must meet the requirements on its own.

- **Successful commands.** The operation must match and the recorded
  choices must substantially overlap. A long-session proposal relying on
  separate later sessions needs at least three of them.
- **Successful code edits.** Both sources need either the router-wide
  [patch excerpt option](#optional-learning-from-outcomes) or the same
  [named Codex review grant](#review-named-codex-edits-across-projects).
  Method sharing alone cannot enable capture. Each project needs two or
  three source edits and one edit held back from extraction for a blind
  check. With separate sessions throughout, at least one later edit must
  be independently verified. If the original edits share a session,
  verification must credit either at least two later tasks in that session
  or edits from at least two separate later sessions. These counts never
  combine. Review considers at most six edits per project. Only later
  edits with a successful blind assessment and a visible added line can
  earn credit. The same structural choice must be visible in the changes.
  Missing context or a filtered excerpt can prevent review even when
  every check passed.

**When review runs.** After a trial starts in Codex or a trusted linked
client, a background worker with spare time ranks eligible partner trials
across registered projects. It rechecks up to 32 of the best matches,
prioritizing pairs without a prior review claim, and reviews at most
one pair. [Named edits](#review-named-codex-edits-across-projects)
have narrower trigger rules.

For edits, the worker compares the decision and observable criterion.
Opening sentences can also qualify a pair for review if both roles share
ordered phrases and meet the overlap threshold together. Review still
uses the full wording. Different check commands are allowed. Different
wording can hide a match, and similarity alone cannot approve one.
A command trial proposed in one long
session can also trigger review when a fresh check credits a new success
and confirms support from at least three independent later sessions.
There is no scheduled rescan.

Changes to the evidence, project rules or binding can invalidate an
approval. The worker keeps up to 256 recent claims on exact evidence
snapshots. For commands proposed in one long session, retained refusal
claims also block review of the same trial versions as evidence changes.

**Edit review costs and upgrades.** Within the owner's current method
sharing grant, the worker reserves each pair of edit trial versions once,
in either order, even after refusal or admission. More evidence can help
find a new partner but cannot reopen a reserved pair. Only a confirmed
preflight failure before any call can release the reservation. A separate
index holds up to 29,098 pairs. If full or unreadable, it blocks new edit
reviews (`receipts_unavailable`) rather than dropping older reservations.
Withdrawals remain in force independently.

Older claims cannot identify trial versions. On upgrade with existing
claims, at least one trial must have started after the newest legacy
claim. This can skip an unreviewed pair. No such wait applies with an
empty claim history.

**What leaves each project.** Pair review uses separate OpenAI requests
for each project's local method and screened evidence. Command review
includes ordered steps and exit codes. Edit review includes bounded
changed lines labelled as source, held out or later. Held-out and later
examples include a local assessment of whether the request established
the trigger before editing, which can be unknown. Review may include
positions of existing lines in the screened excerpt, references to
applicability conditions and partial counts of supporting examples.
These cannot establish that a check ran or a runtime capability exists.
The edit examples have no fields for paths, check details or session IDs. Neither review
includes a task field.
Other [learning steps](#optional-learning-from-outcomes) can send task
text. Screening can miss sensitive content.

Each project must independently support the same trigger, action,
exceptions and observable first step. The second review compares a
general proposal against its own evidence, without seeing the first
project's examples. Only the reviewed guidance can reach the destination.
It receives no source edits, tasks, commands or project names.

An eligible third project can receive one suggestion on a relevant
prompt through interactive Codex or a [linked client](CLIENTS.md)
(Claude Code or Antigravity), including a [mapped server](REMOTE.md)
with trusted attribution and both outcome and trial permissions.
A guidance-only connection, control turn or session-only project does
not qualify. Selection rechecks the grant, sources and destination.
Missing proof, conflicting rules, pending changes or a timeout can
leave the agent without a suggestion.
Direct and conditional suggestions carry every reviewed exception as a
binding limit. Skip the method if any limit would be violated or is
unclear. If the full suggestion cannot fit alongside higher-priority
guidance and host notices, the router withholds it in full.

**Withdraw one method.** In a follow-up to a suggestion or a separate
request, identify the whole behavior and explicitly ask to stop using
it permanently in this project only or across all your projects.
The former blocks it here. The latter withdraws the shared method for
this owner. Neither removes independent source trials. Two checks must
agree on the exact method and scope against a current version. A vague
reference, temporary exception, partial edit or replacement does not
authorize permanent removal. Check the [owner summary](#short-owner-summary)
for recorded withdrawals.

### Grant Codex excerpts for named projects

This separate grant allows [patch excerpts](#optional-learning-from-outcomes)
for named repository trees and enrolled projects on an existing binding,
without a new state directory. Only eligible local interactive Codex
sessions started after the grant qualify. Resuming an older session
cannot add excerpts. This permits project-local learning, including
screened edits in Learning API calls. It grants no cross-project review.
Router bindings, global flags and hooks stay unchanged. Default off.

**Observing a first action.** For a trusted local Codex treatment turn,
the background observer can use the same screened native edit excerpts
in memory and send them to the Learning API to assess the response to
guidance. It checks the current grant for that project and session.
Missing or revoked permission prevents this use. Neither the observation
queue nor the observation record stores these excerpts. Separate scoped
outcome storage stays unchanged. This adds no access for control turns,
remote clients, other projects or general observation.

**Adjacent lines under this grant.** For a new, fully recorded turn with
one successful single-file update, the native Codex Stop worker may read
the edited regular file locally (up to 256 KiB). It reverses the confirmed
diff in memory and checks that applying it again reproduces the file
exactly. It compares the reconstructed original with earlier successful
command outputs from the same turn, including combined reads. No specific
command is required. The worker skips expansion above 16 eligible outputs
or 256 KiB total. The entire original must occur exactly once, aligned
with line boundaries. A match cannot identify which file a command read.

Only the confirmed edit and reconstructed file supply excerpt text. The
worker can widen each hunk to include up to eight unchanged lines on
either side. It skips expansion if it would expose all nonblank original
lines, fail screening or exceed the [excerpt limits](#optional-learning-from-outcomes).
The Learning API can receive these screened lines as patch context.
Terminal output stays local. Nearby code alone cannot establish that a
method applies or a check ran. Earlier outcomes stay unchanged.

**Local check linking.** On builds with static check
linking, an existing named grant also permits the background Stop worker
to read a separate Python script invoked directly from the project root,
or a module of a regular project package run as `python -m pkg.mod` from
the root, in a fully recorded turn. It can parse up to 256 KiB of UTF-8
source in total, inspect names in the script's directory and in each
package level, and check file metadata locally. For `-m`, every package
level needs its own `__init__.py` and no other module of the same name.
When the module names an edited sibling only as `from pkg import name`
or `from . import name`, the worker also reads that package's
`__init__.py`, up to 4 KiB and within the same 256 KiB total. The link
then needs the file to contain only comments and at most one docstring.
It never runs the script or imports project code. This lookup stores
and sends no script contents. Only previously recorded edited paths can
be attached to the command as evidence of relevance.

The opening imports must unambiguously name every earlier screened edit
as a sibling module. Missing timing, files changed after the command
started, symlinks, nested repositories, dynamic imports or a test runner
can prevent a link. For `-m`, so can any other statement in that package
`__init__.py`, a dunder name, a namespace package, a `__main__.py` run or
an edited `__init__.py`. Code in parent package initializers is not
inspected, and a module run with `-m` assumes the project root as its
working directory. A link cannot establish which code
actually ran or what the check covered. No extra model call is needed for
the lookup. A newly eligible edit can enter ordinary background learning.

```bash
xg=(codex-excerpts --state "$STATE" --tree "$TREE" --project-root "$PROJECT")
"${setup[@]}" "${xg[@]}" --mode status          # read-only
"${setup[@]}" "${xg[@]}" --mode on              # preview
"${setup[@]}" "${xg[@]}" --mode on --apply      # grant after review
"${setup[@]}" codex-excerpts --state "$STATE" --mode off --apply
```

Repeat `--tree` or `--project-root` as needed. Use paths exactly as they
were approved or enrolled. Apply records the exact current binding with a
fresh generation and start time in `codex-excerpts.json` under the state
directory. Applying the same scope again keeps the existing grant and its
time. A changed scope or binding replaces it with a new grant.

Check status in the environment the hook will inherit. For a custom
profile selected by native Codex, run
`CODEX_HOME="$PROFILE" "${setup[@]}" codex-excerpts --state "$STATE" --mode status`.
A receipt can be current with `CODEX_HOME` unset yet unusable when it selects
that profile. Status explains this on stderr. For a new selected-profile
binding, set `CODEX_HOME="$PROFILE"` during setup and review both
`--allow-default-profile` and `--acknowledge-cli-origin-not-human` before
enabling. Reapplying a grant or repeating enable cannot change the original
acknowledgement. Preserve existing state and avoid competing hooks.

`current: false` means the receipt could not be verified here. Check the
profile and router, tree or project pins before applying again. Off removes
only the owner-only receipt. It keeps evidence already learned. The setup refuses a receipt that is not a private regular file
owned by you, and does not remove it.

### Review named Codex edits across projects

Use this separate, default-off permission only after enabling both [method sharing](#share-reviewed-methods-across-projects)
and [named capture](#grant-codex-excerpts-for-named-projects) for the
same owner. Check the capture scope first. This covers **all** eligible
sources in that named grant, including screened edits already captured
under its current generation and future edits under the same grant.
It imports no earlier sessions.

```bash
review=(method-excerpts --state "$STATE" --user-scope "$OWNER_ID")
"${setup[@]}" "${review[@]}" --mode status         # enabled reports current consent
"${setup[@]}" "${review[@]}" --mode on             # preview
"${setup[@]}" "${review[@]}" --mode on --apply     # grant after review
"${setup[@]}" "${review[@]}" --mode off --apply    # revoke review only
```

Granting access starts no review. A trusted local Codex Stop queued
after approval must record a scoped outcome that starts a trial or
freshly credits that same turn's independent, unassisted edit as later
support for an active trial. For edits learned across sessions, every
verification since trial start must preserve all credited session and
edit pairs and add new support without contrary evidence. Cached results,
linked clients and remote jobs cannot trigger this review.
Each source must still qualify separately. Only the approved guidance can
reach an eligible third project, as described [above](#share-reviewed-methods-across-projects).

Turning review off blocks further scoped review and reuse of its
approvals. Local capture, local trials and withdrawals remain intact.
Revoking or replacing either underlying grant invalidates this permission.
Reapplying unchanged active grants keeps them. After revocation, grant
review again explicitly. A fresh review is required before sharing resumes.

### Path rules

Case-insensitive mounts (for example WSL DrvFS): a path that differs from the approved workspace, or from a child, only by letter case is treated as the same project only after it is verified on disk as the same directory. It then maps to one spelling: the approved workspace spelling, and for the child the spelling already enrolled for that directory, else the child's own directory entry. Prompts, session records, `enroll`, `disable-project` and `enable-project` all use that spelling, so an alias can neither create a second project nor bypass a disabled project or `--enrolled-only`. Case-distinct directories on Linux stay separate. If the same directory is already enrolled under two spellings, or a spelling cannot be resolved to exactly one entry, events and project commands for it are refused. Disabling one registration does not remove it, so it does not clear this; review the duplicate registrations by hand. `--project-root` must name the immediate child itself in any letter case, never a directory inside it. Client onboarding (`setup_client.py`, remote) still needs the enrolled spelling.

The workspace root itself, nested checkouts, Git pointer files, and local .codex/hooks.json along the routed path are excluded. Keep each direct child dedicated to a single project. No per-child setup is needed. The router shares a local engine under the state directory and does not synchronize machines.

## Change opening learning or personal inference

An existing binding can change `--learn-opening`, `--infer-personal` and,
on explicit request, `--outcomes` and `--trials` offline, without a new state
directory. History, practices, exclusions, withdrawals, enrollments, project
identities and every other option are kept. Use the packaged interpreter and
state both opening options explicitly as `on` or `off`. `--outcomes` and
`--trials` are optional: an omitted one stays unchanged. To opt into learning
from tool failures and successes, keep the current opening values and add
`--outcomes on`, optionally with `--trials on`:

```bash
want=(--state "$STATE" --learn-opening off --infer-personal off --outcomes on --trials on)
```

- `--trials on` needs outcomes on, and outcomes off needs `--trials off`
  when trials are on. Outcomes cannot be turned off while patch excerpts are
  on. `--patch-excerpts` is never added here.
- Earlier evidence and trials never return silently. When an enrolled
  project still holds outcome evidence or trials from an earlier period with
  the option, the preview lists each such project in
  `resumes_earlier_evidence`: `outcome_evidence` gives the line count per
  stored file, and `trials` gives `resume` (trials delivered again) and
  `stay_off` (revoked, ended or suppressed trials, which are not revived).
  `fingerprint` digests each file's content and each trial's identity and
  state, suppression included; no content is shown. The preview also prints a
  `reactivation_digest` bound to this exact plan and these fingerprints, so
  any change goes stale even when the counts stay the same. Apply then also needs `--approve-reactivation <reactivation_digest>`.
  The plan is recomputed under the router lock, so any change since the
  preview needs a fresh preview and digest. To start without that history
  instead, keep the option off and plan a new binding with a fresh state.
- Turning an option off stops new outcome evidence or trial guidance. Earlier
  evidence and trials stay on disk, unused. Restoring the backup of such a
  change turns the option back on together with that history, and needs
  `--acknowledge-reactivation` when that history exists (see below).
- Changing only `--outcomes` or `--trials` keeps the trusted hook command, so
  `hooks.json` and its `/hooks` approval stay unchanged. The binding still
  changes, so every dependent pin still rotates. Review `outcomes`, `trials`
  and `trust.review_required` in the preview.

The general form:

```bash
reconf=("$RUNTIME/venv/bin/python" -IB "$RUNTIME/integrations/learning-development/reconfigure_router.py")
want=(--state "$STATE" --learn-opening on --infer-personal on)
"${reconf[@]}" "${want[@]}"
```

The preview only reads. It shows the current and prospective binding digests,
the side effects, the enrolled, disabled and affected project counts, pending
work, the current hook slots and the dependents that need a refresh. Apply
also needs the reviewed digest, a new backup file in an existing private
directory outside the workspace, state, profile and runtime, and an
acknowledgement that dependent pins rotate:

```bash
"${reconf[@]}" "${want[@]}" --apply --expect "$CURRENT_BINDING" \
  --backup "$PRIVATE/router-reconfigure.json" --acknowledge-dependency-rotation
```

- Requires an enabled binding with exactly its three owned hook slots, every
  enrolled project directory unchanged, matching project settings and no
  pending project work. A disabled project needs its own disable receipt. It
  stays disabled and its receipt is reissued for `enable-project`.
- Changes only router-owned settings: `router.json`, `router-setup.json`, the
  command in the three owned slots of `hooks.json` when it changes, each
  project's bridge setting and engine `infer_personal` and `trials`. Other hooks, the trust store, journals,
  client configs and launchers are not changed. Routing stays off while files
  disagree. Any error rolls the files back.
- When the command changes, the old trusted command stops routing. Codex treats the new command as
  unreviewed. Approve it in `/hooks`.
- Every dependent pin rotates. Local Claude Code and Antigravity bindings,
  workspace client approvals and remote servers bound to this router refuse
  until reprovisioned. Remote servers cannot be found offline. Client consent
  is never widened. Approvals with opening learning need a new approval
  without it when the router turns it off.
- `--export FILE` with the acknowledgement writes prospective pins to a new
  private file for separate offline provisioning. It is preview-only and is
  refused together with `--apply`. It holds binding digests, the remote
  workspace pin and per-project router pins with their local client names. It
  has no paths or settings.
- The backup records its status. If that label cannot be written after a
  successful change, the output shows `backup_status_warning`. The change
  stays applied and `--restore` accepts the backup as it is.

To reverse an apply, stop clients, preview `"${reconf[@]}" --state "$STATE"
--restore BACKUP`, then add `--apply --acknowledge-dependency-rotation`.
Restore refuses if any owned file changed after the apply, enrollments
differ, a directory was replaced, a project was enabled, disabled or changed,
or project work is pending. It checks again under the router lock before
writing. It never re-enables a disabled project. Review `/hooks` and dependents again.

The restore preview shows `consent` as `[current, restored]` for each option
and `resumes_earlier_evidence`: the projects whose earlier outcome evidence or
trials a restore would resume because it turns outcomes or trials back on, for
example after a downgrade. Such a restore is refused unless you also add
`--acknowledge-reactivation`. The check runs again under the router lock.

## Read-only workspace report

For everyday use, start with the [short owner summary](#short-owner-summary). `status --state "$STATE"` shows registration, trust notes and your choices, not learning results.

Run `"${setup[@]}" report --state "$STATE"` with the packaged interpreter. It reads local counters and project journals without a runner, network call or state change. Output is aggregate JSON with no names, paths or lesson text.

- `personal_practices` reports this owner's current personal practices whatever the inference setting, so a declared shared rule shows here even when `personal_learning` is `disabled`. `inference_enabled` repeats the binding's `--infer-personal` choice. `status` is `missing`, `invalid` or `recorded` as below; only `recorded` has counts. `declared` (from your explicit personal changes), `inferred` (promoted by inference) and `unknown` (older records or explicit revisions of inferred content) are each split into `active`, `suppressed` and `revoked`. Counted once from the personal store, not per project; whether a practice is offered in a project is decided at selection. No IDs or text.
- `personal_learning` covers inference only. It reads only this owner's personal store, once, and never other scopes. `status` is `disabled` (binding without `--infer-personal`, even when declared personal practices exist), `missing` (no personal store or log yet), `invalid` (unsafe, linked, incomplete or malformed) or `recorded`; counts appear only with `recorded`, so none of the others means zero. `candidates` are portable corrections waiting for or past promotion, `support_events` distinct project supports ever recorded (withdrawn ones included), `open_candidates`, `blocked_candidates` (a stated conflict) and `promoted_candidates`. `active_inferred_practices` (with `suppressed_inferred_practices`) and `revoked_inferred_practices` count the current state of promoted practices in the store; whether one is offered in a given project is still decided at selection. A one-off correction can contribute portable evidence but cannot qualify on its own. Promotion counts combine both inference paths. No IDs or text.
- `projects_without_activity` counts valid enrolled projects with no journal yet, for example before their first prompt. They are neither invalid nor observed.
- Compare `enrolled_projects` with `projects_with_data` for each source. Coverage is `unavailable` without observations from any source, `partial` for detected gaps or invalid records, and `recorded` when each project contributes all three sources. A missing journal can mean there was no work. Totals are observed counts only. Zero with missing coverage cannot establish absence of activity.
- Top-level `prompts` and `hook_latency_ms` pool verified local prompt journals. For the previous Codex-only view use `local_clients.codex`. The other keys are `claude-code` and `antigravity`. A prompt is one logged treatment or control turn. A guidance offer records nonempty guidance. Withheld counts requests held back by pending learning. These counters cannot establish whether the agent followed guidance.
- Each client reports `projects_checked`, `projects_with_prompts`, `projects_without_prompts`, and `invalid_records_or_sources`. Codex is checked across enrolled projects. Other clients require a matching private, project-bound local config and router pin. Workspace clients also require the recorded workspace approval. A disabled workspace approval can still authenticate historical records. The report checks stored bindings only. It never opens a referenced workspace, executable or client profile. Invalid or linked sources are excluded. A project with prompts from several clients contributes once to `projects_with_data.prompts`.
- Client coverage is `unavailable` without recorded prompts, `partial` with missing journals among checked projects, rejected sources or missing measurements, and `recorded` otherwise. Overall coverage is per project. A project may have local prompts even if Codex has none. Socket clients are outside the default JSON report. `remote_prompt_coverage` is always `unavailable`. Zero local observations give no evidence about remote activity.
- Hook latency uses each prompt handler's in-process elapsed milliseconds. `rows` and `unknown` separate measured and missing durations. Percentiles are nearest-rank p50/p95 of individual durations. Process startup, the outer workspace dispatcher, secret runner startup and the rest of the agent turn are excluded. These durations do not measure the user's active time.
- `journal_costs` splits recorded Learning calls and tokens into selection (prompt-time: the `apply` selection and a trusted opening's `change_only` reading, also when no decision follows) and background work. The report reads shared engine costs and action verdicts once per project, without assigning them to individual clients or adding a selection call per prompt. Engine journals may include remote work. Codex bridge verification is separate in `background_verification_outside_journals`. These counters omit unreported calls, Codex token usage and prices.
- First actions count each applicable practice selected by the engine on independent tasks. Conditional selections are separate. Selection precedes delivery and cannot confirm receipt. An unknown verdict means the observer could not decide. A missing verdict means there was no observation. Repeat counts for applicable selections exclude selection misses, which have their own counter. Regressions count flagged observation results. The shared personal journal is never added to project observations. These measurements alone do not show improvement over a control.
- `action_coverage` separates applicable and conditional practices. An observed verdict can be unknown. A missing verdict has no observation.
- `repeat_coverage` separates treatment and control. For each arm, `relevant_tasks` counts eligible tasks, `checked_tasks` counts those with a classified follow-up or linked repeat, and `unobserved_tasks` includes terminal turns. The checked rate is per 100 checked tasks and is null if none were checked. The full rate is null when tasks are unobserved or project event coverage is incomplete. A recorded journal can still have no checked follow-ups. Zero detected repeats alone does not establish a zero rate.

### Personal transfer on the first recorded task

`first_project_transfer` counts each enrolled project once at its earliest retained engine decision, opening marker or learning event. Activity before recording is unknown. A marker without a decision, a control decision or a withheld change cannot be replaced by a later offer. Projects with no usable task record are reported separately.

An offer counts as transferred only when this owner's journal links the selected personal version to a different bound source project and shows the destination was bound at selection. Same-project offers and unresolved origins, including inferred rules without a single explicit origin, stay separate. Applicable and conditional counts are offers. First-step verdicts come from the matching project observation. A missing observation or an unknown action does not establish success.

Linked repeats count projects with an explicit correction linked to an applicable transferred version. Checked projects require a classified follow-up or such a link. Conditional offers lack repeat attribution. An offer alone establishes neither receipt nor time saved.

The [owner summary](#short-owner-summary) also distinguishes reminders
in the first request itself (`opening_repeats`). The earliest record
must be a treatment decision. The opening check must match an unchanged
personal instruction from another project to the exact version judged
then. The summary counts each such project once, plus matching spans
and characters in those spans. "Selections with a reminder" counts
the subset also selected as applicable or conditional. These offers
cannot show unprompted use. Older or unchecked openings remain unknown.

### Short owner summary

Git tree coverage reports active tree count and the number of projects
registered through it. These projects are already included in the overall
count. Earlier registrations can remain after a grant is disabled.

`"${setup[@]}" report --state "$STATE" --summary` prints a few plain lines instead of the JSON. The default JSON is unchanged. The summary uses the same report and adds what the JSON does not show: the router's outcomes, trials and patch-excerpt switches, current project and trial practice counts, outcome progress and partial recoveries. The practice counts come from each project's own log; personal practices are counted once, as in `personal_practices`. The summary shows:

- coverage and enrolled projects;
- projects with data per source, and projects with no prompt, usage or event records yet (a cold start or remote outcomes only, not a failure);
- local prompts and guidance offers per client;
- first relevant actions (followed, violated, unknown, no observation) for applicable and conditional selections;
- repeated corrections against checked tasks, with relevant and unobserved tasks;
- regressions;
- outcome progress from the shared engine, also when there are no local prompts. Local and socket clients are counted together because their origin is not recorded;
- partial recoveries on a line of their own. They are never added to recorded turns, first actions or trials. "No journal" means none were kept or the engine is too old to keep them. "Unreadable" means an unsafe file or any malformed row; that project's partial count is left out and its other counts stay;
- measured secondary cost.

When recorded, the portable methods section separates background reviews
and admissions from offers, observed first steps, regressions and withdrawals.
Offers are already in treatment totals. Missing observations cannot establish
success or time saved. A background pass can cost up to five model calls
including withdrawal screening. Choosing among several candidates may add
one prompt-time call before normal applicability. The summary shows recorded
calls and input/output tokens for review and selection. The report itself
makes no model calls. To assess transfer, compare the first relevant
action without reminders in a fresh project with a blank control and
an experienced agent. Compare repeated instructions, corrections and
manual fixes at equal final quality.

`Recorded paired edit inputs` counts review attempts and example
appearances, including repeats. An example can have clause references as well as
pre-edit positions. Budget omissions count examples whose positions
were dropped.
Coverage and destination check each count attempts in the order
included/omitted/absent. These counts describe reviewer inputs only.

Optional details help interpret missing or ambiguous outcomes:

- `Methods from successful edits` separates proposal rejections,
  refusals on the blind held-out edit and other refusals or failures.
  Each declined method counts once, even when another method in the
  same reply was accepted. The project count covers projects with
  records. Missing or unrecognized reasons appear as `unknown`. The
  line appears only for recorded refusals or failures. It covers local
  extraction, before later verification or cross-project review.
  For ungrounded held-out edits, a separate breakdown counts only
  recorded gaps in the supporting line references. These are already
  included in refusals. Pre-edit gaps accompany `not_relevant` votes.
  Reported constraint sources are unverified. Older records without
  detail stay unclassified. A missing, invalid or different checker
  fingerprint blocks cross-project use without deleting the local proposal.

- Conditional recovery trials stay in the originating project. Separate
  tasks in one long session can support a suggestion for the first attempt
  only if the condition was checkable before the failure. Later independent
  evidence must confirm the choice on the first attempt. When the observer
  leaves that step unknown because the condition is unproven, the summary
  can separately count turns where the first recorded attempt used the
  choice and exited successfully. Retries do not count. This adds no credit
  and establishes neither applicability nor an avoided failure.

- With trials on, a local interactive Codex verification job can count
  one repeated check around a different operation in a fully recorded
  turn. The comparison requires ordered native command records, the
  same check arguments and the project root. The summary distinguishes
  changed or unchanged results, conflicting rechecks and a failed
  alternative. It cannot establish that the alternative caused a change
  or that the method transfers. No line means no comparison was reported.
- The cross-project proof warning counts distinct stored edit-method
  proposals per project whose checker fingerprint differs from the
  reporting runtime or is missing or invalid. Even a prompt change can
  change this fingerprint. The count says nothing about local trial
  status, prior sharing or whether other transfer checks would pass.
- With router patch excerpts enabled, the summary can match existing
  edit assessments to applicable method trial selections whose first
  step is missing or unclear. Pass and failure counts require the same
  turn and method version, the current checker, citations to added lines
  and recorded checks after the edit. Outside-scope edits, an absent
  method, weak citations, other or unknown checker versions and missing
  matches stay separate. This read adds no model calls. With excerpts
  off the comparison is unavailable. A passing check cannot establish
  receipt, independence, the first action or time saved.
- Scoped Codex capture history (`codex_capture`) counts measured outcome
  jobs under [named excerpt grants](#grant-codex-excerpts-for-named-projects)
  across grant periods. A job can include both a stored excerpt and
  rejected edits, so the counts overlap. Check for a missing or unverified
  native edit, a refused target, screening, excerpt limits, a missing
  qualifying check after the edit, or other storage exclusions such as
  duplicates. Storage alone shows neither a model request nor a learned
  method. An absent line leaves capture unknown.
  When recorded, `post_mismatch` counts jobs in that same total where
  the final file differed from the confirmed native edit. A command can
  pass on a different version, so the worker withholds the edit excerpt
  from method learning. This identifies neither the cause nor who changed
  the file. An absent count does not establish a match.

Read the first recorded task alongside [transfer coverage](#personal-transfer-on-the-first-recorded-task).
An unknown first step with `evidence_truncated` means the observer detected
a reduction somewhere in the action trace or outcome. A later command
alone can trigger the flag even when the first edit was visible.

For a missing first action, check remote observation permission. A
guidance-only request could not report that observation. An eligible
request may still lack a verdict. The user effort line measures text
behind stored changes and explicit repeats. It omits manual repairs,
other explanations and elapsed time. Secondary cost covers recorded
calls, tokens and hook latency. Check provider billing for actual spend.
The [optional background call cap](BUDGET.md) leaves prompt selection outside its limit.

For a remote learning server, append `--remote-server "$SERVER_CONFIG"`
to the summary command once per server. Use its absolute config path on
the engine host, bound to this router. This adds counts of session marker
files, which can include automation. They cannot establish human usage.

The summary separately counts prepared socket replies to trusted learning prompts by client. The router-bound server keeps three private counters per project and client in the bridge directory. Guidance excludes a status-only reply. Counts are lower bounds since installation, including retries. A prepared reply does not prove delivery or action. Missing data stays unknown, unsafe counters are skipped, and lock contention or a write failure can lose a count without affecting the request. No prompt text, IDs, or timestamps are stored in these counters. These counts do not change local coverage. A value the report does not carry is printed as "not reported", never as zero. With `unavailable` coverage the measurement lines are replaced by one line saying they are unavailable, not zero. With `partial` coverage the counts are marked as lower bounds. Time saved is never inferred. No names, paths, IDs or text are printed. A refused report prints "report unavailable" and exits 2.

A proposal, an active trial, an offer and a followed action are different stages. Counts combine several kinds of learning. They cannot show how many reminders you saved. Compare first actions and final results on new tasks with and without guidance. Include follow-up corrections and unintended edits. Background proposal and verification, prompt selection and later observation can each cost model calls. For Codex, check the bridge outcome journal for verification usage as well as engine usage journals. Missing counters are unknown.

To summarize a pinned runtime's report without touching its hooks or files, pipe its JSON into the standalone, standard-library-only renderer from a trusted checkout:

```bash
"${setup[@]}" report --state "$STATE" | python3 -I /trusted/checkout/integrations/learning-development/router_summary.py
```

An older runtime's report lacks the router switches and project practice counts, so those show as "not reported".

## Upgrade an existing pinned installation in place

Review the [personal inference change](#personal-practices-across-projects)
before replacing a runtime with inference enabled.

The interpreter path, hook commands and project pins must stay stable.
A copied venv can still import the old source through its absolute
`.pth`. Rebuild at the original canonical path. Keep the existing profile,
state, owner and enrollment mode. No installer enable step is needed.

**Maintenance window.** Close attached clients, drain workers and stop
the associated servers and supervisors. The runtime path will briefly
be absent. Back up state and hook settings privately with permissions
preserved. Record `status`, `report`, hook checksums and the approved
release source hashes. Keep a system Python outside the runtime.
In Bash set `RUNTIME` and `STATE` to their original absolute paths and
`BUILD` to the reviewed new checkout's `package_runtime.py` outside
both trees. Use a new private sibling backup name on the same filesystem.

```bash
hold="${RUNTIME}.previous"
(
  set -eu
  umask 077
  test -d "$RUNTIME" && test ! -L "$RUNTIME" || exit 1
  test ! -e "$hold" && test ! -L "$hold" || exit 1
  (cd "$RUNTIME" && sha256sum --strict --quiet -c SHA256SUMS)
  mv -T -- "$RUNTIME" "$hold"
  /usr/bin/python3 -IB "$BUILD" "$RUNTIME"
  (cd "$RUNTIME" && sha256sum --strict --quiet -c SHA256SUMS)
)
```

Before resuming, compare source hashes with the reviewed release.
The generated `.pth` should point to `$RUNTIME/src` and can differ from
another installation. With the original `setup` array from Install once,
run `"${setup[@]}" status --state "$STATE"` and
`"${setup[@]}" report --state "$STATE"`. Check unchanged hook hashes,
member count, project permissions, client pins and existing trust.
Keep new opt-ins off during rollback testing. Before restarting services,
verify any external runner or launcher pins against the reviewed scripts
and installed manifest. A server restart invalidates pending turn tokens.
Recheck the forward and learning mode before opening a fresh remote session.

**Rollback.** With writers still stopped, preserve any incomplete or
rejected build under a fresh sibling name. Once the original path is
vacant, run `mv -T -- "$hold" "$RUNTIME"` and repeat the checks. Never
run a parked venv. Keep the latest state, including withdrawals. If the
old reader cannot handle newer records, leave services stopped and
reconcile them before resuming.

### Coordinated rollback with attached clients

1. Before upgrading, record both releases' trusted hashes and keep each
   matched set together. Include the runtime manifest, service runners
   and their engine and configuration pins, any standalone client bundle,
   and any separate owner report package and its pinned wrapper.
2. Hold new traffic on every host. Close sessions, drain queued work and
   stop writers, servers, forwards and their supervisors. Confirm they
   stay idle. Pause report readers during replacement. Restarting a server
   invalidates all its in-memory turn tokens. There is no per-token revoke
   command. Finish open turns first or their feedback can be lost.
3. With traffic held, follow the rollback above. Restore matching runners,
   then any separate report package and wrapper together, then affected
   client bundles. Verify unchanged components too. Preserve current
   permissions, disabled projects, withdrawals and scope restrictions.
   Stop if the older release cannot honor them.
   Preserve the method grant, owner ledger and project journals together.
   Never restore an earlier grant or ledger to recover an offer. Keep
   sharing off on builds that cannot enforce current withdrawals.
   An older release may read existing withdrawals yet omit the `replaces`
   link when a user withdraws a personal practice and supplies a successor.
   Later checks could then miss the displaced version. Keep writers stopped
   on builds that omit this link. Preserve the current journals as the
   authoritative history and resume changes only with a compatible writer.
4. Verify hashes against the saved pins, canonical import paths, hook
   registrations, `status`, `report` and any separate summary. Start the
   servers and forwards under their normal supervision. Confirm listener
   ownership, connectivity and expected learning mode before admitting
   fresh sessions. Keep traffic paused on any mismatch.

## Disable and restore

To stop one project, use [`disable-project`](#explicit-paths). To stop the whole router, preview and apply:

```bash
"${setup[@]}" disable --state "$STATE"
"${setup[@]}" disable --state "$STATE" --apply
"${setup[@]}" status --state "$STATE"
```

Disable marks the router inactive and removes its recorded groups. Unrelated hooks, prior trust metadata, enrollments and practice data remain. Already running workers may finish. Reapply the same binding to restore routing and check `/hooks` again. Changed commands, owner or paths require separate review. Do not repoint a state directory to a different binding.

For a full shutdown, also follow the [local workspace client
steps](CLIENTS.md#one-local-client-across-an-approved-workspace) and
[remote shutdown steps](REMOTE.md#disable-and-rollback) for each attached
profile. Check the native hook entries are gone and dedicated supervisors,
servers and forwards stay stopped. Removing a hook alone leaves the server
running and outstanding tokens may remain valid. Keep shared state intact.

### Revoke one practice

Disabling keeps what was learned. To withdraw a single practice:

- **In a session:** in a routed project, tell the agent plainly which practice to stop using, and whether that is for this project or all your projects. The change is judged by the model and recorded only when its checks agree, so confirm it in the Inspector.
- **In the Inspector:** use the [Learning tab](../../docs/learning.md#inspector-learning-tab) on the engine host. Take its two values from this read-only preview: `engine_root` is the root and `project` (`auto-...`) is the project name.

```bash
"${setup[@]}" enroll --state "$STATE" --project-root "$PROJECT"
```

For an outcome trial, use the Inspector to check the project, trial ID and version before confirming revocation. Revoking a personal practice removes it from every project that shares this owner. `report --summary` shows revoked counts, not names.

For an existing child, use [local layout consent](UNIVERSAL.md#local-project-layout-for-assisted-repairs) to allow metadata checks for assisted repairs in that project only.
