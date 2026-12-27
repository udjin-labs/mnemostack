# Learning integrations

Start here to learn from your ordinary interactive sessions. Everything is
opt-in and POSIX only, and setup needs Python 3.11 or newer. For ordinary Codex
CLI use, start with the [workspace router](ROUTER.md#install-once). Hooks hold no lesson content; it lives only in the
private engine store. Single-project and manual setup:
[UNIVERSAL.md, Isolated setup](UNIVERSAL.md#isolated-setup).

| Client | Entry point | Reference |
|---|---|---|
| Codex CLI, workspace (start here) | `setup_router.py` for projects under one approved directory | [ROUTER.md, Install once](ROUTER.md#install-once) |
| Codex CLI, one project | `setup_universal.py` (writes the profile hooks for you) | [UNIVERSAL.md, Setup utility](UNIVERSAL.md#setup-utility-posix) |
| Claude Code or Antigravity CLI, local workspace | `client_router.py` with an approved native executable | [One local client across a workspace](CLIENTS.md#one-local-client-across-an-approved-workspace) |
| Claude Code or Antigravity CLI, one project | `setup_client.py` (writes the private config, prints the hook entries to add) | [From a router](CLIENTS.md#onboarding-from-a-workspace-router), [from a single-project setup](CLIENTS.md#onboarding-from-an-enabled-codex-setup) |
| Engine on another host | `client_hook.py` over an SSH socket forward | [REMOTE.md, Setup](REMOTE.md#setup) |

Choose one Codex setup per profile. The workspace router refuses competing
Learning hooks, including the older pairs in an existing default profile.
Review the [migration and rollback order](ROUTER.md#switching-from-older-hooks)
before changing registrations.

## Everyday use in a new project

1. Use the terminal Codex profile connected to your approved workspace.
   [Choose permissions](ROUTER.md#3-choose-what-may-be-read-and-shared)
   before setup. Use `--enrolled-only` for explicit enrollment. Opening
   learning, personal inference and outcome trials are separate choices.
   Before upgrading with [personal inference](ROUTER.md#personal-practices-across-projects)
   enabled, review when one correction can now reach other projects.
2. [Enroll the direct child](ROUTER.md#enroll-before-the-first-codex-session)
   before the first task if explicit enrollment is on, or use an
   [approved repository tree](ROUTER.md#approve-a-parent-directory-once-for-terminal-codex).
   Start `codex` inside that project with the configured profile.
   [Terminal resume](UNIVERSAL.md#interactive-cli-only-optional-source-filter)
   requires evidence for the current session and turn. A desktop or editor session
   does not establish coverage of the terminal profile. Claude Code and
   Antigravity [need their own bindings](CLIENTS.md#setup).
3. Give the task normally. A new agent can receive matching personal
   practices from the same owner's engine before acting, without a memory
   command. Local project conventions stay with their project. With
   [opening learning](UNIVERSAL.md#learning-a-preference-from-the-opening-prompt),
   you can state several independent preferences in that first request.
4. Check [coverage](ROUTER.md#checking-an-ordinary-session) and the first
   relevant action. Did the result meet the same quality bar without an
   extra explanation, correction or manual repair? A recorded prompt or
   offered practice alone cannot answer that question.

## Codex in WSL or another POSIX shell

This sets up one project with `setup_universal.py`. For several projects use
the [workspace router](ROUTER.md#install-once) instead.

Use the interpreter that imports mnemostack (it goes into the hook command).
Quote every path: the repository path may contain spaces. `plan` and
`enable` get the same argument set, so what you review is what you apply.

```sh
# 1. Define once. Opt-ins go in the one argument set below.
PY='/ABS/PYTHON'
SETUP='/ABS/REPO/integrations/learning-development/setup_universal.py'
ms() { "$PY" -IB "$SETUP" "$@" --codex-home '/ABS/CODEX_PROFILE' \
       --project-root '/ABS/PROJECT' --state '/ABS/PRIVATE_STATE' --project 'PROJECT_ID'; }
set -- --model 'MODEL_ID' --secret-runner '/ABS/RUN_WITH_KEY' \
       --human-attribution --interactive-cli-only   # optional: --learn-opening --outcomes --trials --patch-excerpts
# 2. Review; both commands write nothing.
ms plan "$@"
ms enable --dry-run "$@"
```

```sh
# 3. Apply, only after the review above, with the same "$@".
ms enable "$@"
ms status
ms report --format text     # read-only, content-free counts
```

- Required: `--codex-home`, `--project-root`, `--state`, `--project` for every
  action; `plan` and `enable` also need `--model` and `--secret-runner`.
- Private state: `--state` must lie outside the project and the profile; its
  directories are `0700` and its config files `0600`.
  Setup creates only `--state`, its subdirectories, the engine root and
  `--codex-home`, never their parents: `plan`, `enable --dry-run` and `enable`
  refuse a missing parent before any write; create it yourself as a private
  directory (`mkdir -m 700`) and run `plan` again.
- Secrets: the secret runner is your executable that runs its argv with the
  API key from your secret manager. No key goes into a file or argument.
- Consent: without `--human-attribution` the bridge gives guidance only and
  learns nothing. The flag is your declaration that only you type in this
  profile; the CLI cannot prove who typed. Scripts, terminal multiplexers,
  `expect` or another agent typing into the Codex UI are learned from as you
  ([Human attribution](UNIVERSAL.md#human-attribution-trust-boundary)).
- Source filter: `--interactive-cli-only` (needs `--human-attribution`) ignores
  `codex exec`, IDE and subagent sessions ([Interactive CLI only](UNIVERSAL.md#interactive-cli-only-optional-source-filter)).
- CLI profile defaults: the default `~/.codex` profile, or one your shell
  selects with `$CODEX_HOME`, is refused without `--allow-default-profile`;
  human attribution there also needs `--interactive-cli-only` and
  `--acknowledge-cli-origin-not-human`
  ([Shared default profile](UNIVERSAL.md#shared-default-profile-interactive-cli-only-explicit-opt-in)).
- Further opt-ins, all off unless given: `--outcomes`
  ([Outcome learning](UNIVERSAL.md#outcome-learning-opt-in)), `--trials`
  (needs `--outcomes`; [Restricted trials](UNIVERSAL.md#restricted-trials-opt-in)),
  `--patch-excerpts`.
- Native review: start Codex with that `CODEX_HOME` and trust both new hooks
  in its hook UI; they run only after that.
- Old hooks: `enable` refuses another bridge in the profile and, for human
  attribution in the default profile, any learning hook it finds by name. It
  never removes one. Detach the older pairs yourself, reversibly, with
  `detach_legacy.py plan|apply|restore`
  ([Detaching](UNIVERSAL.md#detaching-the-older-codex-learning-hooks)).
- Rollback, in this order: `ms disable --dry-run`, then `ms disable` (removes
  only this setup's hooks, keeps the evidence; exit 0 done, 3 local only,
  2 refused); only then, if you detached old hooks, `detach_legacy.py restore`.

## Claude Code and Antigravity CLI

For ordinary interactive use across projects, choose the
[local workspace binding](CLIENTS.md#one-local-client-across-an-approved-workspace)
or, for Claude Code on a second Linux host, the
[forwarded workspace](REMOTE.md#one-claude-code-profile-across-a-forwarded-workspace).
Use one binding per client and project. Review native hooks in each profile.
Transcript changes can prevent observation even when guidance appears
([client limits](CLIENTS.md#limits)).

For **one project**, set up Codex first, then run `setup_client.py` with `--router-state` (router) or
`--state` (single project). `plan` writes nothing. `enable` writes one private
`0600` config for `client_hook.py` with the same project ID and engine root, and
prints the hook entries, with the secret runner in the command. You add and
trust those entries in the client yourself. Writing the config by hand
([CLIENTS.md, Setup](CLIENTS.md#setup)) is only needed for cases this tool refuses.
 Claude Code registers it in the project's
`.claude/settings.local.json`; Antigravity in the user-level hooks file of an
isolated `HOME`. Both are read-only until `human_attribution` is set, with the
same consent caveat as above ([CLIENTS.md](CLIENTS.md#learning-read-only-by-default)).
Opt-ins, each needing `human_attribution` and unavailable to clients set up from
a router by `setup_client.py`:

- `outcomes_enabled`: command turns feed the outcome store (local engine).
- `trial_enabled`: alone, reuses trials already active in the engine. With
  `outcomes_enabled` too, the client's outcome jobs also run the engine's
  trial reconciliation, which can start and end trials automatically. The
  engine project must have trials enabled either way.
- `patch_excerpts`: permits screened edit evidence with outcomes. Antigravity
  also requires `verify_edit_files`. [Socket clients](REMOTE.md) need the
  corresponding server permission. See [command outcomes](CLIENTS.md#command-outcomes-opt-in)
  and [learning which files change together](UNIVERSAL.md#learning-which-files-change-together).

To disconnect one project client, remove only its matching hook entries.
Keep private state for review. For a workspace binding, follow the
[local disable steps](CLIENTS.md#one-local-client-across-an-approved-workspace)
or [forwarded workspace shutdown](REMOTE.md#disable-and-rollback).
Disconnecting a client leaves previously learned practices available to
other authorized clients.

## Private runtime snapshot

`package_runtime.py` copies the runtime into a new private directory outside
the checkout, so hooks keep working while you edit the repository. It copies
exactly `src/mnemostack/{__init__,ingest_policy}.py`,
`src/mnemostack/learning/*.py` and the integration entry points (`setup_universal`,
`setup_client`, `client_hook`, `universal_hook`, `remote_engine`,
`detach_legacy`, `setup_router`, `universal_router`, `interactive_launch`,
`client_router`, `remote_router`, `remote_client_router`, and the management
tools `reconfigure_router` and `reconfigure_socket_client`, and the owner
commands `router_summary`, `onboard_history`, `history_bootstrap` and
`rollout_history`, see
[HISTORY_BOOTSTRAP.md](HISTORY_BOOTSTRAP.md) and
[ROLLOUT_HISTORY.md](ROLLOUT_HISTORY.md)), plus the `method_*.py` helpers
listed in `SCRIPTS`. Keep the root `LICENSE` and the integration directory’s
[compaction attribution](ATTRIBUTION-compaction.md) and
[budget attribution](BUDGET.md#attribution) with the runtime. New snapshots
include all three in `SHA256SUMS`. Verify and pin each new snapshot separately.
Leave existing snapshots and their pins intact.

The packager builds a stdlib `venv` without pip whose single
`mnemostack-learning.pth` points at the copied `src`, and writes `SHA256SUMS`
relative to the root, `.pth` included. It copies no secret runner, credential
or config and touches no profile.

```sh
python3 -IB '/ABS/REPO/integrations/learning-development/package_runtime.py' \
  '/ABS/NEW/RUNTIME' [--python '/ABS/PYTHON']
cd '/ABS/NEW/RUNTIME' && sha256sum -c SHA256SUMS
```

The target must not exist (no reuse), must be absolute without `..`, and its
parent must be a real directory outside the checkout. The runtime needs Python
3.11 or newer; an older interpreter is refused before anything is created. If
`python3` is older, pass a newer one with `--python`. Exit codes: 0 packaged,
2 refused, 1 failed (the new directory is removed). Then use
`/ABS/NEW/RUNTIME/venv/bin/python` and the copied entry points in the setup
commands above, and put your own secret runner next to them.

## Privacy and evidence limits

- Masked, bounded evidence screened for secrets (prompt, previous turn, step
  trace, patch excerpts only if opted in) goes to the judge model through the
  secret runner. Tool output, raw history and reasoning are not sent.
- Delivery and `report` counts alone cannot show whether behavior improved.
  Freeze the implementation before selecting unseen tasks, then compare
  the first relevant action against a control ([Control measurement](UNIVERSAL.md#control-measurement-opt-in-isolated-profile-only)).
