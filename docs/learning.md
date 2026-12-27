# MnemoStack Learning

## Start here: universal Learning pilot (experimental)

Learning can extract practices from ordinary interactive sessions and
offer them to later sessions in the workspace or projects you approve.
It is experimental and disabled by default. Its effect on day-to-day
work has not been established.

- **Start with:** the Codex CLI [workspace router](../integrations/learning-development/ROUTER.md#install-once).
  It is installed once from a source checkout and covers the projects under one
  directory you approve. Setup needs Python 3.11 or newer; the pip package does
  not include the setup scripts.
- **Supported surfaces:** Codex CLI through `setup_router.py` (workspace) or
  `setup_universal.py` (one project). For interactive Claude Code and
  Antigravity CLI on Linux or WSL, choose a [local workspace binding](../integrations/learning-development/CLIENTS.md#one-local-client-across-an-approved-workspace)
  or [one project](../integrations/learning-development/README.md#claude-code-and-antigravity-cli).
  A [forwarded Claude workspace](../integrations/learning-development/REMOTE.md#one-claude-code-profile-across-a-forwarded-workspace)
  needs separate approval on both hosts.
- **Scope:** only the workspace or projects you approve. Other directories in
  the same client profile get nothing. Personal practices are shared only
  between projects in the same user scope; all projects of one router share it
  ([shared personal scope](../integrations/learning-development/UNIVERSAL.md#shared-personal-scope-explicitly-enrolled-projects)).
- **Who enrolls projects:** by default the router enrolls every non-hidden direct child of
  the approved workspace at its first interactive prompt, including future ones.
  With `--enrolled-only`, use [explicit enrollment or an approved repository tree](../integrations/learning-development/ROUTER.md#enroll-before-the-first-codex-session).
  `setup_universal.py` sets up one project at a time.
- **Startup:** review with `plan` and `enable --dry-run`, then `enable`. The router has no `--dry-run`: it only plans until you add
  `--apply`
  ([router](../integrations/learning-development/ROUTER.md#install-once),
  [one Codex project](../integrations/learning-development/UNIVERSAL.md#setup-utility-posix),
  [Claude Code and Antigravity CLI](../integrations/learning-development/CLIENTS.md#onboarding-from-a-workspace-router),
  [engine on another host](../integrations/learning-development/REMOTE.md#setup)).
  Then start the client and trust the new hooks in its native hook review;
  they do not run before that.
- **First eligible session:** an interactive session started after trust,
  with its working directory inside an enrolled project, or in a project the
  router can enroll. Learning from
  a correction needs a completed previous turn in the same session.
- **Cloud consent:** the judge is a cloud model reached through your own
  secret runner. Masked, bounded evidence goes to it
  ([privacy and evidence limits](../integrations/learning-development/README.md#privacy-and-evidence-limits)).
  The router always treats prompts in its profile as yours, so reserve that
  profile for your own typing; its [privacy choices](../integrations/learning-development/ROUTER.md#3-choose-what-may-be-read-and-shared)
  are listed in one table. With `setup_universal.py` and the other clients,
  nothing is learned without `--human-attribution`
  ([human attribution](../integrations/learning-development/UNIVERSAL.md#human-attribution-trust-boundary)).
- **Automatic behavior:** on each prompt, applicable learned practices are
  added to the agent's context before its first action. After a turn, its
  steps and your next prompt are judged in background workers; a correction
  can become a practice, and an explicit revision or withdrawal in a prompt
  withholds the targeted practice
  ([what it does](../integrations/learning-development/UNIVERSAL.md#what-it-does)).
- **Learning from completed work.** With [outcomes and trials](../integrations/learning-development/ROUTER.md#optional-learning-from-outcomes)
  enabled, repeated recoveries and checked successes can lead to project
  suggestions. Codex can [learn which files change together](../integrations/learning-development/UNIVERSAL.md#learning-which-files-change-together)
  from paths and checks with patch excerpts off. Both switches default to off.
- **Diagnostics:** `status` and the content-free `report` of either Codex setup
  tool ([`report --summary`](../integrations/learning-development/ROUTER.md#short-owner-summary)
  on the router is the short version), the [Inspector Learning tab](#inspector-learning-tab), and an
  optional shared daily cap on background calls ([BUDGET.md](../integrations/learning-development/BUDGET.md)).
- **Stop, restore, revoke:** `disable` stops Learning for Codex and keeps the evidence
  ([router](../integrations/learning-development/ROUTER.md#disable-and-restore),
  [one project](../integrations/learning-development/README.md#codex-in-wsl-or-another-posix-shell)).
  The router can also stop and restore one project. For the other clients,
  [disconnect the matching binding](../integrations/learning-development/README.md#claude-code-and-antigravity-cli).
  To [roll back a runtime upgrade](../integrations/learning-development/ROUTER.md#upgrade-an-existing-pinned-installation-in-place),
  retain the latest practice state, including withdrawals. To withdraw a single practice, see
  [Revoke one practice](../integrations/learning-development/ROUTER.md#revoke-one-practice).
- **Limits:** human attribution is a declaration, not a proof. Client
  transcript formats are not public contracts. Delivery, fixture success and
  report counts do not show learning; only a comparison of the first relevant
  action on unseen tasks against a control, with the implementation frozen
  first, can
  ([control measurement](../integrations/learning-development/UNIVERSAL.md#control-measurement-opt-in-isolated-profile-only),
  [client limits](../integrations/learning-development/CLIENTS.md#limits), [remote limits](../integrations/learning-development/REMOTE.md#limits)).

## Inspector Learning tab

The admin console (`mnemostack inspect --auth`) can show the practices of one
local Learning project and revoke one of them. It is off by default. The
operator turns it on in the server environment only:

```bash
export MNEMOSTACK_INSPECTOR_LEARNING_ROOT=/absolute/private/engine/root
export MNEMOSTACK_INSPECTOR_LEARNING_PROJECT='your-project'
mnemostack inspect --auth
```

From a source checkout, install the console with `pip install -e '.[server]'`.
If you have no admin key, create one with
`mnemostack keys add --tenant <tenant> --scopes admin`; it is printed once. For
a project under the workspace router, find both values with
[this preview](../integrations/learning-development/ROUTER.md#revoke-one-practice).

- Without `--auth`, without both variables, or when the root is not an
  absolute directory owned by the server user with no group or other access,
  the `/api/learning` routes are not registered and answer 404.
- With them, every call needs an admin key. No request field selects a root,
  path or project; extra fields are rejected.
- The tab reads `learning.universal.list_practices` and `summary` and returns
  only the source type, rule, scope, version, status and the followed,
  violated and regression counts of the current version. Evidence quotes,
  criteria, provenance, prompts, paths and the project name are not returned.
  Values are rendered as text only.
- Delivery (tasks for which the engine selected and issued guidance; this
  does not show that the client received it or the agent obeyed it) and
  first actions (what the agent did next, judged by the observer) are shown
  as separate counters. The engine records no usage or cost per practice, and
  the tab says so.
- Per practice, only followed and violated verdicts are counted. A practice
  with neither reads "no followed or violated verdict", not "never
  observed": it may have unknown or not-applicable verdicts, or none.
- When `summary()["budget_withheld"]` is nonzero, a card shows the tasks and
  practices withheld by the delivery budget for treatment and control
  separately. Those practices were judged applicable but not issued, so they
  are in no other counter. Older engines without it show no card.
- When a first step was observed but judged unknown, or has no observation
  yet, the note below the cards says so, separately for confirmed (delivered)
  practices and for conditional offers. Unknown steps are split by the fixed
  buckets of `summary()["first_step_unknown"]` (for example a condition not
  shown by the trace, or an older record without a reason); only those
  allowlisted counts are returned, and any remainder is shown as "other". An
  engine build without the breakdown reads "reasons not reported".
- Treatment and control arms come from `summary()["arms"]`: relevant,
  checked and unobserved tasks (follow-up not classified, or no follow-up)
  and repeated-correction tasks. The repeat rate per 100 relevant tasks is
  shown only when every relevant task was checked; otherwise it reads "n/a".
  The checked-only rate is labelled as the measured subset. An arm the engine
  does not report reads "not reported", never zero. Selection misses (a
  practice applied but was not selected) are a separate card from repeats
  after delivery; their denominator is unknown. No causal effect or human
  time is derived.
- Project-level judge usage comes from the engine's own usage journals,
  `<root>/<digest>/usage.jsonl` and
  `<root>/universal_outcomes/<digest>/usage.jsonl`, read by
  `mnemostack.inspector_learning_usage.project_usage`. The tab shows actual
  calls, failures, input and output tokens and total elapsed time, with the
  interactive choice of practices (`apply` stages) apart from background
  stages; an unknown phase is shown as unclassified. It shows no estimated
  price, no per-practice split and no Codex tokens, which these journals do
  not hold. A journal that is a symbolic link, not a regular file, not owned
  by the server user, writable by group or others, or larger than 16 MiB is
  not read and is named as not counted. Malformed lines and rows with a
  missing or invalid counter are excluded and counted. Timestamps, engine
  fingerprints, phase names and paths are not returned. The aggregation
  adapts `_usage` and `_rows` of
  `integrations/learning-development/setup_universal.py`; upstream
  claude-smart code was not used for it.
- Revocation needs the typed practice id. The dialog states who is affected:
  this project only, every project bound to the same personal scope, or the
  outcome trial. The server re-reads the practice and refuses with 409 when
  the version or scope changed since the page loaded, then calls
  `learning.universal.revoke_practice(root, project, practice_id=...,
  version=..., scope=...)`, which re-checks again and may refuse. Without that
  function the action answers 501. The tab makes no other write.

### Provenance of adapted upstream design

Source: ReflexioAI/claude-smart at
`e7d5213d12cc0b9260ded4953a9aab82b6361a16`, `plugin/dashboard`, read through
GitHub raw and API only. License Apache-2.0 (`LICENSE` and `plugin/LICENSE`);
no `NOTICE` file exists at that revision or in `plugin/`.

| Upstream file | Used | Change |
| --- | --- | --- |
| `components/common/delete-learning-danger-zone.tsx` | Typed confirmation with a list of consequences before a destructive learning action | Rewritten in the console's existing vanilla JS dialog. The typed word is the practice id. Consequences come from the server by scope. The action is revocation of one version, not deletion, and the server re-checks version and scope. |
| `components/common/learning-application-badge.tsx` | Telling "never applied" apart from counted use | Shown as "no followed or violated verdict" when the current version has neither; unknown and not-applicable verdicts are not counted per practice. Upstream counts citations; here the counts are observer verdicts. |
| `lib/status.ts` | Normalising wire status to one display label | Labels come from the engine state (`active`, `suppressed`, `revoked`, `ended`). |

No upstream source text was copied, so no file carries an upstream notice.

The Inspector uses its existing FastAPI and vanilla JS stack. MnemoStack
manages identity, scope, versions and withdrawal.
