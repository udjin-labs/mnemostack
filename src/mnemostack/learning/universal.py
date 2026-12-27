"""Project-scoped practice learning from ordinary user corrections.

Public interface for a separate hook agent. The engine is opt-in per project,
stores versioned evidence locally, and fails closed: ambiguity, conflicts,
unsafe content, secret-shaped input or an unusable model reply all produce a
refusal and no change to delivered practices.

Lifecycle for one agent turn, driven by the hook (the agent never calls memory):

1. ``before_action(root, project, task=..., session_id=...)`` before the agent
   acts. The engine judges, from the task alone, which active practices apply.
   In the ``treatment`` arm it returns guidance to inject; in the ``control``
   arm it returns no guidance but records the same applicability decision.
2. ``observe_action(root, project, decision_id=..., action=..., outcome=...)``
   after the first relevant action. Each applicable practice is checked
   against its learned criterion. Repeated regressions suppress the version.
   A version may also carry an optional learned ``first_criterion`` (its
   distinct first action and what shows an incompatible start), extracted in
   the same learning call. Only the observer sees it, and only for the separate
   ``first_step`` judgement; it is never guidance and never decides the verdict.
3. ``learn_from_exchange(root, project, Exchange(...))`` when the user's next
   message follows a task, action and outcome. The engine extracts a durable
   practice, a one-off request, a revision, a revocation, or nothing.

A ``judge`` is any ``Callable[[str], str]`` mapping a prompt to model text.
When omitted, the project's configured OpenAI Responses model is used with
``OPENAI_API_KEY`` from the environment. An empty reply means "unavailable".

Lesson content lives only in the project store; the code, prompts and
configuration contain no practice, topic or keyword list.

Personal scope (opt-in): ``enable_project(..., user_scope=...)`` binds a
project to one user's personal store under the same ``root``. Projects bound to
the same ``user_scope`` share personal practices; other users' projects and
unbound projects never see them. A correction has declared personal scope only when the
model judges it a non-project convention, the user's text explicitly extends it
to all projects (a grounded quote), and the generalised content carries no
project or private details. The personal store keeps only that content, version
history and verdict counts; raw evidence stays in the originating project's log.
Any bound project can revise or withdraw a personal practice through the same
independent confirmation; all bound projects read the single live copy.
A lasting exception limited to one project is an ``override``: it creates a
local practice that overrides the personal id in that project only and never
changes the personal log. Like any change, it is recorded only when the
applicability judge and the extraction judge agree. The override is a project
practice, so it survives a later global revocation of the personal practice.
A local override stores only the user's local delta: it needs a grounded
minimal change quote, no verbatim personal statement or criterion, and one extra
independent check (phase ``delta``, only when an override is learned or revised)
that it copies no retained personal clause, preserves the change and stays
local. Otherwise it is refused. Retained parts stay in the live personal layer.
Precedence: explicit task request, then local (project) agreement, then
personal practice. Applicability is one batched call over both scopes.
Composition is per task and never stored: a personal practice is contested only
by local practices delivered for this task. The same call reports whether a
compatible remainder survives; if so, the live personal statement is delivered
verbatim, marked as yielding to those local practices (``Guidance.yields_to``),
and observation judges it only on the non-conflicting part; otherwise it is
withheld. A local practice that does not apply never suppresses a personal one.
Refusals are logged locally as ``refusals.jsonl`` (phase and reason code only).

Repeated corrections: the existing learn call may mark a correction as a
repeat of a current project or personal practice the agent missed
(``repeats_id`` with intent ``none``; grounded quote, no conflicts, never a
trial). It changes no practice. It is counted only against the latest
treatment decision of the same project and session before this message (before
its own preflight when that is recorded under the same turn ID), never that
preflight, and only when it is for exactly the previous task and every retry of
it agrees. A delivery miss (reason ``repeated_correction``) needs that decision
to have delivered the practice. A selection miss (reason
``repeated_correction_unselected``) needs it to have judged the practice's
current version and not selected it, with no unknown, conflict, change,
override or conditional judgement; a withdrawn practice or a changed version
is skipped as unknown. ``summary`` reports both read-only and separately.

Explicit global scope: declaring a personal practice in one correction needs a
grounded scope quote, portable content and an independent ``scope`` check (one
extra call, only for that prospective expansion) that the quoted span
explicitly extends it to all projects or an explicitly broader scope. Lasting
or general wording alone is not enough. Otherwise the practice is learned for
this project only; with ``infer_personal`` and a portable personal preference
read by both judges it may count as one independent inference source, never as
authorization.

Conditional trials: in the same applicability call the judge may answer
``check`` for a trial only, when the task plausibly requests the work it
addresses but its condition is visible only in project content the agent
inspects anyway. At most one such trial, not disputed, conflicting or contested,
is offered as short conditional guidance (``Guidance.conditional``,
``Preflight.conditional``): check the learned condition during normal
inspection, apply only if it clearly holds, otherwise ignore; no extra steps,
tools or permissions. It is logged as ``conditional`` in the decision, never as
``applicable``. Observation judges it only on edit steps, and harm counts only
when it was actually applied. Nothing from the inspected source is forwarded.
The same ``check`` answer covers a confirmed (project or personal) practice when
the task clearly requests the operation it governs but a narrower condition of
it depends only on a realization choice the agent has not made yet. It also
covers a specific transition identified by the user when only the opportunity
to perform a governed step is unresolved. A bare permission without context
does not identify a transition. A condition
that is a property of one possible means, which the task neither requests nor
entails and which a sound realization could avoid, never makes a practice
``applicable``: the request is the outcome, and the practice must not force its
means into the design. Such an
offer keeps its own scope, takes the single conditional slot before any trial,
is excluded by the same disputes (override, conflict, supersession, change), and
tells the agent to choose the realization on the task's merits and to follow
the practice only if that choice makes the condition hold. It is never
``applicable``, never a selection miss, and is observed like a conditional trial.
When several undisputed candidates share the highest priority, the same
applicability call names the one whose condition fits the task's visible request
most closely (``check_choice``, judged from the task text only); insertion order
never decides, and without a valid choice none is offered. Such a decision also
records ``conditional_selection`` (eligible ids and the basis ``priority``,
``fit`` or ``unresolved``; no text), and an unselected candidate is never a
selection miss. A single candidate is recorded exactly as before.
Bounded fallback: when exactly two undisputed trials (and no confirmed practice)
are ``check`` with no visible preference, both are offered only if the same call
answers ``check_pair`` true (positive evidence they can be followed together and
need no wider access) and the pair stays within ``_PAIR_CHARS`` and all guidance
within ``_DELIVERY_CHARS``. They are rendered as one block: check each condition
only within the inspection done anyway, no extra investigation, ignore if
unclear, no extra permissions. Basis ``pair``; a considered pair not offered
records ``pair`` (``compatible``, ``within_budget``). Each is logged, observed
and counted as its own conditional offer.

Inferred personal practices (opt-in per project, ``infer_personal=True``, needs
``user_scope``): when the extraction judge reads a user's own correction as a
durable, portable personal way of working (``portable``; never a project
convention, never task, action or outcome text), the local practice is learned
as usual and the generalised content becomes a candidate in the user's personal
store with an opaque per-project token as its only provenance. The same
extraction call later matches corrections in other projects against the open
candidates (``candidate_relation``). Distinct opted-in projects count once each,
however many sessions they have. Normally two are required. For a new candidate
only, one opted-in source can qualify when a correction states a first-person
standing preference and an independent reading confirms its complete portable
meaning. Its unique verbatim spans may nest. This remains inferred and dependent on the
source, and does not grant explicit global scope. A stated
conflict blocks a candidate for good. While the user has explicitly withdrawn
personal practices, a due promotion must first be judged distinct from each
of them (statement and situation only; up to two bounded calls of 16 new
pairs per learning event, before the engine lock, only then). "distinct"
verdicts are kept in the personal store as content keys (store, model, prompt
version, candidate, withdrawal) and reused, so a long history clears over
later events. "same", "unclear", an unusable reply, an unavailable judge or no
time left record only the support. A later matching correction can resume
the screen once the ordinary two-project threshold is met. Repeating a
correction in one project never adds a source. Explicit personal teaching never
passes through this check. Inferred practices are delivered only to
opted-in projects and never in a project with its own practice from the same
candidate, so local revisions, exceptions and revocations there keep priority.
Once active they are revised, withdrawn and overridden like any personal practice.

Safe fallback: the extraction call also judges, conservatively, whether a
revision is a compatible refinement that keeps every prior obligation
(``refines_prior``). Only then is the lineage stored. If that refinement is
later suppressed for regressions while it is still the current version of an
active practice, and the prior version was observed followed with no
regression, the prior content is restored as a new, higher version
(``practice_restored`` with ``restored_from`` and ``replaced_version``) in the
same store. Revoked practices, replacements, restrictions, later revisions and
other scopes never fall back; old decision versions no longer match.

Outcome-derived trials (opt-in with ``enable_project(..., trials=True)``):
``reconcile_trials`` reads the latest verification per hypothesis from the
``universal_outcomes`` store and starts a labelled,
versioned, project-only trial for a hypothesis of this project that is
``eligible_for_trial`` with independent support and no contrary evidence, and
ends a running trial when that no longer holds. No user correction is
fabricated; provenance (hypothesis, evidence digest, supporting episodes and
sessions, source fingerprints) is stored with it. Trials take part in the same
batched selection and observation with the lowest priority: any conflict with
a user practice or another trial drops them, the task's explicit request wins,
the first observed regression suppresses them, and the user can revoke one
like any practice. A trial is never restarted once ended, revoked or
suppressed, never copies withdrawn practice text, and never reaches a personal
store. While the user has explicitly withdrawn practices, a trial that would
start or resume must first be judged distinct from each of them (one bounded
call outside the engine lock, only for pairs not judged before; "same" keeps
it out, while "unclear", an unusable reply or an unavailable judge defer it to
a later reconcile, which re-reads config and evidence before admitting).
A local trial's ``applies_when`` is the hypothesis's task-visible condition only; its
limitations are kept in provenance and rendered briefly as uncertainty bounds,
never used to exclude it. It may apply before any failure when the task visibly
involves the work it addresses. For projected methods, the reviewed exceptions
are binding in both direct and conditional guidance.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from . import _universal as _impl

Judge = Callable[[str], str]
Arm = Literal["treatment", "control"]

LearnStatus = Literal["learned", "revised", "revoked", "one_off", "no_lesson", "refused", "disabled"]
Verdict = Literal["followed", "violated", "not_applicable", "unknown"]


@dataclass(frozen=True)
class TrialChange:
    hypothesis_id: str
    practice_id: str
    action: Literal["started", "ended"]
    reason: str


@dataclass(frozen=True)
class Exchange:
    """One user correction with the task, action and outcome that preceded it.

    ``correction`` must be text the user wrote. Only it can be the source of a
    lesson; ``task``, ``action`` and ``outcome`` are context. ``author`` other
    than ``"user"`` is refused, so assistant or tool text is never learned.
    """

    task: str
    action: str
    outcome: str
    correction: str
    session_id: str
    turn_id: str
    author: str = "user"


@dataclass(frozen=True)
class LearnResult:
    status: LearnStatus
    reason: str
    practice_id: str | None = None
    version: int | None = None
    # All ids in message order for a multi-instruction opening. practice_id remains the first.
    practice_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Guidance:
    practice_id: str
    version: int
    statement: str
    applies_when: str
    criterion: str
    scope: str = "project"
    yields_to: tuple[str, ...] = ()  # project practice ids that take precedence over this one on this task
    limitations: tuple[str, ...] = ()  # local trial uncertainty or projected method exclusions
    conditional: bool = False  # offered only if its condition holds (inspection or a realization choice), not applicable
    anchor: int = 0  # selected trials only: 1-based line of the current request that shows the condition, else 0
    # Conditional offers of a project version learned from recurring causal evidence only: its bounded, screened
    # learned decision check, rendered as design guidance; "" otherwise.
    decision_check: str = ""
    # One exact unchanged part of a practice the current request revises or overrides, for this task only: never an
    # applicable or conditional practice, never observed, counted or replayed.
    transient: bool = False
    # Personal scope only, from engine-written provenance, never model text: "declared" (the user's explicit
    # personal practice), "inferred" (inferred cross-project scope; rendered as defeasible) or "" (not
    # distinguishable; rendered neutrally).
    origin: str = ""
    # Optional prior project symbol on a single trial. Not part of the practice or applicability test.
    prior_symbol: str = ""
    prior_file: str = ""  # Optional screened previous inspection, local trial delivery only.
    recheck: bool = False  # Local delivery reminder only. Does not change applicability or priority.
    # Trials learned from successes alone, by engine-written provenance (never model text): the recorded choice is
    # only part of a method. Delivery wording only; no applicability, priority, observation or stored text change.
    partial: bool = False


@dataclass(frozen=True)
class Projection:
    """Host-only ephemeral projection of one admitted portable method into this destination.

    Never stored as a practice. ``receipt`` and ``receipt_version`` are the ledger's opaque receipt binding and
    ``owner`` must equal the destination's ``user_scope``. ``guard()`` returns a fresh context manager that
    yields True only while the exact receipt is current and the destination project and owner locks are held.
    """

    receipt: str
    receipt_version: str
    owner: str
    trigger: str
    action: str
    limitations: tuple[str, ...]
    first_criterion: str
    guard: Callable[[], AbstractContextManager[bool]] = field(repr=False, compare=False)
    delivery_chars: int = _impl._DELIVERY_CHARS  # Host can only lower the budget for a mixed block.


@dataclass(frozen=True)
class Preflight:
    """Result of the applicability check made before the agent acts.

    ``applicable`` lists practice ids judged applicable in either arm.
    ``guidance`` is empty in the control arm. ``status`` is ``ok``,
    ``disabled``, ``no_practices``, ``refused`` or ``judge_unavailable``.
    ``changes`` holds the ``learn_from_exchange``-validated result of an explicit
    lasting revision or revocation found in the task (first-message mode only).
    ``deferred`` is True when that change was detected and withheld but left for
    ``apply_deferred_change`` (``defer_changes=True``); ``changes`` is then empty.
    """

    decision_id: str | None
    arm: Arm
    status: str
    applicable: tuple[str, ...] = ()
    guidance: tuple[Guidance, ...] = field(default=())
    changes: tuple[LearnResult, ...] = field(default=())
    conditional: tuple[str, ...] = ()  # conditional ids (one, or a bounded trial pair); never ``applicable``
    deferred: bool = False
    pretool: tuple[str, ...] = ()  # tool kinds with a ``pretool_guidance`` offer (``pretool=True`` only)
    # Host-only handle of a ``prepared`` projected turn for ``commit_projected``; None otherwise.
    prepared: object | None = field(default=None, repr=False, compare=False)
    method_change: bool = False  # Withheld request for native review only. Never a delivery.

    delivery_chars: int = field(default=_impl._DELIVERY_CHARS, repr=False, compare=False)

    def render(self) -> str:
        """Text for the hook to inject into the agent context; empty when nothing applies."""
        return _impl.render(self.guidance, self.delivery_chars)


@dataclass(frozen=True)
class Observation:
    practice_id: str
    version: int
    arm: Arm
    verdict: Verdict
    regression: bool
    suppressed: bool


def enable_project(root: str | Path, project: str, *, model: str, max_output_tokens: int = 700,
                   timeout: float = 30.0, user_scope: str | None = None, trials: bool = False,
                   infer_personal: bool = False, adjudicator_model: str | None = None) -> None:
    """Opt a project in. Nothing is learned or delivered for a project that is not enabled.

    ``user_scope`` is an explicit opt-in: a stable identifier of the user whose personal
    practices this project shares with the user's other bound projects under the same
    ``root``. Omit it to keep the project unbound (project-only behaviour). Re-enabling
    with another or no ``user_scope`` unbinds the project from the previous scope.
    ``trials=True`` opts the project in to outcome-derived trials; re-enabling without it
    stops their delivery (their log is kept).
    ``infer_personal=True`` (requires ``user_scope``) lets this project contribute to and
    receive inferred preferences from independent corrections or a directly
    stated standing preference independently confirmed in one correction.
    ``adjudicator_model`` optionally names the model of the tie-break that runs only when the
    prompt-time and learning judges disagree about one lasting change; omitted, ``model`` is used.
    """
    _impl.enable_project(Path(root), project, model=model, max_output_tokens=max_output_tokens, timeout=timeout,
                         user_scope=user_scope, trials=trials, infer_personal=infer_personal,
                         adjudicator_model=adjudicator_model)


def disable_project(root: str | Path, project: str) -> None:
    """Opt a project out. The evidence log is kept; delivery and learning stop."""
    _impl.disable_project(Path(root), project)


def revoke_practice(root: str | Path, project: str, *, practice_id: str, version: int, scope: str) -> bool:
    """Record an explicit owner withdrawal of one practice, for an admin console after authenticated confirmation.

    ``scope`` (``project``, ``personal`` or ``trial``) and ``version`` must match the current practice as listed
    by ``list_practices``. Returns False with no write for a disabled project, an invalid, missing, already revoked
    or out-of-scope practice (a personal one is reachable only through a project still bound to it), a stale or
    wrong version or scope, or a busy store. Prior evidence is kept; a revoked practice is never re-delivered,
    resumed or re-promoted.
    """
    return _impl.revoke_practice(Path(root), project, practice_id, version, scope)


def learn_from_opening(root: str | Path, project: str, *, session_id: str, turn_id: str, task: str,
                       judge: Judge | None = None) -> LearnResult:
    """Consider up to four independent new standing instructions in a user's first message.

    A batch needs separate exact quotes and unanimous confirmation against the entire message and
    all known versions. Each practice gets its own id and can be revised or withdrawn independently.
    Batch results include all ids in practice_ids. Only explicitly authorized personal rules may cross
    project boundaries in a batch. Inferred promotion below is limited to a single instruction.

    Only a trusted, opted-in interactive treatment bridge may supply this original user turn, after
    preflight. This never learns revisions, overrides or exceptions. In a project opted in to personal inference, a
    new project practice may also add evidence for a cross-project personal practice, read from the verified quote
    alone, only when it is an explicit first-person preference independent of this project; a promotion still needs
    the usual corroboration by independent projects. Run in the background.
    """
    return _impl.learn_opening(Path(root), project, session_id, turn_id, task, judge)


def learn_from_exchange(root: str | Path, project: str, exchange: Exchange, *,
                        judge: Judge | None = None, prior_turn_id: str | None = None) -> LearnResult:
    """Extract and record a practice change from one user correction, or refuse.

    A revision or revocation of an existing practice is recorded only on independent
    agreement on exact target, intent and lasting scope. If ``before_action`` already
    judged this exact message (same session, same text) every such decision must have
    judged the current target version and report the same change; otherwise the change
    is refused as ``unconfirmed_change``. Only without any preflight decision does one
    extra semantic check run, and only for a proposed revision or revocation. One-off
    requests and new practices never alter existing practices; a new practice is refused
    as ``change_mismatch`` when preflight saw a change request in the same message.

    ``prior_turn_id`` (the turn this message follows) only records content-free repeat-check coverage for
    ``summary()["arms"]`` after a successful classification; it never changes what is learned.
    """
    return _impl.learn(Path(root), project, exchange, judge, prior_turn_id=prior_turn_id)


def before_action(root: str | Path, project: str, *, task: str, session_id: str, arm: Arm = "treatment",
                  judge: Judge | None = None, turn_id: str | None = None, trials: bool = True,
                  record_turn_id: str | None = None, defer_changes: bool = False, pretool: bool = False,
                  previous_task: str | None = None, remote_observation_eligible: bool | None = None,
                  remote_observation_reason: str | None = None, projection: Projection | None = None,
                  delivery_limits: tuple[int, int] | None = None) -> Preflight:
    """Judge applicability from the task alone, before the agent acts.

    The same single semantic call also detects explicit requests in the task to
    revise or revoke a current practice beyond this task. Guidance for such a
    practice is withheld at once. Pass ``turn_id`` only when the task is a first
    message with no previous exchange: the detected change is then validated and
    recorded through the ``learn_from_exchange`` path (one more model call, only
    when a change is detected), with the task as the user's correction and the
    same session/turn idempotency. The result is in ``Preflight.changes``. If
    validation finds no change request, the practice is delivered again only when
    it was judged applicable and is still the current, non-revoked, non-suppressed
    version; otherwise it stays withheld. If any delivered practice changed while
    the calls ran, the whole result is refused as stale.
    ``trials=False`` leaves trials out of this turn entirely (per-turn opt-out).
    ``remote_observation_eligible`` records the remote host's trust decision for reporting alone.
    It cannot authorize observation or prove delivery. Absent on local and older decisions.
    Optional remote_observation_reason records the server classification of an ineligible turn.
    ``record_turn_id`` only records this prompt's turn ID on the decision (no learning), so ``summary`` can
    link it to a repeated correction made by the same turn. Pass the same ID as ``Exchange.turn_id``.
    ``pretool=True`` (opt-in, no extra call) also lets the same call map a tool kind (``shell``, ``edit``,
    ``mcp``) to one project or personal practice whose applicability is unknown only because it depends on that
    kind. It is kept only on a treatment turn that delivers no guidance and has no change or conflict, and only
    for an undisputed practice without override layers; ``Preflight.pretool`` lists the mapped kinds and the
    decision records them apart from ``applicable`` and ``conditional``. See ``pretool_guidance``.
    ``previous_task`` (optional) is the caller's already consented and filtered immediately preceding user request
    of the same session, arm and exchange. The engine screens it like the task and drops it when oversized, secret,
    equal to the task or when ``turn_id`` is given. The judge may use it only as background facts for a clear
    continuation; it never supplies a change, withdrawal, exception, instruction, quote or anchor. It is not stored.
    ``delivery_limits`` (host-only) can lower the guidance budget for ordinary and change-queued
    responses respectively, after reserving host text. Optional notes share the selected budget.
    ``projection`` (host-only) overlays one ephemeral portable method at the lowest trial priority under the
    ordinary selection. The change path runs now, but no decision is appended: the result is ``prepared`` (or an
    ordinary terminal status) and must be finished with ``commit_projected``. Without it nothing changes.
    """
    return _impl.before_action(Path(root), project, task, session_id, arm, judge, turn_id, trials, record_turn_id,
                               defer_changes, pretool, previous_task, remote_observation_eligible,
                               remote_observation_reason, projection, delivery_limits)


def commit_projected(preflight: Preflight) -> Preflight:
    """Append a ``prepared`` decision once. Enter outside engine locks: the projection is kept only when its guard
    yields True, and the decision is then appended under the guard's locks without relocking. Otherwise only the
    local selection is committed. ``refused`` on local staleness or reuse."""
    return _impl.commit_projected(preflight)


def projection_id(project: str, projection: Projection) -> str:
    """Opaque ``mx-`` id of a projection, bound to owner, destination and receipt version."""
    return _impl.projection_id(project, projection)


def is_projected(practice_id: object) -> bool:
    """True for an ephemeral projection id in a decision, never for a local practice."""
    return _impl.is_projected(practice_id)


def pretool_guidance(root: str | Path, project: str, *, decision_id: str, session_id: str, turn_id: str,
                     kind: str) -> str:
    """Conditional reminder for a tool kind (``shell``, ``edit``, ``mcp``) the agent is about to use, or "".

    Read-only and local: no model call, no tool input. Returns text only for the decision's own treatment
    session and turn (``turn_id`` as recorded by ``before_action``), when that decision mapped this kind, nothing
    that governs practices changed since, and the practice is still the exact live version in its scope, not
    withdrawn, suppressed or overridden. The text is the existing conditional rendering; it is not counted as
    delivered guidance in ``summary``.
    """
    return _impl.pretool_guidance(Path(root), project, decision_id, session_id, turn_id, kind)


def apply_deferred_change(root: str | Path, project: str, *, decision_id: str, session_id: str, turn_id: str,
                          task: str, judge: Judge | None = None, seconds: float = 60.0) -> LearnResult:
    """Record an opening change that ``before_action(..., defer_changes=True)`` withheld, off the interactive path.

    With ``defer_changes=True`` (and ``turn_id``), ``before_action`` withholds the affected guidance at once and
    records the decision as deferred instead of running the change validation within the caller's deadline.
    This call, for example from a background worker, then runs the same validation (``learn_from_exchange``
    with that decision as the independent support), bound to the decision's session, turn, exact text and the
    practice versions it judged: a target changed or withdrawn meanwhile is refused as ``stale``. ``seconds``
    bounds the confirmation steps after the extraction. Without ``defer_changes`` nothing changes.
    """
    return _impl.apply_change(Path(root), project, decision_id, session_id, turn_id, task, judge, seconds)


def observe_action(root: str | Path, project: str, *, decision_id: str, action: str, outcome: str = "",
                   judge: Judge | None = None) -> tuple[Observation, ...]:
    """Check the first relevant action against each applicable practice's learned criterion.

    A version's optional ``first_criterion`` is listed to the observer in the same call and anchors only the
    separate ``first_step`` judgement; versions without it are judged exactly as before.
    A portable offer uses the screened criterion recorded at delivery. Confirmed harm withholds
    that family in this project only. No observation is credited to a source trial.
    """
    return _impl.observe(Path(root), project, decision_id, action, outcome, judge)


def assign_arm(project: str, session_id: str, *, control_share: float = 0.5) -> Arm:
    """Deterministic per-session arm assignment for a with/without comparison."""
    return cast(Arm, _impl.assign_arm(project, session_id, control_share))


def reconcile_trials(root: str | Path, project: str, *, evidence_root: str | Path | None = None,
                     judge: Judge | None = None, screen: bool = True) -> tuple[TrialChange, ...]:
    """Start or end outcome-derived trials from the latest on-disk verification per hypothesis.

    Call after ``universal_verification.verify_after_recording`` for the same project. No model
    call unless the user has explicitly withdrawn a practice and a trial would start or resume:
    then pairs not judged before get one bounded call (``judge``, else the project's model) after
    the engine lock is released, and the trial starts only when judged distinct from every such
    withdrawal. ``screen=False`` makes no call; such a trial waits for a later reconcile.
    ``evidence_root`` is the root passed to ``universal_outcomes``/``universal_verification``
    when it differs from the engine ``root``. Returns nothing unless the project is enabled with
    ``trials=True``.
    """
    changes = _impl.reconcile_trials(Path(root), project, Path(evidence_root) if evidence_root is not None else None,
                                     judge, screen)
    return tuple(TrialChange(item["hypothesis_id"], item["practice_id"], item["action"],  # type: ignore[arg-type]
                             item["reason"]) for item in changes)


def list_practices(root: str | Path, project: str) -> list[dict[str, object]]:
    """Current practice state replayed from the evidence log, for audit.

    Each entry has ``scope`` (``project`` or ``personal``); personal entries appear only for an
    enabled project bound to a user scope and carry no raw evidence.
    """
    return _impl.list_practices(Path(root), project)


def summary(root: str | Path, project: str) -> dict[str, object]:
    """Local read-only user metric, treatment arm only; counts, no projected rates.

    ``delivered_tasks``: decisions that delivered at least one practice, each counted once.
    ``independent_tasks``: delivered tasks minus ``excluded_correction_preflights``, the preflights of messages
    that were themselves repeated corrections, linked by exact session and turn ID only.
    ``unlinked_delivered``: delivered decisions without a recorded turn ID (cannot be checked for exclusion).
    ``first_actions``: per practice on independent tasks, ``followed``/``violated``/``not_applicable``/``unknown``
    from observation and ``missing`` when none was recorded (never counted as success).
    ``repeated_correction_tasks`` (independent tasks with at least one) and ``repeated_correction_events``:
    delivery misses only. ``selection_miss_tasks`` and ``selection_miss_events``: repeats of a practice that a
    treatment task judged at its current version and did not select (excluding repeat preflights);
    ``selection_miss_denominator`` is ``"unknown"`` because the tasks a practice should have been selected for
    are not known. ``repeat_misses``: ``delivery`` and ``selection`` event counts side by side.
    A repeat preflight is excluded from ``independent_tasks`` for either kind of miss.

    ``budget_withheld`` (``treatment`` and ``control``): ``tasks`` counts recorded decisions of that arm in which
    at least one practice judged applicable, or one conditional offer, was withheld solely because the assembled
    guidance would exceed the delivery budget; ``practices`` counts those withheld practice ids in total. Every
    decision of the arm counts, repeat preflights included. Withheld practices appear in no other counter: they
    are neither delivered, offered, observed, missed nor negative. Ids and counts only.

    ``conditional``: conditional offers, reported apart; every counter above stays exactly as without them.
    ``offered_tasks``: treatment decisions with at least one conditional offer, each counted once (a pair is one
    task). ``independent_tasks``: those minus ``excluded_correction_preflights`` (same exact session and turn
    link). ``unlinked_offered``: offering decisions without a turn ID. ``conditional_only_tasks`` and
    ``mixed_tasks`` split ``independent_tasks``; a mixed task is also in the top-level ``independent_tasks``, so
    never add the two. ``pair_tasks``: independent tasks offering two. ``offers``: conditional offers on
    independent tasks. ``first_actions``: per offer, the observer's verdict on its first relevant step, or
    ``missing`` without an observation; ``followed`` means the condition was found to hold and the practice was
    applied, ``not_applicable`` that the condition was not shown to hold. Neither is a success rate or evidence
    that the offer caused the action. ``regressions``: offers whose observation recorded harm (only when
    applied). ``selection``: independent treatment decisions where several candidates were eligible, by basis
    (``priority``, ``fit``, ``pair``, ``unresolved``); ``pair_incompatible`` and ``pair_over_budget`` count the
    considered pairs not offered for that reason. Older decisions without that record are not counted there.

    ``first_steps`` (top level for delivered practices, and inside ``conditional`` for offers): a separate count,
    per offer on the same independent tasks, of whether the first relevant action matched the practice's
    required first step (``matched``/``missed``/``not_applicable``/``unknown``, ``missing`` without an
    observation). It comes from the same observation call, needs an exact trace excerpt checked locally and
    never changes or derives from ``first_actions``, withdrawal or regressions. Observations without it
    (older records or judges) count as ``unknown``. Project log only; no excerpt is stored.

    ``first_step_unknown`` (beside each ``first_steps``): diagnostics only, splitting exactly the observed
    ``first_steps["unknown"]`` (not ``missing``) into fixed buckets. Local checks first: ``invalid``,
    ``inconsistent``, ``missing_evidence``, ``ambiguous_evidence``, ``incomplete``, ``unconfirmed`` (and
    ``missing`` for a row without a first-step answer). Only when the observer itself answered unknown, its
    optional category: ``task_scope`` (unclear whether the task is in the practice's scope),
    ``condition_unproven`` (in scope, a material condition not proven by the trace) or ``first_action_unclear``
    (unclear which step is first or whether it performs the action); ``unspecified`` without a valid one.
    ``unrecorded``: older rows without a reason. The category never changes a verdict, first step, regression,
    suppression or delivery, and never reaches the personal log.
    """
    return _impl.summary(Path(root), project)


def set_preselect(root: str | Path, project: str, *, mode: str, limit: int | None = None) -> dict[str, object]:
    """Opt-in bounded preselection before the applicability call; off unless set here.

    ``mode``: ``off`` (default, judge every active practice), ``shadow`` (judge every practice, record what a
    shortlist would have left out) or ``on`` (judge the shortlist in full plus a bounded index of the rest; the
    same call can ask for a bounded full judgement: the capped pool plus the shortlist). Opted-in modes rank the
    complete eligible pool, older practices beyond the per-scope cap included. ``limit``: practices judged in full,
    default 12. Sets at or below the
    limit are always judged in full. ``enable_project`` rewrites the config and so turns it off again.
    """
    return _impl.set_preselect(Path(root), project, mode, limit)


def preselect_report(root: str | Path, project: str) -> dict[str, object]:
    """Read-only full-versus-shortlist comparison per mode from recorded decisions (ids and counts only).

    ``rows_total``: complete eligible pool (opted-in modes rank it uncapped); ``rows_outside_cap``: beyond the
    per-scope cap that ``off`` judges; ``rows_pruned``: left out of the full listing; ``rows_unseen``: neither
    judged nor indexed; ``rows_uncompared``: shortlist rows the full judgement never saw, so no miss or hit is
    claimed for them. ``full_chars`` (the capped listing ``off`` sends) versus
    ``judged_chars``: size of the full listing and of what was judged in full (token proxy; the index of left-out
    practices adds to ``on``). ``need_full``: decisions where the shortlist call asked for, or named, a left-out
    practice and everything was judged again (``calls`` counts both calls). ``compared``: decisions where left-out
    practices were also judged in full; ``decisions_with_miss``/``missed_rows``: those the full judgement did not
    answer "no" for or disputed. ``unverified``: pruned and never judged. ``repeat_misses`` (``on``): repeated
    corrections of a practice left out at its current version.
    """
    return _impl.preselect_report(Path(root), project)


def engine_fingerprint() -> str:
    """SHA-256 over the engine code and prompts; record it to prove the engine was frozen."""
    return _impl.engine_fingerprint()


__all__ = [
    "Arm", "Exchange", "Guidance", "Judge", "LearnResult", "Observation", "Preflight", "TrialChange", "Verdict",
    "apply_deferred_change", "assign_arm", "before_action", "disable_project", "enable_project", "engine_fingerprint",
    "learn_from_exchange", "learn_from_opening", "list_practices", "observe_action", "preselect_report", "reconcile_trials",
    "set_preselect", "summary",
]
