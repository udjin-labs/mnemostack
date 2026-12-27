#!/usr/bin/env python3
"""Short owner summary of a ``setup_router.py report`` (read-only, standard library only).

Renders the aggregate JSON that the report prints, so a trusted pinned runtime's report can be read without changing
its hooks: ``"$RUNTIME/venv/bin/python" -IB "$RUNTIME/.../setup_router.py" report --state "$STATE" | python3 -I
router_summary.py``. Counts only; the report holds no names, paths, IDs or lesson text, and none are added. A key the
report does not carry is shown as "not reported", never as zero; missing or unknown verdicts are never success, and
no time saved is inferred.
"""
from __future__ import annotations

import json
import sys
from typing import Any

SCHEMA = "learning-router-report/1"


def _n(value: Any) -> str:
    return str(value) if type(value) is int and value >= 0 else "not reported"


def _ms(value: Any) -> str:
    return f"{value} ms" if type(value) in (int, float) else "n/a"


def _get(data: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _onoff(value: Any) -> str:
    return "on" if value is True else "off" if value is False else "not reported"


def _verdicts(counts: Any) -> str:
    if not isinstance(counts, dict):
        return "not reported"
    total = sum(v for v in counts.values() if type(v) is int)
    return (f"{total} selections: followed {_n(counts.get('followed'))}, violated {_n(counts.get('violated'))}, "
            f"unknown {_n(counts.get('unknown'))}, no observation (not success) {_n(counts.get('missing'))}, "
            f"not applicable {_n(counts.get('not_applicable'))}")


def _practices(block: Any, kinds: tuple[str, ...]) -> str:
    if not isinstance(block, dict):
        return "not reported"
    if block.get("status") != "recorded":
        return f"{block.get('status', 'not reported')} (no counts)"
    parts = []
    for state in ("active", "suppressed", "revoked"):
        values = [_get(block, kind, state) for kind in kinds]
        total = sum(v for v in values if type(v) is int)
        parts.append(f"{state} {total}" if all(type(v) is int for v in values) else f"{state} not reported")
    return ", ".join(parts)


def _repeat(arm: Any) -> str:
    if not isinstance(arm, dict):
        return "not reported"
    rate = arm.get("rate_per_100_checked")
    shown = f"{rate} per 100 checked" if isinstance(rate, (int, float)) and not isinstance(rate, bool) else "no rate"
    return (f"{_n(arm.get('repeated_correction_tasks'))} of {_n(arm.get('checked_tasks'))} checked tasks ({shown}); "
            f"relevant {_n(arm.get('relevant_tasks'))}, unobserved {_n(arm.get('unobserved_tasks'))} "
            f"(no later turn recorded {_n(arm.get('unobserved_terminal'))}, "
            f"later turn recorded without linked check {_n(arm.get('unobserved_followed'))})")


def _cost(block: Any) -> str:
    if not isinstance(block, dict):
        return "not reported"
    if not block.get("calls"):
        return "none recorded"
    return (f"{_n(block.get('calls'))} calls, {_n(block.get('input_tokens'))} input / "
            f"{_n(block.get('output_tokens'))} output tokens")


def _split(block: Any, labels: tuple[tuple[str, str], ...], key: str = "total") -> str:
    """A total with its nonzero parts. An absent stage is unknown, never zero."""
    if not isinstance(block, dict):
        return "unknown (no journal)"
    parts = ", ".join(f"{label} {_n(block.get(name))}" for name, label in labels if block.get(name) != 0)
    return (_n(block.get(key)) + (f" ({parts})" if parts else "")) if key else parts or "none"


_ORIGINS = (("recovery", "recovery"), ("success", "verified success"), ("repeated_failure", "repeated failure"))
_CHECKS = (("eligible_for_trial", "eligible for trial"), ("insufficient_evidence", "insufficient evidence"),
           ("contrary_evidence", "contrary evidence"), ("rejected", "rejected"), ("refused", "refused"),
           ("judge_unavailable", "judge unavailable"), ("not_recorded", "not recorded"), ("unknown", "unknown"))


def _scopes(block: Any) -> str:
    """Scope checks still without a later verdict, apart from the verdicts; nothing when there are none."""
    if not isinstance(block, dict):
        return ""
    labels = (("in", "in scope"), ("out", "out of scope"), ("unclear", "unclear"), ("unknown", "unknown"))
    shown = [_split(block, labels)] if block.get("total") else []
    if block.get("unrecorded"):
        shown.append(f"unknown for {_n(block.get('unrecorded'))} hypotheses (no readable record)")
    return f"; scope checks without a later verdict (not success): {', '.join(shown)}" if shown else ""


WORKFLOW_REASONS = ("judge_unparseable", "invalid_schema", "missing_ids", "ungrounded_ids", "exceptions_mismatch",
                    "proposal_refused", "unsafe", "not_useful", "not_verified", "omitted_support", "not_independent",
                    "exceptions_missing", "unknown")
RECOVERY_REASONS = ("not_verified", "prescribed", "condition_unclear", "objective_unclear", "unsafe",
                    "no_benefit", "task_specific", "conflicting", "unknown")

POSITIVE_REASONS = ("not_verified", "prescribed", "routine", "task_specific", "ambiguous", "other", "unspecified")
# Legacy ungrounded_choice did not distinguish missing, unknown or over-limit parts.
POSITIVE_REFUSALS = ("ungrounded_choice", "malformed_choice", "empty_choice", "unknown_choice", "choice_display_bound",
                     "ungrounded_evidence", "ungrounded_autonomy", "ungrounded_independence", "not_independent",
                     "not_autonomous", "not_verifies_result", "not_useful", "claims_necessity", "invalid_field",
                     "entity_bound", "missing_limitations", "copied_evidence", "executable_or_secret",
                     "malformed_results", "judge_unparseable")


PROCEDURE_REASONS = ("not_verified", "generic", "ambiguous", "unobservable", "too_broad", "unsupported",
                     "unsupported_disagreement", "unsupported_unclear_role", "prescribed", "task_specific",
                     "other", "unspecified")
PROCEDURE_REFUSALS = ("ungrounded_evidence", "ungrounded_autonomy", "not_autonomous", "not_verifies_result",
                      "not_useful", "claims_necessity", "invalid_field", "entity_bound", "missing_limitations",
                      "copied_evidence", "executable_or_secret", "unsupported_roles", "procedure_display_bound",
                      "malformed_results", "judge_unparseable", "judge_unavailable", "prompt_bound",
                      "stale_evidence", "unspecified")


EDIT_BEFORE = ("declared_unclear", "task_reference_rejected", "code_reference_rejected",
               "malformed_basis", "unresolved", "conflict")
EDIT_GAPS = ("required_missing", "required_invalid", "required_empty", "part_invalid", "lines_missing",
             "lines_invalid", "lines_empty", "number_invalid", "not_added", "context_invalid",
             "context_misplaced", "context_malformed", "context_wrong_role",
             "context_link_unproven", "context_unrequested", "unavailable")
EDIT_CONSTRAINTS = ("request", "existing_code", "check", "mixed", "unknown")
EDIT_REASONS = ("no_shared_choice", "one_task", "too_few", "restates_requirement", "restates_known",
                "prescribed", "no_situation", "uncertain", "unknown")
EDIT_HOLDOUT = ("not_relevant", "invariant_absent", "prescribed", "method_uncertain", "ungrounded",
                "check_outcome", "unknown")
EDIT_REFUSALS = ("ungrounded_autonomy", "not_autonomous", "ungrounded_evidence", "invalid_field",
                 "executable_or_secret", "copied_evidence", "entity_bound", "missing_limitations",
                 "duplicate_of_known", "duplicate_of_sibling", "contrary_evidence", "malformed_results",
                 "incomplete_results", "judge_unparseable", "prompt_bound", "unknown")


WITHIN_SUPPORT = (("single_task", "at most one matching task"),
                  ("too_few_tasks", "insufficient task support (includes older unsplit reasons)"),
                  ("no_supported_choice", "enough tasks but no eligible recurring choice"),
                  ("no_corroborating_task", "no corroborating task"),
                  ("no_distinguishing_choice", "no distinguishing choice"),
                  ("counter_evidence", "counterevidence"))


def _progress(block: Any) -> list[str]:
    """Shared engine lines. Trial states stay in the project practices line; only starts are counted here."""
    if not isinstance(block, dict):
        return ["Outcome progress: not reported."]
    recorded = block.get("projects_recorded")
    scope = (f"projects with data {_n(recorded)}, without {_n(block.get('projects_missing'))}, "
             f"unreadable {_n(block.get('projects_invalid'))}")
    if not recorded:
        return [f"Outcome progress: unknown, not zero ({scope})."]
    turns, events = block.get("turns"), block.get("engine_events")
    origins = (*_ORIGINS, ("unknown", "unknown origin"))
    workflow = block.get("workflow_rejections")
    recovery = block.get("corroborated_recovery_rejections")
    rejected = []
    if isinstance(workflow, dict) and isinstance(recovery, dict):
        rejected.append(f"Rejected proposals in {_n(workflow.get('projects'))} projects with judgement records "
                        f"(reasons may overlap) — workflow {_split(workflow, tuple((k, k) for k in WORKFLOW_REASONS))}, "
                        f"corroborated recovery {_split(recovery, tuple((k, k) for k in RECOVERY_REASONS))}.")
    positive, refused = block.get("positive_rejections"), block.get("positive_refusals")
    if _get(positive, "total") or _get(refused, "total"):
        labels = tuple((k, "choice reason unspecified (legacy)" if k == "ungrounded_choice" else k)
                       for k in POSITIVE_REFUSALS)
        rejected.append(f"Methods from successful commands — judge rejections "
                        f"{_split(positive, tuple((k, k) for k in POSITIVE_REASONS))}, "
                        f"local validation refusals {_split(refused, labels)}.")
    procedure, declined = block.get("procedure_rejections"), block.get("procedure_refusals")
    if _get(procedure, "total") or _get(declined, "total"):
        rejected.append(f"Checked command procedures — judge rejections "
                        f"{_split(procedure, tuple((k, k.replace('_', ' ')) for k in PROCEDURE_REASONS))}, "
                        f"other refusals or failures {_split(declined, tuple((k, k) for k in PROCEDURE_REFUSALS))}.")
    edits = block.get("edit_rejections")
    held, other = block.get("edit_holdout_refusals"), block.get("edit_other_refusals")
    if any(_get(stage, "total") for stage in (edits, held, other)):
        rejected.append(f"Methods from successful edits in {_n(_get(edits, 'projects'))} projects with records — "
                        f"proposal rejections "
                        f"{_split(edits, tuple((k, k) for k in EDIT_REASONS))}, "
                        f"held-out refusals {_split(held, tuple((k, k) for k in EDIT_HOLDOUT))}, "
                        f"other refusals or failures {_split(other, tuple((k, k) for k in EDIT_REFUSALS))}.")
    proofs = block.get("edit_incompatible_proofs")
    if _get(proofs, "total"):
        labels = (("different", "different checker"), ("missing_or_invalid", "missing or invalid fingerprint"))
        rejected.append(f"Stored edit proposals with incompatible proof for cross-project review "
                        f"{_split(proofs, labels)}.")
    gaps = block.get("edit_grounding_gaps")
    if _get(gaps, "total"):
        labels = tuple((k, k.replace("_", " ")) for k in EDIT_GAPS)
        rejected.append(f"  Recorded gaps among ungrounded held-out edits {_split(gaps, labels)}.")
    before = block.get("edit_before_gaps")
    if _get(before, "total"):
        labels = tuple((k, k.replace("_", " ")) for k in EDIT_BEFORE)
        rejected.append(f"  Pre-edit evidence alongside held-out not_relevant votes {_split(before, labels)}.")
    conditions = block.get("edit_condition_evidence")
    if _get(conditions, "total"):
        verdicts = (("full", "task established the full condition"), ("need_only", "task established the need only"))
        rejected.append(f"  Condition evidence among held-out not_relevant refusals {_split(conditions, verdicts)}. "
                        f"Cited parts only (coverage may be incomplete) — task {_n(conditions.get('task'))}, "
                        f"pre-edit code {_n(conditions.get('pre_edit_code'))}, unclear {_n(conditions.get('unclear'))}.")
    constraints = block.get("edit_constraint_sources")
    if _get(constraints, "total"):
        labels = tuple((k, k.replace("_", " ")) for k in EDIT_CONSTRAINTS)
        rejected.append(f"  Constraint sources for rejected edit proposals (judge-reported, unverified) "
                        f"{_split(constraints, labels)}.")
    within = block.get("within_support")
    if _get(within, "total"):
        rejected.append(f"Within-session drafts lacking support at last assessment {_split(within, WITHIN_SUPPORT)}.")
    return [f"Outcome progress ({scope}; outcome journals in {_n(_get(turns, 'projects') or 0)}): recorded turns "
            f"{_split(turns, (*_ORIGINS, ('other', 'other')))}; hypotheses {_split(block.get('hypotheses'), origins)}; "
            f"latest verification {_split(block.get('verification'), _CHECKS, '')}"
            f"{_scopes(block.get('scope_checks'))}; trials started "
            f"{_split(block.get('trials_started'), origins)}. A turn can count under several outcomes.",
            *rejected,
            f"Shared engine: decisions {_n(_get(events, 'decisions'))}, observations {_n(_get(events, 'observations'))}; "
            "local and socket clients together, origin not recorded. This is not remote prompt coverage."]


def _partials(block: Any) -> str:
    """Partial recoveries on a line of their own; without a readable journal the count is unknown, never zero."""
    recorded = _get(block, "projects_recorded")
    count = f"{_n(_get(block, 'recoveries'))} kept" if recorded else "unknown, not zero"
    return (f"Partial recoveries (separate; not full outcomes, first actions or trial evidence): {count}; projects "
            f"with a journal {_n(recorded)}, no journal {_n(_get(block, 'projects_missing'))}, unreadable (not "
            f"counted) {_n(_get(block, 'projects_invalid'))}.")


_PHASES = (("learn", "rule learning"), ("learn_repair", "rule learning retry"), ("learn_clarity", "rule clarity check"),
           ("replace", "rule replacement"), ("confirm", "change confirmation"), ("exchange_check", "exchange check"),
           ("correspond", "message-to-rule match"), ("opening", "first-message reading"),
           ("opening_check", "first-message check"), ("opening_repair", "first-message retry"),
           ("portable", "cross-project evidence reading of one-time messages (not a rule rejection)"),
           ("opening_portable", "cross-project evidence reading of first messages (not a rule rejection)"))
_STEERING = {"one_off": "one-time", "no_lesson": "no lesson"}


def _counts(block: Any, labels: dict | None = None) -> str:
    if not isinstance(block, dict):
        return "not reported"
    shown = [(labels or {}).get(k, k.replace("_", " ")) + f" {_n(v)}" for k, v in
             sorted(block.items(), key=lambda kv: (-kv[1] if type(kv[1]) is int else 0, kv[0])) if v]
    return ", ".join(shown) or "none"


def _stages(block: Any) -> str:
    """Engine checks by stage and outcome; checks, not messages, so they are never summed into a message count."""
    if not isinstance(block, dict):
        return "not reported"
    known = dict(_PHASES)
    order = [k for k, _ in _PHASES if k in block] + sorted(k for k in block if k not in known)
    return "; ".join(f"{known.get(k, k.replace('_', ' '))}: {_counts(block[k])}" for k in order
                     if isinstance(block[k], dict)) or "none"


def _effort_part(block: Any, label: str) -> str:
    if not isinstance(block, dict):
        return f"{label}: not reported"
    return (f"{label}: {_n(block.get('messages'))} messages measured, grounded instruction text "
            f"{_n(block.get('grounded_chars'))} of {_n(block.get('message_chars'))} message chars "
            f"({_n(block.get('unmatched'))} quotes not found verbatim, so not counted); unmeasured "
            f"{_n(block.get('unmeasured'))} (older records or busy store)")


def _repeat_sizes(block: Any) -> str:
    if not isinstance(block, dict):
        return ""
    lines = ["  Repeat message lengths (whole screened messages, separate from grounded text). "
             "Do not add overlaps to change totals."]
    for arm in ("treatment", "control"):
        parts = []
        for key, label in (("repeat_only", "repeat only"), ("with_change", "also a stored change")):
            sizes = _get(block, arm, key)
            parts.append(f"{label}: {_n(_get(sizes, 'messages'))} measured, "
                         f"{_n(_get(sizes, 'message_chars'))} chars, {_n(_get(sizes, 'unmeasured'))} unmeasured")
        lines.append(f"    {arm}: " + "; ".join(parts))
    return "\n" + "\n".join(lines)


def _effort(block: Any) -> str:
    """User text behind stored changes only: lower bounds, never minutes, savings or ordinary task text."""
    if not isinstance(block, dict):
        return "  User effort: not reported by this runtime; no minutes or savings are inferred."
    return ("  User effort, observed lower bounds (user text behind stored changes only; no minutes or savings): "
            f"{_effort_part(block.get('opening'), 'first messages')}; "
            f"{_effort_part(block.get('followup'), 'later follow-ups')}; explicit correction repeats "
            f"{_n(_get(block, 'repeats', 'treatment'))} messages (control {_n(_get(block, 'repeats', 'control'))}); "
            "manual edits, other explanations and time are not recorded."
            + _repeat_sizes(block.get("repeat_sizes")))


def _glance(report: dict, extra: dict) -> list[str]:
    """The owner's short answer: what was learned, refused, missed and observed. Counts only."""
    d = extra.get("learning_detail")
    if not isinstance(d, dict):
        return ["At a glance: learning detail not reported by this runtime."]
    learned, gone, msgs, late = d.get("learned", {}), d.get("withdrawn", {}), d.get("effort", {}), d.get("late", {})
    personal = report.get("personal_practices") if isinstance(report.get("personal_practices"), dict) else {}
    candidates = report.get("personal_learning") if isinstance(report.get("personal_learning"), dict) else {}
    active = (sum(_get(personal, k, "active") or 0 for k in ("declared", "inferred", "unknown"))
              if personal.get("status") == "recorded" else None)
    trials = _get(extra, "outcome_progress", "trials_started", "total")
    offers = {k: sum(_get(report, name, k) or 0 for name in ("first_actions", "conditional_first_actions"))
              for k in ("followed", "violated", "unknown", "missing", "not_applicable")}
    arms = report.get("repeat_coverage") if isinstance(report.get("repeat_coverage"), dict) else {}
    control = _get(arms, "control", "checked_tasks")
    remote = extra.get("remote_sessions")
    lines = [f"At a glance ({_n(d.get('projects'))} projects read, {_n(d.get('projects_invalid'))} unreadable; "
             "counts only, unknown is never zero or success):",
             f"  Practice verdicts at the first relevant action ({sum(offers.values())} turn-start selections, applicable and "
             f"conditional): followed {offers['followed']}, violated {offers['violated']}, unknown "
             f"{offers['unknown']}, unobserved {offers['missing']}, not applicable {offers['not_applicable']}.",
             f"  Learned: project practices {_n(learned.get('project'))} (from a user follow-up message "
             f"{_n(learned.get('from_correction'))}, from other evidence {_n(learned.get('from_other_evidence'))}); "
             f"personal practices active {_n(active)} (from project work {_n(learned.get('personal_from_project'))});"
             f" personal candidates waiting for support {_n(candidates.get('open_candidates'))}, blocked "
             f"{_n(candidates.get('blocked_candidates'))}, promoted {_n(candidates.get('promoted_candidates'))}; "
             f"trials started {_n(trials)}.",
             f"  Withdrawn: after a later user message {_n(gone.get('correction'))}, by you directly "
             f"{_n((gone.get('owner') or 0) + (gone.get('owner_personal') or 0))}, replaced after a trial "
             f"{_n(gone.get('replaced'))}, other {_n(gone.get('other'))}; delivery stopped: "
             f"{_counts(d.get('suppressed'))}.",
             f"  Engine checks by stage and outcome (checks, not messages): {_stages(d.get('refusals'))}.",
             *([f"  Portable checks without evidence (subset) — {_counts(d['portable_no_evidence'])}."]
               if d.get("portable_no_evidence") else []),
             *([f"  Standing preference checks (scope decisions only) — {_stages(d['standing_checks'])}. "
                "Promoted candidates above include both inference routes."]
               if d.get("standing_checks") else []),
             f"  Outcome drafts: {_counts(d.get('drafts'))}.",
             f"  Coverage: selections without observations {offers['missing']}; decisions with applicability unknown "
             f"{_n(_get(d, 'decisions', 'applicability_unknown'))} of {_n(_get(d, 'decisions', 'total'))}; "
             f"repeat events linked to a missed offer: {_counts(d.get('repeat_misses'))}.",
             f"  Harm: turn-start guidance regressions {_n(report.get('observed_regressions'))} (turn observations); "
             f"late guidance (after a tool call) offered in {_n(late.get('decisions'))} decisions, "
             f"{_n(late.get('versions'))} practice versions, confirmed harm {_n(late.get('harm'))} of "
             f"{_n(late.get('rows'))} judged rows; practice violations {offers['violated']}.",
             "  Repeats vs control: treatment repeated in "
             f"{_n(_get(arms, 'treatment', 'repeated_correction_tasks'))} of "
             f"{_n(_get(arms, 'treatment', 'checked_tasks'))} checked tasks; control "
             + (f"{_n(_get(arms, 'control', 'repeated_correction_tasks'))} of {_n(control)}" if control else
                f"none recorded (control decisions {_n(_get(d, 'decisions', 'control'))}), so no comparison")
             + f"; missed-selection repeats {_n(report.get('selection_miss_events'))}.",
             "  Messages, where classified (separate views that overlap; not additive and not proof of user "
             f"corrections or effort): follow-ups checked for repeats {_n(msgs.get('followups_checked'))}; "
             f"classified one-time (no lasting rule) {_n(msgs.get('one_off_corrections'))}; steering exchanges: "
             f"{_counts(d.get('steering'), _STEERING)}; first-turn reservations before classification "
             f"{_n(msgs.get('openings_seen'))}, committed first-message readings {_n(msgs.get('openings_learned'))}; "
             f"changes left unconfirmed {_n(msgs.get('changes_unconfirmed'))}.",
             _effort(d.get("user_effort"))]
    if isinstance(remote, list) and remote:
        parts = [f"{r.get('client', 'unknown')} {r.get('kind', 'unknown')} "
                 + (f"{r['sessions']}" if type(r.get("sessions")) is int else
                    "unreadable" if r.get("sessions") == "invalid" else "learning off") for r in remote
                 if isinstance(r, dict)]
        lines.append(f"  Remote session markers (technical activity only; include automation, not user sessions or "
                     f"use): {', '.join(parts)}. Local Antigravity and Claude Code hooks count under Local prompts.")
    else:
        lines.append("  Remote session markers: not checked (no --remote-server given); unknown, not zero.")
    return lines


# Fixed journal vocabulary only. Never render a provider string or an unrecognized key.
METHOD_REASONS = {
    "unknown", "unauthorized", "judge_unavailable", "no_grant", "sources_unavailable", "source_ineligible",
    "no_candidate", "already_claimed", "receipts_unavailable", "grant_changed", "evidence_changed",
    "admission_refused", "authority_unavailable", "internal_error", "budget_exhausted",
    "ineligible", "invalidated", "evidence_ineligible", "confirmation_refused", "review_dissent",
}
for _phase in ("draft_", "review_"):
    METHOD_REASONS.update(_phase + k for k in ("unknown", "prompt_limit", "safety_filter", "provider_failure",
                                             "format", "parse"))
    METHOD_REASONS.update(_phase + "abstain_" + k for k in ("unclassified", "insufficient_evidence",
                          "ambiguous_order", "unclear_check", "missing_prerequisite", "local_dependency",
                          "unsafe_disclosure", "unobservable", "unknown"))
METHOD_REASONS |= {"confirmation_" + code for code in METHOD_REASONS}

# Keep the standalone renderer independent of the learning package and use only known labels.
_EDIT_REASONS = {
    f"{prefix}{stage}_abstain_missing_prerequisite_{role}_{gap}":
        f"{project} {stage} lacked evidence of {label} ({where})"
    for prefix, project in (("", "first project"), ("confirmation_", "second project"))
    for stage in ("draft", "review")
    for role, where in (("source", "source edits"), ("held_out", "held-out edit"),
                        ("later", "later edits"), ("across_examples", "across examples"))
    for gap, label in (("user_need", "user need"), ("pre_edit_state", "prior state"),
                       ("environment", "environment support"), ("applicability_limit", "scope limits"),
                       ("pre_action_check", "how to check before acting"))
}
METHOD_REASONS.update(_EDIT_REASONS)


def _portable(block: dict) -> list[str]:
    lines = []
    if block.get("passes"):
        reasons = {k: v for k, v in block.get("reasons", {}).items() if k in METHOD_REASONS}
        lines.append(f"Portable methods across projects. Background passes {_n(block.get('passes'))}, "
                     f"negative reviews {_n(block.get('negative'))}, admissions {_n(block.get('admitted'))}, "
                     f"admission refusals {_n(block.get('refused'))}."
                     + (f" Reasons for no admission include {_counts(reasons, _EDIT_REASONS)}." if reasons else ""))
    inputs = block.get("edit_inputs")
    if _get(inputs, "attempts"):
        def counts(key: str) -> str:
            return "/".join(_n(_get(inputs, key, state)) for state in ("included", "omitted", "absent"))

        lines.append(f"Recorded paired edit inputs. {_n(inputs['attempts'])} attempts, {_n(inputs['rows'])} example "
                     f"appearances including repeats. Pre-edit positions included for {_n(inputs['marked'])}, "
                     f"omitted due to budget on {_n(inputs['omitted'])}, clause references on {_n(inputs['clauses'])}. "
                     f"Included/omitted/absent per attempt — coverage {counts('coverage')}, "
                     f"destination check {counts('destination')}.")
    if block.get("offers") or block.get("withdrawals"):
        offers, steps, gone = (block.get(k, {}) for k in ("offers", "steps", "withdrawals"))
        detail = ", ".join(f"{'no observation' if k == 'missing' else k.replace('_', ' ')} {_n(steps.get(k, 0))}"
                           for k in ("matched", "missed", "not_applicable", "unknown", "missing"))
        lines.append(f"Portable offers within treatment totals. Applicable {_n(offers.get('applicable', 0))}, "
                     f"conditional {_n(offers.get('conditional', 0))}. First steps per offer, {detail}. "
                     f"Regressions {_n(block.get('regressions', 0))}. User withdrawals in one project "
                     f"{_n(gone.get('project', 0))}, across projects {_n(gone.get('owner', 0))}.")
    costs = []
    for phase, label in (("method_review", "review"), ("method_select", "selection")):
        if phase in block:
            cost = _cost(block[phase])
            if block[phase].get("calls") == 1:
                cost = cost.replace("1 calls", "1 call", 1)
            costs.append(f"{label} {cost}")
        elif phase == "method_review" and block.get("calls"):
            costs.append(f"review {_n(block['calls'])} calls from diagnostics, token usage unavailable")
    if costs:
        lines.append("Portable method costs (journal entries included in totals) — " + ", ".join(costs) + ".")
    if block.get("invalid"):
        lines.append(f"Unavailable portable method records in {_n(block['invalid'])} projects.")
    return lines


def render(report: Any) -> str:
    """The summary text of one report object. Anything other than a full report is shown as unavailable."""
    if not isinstance(report, dict) or report.get("schema") != SCHEMA or "enrolled_projects" not in report:
        return ("Learning summary: report unavailable (refused or incomplete). Nothing is known about coverage, "
                "use or savings.")
    data = report.get("projects_with_data")
    prompts = report.get("prompts")
    extra = report.get("summary_extra") if isinstance(report.get("summary_extra"), dict) else {}
    lines = ["Learning summary (read-only aggregate; counts only, no text or IDs)",
             f"Coverage: {report.get('coverage', 'not reported')}. Enrolled projects {_n(report.get('enrolled_projects'))}"
             f"; with prompt records {_n(_get(data, 'prompts'))}, engine usage {_n(_get(data, 'usage'))}, judged events "
             f"{_n(_get(data, 'events'))}; no local prompt, usage or event records yet (cold start "
             f"or remote activity only, not a failure) "
             f"{_n(report.get('projects_without_activity'))}; invalid records or sources "
             f"{_n(report.get('invalid_records_or_sources'))}.",
             f"Settings: enrolled-only {_onoff(report.get('enrolled_only'))}, learn opening "
             f"{_onoff(report.get('learn_opening'))}, infer personal {_onoff(report.get('infer_personal'))}"
             + "".join(f", {label} {_onoff(extra[key])}" for key, label in
                       (("outcomes", "outcomes"), ("trials", "trials"), ("patch_excerpts", "global patch excerpts"))
                       if key in extra) + "."]
    lines[1:1] = _glance(report, extra) + ["Details:"]
    if "tree_enabled" in extra:
        lines.append(f"Git tree coverage: {_onoff(extra['tree_enabled'])}. Active trees: {_n(extra.get('tree_count'))}. "
                     f"Projects registered through a tree (included above): {_n(extra.get('tree_projects'))}. "
                     "Check the current directory with mnemostack-project --coverage.")
    if report.get("coverage") == "partial":
        lines.insert(lines.index("Details:") + 2,
                     "Partial coverage: the counts below are observed lower bounds, not totals.")
    unconfirmed = report.get("projects_with_unconfirmed_outcomes")
    if type(unconfirmed) is int and unconfirmed > 0:
        lines.append(f"Outcome activity unconfirmed in {unconfirmed} "
                     f"{'project' if unconfirmed == 1 else 'projects'} with local Codex prompts and no recorded "
                     "outcome jobs. Only qualifying turns queue jobs.")
    command_only = report.get("command_only_turns_without_outcome")
    if type(command_only) is int and command_only > 0:
        lines.append(f"Command-only turns with all commands marked completed and no outcome job queued — {command_only}. "
                     "Completion alone does not establish a file change or a passing check.")
    clients = report.get("local_clients")
    per = ", ".join(f"{name} {_n(_get(c, 'prompts', 'prompts'))} ({c.get('coverage', 'not reported')})"
                    for name, c in clients.items() if isinstance(c, dict)) if isinstance(clients, dict) else ""
    lines.append(f"Local prompts: {_n(_get(prompts, 'prompts'))}; guidance offered {_n(_get(prompts, 'offered'))}, "
                 f"withheld {_n(_get(prompts, 'withheld'))}, offer state unknown "
                 f"{_n(_get(prompts, 'offered_unknown'))}" + (f". By client: {per}." if per else "."))
    remote = extra.get("remote_replies")
    if isinstance(remote, dict) and remote:
        lines.append("Remote socket prompts (trusted replies prepared only, lower bounds, receipt and use unknown):")
        for name in ("claude-code", "antigravity"):
            counts = remote.get(name, {})
            detail = (f"prepared {_n(counts.get('prepared'))}, guidance offered {_n(counts.get('offered'))}, "
                      f"withheld {_n(counts.get('withheld'))}" if counts.get("recorded") else "unknown, not zero")
            lines.append(f"  {name}: {detail}. Projects recorded {_n(counts.get('recorded'))}, "
                         f"unreadable counters {_n(counts.get('invalid'))}.")
    else:
        lines.append("Remote socket prompts: not covered; absence here is a gap, not zero use.")
    lines.append(f"Personal practices: {_practices(report.get('personal_practices'), ('declared', 'inferred', 'unknown'))}"
                 f". Project practices: {_practices(extra.get('project_practices'), ('project',))}"
                 f"; project trials (revoked includes ended): {_practices(extra.get('project_practices'), ('trial',))}.")
    transfer = report.get("first_project_transfer")
    if isinstance(transfer, dict) and transfer.get("owner_status") != "recorded":
        lines.append("First recorded task: personal transfer unavailable (owner journal missing or invalid).")
    elif isinstance(transfer, dict):
        steps = ", ".join(f"{name} {_n(_get(transfer, 'first_steps', name))}"
                          for name in ("matched", "missed", "not_applicable", "unknown", "missing"))
        lines.append(f"First recorded task: personal guidance from another project selected in "
                     f"{_n(transfer.get('projects_offered'))} of {_n(transfer.get('projects_recorded'))} projects "
                     f"({_n(transfer.get('projects_unrecorded'))} unrecorded). Applicable "
                     f"{_n(transfer.get('applicable'))}, conditional {_n(transfer.get('conditional'))}, "
                     f"origin unknown {_n(transfer.get('unknown_origin'))}.")
        if transfer.get("projects_offered"):
            repeats = (f"Linked repeats in {_n(transfer.get('repeat_projects'))} of "
                       f"{_n(transfer.get('checked_projects'))} checked projects with applicable selections."
                       if transfer.get("checked_projects") else "No checked follow-ups for applicable selections.")
            lines.append(f"  First steps per transfer selection: {steps}. {repeats}")
        opening = transfer.get("opening_repeats")
        if isinstance(opening, dict):
            lines.append("  Restatements of personal guidance from another project in the first recorded request. "
                         f"Projects {_n(opening.get('projects'))}, verified spans {_n(opening.get('practices'))}, "
                         f"characters in spans {_n(opening.get('chars'))}. "
                         f"Selections with a reminder {_n(opening.get('selected'))}. "
                         "Unmeasured openings remain unknown.")
        elif transfer.get("treatment_decisions"):
            lines.append("  Opening restatements of cross-project guidance: unknown.")
        missed = transfer.get("unselected_repeats")
        if isinstance(missed, dict):
            lines.append(f"  Unselected personal guidance from another project repeated after the first "
                         f"recorded task. Projects {_n(missed.get('projects'))}, "
                         f"linked follow-ups {_n(missed.get('messages'))}, whole-message characters "
                         f"{_n(missed.get('message_chars'))}, size unknown for {_n(missed.get('unmeasured'))}. "
                         "May overlap overall repeat counts.")
    if "outcome_progress" in extra:
        lines.extend(_progress(extra["outcome_progress"]))
    workflow = extra.get("workflow_outcomes")
    if isinstance(workflow, dict) and workflow:
        lines.append("Workflow trial selections by turn. Matching related-file edits with recorded checks "
                     f"passed {_n(workflow.get('passed', 0))}, failed {_n(workflow.get('failed', 0))}, "
                     f"other single edits covering the same roles without establishing order or trigger "
                     f"passed {_n(workflow.get('group_passed', 0))}, failed {_n(workflow.get('group_failed', 0))}, "
                     f"judged outside scope {_n(workflow.get('not_applicable', 0))}, "
                     f"unconfirmed turns {_n(workflow.get('unknown', 0))}. Projects omitted {_n(workflow.get('invalid', 0))}. "
                     "Same-turn evidence alone cannot establish receipt, first action or cause.")
    if isinstance(extra.get("portable_methods"), dict):
        lines.extend(_portable(extra["portable_methods"]))
    effects = extra.get("method_outcomes")
    if extra.get("trials") is True and extra.get("patch_excerpts") is False:
        scoped = extra.get("codex_excerpts")
        if scoped == "current":
            lines.append("Scoped edit learning enabled for new local interactive Codex sessions in approved "
                         "repositories only. Screened excerpts are permitted; no edit observation is implied.")
        elif scoped == "unverified":
            lines.append("Scoped Codex excerpt receipt unverified. Check current with the installed router's "
                         "setup_router.py codex-excerpts --state STATE --mode status.")
        else:
            lines.append("Edit evidence for method trials unavailable here with router patch excerpts off.")
    elif isinstance(effects, dict) and effects:
        keys = (("passed", "recorded checks passed"), ("failed", "a recorded check failed"),
                ("irrelevant", "outside method scope"), ("absent", "method judged absent"),
                ("ungrounded", "insufficient line citations"), ("legacy", "unknown or different checker"),
                ("unchecked", "unmatched or unchecked"))
        tally = ", ".join(f"{label} {_n(effects.get(key, 0))}" for key, label in keys)
        lines.append("Applicable method trial selections with a missing or unclear first step. "
                     f"Same-turn edit evidence: {tally}. Projects omitted {_n(effects.get('invalid', 0))}. "
                     "Pass/fail counts require a cited edit. Receipt, first action and cause remain unknown.")
    capture = extra.get("codex_capture")
    if isinstance(capture, dict):
        keys = (("retained", "new evidence stored"), ("no_native", "no native file change"),
                ("unproven", "incomplete or unverified edit"), ("target", "target refused"),
                ("screen", "screening refused"), ("empty", "no excerpt within limits"),
                ("no_check", "no qualifying check after edit"), ("not_stored", "other or duplicate"))
        counts = ", ".join(f"{label} {_n(capture.get(key))}" for key, label in keys)
        lines.append(f"Scoped Codex capture history, {_n(capture.get('jobs'))} measured outcome jobs "
                     f"(counts may overlap). {counts}. Storage does not show a model request or learning.")
        if _get(capture, "post_mismatch"):
            lines.append(f"Final file differed from the recorded edit in {_n(capture['post_mismatch'])} of these jobs. "
                         "A passing command cannot confirm that edit. The worker withheld its excerpt from method learning.")
    contrast = extra.get("confirmation_contrast")
    if isinstance(contrast, dict):
        labels = (("failed_then_passed", "failed then passed"), ("still_failing", "still failing"),
                  ("regressed", "passed then failed"), ("unchanged_pass", "passed both times"),
                  ("contradicted", "conflicting rechecks"), ("alternative_failed", "alternative failed"))
        counts = ", ".join(f"{label} {_n(contrast.get(key))}" for key, label in labels)
        lines.append(f"Local Codex verification jobs with a repeated check after a different operation: {counts}. "
                     "These outcomes alone cannot establish cause or transfer.")
    if "partial_recoveries" in extra:
        lines.append(_partials(extra["partial_recoveries"]))
    if report.get("coverage") != "recorded":
        if report.get("coverage") != "partial":
            lines.append("No usable local learning data yet: first actions, corrections, regressions and costs are "
                         "unavailable, not zero.")
            lines.append("Not shown: time saved is not inferred; missing, unknown or unavailable data is not success "
                         "or savings.")
            return "\n".join(lines)
    lines.append("Engine selections count practices before client delivery. Receipt is unknown. "
                 "An unknown verdict has an observation. An unobserved selection has no verdict row.")
    for kind, key in (("applicable", "first_actions"), ("conditional", "conditional_first_actions")):
        lines.append(f"Practice verdicts for {kind} guidance — {_verdicts(report.get(key))}.")
        block = _get(extra, "first_step_uncertainty", kind)
        steps = _get(block, "steps")
        if isinstance(steps, dict) and any(steps.values()):
            lines.append(f"  Required first steps — matched {_n(steps.get('matched'))}, missed {_n(steps.get('missed'))}, "
                         f"unknown {_n(steps.get('unknown'))}, unobserved {_n(steps.get('missing'))}, "
                         f"not applicable {_n(steps.get('not_applicable'))}.")
            if block.get("matched_with_unknown_verdict"):
                lines.append(f"  Of the matched first steps, {_n(block['matched_with_unknown_verdict'])} "
                             "had an unknown practice verdict.")
        if isinstance(block, dict) and isinstance(block.get("reasons"), dict) and any(block["reasons"].values()):
            reasons = _counts(block["reasons"], {"missing": "step assessment absent"})
            lines.append(f"  Unknown first steps — {reasons}. Of these, {_n(block.get('reduced'))} "
                         "had a reduction marker.")
    choices = extra.get("conditional_choices")
    if isinstance(choices, dict) and choices:
        lines.append("  Conditional recovery trials with an unknown first step and unproven condition. "
                     f"Matching turns {_n(choices.get('matched', 0))}. The first recorded attempt at the "
                     "relevant operation used the suggested choice and exited successfully in each match. "
                     f"Projects omitted {_n(choices.get('invalid', 0))}. Applicability remains unknown. No credit added.")
    repeats = report.get("repeat_coverage")
    lines.append(f"Repeated corrections: treatment {_repeat(_get(repeats, 'treatment'))}; control "
                 f"{_repeat(_get(repeats, 'control'))}.")
    eligibility = extra.get("observation_eligibility")
    if isinstance(eligibility, dict):
        lines.append("Remote observation permission at selection (treatment only). Unknown includes local, "
                     "older and mixed records. Permission does not prove receipt or a later check.")
        for key, label in (("missing_verdicts", "Missing first-action verdicts"),
                           ("applicable_turns", "Applicable repeat turns"),
                           ("unchecked_turns", "Of those, unchecked")):
            lines.append(f"  {label}: eligible {_n(_get(eligibility, key, 'eligible'))}, "
                         f"guidance only {_n(_get(eligibility, key, 'guidance_only'))}, "
                         f"unknown {_n(_get(eligibility, key, 'unknown'))}.")
            reasons = _get(eligibility, "guidance_reasons", key)
            if isinstance(reasons, dict) and reasons:
                labels = {"server_control": "server control", "server_disabled": "server learning off",
                          "client_declined": "client learning flag off (cause unknown)",
                          "unknown": "unknown or mixed reason"}
                known = {k: reasons[k] for k in labels if k in reasons}
                if known:
                    lines.append("    Guidance only by reason — " + _counts(known, labels) + ".")
    lines.append(f"Regressions observed: {_n(report.get('observed_regressions'))}.")
    latency = report.get("hook_latency_ms")
    lines.append(f"Secondary cost (measured only): selection {_cost(_get(report, 'journal_costs', 'selection'))}; "
                 f"background {_cost(_get(report, 'journal_costs', 'background'))}; verification "
                 f"{_cost(report.get('background_verification_outside_journals'))}; hook latency p50 "
                 f"{_ms(_get(latency, 'p50'))}, p95 {_ms(_get(latency, 'p95'))} over {_n(_get(latency, 'rows'))} rows "
                 f"({_n(_get(latency, 'unknown'))} unmeasured).")
    lines.append("Not shown: time saved is not inferred; missing, unknown or unavailable data is not success or savings.")
    return "\n".join(lines)


def main() -> int:
    try:
        report = json.loads(sys.stdin.read(4 * 1024 * 1024))
    except ValueError:
        report = None
    print(render(report))
    return 0 if isinstance(report, dict) and report.get("schema") == SCHEMA and "enrolled_projects" in report else 2


if __name__ == "__main__":
    sys.exit(main())
