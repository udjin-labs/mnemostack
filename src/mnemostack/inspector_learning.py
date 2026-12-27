"""Learning tab of the Inspector admin console (opt-in).

The tab serves one fixed, private, local Learning engine root and one project,
both chosen by the operator in the server environment and never by a request:

    MNEMOSTACK_INSPECTOR_LEARNING_ROOT     absolute path of the engine root
    MNEMOSTACK_INSPECTOR_LEARNING_PROJECT  project name inside that root

Its routes exist only under ``mnemostack inspect --auth`` with both variables
set and a private root; otherwise they are not registered at all. The tab shows
the minimal safe fields of ``learning.universal.list_practices`` and
``summary``: source type, rule, scope, version, status and observation counts.
Evidence quotes, criteria, provenance, prompts, paths and the project name are
never returned. Project-level judge usage (calls, failures, tokens, elapsed
time; interactive apart from background) comes from
``inspector_learning_usage.project_usage``. Its only write is the revocation of the current version of one
practice through ``learning.universal.revoke_practice``, after the server
re-checks the latest version and scope. Mnemostack stays the authority for
identity, scope, versions and withdrawal; this module never edits the store.

Provenance: the typed confirmation with listed consequences and the separate
"never applied" usage wording adapt the design of ReflexioAI/claude-smart
(Apache-2.0), revision e7d5213d12cc0b9260ded4953a9aab82b6361a16, files
plugin/dashboard/components/common/delete-learning-danger-zone.tsx and
plugin/dashboard/components/common/learning-application-badge.tsx. Their React
code was not copied; see "Inspector Learning tab" in docs/learning.md.
"""

from __future__ import annotations

import logging
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

ROOT_ENV = "MNEMOSTACK_INSPECTOR_LEARNING_ROOT"
PROJECT_ENV = "MNEMOSTACK_INSPECTOR_LEARNING_PROJECT"
PRACTICE_ID_PATTERN = r"^[a-z]-[0-9a-f]{6,64}$"

_IMPACT = {
    "project": "Only this project stops receiving this practice. Other projects and the personal store "
               "are not changed.",
    "personal": "Shared practice: every project bound to the same personal scope stops receiving it, in "
                "every client and on every machine that reads this store. Local overrides inside single "
                "projects stay.",
    "trial": "Ends this outcome trial in this project. An ended trial is never restarted.",
}
# Mirrors the engine; revoke_practice re-checks. A suppressed version is still an active practice.
_REVOCABLE = {"project": ("active", "suppressed"), "personal": ("active", "suppressed"),
              "trial": ("active", "suppressed", "ended")}
_FIRST_ACTIONS = ("followed", "violated", "not_applicable", "unknown", "missing")
_FIRST_STEPS = ("matched", "missed", "not_applicable", "unknown", "missing")
# Buckets of summary()["first_step_unknown"]: the observer's categories, then the engine's local reasons.
_FIRST_STEP_UNKNOWN = ("task_scope", "condition_unproven", "first_action_unclear", "unspecified", "missing",
                       "invalid", "inconsistent", "missing_evidence", "ambiguous_evidence", "incomplete",
                       "unconfirmed", "unrecorded")


class LearningError(Exception):
    """A refusal with an HTTP status and a detail that holds no path or store content."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class LearningTarget:
    root: Path = field(repr=False)
    project: str = field(repr=False)


def target_from_env(*, auth_enabled: bool) -> LearningTarget | None:
    """The configured target, or None when the tab is off. Never raises."""
    raw_root = os.environ.get(ROOT_ENV, "").strip()
    project = os.environ.get(PROJECT_ENV, "").strip()
    if not raw_root and not project:
        return None
    if not auth_enabled:
        log.warning("Learning tab disabled: it needs `mnemostack inspect --auth`")
        return None
    if not raw_root or not project:
        log.warning("Learning tab disabled: set both %s and %s", ROOT_ENV, PROJECT_ENV)
        return None
    if len(project) > 512 or not project.isprintable():
        log.warning("Learning tab disabled: %s is not a valid project name", PROJECT_ENV)
        return None
    root = Path(raw_root)
    if not root.is_absolute():
        log.warning("Learning tab disabled: %s must be an absolute path", ROOT_ENV)
        return None
    try:
        info = root.lstat()
    except OSError:
        log.warning("Learning tab disabled: %s is not readable", ROOT_ENV)
        return None
    if not stat.S_ISDIR(info.st_mode):
        log.warning("Learning tab disabled: %s must be a directory, not a link or file", ROOT_ENV)
        return None
    if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        log.warning("Learning tab disabled: %s must be owned by this user with no group or other access",
                    ROOT_ENV)
        return None
    return LearningTarget(root, project)


def _universal() -> Any:
    from mnemostack.learning import universal

    return universal


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _source(entry: dict[str, Any], current: dict[str, Any]) -> str:
    if entry.get("scope") == "trial":
        return "outcome trial"
    if current.get("overrides"):
        return "local override"
    if entry.get("candidate"):
        return "inferred from corrections"
    return "user correction"


def practice_row(entry: dict[str, Any]) -> dict[str, Any]:
    """Safe fields of one ``list_practices`` entry; counts are for the current version."""
    versions = [item for item in entry.get("versions") or [] if isinstance(item, dict)]
    current = versions[-1] if versions else {}
    scope = str(entry.get("scope") or "project")
    status = str(entry.get("status") or "unknown")
    if status == "active" and current.get("suppressed"):
        status = "suppressed"
    return {
        "id": str(entry.get("id") or ""),
        "scope": scope,
        "source": _source(entry, current),
        "rule": str(current.get("statement") or ""),
        "version": _count(current.get("version")),
        "versions": len(versions),
        "status": status,
        "followed": _count(current.get("followed")),
        "violated": _count(current.get("violated")),
        "regressions": _count(current.get("regressions")),
        "revocable": status in _REVOCABLE.get(scope, ()),
        "impact": _IMPACT.get(scope, ""),
    }


def _counts(data: Any, keys: tuple[str, ...]) -> dict[str, int]:
    data = data if isinstance(data, dict) else {}
    return {key: _count(data.get(key)) for key in keys}


_ARMS = ("treatment", "control")
_ARM_COUNTS = ("relevant_tasks", "checked_tasks", "unobserved_tasks", "unobserved_followed", "unobserved_terminal",
               "repeated_correction_tasks")


def _rate(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 100:
        return float(value)
    return None


def _arm(data: Any) -> dict[str, Any] | None:
    """Counts of one comparison arm from ``summary()["arms"]``; None when the engine reported no such arm.

    The full rate is kept only when every relevant task was checked; the checked-only rate is the measured
    subset. A rate the counts cannot support is dropped, never recomputed or shown as zero.
    """
    if not isinstance(data, dict) or any(_count(data.get(key)) != data.get(key) for key in _ARM_COUNTS):
        return None
    out: dict[str, Any] = {key: data[key] for key in _ARM_COUNTS}
    complete = out["relevant_tasks"] > 0 and out["unobserved_tasks"] == 0 and \
        out["checked_tasks"] == out["relevant_tasks"]
    out["complete"] = complete
    out["rate_per_100"] = _rate(data.get("rate_per_100")) if complete else None
    out["rate_per_100_checked"] = _rate(data.get("rate_per_100_checked")) if out["checked_tasks"] else None
    return out


def _step_unknown(steps: Any, reasons: Any) -> dict[str, Any]:
    """Why observed first steps are ``unknown``, apart from tasks without any observation.

    ``reasons`` is None when the engine reported no breakdown (older builds). ``other`` is the part of
    ``unknown`` that the allowlisted buckets do not explain; other keys are never read.
    """
    counts = _counts(steps, ("unknown", "missing"))
    out: dict[str, Any] = {"unknown": counts["unknown"], "no_observation": counts["missing"], "reasons": None,
                           "other": 0}
    if isinstance(reasons, dict):
        out["reasons"] = _counts(reasons, _FIRST_STEP_UNKNOWN)
        out["other"] = max(0, counts["unknown"] - sum(out["reasons"].values()))
    return out


def _budget(data: Any) -> dict[str, Any] | None:
    """``summary()["budget_withheld"]`` per arm (tasks and practice counts only); None from older engines."""
    if not isinstance(data, dict):
        return None
    return {arm: _counts(data.get(arm), ("tasks", "practices")) for arm in _ARMS}


def _summary(data: dict[str, Any]) -> dict[str, Any]:
    raw = data.get("conditional")
    conditional: dict[str, Any] = raw if isinstance(raw, dict) else {}
    usage = data.get("usage")
    return {
        "delivered_tasks": _count(data.get("delivered_tasks")),
        "independent_tasks": _count(data.get("independent_tasks")),
        "first_actions": _counts(data.get("first_actions"), _FIRST_ACTIONS),
        "first_steps": _counts(data.get("first_steps"), _FIRST_STEPS),
        "repeated_correction_tasks": _count(data.get("repeated_correction_tasks")),
        "selection_miss_events": _count(data.get("selection_miss_events")),
        "selection_miss_tasks": _count(data.get("selection_miss_tasks")),
        "arms": {arm: _arm((data["arms"] if isinstance(data.get("arms"), dict) else {}).get(arm))
                 for arm in _ARMS},
        "conditional_offers": _count(conditional.get("offers")),
        "conditional_regressions": _count(conditional.get("regressions")),
        "budget_withheld": _budget(data.get("budget_withheld")),
        # Confirmed (delivered) practices and conditional offers are judged and reported separately.
        "first_step_unknown": {
            "confirmed": _step_unknown(data.get("first_steps"), data.get("first_step_unknown")),
            "conditional": _step_unknown(conditional.get("first_steps"), conditional.get("first_step_unknown")),
        },
        # The engine records no usage or cost per practice today; None tells the page to say so.
        "usage": {key: _count(value) for key, value in usage.items()} if isinstance(usage, dict) else None,
    }


def overview(target: LearningTarget) -> dict[str, Any]:
    universal = _universal()
    try:
        practices = universal.list_practices(target.root, target.project)
        summary = universal.summary(target.root, target.project)
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        log.warning("Learning tab: the learning store could not be read", exc_info=False)
        raise LearningError(503, "the learning store could not be read") from None
    return {
        "practices": [practice_row(entry) for entry in practices if isinstance(entry, dict)],
        "summary": _summary(summary if isinstance(summary, dict) else {}),
        "revoke_available": callable(getattr(universal, "revoke_practice", None)),
        "usage": _usage(target),
    }


def _usage(target: LearningTarget) -> dict[str, Any] | None:
    from mnemostack.inspector_learning_usage import project_usage

    try:
        return project_usage(target.root, target.project)
    except (OSError, ValueError, TypeError):
        log.warning("Learning tab: usage journals could not be read", exc_info=False)
        return None


def revoke(target: LearningTarget, *, practice_id: str, version: int, scope: str) -> dict[str, Any]:
    """Revoke the confirmed version; refuse when the practice changed since the owner confirmed."""
    universal = _universal()
    revoke_practice = getattr(universal, "revoke_practice", None)
    if not callable(revoke_practice):
        raise LearningError(501, "revocation is not available in this engine build")
    rows = overview(target)["practices"]
    row = next((item for item in rows if item["id"] == practice_id), None)
    if row is None:
        raise LearningError(404, "practice not found")
    if row["scope"] != scope or row["version"] != version:
        raise LearningError(409, f"stale: the practice is now version {row['version']} with scope "
                                 f"{row['scope']}. Nothing was changed. Check the current rule before revoking.")
    if not row["revocable"]:
        raise LearningError(409, f"the practice is {row['status']}. Nothing was changed.")
    try:
        done = revoke_practice(target.root, target.project, practice_id=practice_id, version=version,
                               scope=scope)
    except (OSError, ValueError, KeyError, TypeError):
        raise LearningError(503, "the revocation failed with an unknown result. "
                                 "Reload to see the current state.") from None
    if done is not True:
        raise LearningError(409, "the engine refused: the version is stale, the project is disabled or the "
                                 "change was not allowed. Nothing was changed.")
    after = next((item for item in overview(target)["practices"] if item["id"] == practice_id), row)
    return {"revoked": True, "practice": after}
