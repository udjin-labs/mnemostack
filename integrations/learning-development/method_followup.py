"""Trusted local follow-up only. No change is authorized by a selection or a model reading alone."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import method_ledger as ledger
import universal_hook as hook
import universal_router as router
from mnemostack.learning import _universal as engine
from mnemostack.learning.universal import Exchange, LearnResult

_RULE = """The separate delivered_method is a suggestion from elsewhere, not a personal rule. Only if the
user's correction alone explicitly and unconditionally removes that whole method going forward, with no
replacement or other change, use this separate reply instead:
{"intent":"withdraw_method","scope":"project" | "owner","identity":"...","withdrawal":"...",
"duration":"...","extent":"..."}
Quote exact nonempty spans of the correction identifying the specific behavior, removing it, making removal
lasting and naming the scope (this project only or all projects respectively). A pointer, generic objection,
temporary exception, ambiguous or implied scope, partial change, conflict with another possible target,
unsafe change or doubt never qualifies. Do not infer scope or intent from previous messages or delivery.
"""
_CHECK = """Independently decide whether the user's entire message removes exactly the delivered method.
Consider all other possible targets. Reject any generic reference, implied identity, uncertain scope or change
conditional on another decision. Return {"intent":"none"} unless all of the following hold.
""" + _RULE + "\nINPUT (JSON):\n"
_QUOTES = ("identity", "withdrawal", "duration", "extent")


def _grounded(reply, text):
    return (set(reply) == {"intent", "scope", *_QUOTES} and reply["intent"] == "withdraw_method"
            and reply["scope"] in ("project", "owner")
            and all(isinstance(reply[k], str) and reply[k].strip() and reply[k] in text for k in _QUOTES)
            and reply["identity"].strip() != reply["withdrawal"].strip())


@dataclass(frozen=True, repr=False)
class Followup:
    cfg: hook._Config
    exchange: Exchange
    prior: str | None
    delivery: dict
    row: dict
    pin: str
    client_check: Callable[[], bool] | None = None

    def request(self, template, payload):
        method = {k: self.row[k] for k in ("statement", "applies_when", "first_criterion")}
        if self.prior is None:
            rule = _RULE.replace("delivered_method", "available_method")
            method["limitations"] = self.row["limitations"]
            return template.replace("INPUT (JSON):\n", rule + "\nINPUT (JSON):\n"), dict(payload, available_method=method)
        if self.delivery.get("offer_only"):
            rule = _RULE.replace("delivered_method", "offered_method")
            return template.replace("INPUT (JSON):\n", rule + "\nINPUT (JSON):\n"), dict(payload, offered_method=method)
        return template.replace("INPUT (JSON):\n", _RULE + "\nINPUT (JSON):\n"), dict(payload, delivered_method=method)

    def confirm(self, first, directory, config, correction, existing, judge, deadline):
        denied = LearnResult("refused", "method_unconfirmed")
        remaining = deadline - time.monotonic() - 1
        if not _grounded(first, correction) or remaining < engine._ADJUDICATE_MIN:
            return denied
        try:
            settings = dict(config, timeout=min(config["timeout"], remaining),
                            model=config.get("adjudicator_model") or config["model"])
            _, payload = self.request("", dict(message=correction, other_practices=existing))
            check = _CHECK if self.prior else _CHECK.replace("delivered", "available")
            if self.delivery.get("offer_only"):
                check = _CHECK.replace("delivered", "offered")
            second = engine._ask(directory, settings, judge, "confirm", check, payload)
            if not _grounded(second, correction) or second["scope"] != first["scope"]:
                return denied
            with _bound(self.cfg, self.exchange, self.prior, self.delivery, self.client_check) as (fresh, events, shared, grant):
                if self != fresh or time.monotonic() > deadline:
                    return denied
                ref, version = self.row["receipt"], self.row["receipt_version"]
                if first["scope"] == "owner" and not ledger._withdraw_locked(
                        shared, grant, config["user_scope"], ref, version):
                    return denied
                key = dict(session_id=self.exchange.session_id, turn_id=self.exchange.turn_id)
                event = dict(type="method_withdrawn", decision_id=self.delivery["decision"], method_receipt=ref,
                             **({"opening": True} if self.prior is None else {}),
                             method_version=version, scope=first["scope"], **key,
                             correction_digest=hashlib.sha256(correction.encode()).hexdigest())
                # Retain lengths only. No new copy of correction text or evidence spans.
                effort = dict(type="user_effort", source="followup" if self.prior else "opening",
                              message_chars=len(correction),
                              grounded_chars=len(first["withdrawal"]), spans=1, unmatched=0, **key)
                engine._append(directory, events, event, effort)
                return LearnResult("revoked", "method_withdrawn")
        except Exception:
            return denied


@contextmanager
def _bound(cfg, exchange, prior, delivery, client_check=None):
    state = cfg.engine_root.parent
    directory = engine._project_dir(cfg.engine_root, cfg.project)
    config = engine._config(cfg.engine_root, cfg.project)
    owner = config["user_scope"]
    with ledger._owner(state, owner, True) as (_, shared, grant):
        router._require(client_check is None or client_check() is True)
        registry, _ = router.S._registry(cfg.engine_root)
        tree = "tree" in registry["projects"][cfg.project]
        proof = router.client_source(state, cfg.root, str(cfg.root), tree=tree)
        router._require(proof["project"] == cfg.project and proof["engine_root"] == cfg.engine_root
                        and cfg.path == proof["bridge_state"].parent / "bridge.json"
                        and vars(hook._load(str(cfg.path), make_state=False)) == vars(cfg))
        with engine._locked_all(directory, shared):
            events = engine._events(directory)
            key = exchange.session_id, exchange.turn_id
            router._require(engine._config(cfg.engine_root, cfg.project) == config
                            and engine._recorded(events, key, exchange.correction.strip()) is None)
            decision, = [e for e in events if e["type"] == "decision" and e["decision_id"] == delivery["decision"]]
            message = exchange.task if prior else exchange.correction
            router._require(decision["session_id"] == key[0] and decision["turn_id"] == (prior or key[1])
                            and decision["task_sha256"] == hashlib.sha256(message.strip().encode()).hexdigest())
            if prior is None:
                row = decision["method_change"]
                router._require(decision["arm"] == "treatment" and not decision.get("projected")
                                and row["id"] == engine._projection_key(cfg.project, owner, row["receipt"],
                                                                       row["receipt_version"])
                                and sum(r == dict(id=row["id"], version=1) for r in decision["judged"]) == 1
                                and not any(r["id"] == row["id"] for k in ("applicable", "conditional")
                                            for r in decision.get(k, []))
                                and not engine._method_blocked(events, row["receipt"]))
            else:
                row = engine._observed_method(decision, cfg.project, config)
            item = ledger._read(shared)[2][row["receipt"]]
            router._require(item["generation"] == grant and ledger._reference(
                shared, row["receipt"], item).version == row["receipt_version"])
            stamp = hook._digest("method-replay", proof["router_pin"], row["receipt"], row["receipt_version"])
            digest = hashlib.sha256(exchange.correction.strip().encode()).hexdigest()
            if prior is None:
                method = ledger.PortableMethod(**item["method"])
                router._require(ledger.evidence.family_id(owner, method) == row["receipt"])
                # The independent reading must still be resolving the same alternatives at commit.
                snapshot = engine._signature(engine._state(cfg.engine_root, cfg.project, config, events)[0])
                row = dict(row, snapshot=snapshot, statement=method.action, applies_when=method.trigger,
                           limitations=method.limitations, first_criterion=method.first_criterion)
            expected = hook._digest(stamp, key[0], prior, key[1], exchange.correction) if prior else stamp
            router._require(delivery["proof"] == expected
                            and engine._exchange_clear(events, key, digest, engine._replay(events)[0]))
            yield Followup(cfg, exchange, prior, delivery, row, proof["router_pin"], client_check), events, shared, grant


def standalone(cfg, *, decision_id, session_id, turn_id, task, method_stamp, seconds, judge=None, client_check=None):
    """Native change job only. Never promote this reference to an offer or a delivered practice."""
    denied = LearnResult("refused", "method_unconfirmed")
    if (not cfg.interactive_cli_only or not cfg.human_attribution or cfg.verified_channel or cfg.session_only
            or not cfg.trial_enabled or not cfg.outcomes or not session_id or not turn_id or not task.strip()
            or len(task) > engine._CORRECTION_LIMIT or engine._secret(task) or not 0 < seconds <= 120):
        return denied
    deadline = time.monotonic() + seconds
    exchange = Exchange("", "", "", task, session_id, turn_id)
    delivery = dict(decision=decision_id, proof=method_stamp)
    directory = engine._project_dir(cfg.engine_root, cfg.project)
    try:
        with _bound(cfg, exchange, None, delivery, client_check) as (request, events, shared, _):
            config = engine._config(cfg.engine_root, cfg.project)
            practices, _, owner, personal = engine._state(cfg.engine_root, cfg.project, config, events)
            router._require(owner == shared)
            _, _, existing, payload = engine._learn_payload(practices, personal, False, "", "", "", task.strip())
        template, payload = request.request(engine._EXTRACT, payload)
        remaining = deadline - time.monotonic() - engine._ADJUDICATE_MIN
        if remaining <= 0:
            return denied
        settings = dict(config, timeout=min(config["timeout"], remaining))
        first = engine._ask_extraction(directory, settings, judge, "learn", template, payload)
        return request.confirm(first, directory, config, task.strip(), existing, judge, deadline)
    except Exception:
        return denied


def prepare(cfg, exchange, prior, delivery, *, client_check=None):
    if (not cfg.interactive_cli_only or not cfg.human_attribution or cfg.verified_channel or cfg.session_only
            or not cfg.trial_enabled or not cfg.outcomes or not prior or prior == exchange.turn_id
            or exchange.author != "user" or not isinstance(delivery, dict)):
        return None
    try:
        with _bound(cfg, exchange, prior, delivery, client_check) as (followup, *_):
            return followup
    except Exception:
        return None
