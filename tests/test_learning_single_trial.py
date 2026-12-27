"""Offline contract for compact single-trial selection. No model calls."""

from unittest import TestCase

from mnemostack.learning import _universal as engine


class SingleTrial(TestCase):
    def test_eligibility(self):
        version = dict(applies_when="a", statement="b")
        practices = {"t": dict(scope="trial", provenance={"hypothesis_scope": "c"})}
        _, _, _, rows = engine._listing(practices, [("t", version)])
        self.assertEqual(rows[0]["trial_scope"], "c")

        def eligible(items, judge=None, shortlisted=False, pretool=False):
            return engine._single_apply(judge, items, version, shortlisted=shortlisted, pretool=pretool)

        self.assertTrue(eligible(rows))
        self.assertTrue(eligible([dict(id="t", scope="trial", **version)]))
        self.assertFalse(eligible(rows * 2))
        self.assertFalse(eligible(rows, judge=str))
        self.assertFalse(eligible(rows, shortlisted=True))
        self.assertFalse(eligible(rows, pretool=True))
        self.assertFalse(eligible([{**rows[0], "extra": True}]))
        template = engine._single_template("trial")
        self.assertLess(len(template), len(engine._APPLY_TRIALS))
        for section in (engine._PRIORITY, engine._APPLY_RELEVANCE, engine._APPLY_CHECK_TRIAL,
                        engine._APPLY_TRIAL, engine._APPLY_CHECK_NEVER, engine._APPLY_CHANGES):
            self.assertIn(section, template)
        self.assertIn(engine._TASK_CONTEXT, engine._with_previous(template, "d"))

    def test_trial_reply(self):
        raw = dict(applies="yes", superseded=False, change="none", retained="", trial_evidence="abcd",
                   unknown_reason="")
        schema = engine._single_format("trial")["schema"]
        self.assertEqual(set(schema["required"]), set(raw))
        self.assertNotIn("trial_evidence", engine._single_format("project")["schema"]["properties"])
        answer = engine._single_reply(raw, "t", "trial")
        self.assertEqual(engine._anchors(answer["trial_evidence"], "xyz\nabcd", {"t"}), {"t": 2})
        self.assertFalse(engine._anchors(answer["trial_evidence"], "xyz", {"t"}))
        legacy = {k: v for k, v in raw.items() if k != "unknown_reason"}  # replies predating the field
        older = engine._single_reply(legacy, "t", "trial")
        self.assertEqual(older["decisions"], answer["decisions"])
        self.assertEqual(older["trial_evidence"], answer["trial_evidence"])
        for choice in ("unknown", "check", "no"):
            answer = engine._single_reply(dict(raw, applies=choice, trial_evidence=""), "t", "trial")
            self.assertEqual(answer["decisions"], [{"id": "t", "applies": choice}])
        for change in ("revise", "revoke"):
            answer = engine._single_reply(dict(raw, change=change, superseded=True), "t", "trial")
            self.assertEqual(answer["changes"], [{"id": "t", "intent": change}])
            self.assertEqual(answer["superseded"], ["t"])
        for bad in (dict(raw, change="override"), dict(raw, superseded=1), dict(raw, trial_evidence=[]),
                    dict(raw, id="foreign"), {k: v for k, v in raw.items() if k != "trial_evidence"}):
            with self.assertRaises(engine._Refusal):
                engine._single_reply(bad, "t", "trial")
