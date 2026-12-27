"""Prompt-time cost classification and budget routing, offline only."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from mnemostack import inspector_learning_usage as usage

HERE = Path(__file__).resolve().parents[1] / "integrations" / "learning-development"
ROW = dict(calls=1, failures=0, input_tokens=10, output_tokens=2, elapsed_ms=100)
PHASES = ("apply", "change_only", "learn", "correspond", "made_up")


def _module(name: str):
    sys.path.insert(0, str(HERE))
    spec = importlib.util.spec_from_file_location(f"_cost_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prompt_checks_bypass_background_budget(tmp_path, monkeypatch):
    from mnemostack.learning import _universal as engine
    from mnemostack.learning.openai import OpenAIResponsesEvaluator

    calls = []

    def evaluate(self, prompt, deadline, *, background=True, **kwargs):
        calls.append(background)
        return "{}"

    monkeypatch.setattr(OpenAIResponsesEvaluator, "_evaluate", evaluate)
    config = dict(model="fake", timeout=10, max_output_tokens=128)
    for phase in ("apply", "change_only", "method_select", "learn"):
        engine._ask(tmp_path, config, None, phase, "", {})
    monkeypatch.syspath_prepend(str(HERE))
    import universal_hook as hook

    engine.enable_project(tmp_path, "proj", **config)
    bridge = SimpleNamespace(engine_root=tmp_path, project="proj", hashes=frozenset())
    hook._posttool_check(bridge, task="task", kind="tool", status="ok", excerpt=[], candidates=[])
    assert calls == [False, False, False, True, False]
    journal = engine._project_dir(tmp_path, "proj") / "usage.jsonl"
    assert [json.loads(row)["phase"] for row in journal.read_text().splitlines()] == ["posttool"]


def test_inspector_buckets(tmp_path):
    journal = tmp_path / usage._digest("proj") / "usage.jsonl"
    journal.parent.mkdir(mode=0o700)
    journal.write_text("".join(json.dumps(dict(ROW, phase=phase)) + "\n" for phase in PHASES))
    journal.chmod(0o600)
    found = usage.project_usage(tmp_path, "proj")
    assert found["interactive"]["stages"] == 2 and found["interactive"]["elapsed_ms"] == 200  # apply + change_only
    assert found["background"]["stages"] == 2  # learn + correspond
    assert found["unclassified"]["stages"] == 1
    assert found["total"]["elapsed_ms"] == 500  # each stage counted once


def test_router_and_setup_classification():
    router = _module("setup_router")
    assert set(usage.INTERACTIVE_PHASES) == set(router._PROMPT_TIME)
    assert [router._cost_bucket(p) for p in PHASES] == ["selection", "selection", "background", "background",
                                                        "background"]
    setup = router.S
    phases, unnamed = setup._usage([dict(ROW, phase=phase) for phase in PHASES])
    assert {"change_only", "correspond"} <= set(phases) and unnamed == 1
    selection = setup._selection([dict(ROW, phase=phase) for phase in PHASES])
    assert selection["stages"] == 1 and selection["input_tokens"] == 10  # apply-only statistics stay exact
