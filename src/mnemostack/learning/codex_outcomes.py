"""Classify command tokens for inspection detection in the remote client adapter."""

from __future__ import annotations

import re

_PYTHON = re.compile(r"python(?:3(?:\.\d{1,2})?)?(?:\.exe)?", re.IGNORECASE)
_PY_FLAGS = {"-B", "-E", "-I", "-s", "-u"}
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_NOT_RUNS = {"--version", "-V", "--help", "-h", "--collect-only", "--co", "--fixtures", "--fixtures-per-test",
             "--markers", "--setup-plan"}
_SHELL_META = set(";&|<>`$(){}[]*?~#!\\\n\r")
_MODULES = {"pytest": "test", "unittest": "test", "compileall": "build", "py_compile": "build",
            "build": "build", "mypy": "check", "ruff": "check"}
_READ_ONLY = {"cat", "head", "tail", "ls", "wc", "grep", "rg", "nl", "pwd"}


def _classify(tokens: list[str] | None) -> tuple[str, str]:
    """Return the step kind and, for an attempt, its operation class."""
    kind, module, _ = _check_module(tokens)
    return kind, _MODULES.get(module, "")


def _check_module(tokens: list[str] | None) -> tuple[str, str, list[str]]:
    """Return the step kind and, for an attempt, the module name from ``_MODULES`` and its argument suffix."""
    if not tokens:
        return "other", "", []
    if re.split(r"[\\/]", tokens[0])[-1] == "env" and tokens[1:2] == ["-i"]:
        tokens = tokens[2:]
        while tokens and _ENV_NAME.match(tokens[0]):
            tokens = tokens[1:]
        if not tokens or tokens[0] == "env":
            return "other", "", []
    head, rest = re.split(r"[\\/]", tokens[0])[-1], tokens[1:]
    if _PYTHON.fullmatch(head):
        while rest and rest[0] in _PY_FLAGS:
            rest = rest[1:]
        if len(rest) < 2 or rest[0] != "-m" or rest[1] not in _MODULES:
            return "other", "", []
        module, rest = rest[1], rest[2:]
    elif head in {"pytest", "mypy", "ruff"}:
        module = head
    else:
        module = ""
    if module:
        if module == "ruff" and (rest[:1] != ["check"] or any(x.startswith(("--fix", "--unsafe")) for x in rest)):
            return "other", "", []
        if _NOT_RUNS.intersection(rest):
            return "inspect", "", []
        return "attempt", module, rest
    if head != tokens[0]:
        return "other", "", []
    if head in _READ_ONLY or (head == "sed" and "-n" in rest and not any(x.startswith(("-i", "--in-place"))
                                                                          for x in rest)):
        return "inspect", "", []
    if head == "find" and not any(x.startswith(("-exec", "-ok", "-delete", "-fprint", "-fls")) for x in rest):
        return "inspect", "", []
    if head == "git" and rest[:1] in (["status"], ["diff"], ["log"], ["show"]) and "--output" not in rest:
        return "inspect", "", []
    return "other", "", []
