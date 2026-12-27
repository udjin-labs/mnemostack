"""Interactive launch gate for client_hook.py: synthetic /proc tree, no client, no network."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / "integrations" / "learning-development"
TTY = 34816  # tty_nr of /dev/pts/0


def _module(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def gate(tmp_path, monkeypatch):
    module = _module("interactive_launch")
    monkeypatch.setattr(module, "PROC", tmp_path)
    terminals: set[int] = set()
    monkeypatch.setattr(module, "_terminal", lambda path: int(path.parent.parent.name) in terminals)
    monkeypatch.setattr(module, "_controlling_stdin", lambda pid, tty: tty != 0 and pid in terminals)

    def proc(pid, ppid, exe, *, tty=TTY, tpgid=None, start=100, cmdline=b"", terminal=True):
        d = tmp_path / str(pid)
        (d / "fd").mkdir(parents=True)
        rest = ["S", ppid, pid, pid, tty, pid if tpgid is None else tpgid, *[0] * 13, start]
        (d / "stat").write_text(f"{pid} (x y) " + " ".join(map(str, rest)))
        os.symlink(exe, d / "exe")
        (d / "cmdline").write_bytes(cmdline)
        if terminal:
            terminals.add(pid)

    module.proc = proc
    return module


def _run(gate, monkeypatch, parent, marker="10:100", script="/rt/client_hook.py"):
    monkeypatch.setattr(gate.os, "getppid", lambda: parent)
    return gate.launched(script, {gate.ENV: marker} if marker is not None else {})


def test_stamped_client_through_shell(gate, monkeypatch):
    gate.proc(10, 1, "/usr/bin/claude")
    gate.proc(20, 10, "/usr/bin/dash", terminal=False)
    assert _run(gate, monkeypatch, 20) is True


def test_runner_stage_is_skipped(gate, monkeypatch):
    gate.proc(10, 1, "/usr/bin/agy")
    gate.proc(20, 10, "/usr/bin/bash", terminal=False)
    gate.proc(30, 20, sys.executable, cmdline=b"python\0-IB\0/rt/client_hook.py\0--runner\0/r\0", terminal=False)
    assert _run(gate, monkeypatch, 30) is True


@pytest.mark.parametrize("marker", [None, "", "10", "x:100", "10:100:1"])
def test_missing_or_malformed_marker(gate, monkeypatch, marker):
    gate.proc(10, 1, "/usr/bin/claude")
    assert _run(gate, monkeypatch, 10, marker=marker) is False


def test_nested_client_inherits_marker(gate, monkeypatch):
    gate.proc(10, 1, "/usr/bin/claude")
    gate.proc(20, 10, "/usr/bin/bash", terminal=False)
    gate.proc(40, 20, "/usr/bin/node", terminal=False)  # claude -p started by a tool of the interactive session
    gate.proc(50, 40, "/usr/bin/dash", terminal=False)
    assert _run(gate, monkeypatch, 50) is False


def test_other_python_is_not_the_hook_stage(gate, monkeypatch):
    gate.proc(10, 1, "/usr/bin/claude")
    gate.proc(30, 10, sys.executable, cmdline=b"python\0/some/script.py\0", terminal=False)
    assert _run(gate, monkeypatch, 30) is False


@pytest.mark.parametrize("kwargs", [dict(start=101), dict(tty=0), dict(tpgid=99), dict(terminal=False)])
def test_stamped_process_must_still_be_interactive(gate, monkeypatch, kwargs):
    gate.proc(10, 1, "/usr/bin/claude", **kwargs)  # pid reuse, no terminal, background, piped stdin
    assert _run(gate, monkeypatch, 10) is False


def test_unreadable_proc_and_hop_limit(gate, monkeypatch):
    assert _run(gate, monkeypatch, 77) is False
    gate.proc(10, 1, "/usr/bin/claude")
    for pid in range(11, 18):
        gate.proc(pid, pid - 1, "/bin/sh", terminal=False)
    assert _run(gate, monkeypatch, 17) is False


@pytest.mark.parametrize("argv", [["claude", "-p", "x"], ["claude", "--print"], ["agy", "--output-format=json"],
                                  ["claude", "--input-format", "stream-json"], [], ["agy", "--prompt", "x"],
                                  ["agy", "--prompt=x"], ["agy", "--print-timeout", "9"], ["agy", "-i", "x"],
                                  ["agy", "--prompt-interactive=x"], ["agy", "-ix"], ["agy", "-ci"]])
def test_launcher_refuses_batch_arguments(monkeypatch, argv):
    launch = _module("interactive_launch")
    monkeypatch.setattr(launch.os, "isatty", lambda fd: True)
    monkeypatch.setattr(launch.os, "tcgetpgrp", lambda fd: 5)
    monkeypatch.setattr(launch.os, "getpgrp", lambda: 5)
    assert launch.refusal(argv, {}) is not None


def test_launcher_checks(monkeypatch):
    launch = _module("interactive_launch")
    monkeypatch.setattr(launch.os, "tcgetpgrp", lambda fd: 5)
    monkeypatch.setattr(launch.os, "getpgrp", lambda: 5)
    monkeypatch.setattr(launch.os, "isatty", lambda fd: True)
    assert launch.refusal(["claude", "--resume"], {}) is None
    for argv in (["agy"], ["agy", "--no-server"], ["agy", "-r"], ["claude", "-c"], ["claude", "--continue"]):
        assert launch.refusal(argv, {}) is None  # normal starts and resumes stay allowed
    assert launch.refusal(["claude"], {launch.ENV: "1:2"}) is not None  # nested launch
    monkeypatch.setattr(launch.os, "tcgetpgrp", lambda fd: 6)
    assert launch.refusal(["claude"], {}) is not None  # background
    monkeypatch.setattr(launch.os, "isatty", lambda fd: fd != 0)
    assert launch.refusal(["claude"], {}) is not None  # piped stdin


def test_launcher_refusal_never_execs(monkeypatch, capsys):
    launch = _module("interactive_launch")
    monkeypatch.setattr(launch.os, "isatty", lambda fd: False)
    monkeypatch.setattr(launch.os, "execvp", lambda *a: pytest.fail("exec on refusal"))
    assert launch.main(["claude"]) == 2
    assert "refused" in capsys.readouterr().err


def _client(hook, *, launch_only):
    bridge = SimpleNamespace(hashes=frozenset(), control_repeats=False, outcomes=False)
    return SimpleNamespace(name="claude-code", human=True, trials=False, remote=None, checks=False, previous=False,
                           bridge=bridge, launch_only=launch_only, remote_workspace_pin="")


@pytest.mark.parametrize("launch_only,verified,mode", [(False, None, "learn"), (True, True, "learn"),
                                                        (True, False, "read-only")])
def test_begin_gates_learning(monkeypatch, launch_only, verified, mode):
    hook = _module("client_hook")
    U, spawned = hook.U, []
    monkeypatch.setattr(U, "_turn_arm", lambda cfg, session, state: "treatment")
    monkeypatch.setattr(U, "_learning_pending", lambda cfg: False)
    monkeypatch.setattr(U, "_marked", lambda cfg, flag: contextlib.nullcontext())
    monkeypatch.setattr(hook, "_engine", lambda client, op, **kw: None)
    monkeypatch.setattr(hook, "_spawn", lambda client, job: spawned.append(job["op"]))
    if verified is None:
        monkeypatch.setattr(hook, "_interactive_launch", lambda: pytest.fail("checked without the opt-in"))
    else:
        monkeypatch.setattr(hook, "_interactive_launch", lambda: verified)
    import time
    state = {"seen": True, "previous": {"turn_id": "t1", "task": "Earlier task qa.", "action": "a", "outcome": "o",
                                        "arm": "treatment", "at": time.time()}}
    hook._begin(_client(hook, launch_only=launch_only), "cc:s1", "t2", "A new correction qb.", state, attributed=True)
    assert state["pending"]["mode"] == mode
    assert spawned == (["learn"] if mode == "learn" else [])


def test_config_needs_human_attribution(tmp_path):
    hook = _module("client_hook")
    (tmp_path / "project").mkdir()
    base = dict(schema=hook.SCHEMA, enabled=True, client="claude-code", project_root=str(tmp_path / "project"),
                project="ia", state_directory=str(tmp_path / "state"), engine_root=str(tmp_path / "engine"))
    for extra, ok in ((dict(interactive_launch_only=True), False),
                      (dict(interactive_launch_only=True, human_attribution=True), True),
                      (dict(interactive_launch_only="yes", human_attribution=True), False)):
        path = tmp_path / "c.json"
        path.write_text(__import__("json").dumps({**base, **extra}))
        path.chmod(0o600)
        client = hook._load(str(path), make_state=False)
        assert (client is not None and client.launch_only) is ok


# ---------------------------------------------------------------- interactive_executable (no launcher)

CLIENT = "/opt/qz/claude-bin"


def _direct(gate, monkeypatch, parent, *, uid=None, expected=CLIENT):
    for pid in (10, 11):
        if (gate.PROC / str(pid)).is_dir():
            owner = os.getuid() if uid is None or pid != 10 else uid
            (gate.PROC / str(pid) / "status").write_text(f"Name:\tx\nUid:\t{owner}\t{owner}\t{owner}\t{owner}\n")
    monkeypatch.setattr(gate.os, "getppid", lambda: parent)
    return gate.direct("/rt/client_hook.py", expected)


@pytest.mark.parametrize("args", [b"--resume\0", b"--no-server\0", b"", b"-r\0"])
def test_direct_normal_command_through_shell(gate, monkeypatch, args):
    gate.proc(10, 1, CLIENT, cmdline=b"claude\0" + args)
    gate.proc(11, 10, "/usr/bin/dash", terminal=False)
    assert _direct(gate, monkeypatch, 11) is True


@pytest.mark.parametrize("args", [b"-p\0x\0", b"-cp\0", b"--print=text\0", b"--output-format\0json\0",
                                  b"--input-format=stream-json\0", b"--\0-p\0", b"--prompt\0x\0", b"--prompt=x\0",
                                  b"--print-timeout=9\0", b"--prompt-interactive\0x\0", b"-i\0x\0", b"-ix\0",
                                  b"-ri\0"])
def test_direct_refuses_batch_switches(gate, monkeypatch, args):
    gate.proc(10, 1, CLIENT, cmdline=b"claude\0" + args)
    assert _direct(gate, monkeypatch, 10) is False


@pytest.mark.parametrize("kwargs", [dict(tty=0), dict(tpgid=99), dict(terminal=False)])
def test_direct_needs_foreground_terminal(gate, monkeypatch, kwargs):
    gate.proc(10, 1, CLIENT, cmdline=b"claude\0", **kwargs)
    assert _direct(gate, monkeypatch, 10) is False


def test_direct_exact_binary_user_and_chain(gate, monkeypatch):
    gate.proc(10, 1, "/usr/bin/node", cmdline=b"node\0")  # another program (or a script's interpreter)
    assert _direct(gate, monkeypatch, 10) is False
    assert _direct(gate, monkeypatch, 10, expected="/usr/bin/node", uid=os.getuid() + 1) is False  # other user
    assert _direct(gate, monkeypatch, 10, expected="/usr/bin/dash") is False  # a shell is never the client
    assert _direct(gate, monkeypatch, 10, expected="node") is False  # relative
    gate.proc(20, 10, CLIENT, cmdline=b"claude\0")  # nested client under another process: first ancestor wins
    gate.proc(21, 20, "/usr/bin/node", cmdline=b"node\0", terminal=False)
    assert _direct(gate, monkeypatch, 21) is False
    assert _direct(gate, monkeypatch, 77) is False  # unreadable /proc


def test_direct_and_launch_are_exclusive_and_need_attribution(tmp_path):
    hook = _module("client_hook")
    (tmp_path / "project").mkdir()
    base = dict(schema=hook.SCHEMA, enabled=True, client="antigravity", project_root=str(tmp_path / "project"),
                project="ia", state_directory=str(tmp_path / "state"), engine_root=str(tmp_path / "engine"))
    for extra, ok in ((dict(interactive_executable=CLIENT), False),
                      (dict(interactive_executable=CLIENT, human_attribution=True), True),
                      (dict(interactive_executable="bin/agy", human_attribution=True), False),
                      (dict(interactive_executable="/opt/../agy", human_attribution=True), False),
                      (dict(interactive_executable=CLIENT, interactive_launch_only=True, human_attribution=True),
                       False)):
        path = tmp_path / "c.json"
        path.write_text(__import__("json").dumps({**base, **extra}))
        path.chmod(0o600)
        client = hook._load(str(path), make_state=False)
        assert (client is not None and client.executable == CLIENT) is ok


@pytest.mark.parametrize("verified,mode", [(True, "learn"), (False, "read-only")])
def test_begin_gates_learning_by_executable(monkeypatch, verified, mode):
    hook = _module("client_hook")
    U, spawned = hook.U, []
    monkeypatch.setattr(U, "_turn_arm", lambda cfg, session, state: "treatment")
    monkeypatch.setattr(U, "_learning_pending", lambda cfg: False)
    monkeypatch.setattr(U, "_marked", lambda cfg, flag: contextlib.nullcontext())
    monkeypatch.setattr(hook, "_engine", lambda client, op, **kw: None)
    monkeypatch.setattr(hook, "_spawn", lambda client, job: spawned.append(job["op"]))
    monkeypatch.setattr(hook, "_interactive_launch", lambda: pytest.fail("marker gate used"))
    monkeypatch.setattr(hook, "_interactive_executable", lambda expected: verified and expected == CLIENT)
    import time
    state = {"seen": True, "previous": {"turn_id": "t1", "task": "Earlier task qa.", "action": "a", "outcome": "o",
                                        "arm": "treatment", "at": time.time()}}
    client = SimpleNamespace(**vars(_client(hook, launch_only=False)), executable=CLIENT)
    hook._begin(client, "cc:s1", "t2", "A new correction qb.", state, attributed=True)
    assert state["pending"]["mode"] == mode
    assert spawned == (["learn"] if mode == "learn" else [])


def test_setup_accepts_only_native_binary(tmp_path):
    setup = _module("setup_client")
    elf, script = tmp_path / "client", tmp_path / "shim"
    elf.write_bytes(b"\x7fELF" + b"\0" * 12)
    script.write_bytes(b"#!/bin/sh\nexec x\n")
    for path in (elf, script):
        path.chmod(0o755)
    assert setup._executable(str(elf)) == str(elf)
    for bad in (str(script), "client", str(tmp_path / "missing"), str(tmp_path / ".." / tmp_path.name / "client")):
        with pytest.raises(setup.S.Refused):
            setup._executable(bad)
