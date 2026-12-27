#!/usr/bin/env python3
"""Explicit per-launch boundary for interactive attribution on Linux (opt-in; see CLIENTS.md).

Launch: ``interactive_launch.py [--] CLIENT [ARGS...]`` replaces itself with CLIENT (exec: same process, same
start time) only when this start is visibly interactive: stdin, stdout and stderr are terminals, the process is
in its terminal's foreground group, no non-interactive or scripted-input switch (see ``_batch``) is given and no
marker is inherited. It then sets ``MNEMOSTACK_INTERACTIVE_LAUNCH`` to ``<pid>:<start time>``. Arguments are inspected only, never logged or stored. A refusal exits 2 with one line.

Check (``launched``, used by ``client_hook.py`` with ``"interactive_launch_only": true``): walking up from the
hook's parent, shells and the hook's own first stage (a secret-runner re-execution) are skipped; the first other
process must be the stamped one with the same start time, still on a controlling terminal in its foreground
process group with a terminal on stdin. Anything else, including any unreadable ``/proc`` entry, is False.

Direct check (``direct``, used by ``client_hook.py`` with ``"interactive_executable": "<absolute path>"``): no
launcher and no marker. Walking up the same way, the first other process must run exactly the configured client
binary (``/proc/<pid>/exe`` equal to its real path), belong to the hook's own user, be in the foreground process
group of its controlling terminal and read stdin from that same terminal (its output descriptors are not checked:
a TUI may redirect them to its own log files), and carry no non-interactive switch in
its own command line (``-p`` or ``-i`` alone or in a short-option cluster, any option starting with ``--print``,
``--prompt``, ``--output-format`` or ``--input-format``; a scripted first input withholds the whole session). The command line is read in memory only, never logged or stored. Anything else is False.

This is an attribution boundary, not a security boundary: code running as the same user can forge the marker or
drive a client through a pseudo-terminal.
"""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Mapping
from pathlib import Path

ENV = "MNEMOSTACK_INTERACTIVE_LAUNCH"
PROC = Path("/proc")
SHELLS = frozenset({"sh", "bash", "dash", "zsh"})
MAX_HOPS = 5  # Shell, runner, the hook's first stage, shell, then the client at most.
# Non-interactive or scripted-input switches. A long prefix also covers its attached (``=``) and longer forms
# (``--print-timeout``, ``--prompt-interactive``); a short letter counts anywhere in a short-option cluster.
_BATCH_PREFIXES = ("--print", "--prompt", "--output-format", "--input-format")
_BATCH_SHORT = frozenset("pi")
_TTY_MAJORS = frozenset({4, 5, *range(136, 144)})  # Linux virtual consoles, /dev/tty, pseudo-terminals.


def _stat(pid: int) -> tuple[int, int, int, int, int] | None:
    """(ppid, pgrp, tty_nr, tpgid, starttime) from ``/proc/<pid>/stat``, or None."""
    try:
        fields = (PROC / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[1]), int(fields[2]), int(fields[4]), int(fields[5]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _exe(pid: int) -> str:
    try:
        return os.readlink(PROC / str(pid) / "exe")
    except OSError:
        return ""


def _terminal(path: Path) -> bool:
    try:
        info = os.stat(path)
    except OSError:
        return False
    return stat.S_ISCHR(info.st_mode) and os.major(info.st_rdev) in _TTY_MAJORS


def _own_stage(pid: int, script: str) -> bool:
    """The same interpreter running the same hook file: the first stage that re-executes under a runner."""
    if not _exe(pid) or os.path.realpath(_exe(pid)) != os.path.realpath(sys.executable):
        return False
    try:
        return os.fsencode(script) in (PROC / str(pid) / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return False


def _batch(args: list[str]) -> bool:
    """A non-interactive or scripted-input switch anywhere (see ``_BATCH_PREFIXES`` and ``_BATCH_SHORT``)."""
    for arg in args:
        if arg.startswith(_BATCH_PREFIXES):
            return True
        if arg.startswith("-") and not arg.startswith("--") and _BATCH_SHORT & set(arg[1:]):
            return True
    return False


def _same_user(pid: int) -> bool:
    """Real, effective, saved and filesystem uid of ``pid`` all equal this process's real and effective uid."""
    try:
        for line in (PROC / str(pid) / "status").read_text().splitlines():
            if line.startswith("Uid:"):
                ids = {int(value) for value in line.split()[1:5]}
                return ids == {os.getuid()} and os.geteuid() == os.getuid()
    except (OSError, ValueError):
        return False
    return False


def _controlling_stdin(pid: int, tty: int) -> bool:
    """Stdin of ``pid`` is its controlling terminal itself: a terminal device whose number equals ``tty_nr``."""
    try:
        info = os.stat(PROC / str(pid) / "fd" / "0")
    except OSError:
        return False
    return (tty != 0 and stat.S_ISCHR(info.st_mode) and os.major(info.st_rdev) in _TTY_MAJORS
            and info.st_rdev == tty)


def direct(script: str, expected: str) -> bool:
    """True only when this hook runs for an interactive start of exactly ``expected`` (see the module docstring)."""
    if not os.path.isabs(expected):
        return False
    want = os.path.realpath(expected)
    if os.path.basename(want) in SHELLS or want == os.path.realpath(sys.executable):
        return False
    pid = os.getppid()
    for _ in range(MAX_HOPS):
        info = _stat(pid)
        exe = _exe(pid)
        if info is None or not exe:
            return False
        if os.path.basename(exe) in SHELLS or _own_stage(pid, script):
            pid = info[0]
            continue
        _, pgrp, tty, tpgid, _ = info
        if (os.path.realpath(exe) != want or not _same_user(pid) or tty == 0 or tpgid != pgrp
                or not _controlling_stdin(pid, tty)):
            return False
        try:
            argv = (PROC / str(pid) / "cmdline").read_bytes().split(b"\0")
        except OSError:
            return False
        if not argv or not argv[0]:
            return False
        return not _batch([os.fsdecode(arg) for arg in argv[1:] if arg])
    return False


def launched(script: str, environ: Mapping[str, str] = os.environ) -> bool:
    """True only when this hook runs for exactly the stamped interactive launch (see the module docstring)."""
    parts = environ.get(ENV, "").split(":")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        return False
    target, started = int(parts[0]), int(parts[1])
    pid = os.getppid()
    for _ in range(MAX_HOPS):
        info = _stat(pid)
        if info is None:
            return False
        if pid == target:
            _, pgrp, tty, tpgid, start = info
            return start == started and tty != 0 and tpgid == pgrp and _terminal(PROC / str(pid) / "fd" / "0")
        if os.path.basename(_exe(pid)) not in SHELLS and not _own_stage(pid, script):
            return False  # Another program in between: a subprocess, worker or nested client.
        pid = info[0]
    return False


def refusal(argv: list[str], environ: Mapping[str, str]) -> str | None:
    """Why this start is not a visibly interactive launch, or None."""
    if not argv:
        return "usage: interactive_launch.py [--] CLIENT [ARGS...]"
    if ENV in environ:
        return "a launch marker is already set (nested launch)"
    if not all(os.isatty(fd) for fd in (0, 1, 2)):
        return "stdin, stdout and stderr must all be terminals"
    try:
        if os.tcgetpgrp(0) != os.getpgrp():
            return "not in the terminal foreground"
    except OSError:
        return "no controlling terminal"
    if _batch(argv[1:]):
        return "non-interactive mode requested"
    return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["--"]:
        args = args[1:]
    reason = refusal(args, os.environ)
    info = _stat(os.getpid()) if reason is None else None
    if reason is None and info is None:
        reason = "process start time unavailable"
    if reason is not None:
        print(f"interactive_launch: refused: {reason}", file=sys.stderr)
        return 2
    os.environ[ENV] = f"{os.getpid()}:{info[4]}"
    os.execvp(args[0], args)
    return 2  # not reached


if __name__ == "__main__":
    sys.exit(main())
