#!/usr/bin/env python3
"""Offline, reversible detach of the two older Mnemostack Codex learning hook pairs from one hooks.json (POSIX).

``plan`` (default) prints what ``apply`` would remove and writes nothing. ``apply`` writes an exact private backup,
then removes only the recognized pairs. ``restore`` puts the exact original back only while hooks.json is unchanged
since ``apply``, byte for byte or as the same JSON. Trust (config.toml), legacy state and registries are never read or
touched; nothing runs automatically. See UNIVERSAL.md, "Detaching the older Codex learning hooks".
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from setup_universal import _MAX, Refused, _commands, _hooks, _path, _private_dir, _stamp  # noqa: E402

SCHEMA = "learning-legacy-detach/1"
EVENTS = ("UserPromptSubmit", "Stop")
MARK = "mnemostack-learning-codex"  # Any other registration naming it is unrecognized: refused, never guessed.


def _kind(cmd: str, home: Path, event: str) -> tuple[str, str] | None:
    """The exact installed forms only: canonical argv, this event, this home."""
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return None
    share = f"{home}/.local/share/"
    if event not in EVENTS or shlex.join(argv) != cmd:
        return None
    if argv == [share + "mnemostack-learning-codex/dispatch", event]:
        return "dispatch", ""
    if (len(argv) == 4 and os.path.isabs(argv[0]) and re.fullmatch(r"python3(\.\d+)?", os.path.basename(argv[0]))
            and argv[1] == "-IBS" and argv[3] == event):
        m = re.fullmatch(re.escape(share + "mnemostack-learning-codex-project/") + r"([0-9a-f]{64})/run\.py", argv[2])
        if m:
            return "project", m.group(1)
    return None


def _scan(doc: dict[str, Any], home: Path) -> dict[str, dict[str, tuple[int, int]]]:
    found: dict[str, dict[str, tuple[int, int]]] = {}
    digests: dict[str, set[str]] = {}
    for event, g, i, cmd in _commands(doc):
        hook = doc["hooks"][event][g]["hooks"][i]
        if MARK not in json.dumps(hook):
            continue
        kind = _kind(cmd, home, event) if hook.get("type") == "command" else None
        if kind is None or set(hook) - {"type", "command", "timeout"}:
            raise Refused(f"unrecognized registration naming {MARK} at {event}[{g}][{i}]; edit it by hand")
        if event in found.setdefault(kind[0], {}):
            raise Refused(f"more than one {kind[0]} registration for {event}; ambiguous, edit it by hand")
        found[kind[0]][event] = (g, i)
        digests.setdefault(kind[0], set()).add(kind[1])
    for name, events in found.items():
        if set(events) != set(EVENTS) or len(digests[name]) != 1:
            raise Refused(f"{name}: not one complete UserPromptSubmit + Stop pair; partial, edit it by hand")
    return found


def _detach(doc: dict[str, Any], found: dict[str, dict[str, tuple[int, int]]]) -> tuple[dict[str, Any], list[str]]:
    """Removes only the found hooks and groups they leave empty; event keys stay. Returns moved positions."""
    drop = {(event, g, i) for events in found.values() for event, (g, i) in events.items()}
    new, moves = json.loads(json.dumps(doc)), []
    for event, groups in doc["hooks"].items():
        kept = []
        for g, group in enumerate(groups):
            hooks = group.get("hooks", [])
            left = [(i, h) for i, h in enumerate(hooks) if (event, g, i) not in drop]
            if hooks and not left:
                continue
            moves += [f"{event}[{g}][{i}] -> [{len(kept)}][{n}]"
                      for n, (i, _) in enumerate(left) if (g, i) != (len(kept), n)]
            kept.append({**group, "hooks": [h for _, h in left]} if "hooks" in group else group)
        new["hooks"][event] = kept
    if MARK in json.dumps(new):
        raise Refused(f"{MARK} would remain elsewhere in the file; edit it by hand")
    return new, moves


def _load(path: Path) -> tuple[str, dict[str, Any], tuple[int, int, int]]:
    stamp = _stamp(path)
    if stamp is None or stamp[2] > _MAX:
        raise Refused(f"{path}: missing or too large")
    raw = path.read_bytes()
    if _stamp(path) != stamp:
        raise Refused(f"{path} changed while it was read; run again")
    try:
        text = raw.decode("utf-8")
        return text, _hooks(json.loads(text), path), stamp
    except (ValueError, UnicodeError):
        raise Refused(f"{path}: malformed JSON") from None


def _put(path: Path, text: str, expect: tuple[int, int, int]) -> None:
    """Exact text, atomic replace in the same directory, same mode, refused if the file changed since it was read."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(fd, path.stat().st_mode & 0o777)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        if _stamp(path) != expect:
            raise Refused(f"{path} changed since it was read; nothing written")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def _restore(hooks: Path, backup: Path, text: str, doc: dict[str, Any], stamp: tuple[int, int, int]) -> int:
    info = _stamp(backup)
    if info is None or backup.lstat().st_mode & 0o077 or info[2] > 4 * _MAX:
        raise Refused(f"{backup}: missing or not a private (0600) file")
    try:
        rec = json.loads(backup.read_text(encoding="utf-8"))
        ok = (rec.get("schema") == SCHEMA and rec.get("hooks") == str(hooks)
              and all(isinstance(rec.get(k), str) for k in ("original", "applied")))
        applied = json.loads(rec["applied"]) if ok else None
    except (ValueError, UnicodeError, AttributeError):
        ok = False
    if not ok:
        raise Refused(f"{backup}: not a detach backup of {hooks}")
    if text == rec["original"]:
        print("hooks.json already equals the backup original; nothing written")
        return 0
    if text != rec["applied"] and doc != applied:
        raise Refused("hooks.json changed since apply (not the same JSON); nothing written, restore by hand")
    _put(hooks, rec["original"], stamp)
    print(f"restored the exact pre-apply {hooks}; backup kept at {backup}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", nargs="?", default="plan", choices=("plan", "apply", "restore"))
    parser.add_argument("--hooks", required=True, help="absolute path of the hooks.json to change")
    parser.add_argument("--backup", help="apply: new backup file (its directory must be 0700); restore: that file")
    parser.add_argument("--home", default=str(Path.home()), help="home the legacy hooks were installed under")
    args = parser.parse_args(argv)
    try:
        hooks, home = _path(args.hooks, "hooks"), _path(args.home, "home")
        backup = _path(args.backup or "", "backup") if args.action != "plan" else None
        text, doc, stamp = _load(hooks)
        if args.action == "restore":
            return _restore(hooks, backup, text, doc, stamp)
        found = _scan(doc, home)
        if not found:
            print("no legacy registrations found; nothing to do")
            return 0
        new, moves = _detach(doc, found)
        for name, events in sorted(found.items()):
            print(f"detach {name}: " + ", ".join(f"{e}[{g}][{i}]" for e, (g, i) in sorted(events.items())))
        print("trust: Codex keys trust by position (config.toml hooks.state <hooks.json>:<event>:<group>:<index>); "
              "config.toml is not read or edited, entries of removed slots stay as stale records. "
              + (f"{len(moves)} remaining hook(s) change position, verify them in /hooks: {'; '.join(moves)}"
                 if moves else "no remaining hook changes position."))
        if args.action == "plan":
            print("plan only: nothing written")
            return 0
        out = json.dumps(new, indent=2) + "\n"
        _private_dir(backup.parent)
        fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"schema": SCHEMA, "hooks": str(hooks), "original": text, "applied": out}, f)
            f.flush()
            os.fsync(f.fileno())
        _put(hooks, out, stamp)
        print(f"applied; backup {backup} (0600). Legacy state, registries and trust are unchanged.")
        return 0
    except FileExistsError:
        print(f"refused: {args.backup} exists; choose a new backup path", file=sys.stderr)
    except (Refused, OSError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
