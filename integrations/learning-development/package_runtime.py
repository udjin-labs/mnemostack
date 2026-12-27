#!/usr/bin/env python3
"""Snapshot the learning runtime into a new private directory outside the checkout.

Usage: python3 -IB package_runtime.py /ABS/NEW/TARGET [--python /ABS/PYTHON]

Copies the engine, integration entry points, license and attribution files. Builds a stdlib venv without pip whose
site-packages holds one .pth pointing at the copied src, and writes SHA256SUMS (relative to the target, .pth
included). Copies no secret runner, credential or config; writes nothing outside the target; touches no profile.
The target must not exist; its parent must be an existing real directory. The venv interpreter must be Python 3.11
or newer (stdlib tomllib); it is checked before the target is created. Exit 0 done, 2 refused, 1 failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = ("setup_universal", "setup_client", "client_hook", "universal_hook", "remote_engine", "detach_legacy",
           "setup_router", "universal_router", "interactive_launch", "client_router",
           "remote_router", "remote_client_router", "reconfigure_router", "reconfigure_socket_client",
           "history_bootstrap", "rollout_history", "onboard_history", "router_summary",
           "method_evidence", "method_ledger", "method_sources", "method_worker", "method_projection",
           "method_followup")
NOTICES = ("LICENSE", "integrations/learning-development/ATTRIBUTION-compaction.md",
           "integrations/learning-development/BUDGET.md")
PTH = "mnemostack-learning.pth"
_PROBE = """import sys
if sys.version_info < (3, 11):
    print("old", "%d.%d" % sys.version_info[:2])
else:
    import tomllib, venv
    print("ok")
"""


def _sources() -> list[str]:
    learning = sorted(p.name for p in (REPO / "src/mnemostack/learning").glob("*.py"))
    return (["src/mnemostack/__init__.py", "src/mnemostack/ingest_policy.py"]
            + [f"src/mnemostack/learning/{name}" for name in learning]
            + [f"integrations/learning-development/{name}.py" for name in SCRIPTS])


def _refusal(target: Path, python: str) -> str | None:
    text = str(target)
    if not target.is_absolute() or ".." in target.parts or any(c in text for c in "\r\n\0"):
        return "target must be an absolute path without '..' or control characters"
    if os.path.lexists(target):
        return "target exists; packaging never reuses a directory"
    parent = target.parent
    if not parent.is_dir() or parent.resolve() != parent:
        return "parent must be an existing directory reached without symlinks"
    if target == REPO or REPO in target.parents:
        return "target must lie outside the checkout"
    if not Path(python).is_absolute():
        return "--python must be an absolute path"
    return None


def _python_refusal(python: str) -> str | None:
    """Why this interpreter cannot run the packaged runtime, else None. Runs it isolated; writes nothing."""
    fix = "pass --python with the absolute path of Python 3.11 or newer"
    try:
        done = subprocess.run([python, "-IB", "-c", _PROBE], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=30)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return f"cannot run {python} ({type(exc).__name__}); {fix}"
    words = done.stdout.split()
    if done.returncode == 0 and words == ["ok"]:
        return None
    if done.returncode == 0 and len(words) == 2 and words[0] == "old":
        return f"{python} is Python {words[1]}, but the runtime needs 3.11 or newer; {fix}"
    return f"{python} is not a usable Python with the standard tomllib and venv modules; {fix}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(argv: list[str]) -> str:
    return subprocess.run(argv, check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()


def _build(target: Path, python: str) -> dict:
    files = [*_sources(), *NOTICES]
    for rel in files:
        dest = target / rel
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if (REPO / rel).is_symlink() or not (REPO / rel).is_file():
            raise RuntimeError(f"source missing or not a regular file: {rel}")
        shutil.copyfile(REPO / rel, dest)
        dest.chmod(0o700 if rel.startswith("integrations/") and rel.endswith(".py") else 0o600)
    venv = target / "venv"
    _run([python, "-I", "-m", "venv", "--without-pip", str(venv)])
    vpy = venv / "bin" / "python"
    pth = Path(_run([str(vpy), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"])) / PTH
    if target not in pth.parents:
        raise RuntimeError("venv site-packages lies outside the target")
    pth.write_text(f"{target / 'src'}\n", encoding="utf-8")
    pth.chmod(0o600)
    found = Path(_run([str(vpy), "-IB", "-c", "import mnemostack.learning as m; print(m.__file__)"]))
    if found.parents[2] != target / "src":
        raise RuntimeError("venv does not import the copied src")
    listed = sorted(files + [str(pth.relative_to(target))])
    sums = target / "SHA256SUMS"
    sums.write_text("".join(f"{_sha(target / rel)}  {rel}\n" for rel in listed), encoding="utf-8")
    sums.chmod(0o600)
    return {"status": "packaged", "root": str(target), "python": str(vpy), "files": len(listed),
            "sha256sums": _sha(sums)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target")
    parser.add_argument("--python", default=sys.executable, help="Python 3.11+ for the venv (default: this one)")
    args = parser.parse_args(argv)
    target = Path(args.target)
    reason = _refusal(target, args.python) or _python_refusal(args.python)
    if reason:
        print(json.dumps({"status": "refused", "reason": reason}))
        return 2
    os.umask(0o077)
    try:
        target.mkdir(mode=0o700)  # Exclusive: refuses a directory that appeared after the check.
    except OSError as exc:
        print(json.dumps({"status": "refused", "reason": f"cannot create target: {type(exc).__name__}"}))
        return 2
    try:
        result = _build(target, args.python)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        shutil.rmtree(target)  # Only the directory this run created exclusively above.
        print(json.dumps({"status": "failed", "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
