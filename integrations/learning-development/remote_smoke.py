#!/usr/bin/env python3
"""Isolated smoke for the remote engine (REMOTE.md): read-only main path and denials, then reverse learning.

Everything lives in a fresh temporary directory that is removed at the end. No model is called: the
temporary project is enabled without practices, so the main path proves the round trip (enabled, the
decision call and delivery of the constant host notice), not guidance content or learning. When ``socat``
is installed, the client goes through a relay socket that stands in for the ``ssh -R`` hop.
The learning part runs the server in this process with job spawning captured, so the learn job's bound
arguments are checked without running ``learn_from_exchange`` or any model.
Run with an interpreter that can import mnemostack: <python> -IB remote_smoke.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SID = "0b6c1f0e-smoke-session"


def _module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _private_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value))
    path.chmod(0o600)


def _wait_socket(path: Path) -> None:
    for _ in range(100):
        if path.exists():
            return
        time.sleep(0.05)
    raise RuntimeError(f"socket did not appear: {path.name}")


def _hook(config: Path, event: str, payload: dict) -> dict:
    run = subprocess.run([sys.executable, "-IB", str(HERE / "client_hook.py"), "--config", str(config),
                          "--event", event], input=json.dumps(payload).encode(), capture_output=True, timeout=60)
    return json.loads(run.stdout)


def _learning(base: Path, remote, client_hook, client: dict, binding: dict, results: list) -> None:
    """Prompt, Stop with a recorded step, natural follow-up correction: one bound learn job; then denials."""
    project, sid = Path(client["project_root"]), "1c7d2e0f-learn-session"
    jobs: list[dict] = []
    remote._spawn = lambda server, job: jobs.append(job)  # Captured: no drain, no engine learn, no model.
    remote._reap = lambda: None
    sock_dir = base / "lsrv"
    sock_dir.mkdir(mode=0o700)
    cfg = base / "learn-server.json"
    _private_json(cfg, {"schema": remote.SERVER_SCHEMA, "enabled": True, "socket": str(sock_dir / "e.sock"),
                        "engine_root": str(base / "engine"), "project": "smoke", "client": "claude-code",
                        "account": remote.account(), "learning": True, "state_directory": str(base / "lstate")})
    server = remote.load_server(str(cfg))
    good = json.loads(cfg.read_text())
    _private_json(cfg, {**good, "control_share": 0.5})
    results.append(("deny: learning server with control_share", remote.load_server(str(cfg)) is None))
    _private_json(cfg, good)
    handled: list[str] = []
    handle = remote.handle
    remote.handle = lambda srv, request: (handled.append(request.get("op")), handle(srv, request))[1]
    threading.Thread(target=remote.serve, args=(server,), daemon=True).start()
    _wait_socket(sock_dir / "e.sock")
    transcripts = base / "transcripts" / "p"
    transcripts.mkdir(mode=0o700, parents=True)
    first, correction = "Prepare the release notes", "Next time run the test suite before writing release notes"

    def conversation(human: bool, sid: str) -> Path:
        """Prompt, Stop with one recorded step, natural follow-up correction, through the real hook."""
        ccfg = base / f"client-{human}.json"
        _private_json(ccfg, {**client, "engine_socket": str(sock_dir / "e.sock"), "human_attribution": human})
        transcript = transcripts / f"{sid}.jsonl"
        rows = [{"type": "user", "sessionId": sid, "cwd": str(project), "message": {"role": "user", "content": first}},
                {"type": "assistant", "sessionId": sid, "message": {"content": [
                    {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "git log --oneline -5"}}]}},
                {"type": "user", "sessionId": sid, "message": {"content": [
                    {"type": "tool_result", "tool_use_id": "tu1", "is_error": False}]}}]
        transcript.write_text("".join(json.dumps(r) + "\n" for r in rows))
        transcript.chmod(0o600)
        event = {"session_id": sid, "cwd": str(project)}
        _hook(ccfg, "UserPromptSubmit", {**event, "hook_event_name": "UserPromptSubmit", "prompt": first})
        _hook(ccfg, "Stop", {**event, "hook_event_name": "Stop", "transcript_path": str(transcript),
                             "last_assistant_message": "Release notes drafted."})
        _hook(ccfg, "UserPromptSubmit", {**event, "hook_event_name": "UserPromptSubmit", "prompt": correction})
        return ccfg

    # Read-only client (human_attribution false) against the learning server: nothing but delivery.
    ro_sid = "2e8f3a1b-readonly-session"
    ro_cfg = conversation(False, ro_sid)
    time.sleep(2)
    states = [json.loads(f.read_text()) for f in (base / "state").rglob("sessions/*.json")]
    ro_pending = [st["pending"] for st in states if (st.get("pending") or {}).get("session") == f"cc:{ro_sid}"]
    results.append(("read-only client: only enabled/before reach the server, no job",
                    set(handled) <= {"enabled", "before"} and not jobs))
    results.append(("read-only client: server issued no token for its session",
                    not any(e["session"] == f"cc:{ro_sid}" for e in server["tokens"].values())))
    results.append(("read-only client: no token in its turn state", len(ro_pending) == 1
                    and ro_pending[0]["token"] is None and ro_pending[0]["mode"] == "read-only"))
    ro_client, count = client_hook._load(str(ro_cfg)), len(handled)
    results.append(("read-only client: queued learn/observe never sent (drain after opt-out)",
                    client_hook._engine(ro_client, "learn", **{k: "x" for k in client_hook._LEARN_FIELDS}) is None
                    and client_hook._engine(ro_client, "observe", **{k: "x" for k in client_hook._OBSERVE_FIELDS})
                    is None and len(handled) == count))

    # Happy path: a trusted interactive client.
    sid = "1c7d2e0f-learn-session"
    conversation(True, sid)
    for _ in range(150):
        if jobs:
            break
        time.sleep(0.1)
    kw = jobs[0]["kwargs"] if jobs else {}
    results.append(("learn: one job bound to prior task, correction, session and turn",
                    len(jobs) == 1 and jobs[0]["op"] == "learn" and kw.get("task") == first
                    and kw.get("correction") == correction and kw.get("session_id") == f"cc:{sid}"
                    and kw.get("turn_id") == "t2" and "git log" in kw.get("action", "")))
    # Denials in process against the same server state.
    req = {"v": remote.PROTOCOL, **binding}
    def before(session: str, turn: str, task: str, learn: bool = True) -> str:
        return remote.handle(server, {**req, "op": "before", "session_id": session, "turn_id": turn, "task": task,
                                      "opening": False, "learn": learn})[1]["token"]
    s1, s2 = f"cc:{sid}-a", f"cc:{sid}-b"
    t1, t2, t3, u1 = before(s1, "t1", "A"), before(s1, "t2", "B"), before(s1, "t3", "C"), before(s2, "t1", "A")
    def learn(session: str, prior: str, token: str, task: str = "A", corr: str = "B") -> tuple:
        return remote.handle(server, {**req, "op": "learn", "session_id": session, "prior_token": prior,
                                      "token": token, "task": task, "action": "act", "outcome": "out",
                                      "correction": corr})
    count = len(jobs)
    results.append(("deny: non-adjacent turns", learn(s1, t1, t3, corr="C") == (False, "token")))
    results.append(("deny: token of another session", learn(s1, u1, t2) == (False, "token")))
    results.append(("deny: task not matching the prior turn", learn(s1, t1, t2, task="Z") == (False, "token")))
    results.append(("deny: unknown token", learn(s1, "x" * 43, t2) == (False, "token")))
    results.append(("bound learn accepted once", learn(s1, t1, t2) == (True, "queued")))
    results.append(("deny: replay", learn(s1, t1, t2) == (False, "token")))
    results.append(("deny: observe without a decision", remote.handle(server, {
        **req, "op": "observe", "session_id": s1, "token": t3, "action": "a", "outcome": "o"}) == (False, "token")))
    s3 = f"cc:{sid}-c"
    v1, v2, v3 = before(s3, "t1", "A"), before(s3, "t2", "B", learn=False), before(s3, "t3", "C")
    results.append(("deny: untrusted turn in between", v2 is None and learn(s3, v1, v3, corr="C") == (False, "token")))
    w1, w2 = before(s3, "t4", "D"), before(s3, "t5", "E")
    restarted = remote.load_server(str(cfg))
    results.append(("deny: tokens after a server restart", remote.handle(restarted, {
        **req, "op": "learn", "session_id": s3, "prior_token": w1, "token": w2, "task": "D", "action": "a",
        "outcome": "o", "correction": "E"}) == (False, "token")))
    results.append(("denials queued nothing", len(jobs) == count + 1))


def main() -> int:
    from mnemostack.learning import universal

    client_hook = _module("_smoke_client_hook", "client_hook.py")
    remote = _module("_mnemostack_remote_engine", "remote_engine.py")
    results: list[tuple[str, bool]] = []
    base = Path(tempfile.mkdtemp(prefix="remote-smoke-"))
    procs: list[subprocess.Popen] = []
    try:
        base.chmod(0o700)
        engine_dir, server_dir, client_dir, project, state = (base / n for n in
                                                              ("engine", "srv", "cli", "project", "state"))
        for d in (engine_dir, server_dir, client_dir, project, state):
            d.mkdir(mode=0o700)
        universal.enable_project(engine_dir, "smoke", model="unused-no-practices")
        server_sock = server_dir / "engine.sock"
        server_cfg = base / "server.json"
        _private_json(server_cfg, {"schema": remote.SERVER_SCHEMA, "enabled": True, "socket": str(server_sock),
                                   "engine_root": str(engine_dir), "project": "smoke", "client": "claude-code",
                                   "account": remote.account()})
        log = (base / "server.log").open("w")
        procs.append(subprocess.Popen([sys.executable, "-IB", str(HERE / "remote_engine.py"), "serve", "--config",
                                       str(server_cfg)], stdin=subprocess.DEVNULL, stdout=log, stderr=log))
        _wait_socket(server_sock)
        client_sock = server_sock
        if shutil.which("socat"):  # Stand-in for the sshd end of `ssh -R`: a private relay socket.
            client_sock = client_dir / "engine.sock"
            procs.append(subprocess.Popen(["socat", f"UNIX-LISTEN:{client_sock},mode=600,fork",
                                           f"UNIX-CONNECT:{server_sock}"], stdin=subprocess.DEVNULL,
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            _wait_socket(client_sock)
        results.append(("relay via socat" if client_sock != server_sock else "direct socket (no socat)", True))
        client = {"schema": "learning-client-hook/1", "enabled": True, "client": "claude-code",
                  "project_root": str(project), "project": "smoke", "state_directory": str(state),
                  "engine_socket": str(client_sock), "transcript_root": str(base / "transcripts")}
        client_cfg = base / "claude-code.json"
        _private_json(client_cfg, client)
        binding = {"account": remote.account(), "client": "claude-code", "project": "smoke"}

        # Main path.
        out = _hook(client_cfg, "UserPromptSubmit", {"session_id": SID, "cwd": str(project),
                                                      "hook_event_name": "UserPromptSubmit",
                                                      "prompt": "Run the release checklist"})
        context = (out.get("hookSpecificOutput") or {}).get("additionalContext", "")
        results.append(("main: prompt gets the host notice from the remote engine", context.startswith("Host notice")))
        out = _hook(client_cfg, "Stop", {"session_id": SID, "cwd": str(project), "hook_event_name": "Stop",
                                          "last_assistant_message": "done"})
        jobs = list(state.rglob("jobs"))
        results.append(("main: Stop is {} and queues no learn/observe job", out == {} and not jobs))
        before = remote.call(client_sock, binding, "before", session_id=f"cc:{SID}", turn_id="t2", task="Deploy",
                             opening=False, learn=False)
        results.append(("main: read-only before has no token", isinstance(before, dict) and before["token"] is None))

        # Denials (each is refused by the server or by the client before connecting).
        results.append(("deny: wrong project binding",
                        remote.call(client_sock, {**binding, "project": "other"}, "enabled") is None))
        results.append(("deny: wrong account binding",
                        remote.call(client_sock, {**binding, "account": "nobody"}, "enabled") is None))
        results.append(("deny: unknown field", remote.call(client_sock, binding, "enabled", path="/etc") is None))
        results.append(("deny: unknown op", remote.call(client_sock, binding, "no-such-op") is None))
        results.append(("deny: learn on a read-only server", remote.call(
            client_sock, binding, "learn", **{**{k: "x" for k in client_hook._LEARN_FIELDS}, "session_id": f"cc:{SID}"}) is None))
        results.append(("deny: session of another client",
                        remote.call(client_sock, binding, "before", session_id=f"agy:{SID}", turn_id="t1",
                                    task="x", opening=False, learn=False) is None))
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(10)
            conn.connect(str(client_sock))
            with contextlib.suppress(OSError):
                conn.sendall(b"{" + b" " * (remote.MAX_REQUEST + 10) + b"}\n")
                conn.shutdown(socket.SHUT_WR)
            reply = remote._read_line(conn, remote.MAX_RESPONSE)
        results.append(("deny: oversized request", reply is not None and json.loads(reply)["error"] == "size"))
        client_sock.chmod(0o666)
        results.append(("deny: socket readable by others (client side)",
                        remote.call(client_sock, binding, "enabled") is None))
        client_sock.chmod(0o600)
        _private_json(client_cfg, {**client, "human_attribution": True})
        _private_json(client_cfg, {**client, "control_share": 0.5})
        results.append(("deny: remote config with control_share", client_hook._load(str(client_cfg)) is None))
        _private_json(client_cfg, {**client, "engine_root": str(engine_dir)})
        results.append(("deny: both engine_root and engine_socket", client_hook._load(str(client_cfg)) is None))
        _private_json(client_cfg, client)

        # Disconnect: no cache and no fallback, the client goes on without guidance.
        for proc in reversed(procs):
            proc.terminate()
            proc.wait(timeout=10)
        start = time.monotonic()
        out = _hook(client_cfg, "UserPromptSubmit", {"session_id": SID, "cwd": str(project),
                                                      "hook_event_name": "UserPromptSubmit", "prompt": "Next step"})
        results.append(("disconnect: prompt gets {} quickly", out == {} and time.monotonic() - start < 10))
        log.close()
        refused = [line.split(": ", 1)[1] for line in (base / "server.log").read_text().splitlines()
                   if line.startswith("refused: ")]
        results.append((f"server refusal codes {refused}",
                        refused == ["binding", "binding", "fields", "op", "authority", "value", "size"]))
        _learning(base, remote, client_hook, client, binding, results)
    finally:
        for proc in procs:
            with contextlib.suppress(Exception):
                proc.kill()
                proc.wait(timeout=5)
        shutil.rmtree(base, ignore_errors=True)
    for name, ok in results:
        print(("PASS " if ok else "FAIL ") + name)
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
