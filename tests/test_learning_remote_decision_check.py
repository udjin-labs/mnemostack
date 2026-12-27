"""Remote engine transport and reply-judged decision checks."""

from __future__ import annotations

import errno
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mnemostack.learning import _universal as impl
from mnemostack.learning import universal as engine

HERE = Path(__file__).resolve().parents[1] / "integrations" / "learning-development"
REPLY = "Synthetic reply qe."


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_fragments_share_one_read_deadline(monkeypatch) -> None:
    remote = _module("remote_engine")
    conn = Mock()
    conn.gettimeout.return_value = 1.0
    conn.recv.side_effect = [b"{", b"}\n"]
    clock = SimpleNamespace(monotonic=lambda: 0.75 * conn.recv.call_count)
    monkeypatch.setattr(remote, "time", clock)

    with pytest.raises(TimeoutError):
        remote._read_line(conn, 64)
    conn.settimeout.assert_called_with(0.25)


def test_second_listener_preserves_live_socket(tmp_path, monkeypatch) -> None:
    remote = _module("remote_engine")
    monkeypatch.chdir(tmp_path)
    path = Path("engine.sock")
    with remote._listen(path):
        original = path.stat()
        with pytest.raises(OSError) as error:
            remote._listen(path).close()
        assert error.value.errno == errno.EADDRINUSE
        assert path.stat().st_ino == original.st_ino


class _Judge:
    """``check`` for every listed practice; ``unknown`` on observation, recording only the payload."""

    def __init__(self) -> None:
        self.observed: list[dict] = []

    def __call__(self, prompt: str) -> str:
        payload = json.loads(prompt.split("INPUT (JSON):\n", 1)[1])
        if "trace" in payload:
            self.observed.append(payload)
            return json.dumps({"results": [{"id": p["id"], "verdict": "unknown", "regression": False,
                                            "instruction": "none"} for p in payload["practices"]]})
        evidence = [{"id": p["id"], "quote": payload["task"], "commits": "necessarily"}
                    for p in payload["practices"] if p.get("decision_check")]  # grounded on the synthetic task
        return json.dumps({"decisions": [{"id": p["id"], "applies": "check"} for p in payload["practices"]],
                           "conflicts": [], "changes": [], **({"decision_evidence": evidence} if evidence else {})})


def _private(path: Path, data: dict) -> str:
    path.write_text(json.dumps(data))
    path.chmod(0o600)
    return str(path)


def test_remote_decision_check_reply(tmp_path, monkeypatch) -> None:
    client_hook, remote = _module("client_hook"), _module("remote_engine")
    U, root, judge = client_hook.U, tmp_path / "engine", _Judge()
    impl._write_config(root, "dc", dict(project="dc", enabled=True, model="m", max_output_tokens=700, timeout=30.0))
    impl._append(impl._project_dir(root, "dc"), [], dict(  # opaque recurrent project version: a decision check
        type="practice_learned", practice_id="x-1", version=1, statement="Statement qa.",
        applies_when="Condition qb.", criterion="Criterion qc.",
        recurrence={key: f"span {key}" for key in impl._RECURRENCE}))
    original = engine.before_action
    monkeypatch.setattr(engine, "before_action", lambda *a, **k: original(*a, judge=judge, **k))
    (tmp_path / "srv").mkdir(mode=0o700)
    server = remote.load_server(_private(tmp_path / "server.json", {
        "schema": remote.SERVER_SCHEMA, "enabled": True, "socket": str(tmp_path / "e.sock"),
        "engine_root": str(root), "project": "dc", "client": "claude-code", "account": "tester",
        "learning": True, "state_directory": str(tmp_path / "srv")}))
    sent, server_jobs, client_jobs = [], [], []

    def call(_socket, binding, op, **fields):  # In-process stand-in for the socket: same request, same handler.
        request = json.loads(json.dumps({"v": remote.PROTOCOL, "op": op, **binding, **fields}))
        ok, result = remote.handle(server, request)
        sent.append((request, result if ok else None))
        return result if ok else None

    monkeypatch.setattr(client_hook, "_remote_module", lambda: SimpleNamespace(account=lambda: "tester", call=call))
    monkeypatch.setattr(remote, "_spawn", lambda srv, job: server_jobs.append(job))
    monkeypatch.setattr(client_hook, "_spawn", lambda client, job: client_jobs.append(job))
    (tmp_path / "project").mkdir()
    (tmp_path / "cli").mkdir(mode=0o700)

    def turn(opt_in: bool, attributed: bool, answer: str, name: str) -> tuple[dict, dict | None, list]:
        client = client_hook._load(_private(tmp_path / f"{name}.json", {
            "schema": client_hook.SCHEMA, "enabled": True, "client": "claude-code",
            "project_root": str(tmp_path / "project"), "project": "dc", "state_directory": str(tmp_path / "cli"),
            "engine_socket": str(tmp_path / "e.sock"), "human_attribution": True,
            **({"decision_check_replies": True} if opt_in else {})}))
        sent.clear(), client_jobs.clear()
        state: dict = {}
        client_hook._begin(client, f"cc:{name}", "t1", "Synthetic request qd.", state, attributed)
        client_hook._finish(client, state, ([], 0), answer)  # Client record exists: no tool step.
        (request, reply), = [pair for pair in sent if pair[0]["op"] == "before"]  # exactly one before per turn
        return request, reply, [j for j in client_jobs if j["op"] == "observe"]

    legacy = remote._FIELDS["before"]
    # Opt-in, trusted: one before carries the request; the acknowledgment binds to the token; one observe.
    request, reply, jobs = turn(True, True, REPLY, "a")
    assert set(request) == legacy | {"decision_check"} and reply["decision_check"] is True
    (job,) = jobs
    assert remote.handle(server, {"v": remote.PROTOCOL, "op": "observe", **server["binding"], **job["kwargs"]})[0]
    (queued,) = [j for j in server_jobs if j["op"] == "observe"]
    (seen,) = engine.observe_action(root, "dc", judge=judge, **queued["kwargs"])
    assert seen.verdict == "unknown" and REPLY in judge.observed[-1]["trace"]  # the engine judged the reply
    # Legacy default: exact earlier request and reply shapes, edit gate kept (no observe without a step).
    request, reply, jobs = turn(False, True, REPLY, "b")
    assert set(request) == legacy and set(reply) == client_hook._BEFORE_KEYS and jobs == []
    # Untrusted turn: no capability request, no token, no observe.
    request, reply, jobs = turn(True, False, REPLY, "c")
    assert set(request) == legacy and reply["token"] is None and jobs == []
    # The local screen works in remote mode (engine_root is os.devnull) and refuses a secret-shaped reply.
    secret = "ghp_" + "Zq7" * 12
    cfg = client_hook._load(str(tmp_path / "a.json")).bridge
    assert U._engine(cfg, "screen", values=[secret]) is True and U._engine(cfg, "screen", values=[REPLY]) is False
    (job,) = turn(True, True, f"Use {secret}.", "d")[2]  # masked on the client: only the rest may be judged
    assert secret not in json.dumps(job) and secret not in json.dumps([pair[0] for pair in sent])
    assert turn(True, True, secret, "f")[2] == []  # nothing left after masking: not substantive, no observe
    # Fail closed: a screen that errors clears nothing.
    real = U._engine
    monkeypatch.setattr(U, "_engine", lambda c, op, **k: None if op == "screen" else real(c, op, **k))
    assert turn(True, True, REPLY, "e")[2] == []
