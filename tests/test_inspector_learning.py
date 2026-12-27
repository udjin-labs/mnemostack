"""Inspector Learning tab: off by default, admin-only, fixed target, stale revocation refused."""
# ruff: noqa: F811

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from test_inspector_console import (
    console,  # noqa: E402,F401  (fixture; test arguments reuse the name)
)
from test_learning_universal import RULE, FakeJudge  # noqa: E402

from mnemostack import inspector_learning  # noqa: E402
from mnemostack.learning import universal as u  # noqa: E402

PROJECT = "proj-inspector-x"


@pytest.fixture
def learning(monkeypatch, tmp_path):
    root = tmp_path / "engine"
    root.mkdir(mode=0o700)
    root.chmod(0o700)
    u.enable_project(root, PROJECT, model="fake")
    pid = u.learn_from_exchange(root, PROJECT, u.Exchange("tk-one", "act", "out", RULE, "s0", "t0"),
                                judge=FakeJudge()).practice_id
    monkeypatch.setenv(inspector_learning.ROOT_ENV, str(root))
    monkeypatch.setenv(inspector_learning.PROJECT_ENV, PROJECT)
    calls: list[dict] = []
    reply = {"value": True}

    def fake_revoke(root_arg, project_arg, *, practice_id, version, scope):
        calls.append(dict(root=root_arg, project=project_arg, practice_id=practice_id, version=version,
                          scope=scope))
        return reply["value"]

    monkeypatch.setattr(u, "revoke_practice", fake_revoke, raising=False)
    return root, pid, calls, reply


def test_learning_off_by_default_and_without_auth(console, learning, monkeypatch):
    make_client, _, admin, _ = console
    assert make_client(auth=False).get("/api/learning").status_code == 404
    monkeypatch.delenv(inspector_learning.ROOT_ENV)
    assert make_client().get("/api/learning", headers=admin).status_code == 404
    assert make_client().post("/api/learning/revoke", headers=admin, json={}).status_code == 404


def test_learning_refuses_non_private_root(console, learning):
    make_client, _, admin, _ = console
    learning[0].chmod(0o755)
    assert make_client().get("/api/learning", headers=admin).status_code == 404


def test_learning_requires_admin_and_returns_safe_fields(console, learning):
    make_client, _, admin, reader = console
    root, pid, _, _ = learning
    client = make_client()
    assert client.get("/api/learning").status_code == 401
    assert client.get("/api/learning", headers=reader).status_code == 403
    response = client.get("/api/learning", headers=admin)
    assert response.status_code == 200
    body = response.json()
    assert [row["id"] for row in body["practices"]] == [pid]
    row = body["practices"][0]
    assert row["rule"] == f"Do {RULE}." and row["scope"] == "project" and row["version"] == 1
    assert row["status"] == "active" and row["source"] == "user correction" and row["revocable"]
    assert body["summary"]["usage"] is None and "first_actions" in body["summary"]
    text = response.text
    for hidden in (str(root), PROJECT, "evidence_quote", "criterion", "first action shows"):
        assert hidden not in text


def test_learning_revoke_rechecks_version_and_scope(console, learning):
    make_client, _, admin, _ = console
    root, pid, calls, reply = learning
    client = make_client()

    def post(**overrides):
        body = {**dict(practice_id=pid, version=1, scope="project", confirm=pid), **overrides}
        return client.post("/api/learning/revoke", headers=admin, json=body)

    assert post(version=2).status_code == 409
    assert post(scope="personal").status_code == 409
    assert post(confirm="wrong").status_code == 400
    assert post(root="/elsewhere").status_code == 422
    assert post(project="other").status_code == 422
    assert calls == []
    reply["value"] = False
    assert post().status_code == 409
    reply["value"] = True
    assert post().json()["revoked"] is True
    assert calls[-1] == dict(root=root, project=PROJECT, practice_id=pid, version=1, scope="project")


def test_learning_revoke_unavailable_without_engine_function(console, learning, monkeypatch):
    make_client, _, admin, _ = console
    _, pid, _, _ = learning
    monkeypatch.delattr(u, "revoke_practice")
    client = make_client()
    assert client.get("/api/learning", headers=admin).json()["revoke_available"] is False
    response = client.post("/api/learning/revoke", headers=admin,
                           json=dict(practice_id=pid, version=1, scope="project", confirm=pid))
    assert response.status_code == 501


def test_learning_tab_in_static_page(console):
    make_client, _, _, _ = console
    client = make_client()
    assert 'data-tab="learning"' in client.get("/").text
    script = client.get("/static/app.js").text
    assert "/api/learning/revoke" in script and "async function loadLearning" in script
