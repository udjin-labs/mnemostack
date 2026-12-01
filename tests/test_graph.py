"""Integration tests for GraphStore — requires live Memgraph/Neo4j on bolt://localhost:7687.

Uses a test-specific node label to avoid polluting production data.
All tests clean up after themselves.
"""

import uuid
from unittest.mock import MagicMock

import pytest

from mnemostack.graph import GraphStore

TEST_LABEL = "MnemoTestEntity"


def _skip_if_no_memgraph():
    """Skip graph tests if Memgraph is unreachable."""
    try:
        store = GraphStore()
        ok, _ = store.health_check()
        store.close()
        if not ok:
            pytest.skip("Memgraph not available")
    except Exception:
        pytest.skip("Memgraph not available")


@pytest.fixture
def store():
    _skip_if_no_memgraph()
    s = GraphStore()
    # Run each test in unique namespace to avoid conflicts
    ns = uuid.uuid4().hex[:8]
    yield s, ns
    # Cleanup: delete only nodes created by this test
    with s.driver.session() as session:
        session.run(
            f"MATCH (n:{TEST_LABEL}) WHERE n.name STARTS WITH $ns DETACH DELETE n",
            ns=ns,
        )
    s.close()


def test_health_check(store):
    s, _ns = store
    ok, msg = s.health_check()
    assert ok
    assert "ok" in msg.lower()


def test_add_and_query_triple(store):
    s, ns = store
    subj = f"{ns}-alice"
    obj = f"{ns}-project-x"
    s.add_triple(
        subj,
        "WORKS_ON",
        obj,
        valid_from="2024-01-01",
        subject_label=TEST_LABEL,
        obj_label=TEST_LABEL,
    )
    triples = s.query_triples(subject=subj)
    assert len(triples) == 1
    t = triples[0]
    assert t.subject == subj
    assert t.obj == obj
    assert t.predicate == "WORKS_ON"
    assert t.valid_from == "2024-01-01"
    assert t.valid_until == "current"


def test_invalidate(store):
    s, ns = store
    subj = f"{ns}-bob"
    obj = f"{ns}-project-y"
    s.add_triple(
        subj,
        "WORKS_ON",
        obj,
        valid_from="2024-01-01",
        subject_label=TEST_LABEL,
        obj_label=TEST_LABEL,
    )
    n = s.invalidate(subj, "WORKS_ON", obj, ended="2024-06-30")
    assert n == 1
    triples = s.query_triples(subject=subj)
    assert triples[0].valid_until == "2024-06-30"


def test_point_in_time_query(store):
    s, ns = store
    subj = f"{ns}-carol"
    o1 = f"{ns}-team-A"
    o2 = f"{ns}-team-B"
    # Carol was in team-A from Jan to June, then team-B from July
    s.add_triple(
        subj,
        "MEMBER_OF",
        o1,
        valid_from="2024-01-01",
        valid_until="2024-06-30",
        subject_label=TEST_LABEL,
        obj_label=TEST_LABEL,
    )
    s.add_triple(
        subj,
        "MEMBER_OF",
        o2,
        valid_from="2024-07-01",
        subject_label=TEST_LABEL,
        obj_label=TEST_LABEL,
    )

    # Query as of March 2024 → should only find team-A
    march = s.query_triples(subject=subj, as_of="2024-03-15")
    assert len(march) == 1
    assert march[0].obj == o1

    # Query as of August 2024 → should only find team-B
    august = s.query_triples(subject=subj, as_of="2024-08-15")
    assert len(august) == 1
    assert august[0].obj == o2


def test_filter_by_predicate(store):
    s, ns = store
    subj = f"{ns}-dave"
    s.add_triple(subj, "LIKES", f"{ns}-pizza", subject_label=TEST_LABEL, obj_label=TEST_LABEL)
    s.add_triple(subj, "WORKS_ON", f"{ns}-project", subject_label=TEST_LABEL, obj_label=TEST_LABEL)

    likes = s.query_triples(subject=subj, predicate="LIKES")
    assert len(likes) == 1
    assert likes[0].obj.endswith("pizza")

    works = s.query_triples(subject=subj, predicate="WORKS_ON")
    assert len(works) == 1
    assert works[0].obj.endswith("project")


def test_neighbors(store):
    s, ns = store
    subj = f"{ns}-eve"
    for i in range(5):
        s.add_triple(
            subj, "KNOWS", f"{ns}-person-{i}", subject_label=TEST_LABEL, obj_label=TEST_LABEL
        )
    nbrs = s.neighbors(subj)
    assert len(nbrs) == 5


def test_safe_label_sanitization():
    """Unit test — no DB needed."""
    assert GraphStore._safe_label("Person") == "Person"
    assert GraphStore._safe_label("has space") == "has_space"
    assert GraphStore._safe_label("123name") == "Node"
    assert GraphStore._safe_label("") == "Node"


def test_safe_rel_sanitization():
    """Unit test — no DB needed."""
    assert GraphStore._safe_rel("works_on") == "WORKS_ON"
    assert GraphStore._safe_rel("has space") == "HAS_SPACE"
    assert GraphStore._safe_rel("knows-well") == "KNOWS_WELL"


def test_context_manager(store):
    s, _ns = store
    # Test that __enter__/__exit__ exist
    with GraphStore() as gs:
        ok, _ = gs.health_check()
        assert ok


def test_backfill_current_markers_uses_explicit_current_marker():
    store = GraphStore.__new__(GraphStore)
    store.database = None

    node_rec = {"n": 2}
    rel_rec = {"n": 3}
    session = MagicMock()
    session.run.side_effect = [
        MagicMock(single=MagicMock(return_value=node_rec)),
        MagicMock(single=MagicMock(return_value=rel_rec)),
    ]
    session.__enter__ = MagicMock(return_value=session)
    session.__exit__ = MagicMock(return_value=False)
    driver = MagicMock()
    driver.session.return_value = session
    store.driver = driver

    counts = store.backfill_current_markers()

    assert counts == {"nodes": 2, "relationships": 3}
    cypher = " ".join(call.args[0] for call in session.run.call_args_list)
    assert "SET n.valid_until = 'current'" in cypher
    assert "SET r.valid_until = 'current'" in cypher


def test_tenant_isolation_live(store):
    """Two tenants writing the same (s,p,o) stay isolated on real Memgraph."""
    s, ns = store
    subj = f"{ns}-shared"
    obj = f"{ns}-thing"
    for t in (f"{ns}-A", f"{ns}-B"):
        s.add_triple(
            subj, "OWNS", obj, subject_label=TEST_LABEL, obj_label=TEST_LABEL, tenant=t
        )
    # A scoped read sees only its own tenant's fact...
    a = s.query_triples(subject=subj, tenant=f"{ns}-A")
    assert len(a) == 1
    # ...an unrelated tenant sees nothing...
    assert s.query_triples(subject=subj, tenant=f"{ns}-C") == []
    # ...and an unscoped read sees both distinct (name, tenant) nodes.
    assert len(s.query_triples(subject=subj)) == 2

    # invalidate is tenant-guarded: closing A's edge leaves B's open.
    assert s.invalidate(subj, "OWNS", obj, ended="2024-06-30", tenant=f"{ns}-A") == 1
    assert s.query_triples(subject=subj, tenant=f"{ns}-A")[0].valid_until == "2024-06-30"
    assert s.query_triples(subject=subj, tenant=f"{ns}-B")[0].valid_until == "current"


@pytest.mark.parametrize("tenant_suffix", [None, "A"])
def test_keep_closed_and_restore_live(store, tenant_suffix):
    s, ns = store
    subject, obj = f"{ns}-alice", f"{ns}-project"
    tenant = f"{ns}-{tenant_suffix}" if tenant_suffix else None
    fact = dict(
        subject=subject, predicate="OWNS", obj=obj, subject_label=TEST_LABEL,
        obj_label=TEST_LABEL, tenant=tenant,
    )
    assert s.add_triple(**fact, keep_closed=True, properties={"revision": 1}) is False
    assert s.add_triple(
        **fact, keep_closed=True, properties={"revision": 2}, valid_until="2026-01-01",
    ) is False
    for end in (None, "2027-01-01"):
        assert s.add_triple(
            **fact, keep_closed=True, properties={"revision": 3}, valid_until=end,
        ) is True
    (closed,) = s.query_triples(subject=subject, tenant=tenant)
    assert (closed.valid_until, closed.properties["revision"]) == ("2026-01-01", 2)
    assert s.add_triple(**fact, keep_closed=False) is None
    (reopened,) = s.query_triples(subject=subject, tenant=tenant)
    assert reopened.valid_until == "current"


def test_keep_closed_batch_and_tenant_isolation_live(store):
    s, ns = store
    subject, obj = f"{ns}-alice", f"{ns}-project"
    fact = dict(
        subject=subject, predicate="OWNS", obj=obj,
        subject_label=TEST_LABEL, obj_label=TEST_LABEL,
    )
    a, b = f"{ns}-A", f"{ns}-B"
    s.add_triple(**fact, tenant=a, valid_until="2026-01-01")
    s.add_triple(**fact, tenant=b, valid_until="2026-02-01")
    kept = []
    assert s.add_triples(
        [
            dict(fact, keep_closed=True),
            dict(fact, tenant=a, keep_closed=True),
            dict(fact, tenant=b, keep_closed=False),
        ],
        kept_closed=kept,
    ) == [None, None, None]
    assert kept == [False, True, False]
    assert s.query_triples(subject=subject, tenant=a)[0].valid_until == "2026-01-01"
    assert s.query_triples(subject=subject, tenant=b)[0].valid_until == "current"


def test_keep_closed_handles_multiple_matched_edges_live(store):
    s, ns = store
    subject, obj = f"{ns}-alice", f"{ns}-project"
    fact = dict(
        subject=subject, predicate="OWNS", obj=obj, subject_label=TEST_LABEL, obj_label=TEST_LABEL,
    )
    s.add_triple(**fact, valid_until="2026-01-01")
    with s.driver.session() as session:
        session.run(
            f"MATCH (s:{TEST_LABEL} {{name: $subject}}), (o:{TEST_LABEL} {{name: $obj}}) "
            "CREATE (s)-[:OWNS]->(o)",
            subject=subject, obj=obj,
        ).consume()
    assert s.add_triple(**fact, keep_closed=True, valid_until="2026-02-01") is True
    assert sorted(
        t.valid_until for t in s.query_triples(subject=subject)
    ) == ["2026-01-01", "2026-02-01"]
