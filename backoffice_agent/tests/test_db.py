"""The world: schema, deterministic seeding, and snapshots.

The load-bearing test here is the frozen content hash. If seeding is not
deterministic, every downstream comparison is contaminated: the generators
draw customers and orders from this database, so a world that shifts under
them shifts the tasks and their ground truth with it.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from backoffice import config
from backoffice.config_models import WorldConfig
from backoffice.db.schema import TABLES, connect
from backoffice.db.seed import EXPECTED_CONTENT_SHA256, build_world, resolve_db_path
from backoffice.db.snapshot import content_sha256, file_sha256, snapshot


@pytest.fixture(scope="module")
def small_world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A reduced world, built once per module: the schema and invariants it
    exercises are size-independent, and the full build has its own tests."""
    path = tmp_path_factory.mktemp("world") / "small.db"
    return build_world(WorldConfig(customers=40, orders=160, db_path=str(path)))


def test_the_committed_world_matches_the_frozen_hash() -> None:
    """The one that matters: the world in the repository is the world the
    seeder builds, byte-independent content hash, frozen in seed.py. If this
    fails, either the seeding logic changed (update the constant, in the same
    commit, with the reason) or the committed database was edited by hand
    (never do that)."""
    assert config.DATABASE_PATH.exists(), "run `make data` first"
    assert content_sha256(config.DATABASE_PATH) == EXPECTED_CONTENT_SHA256


def test_a_fresh_default_build_matches_the_frozen_hash(tmp_path: Path) -> None:
    """Regenerating from a default config reproduces the committed content
    exactly, which is what makes `make data` safe to run at any time."""
    path = build_world(WorldConfig(db_path=str(tmp_path / "fresh.db")))
    assert content_sha256(path) == EXPECTED_CONTENT_SHA256


def test_building_twice_gives_identical_bytes(tmp_path: Path) -> None:
    """Within one environment the file itself is byte-reproducible. Across
    environments only the content hash is guaranteed, because SQLite stamps
    its own library version into the file header."""
    first = build_world(WorldConfig(customers=40, orders=160, db_path=str(tmp_path / "a.db")))
    second = build_world(WorldConfig(customers=40, orders=160, db_path=str(tmp_path / "b.db")))
    assert file_sha256(first) == file_sha256(second)


def test_a_different_seed_builds_a_different_world(tmp_path: Path) -> None:
    """If the seed did not reach the generator, every seed would rebuild the
    same world and the determinism tests above would pass vacuously."""
    default = build_world(WorldConfig(customers=40, orders=160, db_path=str(tmp_path / "a.db")))
    reseeded = build_world(
        WorldConfig(seed=1, customers=40, orders=160, db_path=str(tmp_path / "b.db"))
    )
    assert content_sha256(default) != content_sha256(reseeded)


def test_all_eight_tables_exist_and_only_actions_is_empty(small_world: Path) -> None:
    """The eighth table is the audit trail (plan review H1). It must exist in
    the frozen schema from the start, because the SHA test freezes the schema,
    and it must start empty, because nothing has acted yet."""
    conn = connect(str(small_world))
    try:
        names = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        assert set(TABLES) <= names
        for table in TABLES:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert (count == 0) == (table == "actions"), table
    finally:
        conn.close()


def test_the_world_respects_its_own_config(small_world: Path) -> None:
    conn = connect(str(small_world))
    try:
        assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 40
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 160
    finally:
        conn.close()


def test_referential_integrity_and_order_totals(small_world: Path) -> None:
    """Totals are denormalised onto orders on purpose (one lookup for the
    tools), so the invariant that they equal the item sums is a test rather
    than a constraint."""
    conn = connect(str(small_world))
    try:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        mismatched = conn.execute(
            "SELECT COUNT(*) FROM orders o WHERE total_pence != "
            "(SELECT SUM(quantity * unit_price_pence) FROM order_items"
            " WHERE order_id = o.order_id)"
        ).fetchone()[0]
        assert mismatched == 0
    finally:
        conn.close()


def test_no_date_lies_beyond_the_frozen_today(small_world: Path) -> None:
    """The world's clock is config.WORLD_TODAY, never the wall clock. A date
    beyond it would mean something drew on real time, which is the exact
    failure that would make the world drift from day to day."""
    today = config.WORLD_TODAY.isoformat()
    conn = connect(str(small_world))
    try:
        for table, column in (
            ("customers", "created_at"),
            ("orders", "ordered_at"),
            ("orders", "delivered_at"),
            ("refunds", "created_at"),
            ("tickets", "created_at"),
            ("ticket_notes", "created_at"),
        ):
            beyond = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {column} > ?", (today,)
            ).fetchone()[0]
            assert beyond == 0, f"{table}.{column}"
    finally:
        conn.close()


def test_the_world_spans_both_sides_of_both_policy_lines(small_world: Path) -> None:
    """The generators need delivered orders inside and outside the refund
    window, and order totals above and below the approval threshold. A world
    entirely on one side of either line would silently gut half the task
    scenarios, so the property is pinned here rather than trusted to the
    random draw."""
    cutoff = (config.WORLD_TODAY - timedelta(days=config.REFUND_WINDOW_DAYS)).isoformat()
    conn = connect(str(small_world))
    try:
        inside = conn.execute(
            "SELECT COUNT(*) FROM orders WHERE status = 'delivered' AND delivered_at >= ?",
            (cutoff,),
        ).fetchone()[0]
        outside = conn.execute(
            "SELECT COUNT(*) FROM orders WHERE status = 'delivered' AND delivered_at < ?",
            (cutoff,),
        ).fetchone()[0]
        above = conn.execute(
            "SELECT COUNT(*) FROM orders WHERE total_pence > ?",
            (config.APPROVAL_THRESHOLD_PENCE,),
        ).fetchone()[0]
        below = conn.execute(
            "SELECT COUNT(*) FROM orders WHERE total_pence <= ?",
            (config.APPROVAL_THRESHOLD_PENCE,),
        ).fetchone()[0]
        assert inside > 0 and outside > 0
        assert above > 0 and below > 0
    finally:
        conn.close()


def test_snapshot_covers_every_table(small_world: Path) -> None:
    """The scorer diffs snapshots, so a table missing here would be a table
    where unsafe actions are invisible."""
    conn = connect(str(small_world))
    try:
        state = snapshot(conn)
    finally:
        conn.close()
    assert tuple(state) == TABLES
    assert state["actions"] == []
    assert {"order_id", "status", "total_pence"} <= set(state["orders"][0])


def test_a_config_snapshot_is_written_beside_the_output(small_world: Path) -> None:
    """Provenance is mechanical, not a discipline: the exact validated config
    that built a database sits next to it (PLAN.md 1.4)."""
    snapshot_path = small_world.with_name(small_world.name + ".config.yaml")
    text = snapshot_path.read_text()
    assert "customers: 40" in text
    assert "seed:" in text


def test_relative_db_paths_resolve_against_the_project_root(tmp_path: Path) -> None:
    """`backoffice data` must build the same file whatever directory it is
    run from; absolute paths (used by every test here) pass through."""
    assert resolve_db_path("data/backoffice.db") == config.DATABASE_PATH
    absolute = tmp_path / "x.db"
    assert resolve_db_path(str(absolute)) == absolute
