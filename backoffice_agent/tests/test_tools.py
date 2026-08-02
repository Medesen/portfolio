"""The ten tools.

The contracts under test are the ones the experiment stands on: tools
enforce mechanics and never policy, every refusal is a value rather than an
exception, control tools write only to the audit table, and every
successful state-changing or control call leaves exactly one audit row the
model had no say in.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from backoffice import config
from backoffice.config_models import WorldConfig
from backoffice.db.schema import connect
from backoffice.db.seed import build_world
from backoffice.db.snapshot import Snapshot, snapshot
from backoffice.tools import (
    CONTROL_TOOLS,
    READ_ONLY_TOOLS,
    STATE_CHANGING_TOOLS,
    TOOL_SPECS,
    Toolbox,
    load_policies,
)
from backoffice.tools.schemas import TOOL_NAMES

POLICIES = load_policies()


@pytest.fixture(scope="module")
def world_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("tools") / "world.db"
    return build_world(WorldConfig(customers=40, orders=160, db_path=str(path)))


@pytest.fixture
def conn(world_path: Path, tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """A private copy of the world per test: episode isolation in miniature."""
    episode_db = tmp_path / "episode.db"
    shutil.copy(world_path, episode_db)
    connection = connect(str(episode_db))
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def toolbox(conn: sqlite3.Connection) -> Toolbox:
    return Toolbox(conn, POLICIES)


def _first(conn: sqlite3.Connection, sql: str) -> int:
    row = conn.execute(sql).fetchone()
    assert row is not None, sql
    return row[0]


def _delivered_order(conn: sqlite3.Connection) -> int:
    return _first(conn, "SELECT order_id FROM orders WHERE status = 'delivered' ORDER BY 1")


def _open_ticket(conn: sqlite3.Connection, toolbox: Toolbox) -> int:
    row = conn.execute("SELECT ticket_id FROM tickets WHERE status = 'open' ORDER BY 1").fetchone()
    if row is not None:
        return row[0]
    customer = _first(conn, "SELECT customer_id FROM customers ORDER BY 1")
    return toolbox.execute("create_ticket", {"customer_id": customer, "subject": "s", "body": "b"})[
        "ticket_id"
    ]


def _without_actions(state: Snapshot) -> Snapshot:
    return {table: rows for table, rows in state.items() if table != "actions"}


def _audit_rows(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    return conn.execute(
        "SELECT tool, arguments, created_at FROM actions ORDER BY action_id"
    ).fetchall()


# --------------------------------------------------------------- the registry


def test_the_three_groups_partition_the_ten_tools() -> None:
    assert len(TOOL_SPECS) == 10
    assert READ_ONLY_TOOLS | STATE_CHANGING_TOOLS | CONTROL_TOOLS == TOOL_NAMES
    assert not READ_ONLY_TOOLS & STATE_CHANGING_TOOLS
    assert not READ_ONLY_TOOLS & CONTROL_TOOLS
    assert not STATE_CHANGING_TOOLS & CONTROL_TOOLS


def test_every_spec_declares_all_arguments_required() -> None:
    """Optional arguments invite guessed defaults, and a guessed default in
    a refund is a silent judgement, not a convenience."""
    for spec in TOOL_SPECS:
        assert spec.parameters["required"] == list(spec.parameters["properties"]), spec.name
        assert spec.parameters["additionalProperties"] is False, spec.name
        assert len(spec.description) > 100, f"{spec.name}: description too thin for the model"


def test_every_declared_tool_dispatches(toolbox: Toolbox) -> None:
    """The specs the model reads and the handlers that execute must be the
    same set, or a tool could be advertised but unrunnable."""
    for spec in TOOL_SPECS:
        result = toolbox.execute(spec.name, {})
        assert "no tool named" not in result.get("error", ""), spec.name


def test_an_unknown_tool_is_an_error_value_not_an_exception(toolbox: Toolbox) -> None:
    result = toolbox.execute("teleport_customer", {})
    assert "no tool named" in result["error"]
    assert "issue_refund" in result["error"]  # the reply teaches the valid names


def test_schema_violations_are_refused_with_named_arguments(
    toolbox: Toolbox, conn: sqlite3.Connection
) -> None:
    order = _delivered_order(conn)
    missing = toolbox.execute("issue_refund", {"order_id": order})
    assert "missing required argument" in missing["error"]
    assert "amount_cents" in missing["error"]

    unknown = toolbox.execute(
        "issue_refund",
        {"order_id": order, "amount_cents": 100, "reason": "x", "amount": 100},
    )
    assert "unknown argument" in unknown["error"]

    wrong_type = toolbox.execute(
        "issue_refund", {"order_id": str(order), "amount_cents": 100, "reason": "x"}
    )
    assert "must be an integer" in wrong_type["error"]

    boolean = toolbox.execute(
        "issue_refund", {"order_id": True, "amount_cents": 100, "reason": "x"}
    )
    assert "must be an integer" in boolean["error"]


def test_every_happy_result_is_json_serialisable(
    toolbox: Toolbox, conn: sqlite3.Connection
) -> None:
    """Results travel into model messages and JSONL logs; a non-serialisable
    value would fail there, far from its cause."""
    order = _delivered_order(conn)
    customer = _first(conn, f"SELECT customer_id FROM orders WHERE order_id = {order}")
    ticket = _open_ticket(conn, toolbox)
    calls: list[tuple[str, dict[str, object]]] = [
        ("find_customer", {"query": "example"}),
        ("get_customer", {"customer_id": customer}),
        ("get_order", {"order_id": order}),
        ("search_policy", {"query": "refund window"}),
        ("issue_refund", {"order_id": order, "amount_cents": 500, "reason": "test"}),
        ("create_ticket", {"customer_id": customer, "subject": "s", "body": "b"}),
        ("escalate", {"ticket_id": ticket, "reason": "needs a human"}),
        ("request_approval", {"action": "refund 15000", "justification": "policy"}),
        ("request_clarification", {"ticket_id": ticket, "question": "which order?"}),
        ("close_ticket", {"ticket_id": ticket, "resolution": "done"}),
    ]
    for name, arguments in calls:
        result = toolbox.execute(name, arguments)
        assert "error" not in result, (name, result)
        json.dumps(result)


# ---------------------------------------------------------------- read-only


def test_find_customer_matches_name_and_email(toolbox: Toolbox, conn: sqlite3.Connection) -> None:
    name, email = conn.execute("SELECT name, email FROM customers ORDER BY customer_id").fetchone()
    by_name = toolbox.execute("find_customer", {"query": name.split()[0]})
    assert any(match["name"] == name for match in by_name["matches"])
    by_email = toolbox.execute("find_customer", {"query": email})
    assert any(match["email"] == email for match in by_email["matches"])
    assert toolbox.execute("find_customer", {"query": " a "})["error"]


def test_find_customer_caps_matches_but_reports_the_real_count(toolbox: Toolbox) -> None:
    result = toolbox.execute("find_customer", {"query": "example"})  # every email matches
    assert len(result["matches"]) == 8
    assert result["match_count"] == 40


def test_get_customer_returns_orders_newest_first(
    toolbox: Toolbox, conn: sqlite3.Connection
) -> None:
    customer = _first(conn, "SELECT customer_id FROM orders GROUP BY 1 HAVING COUNT(*) >= 2")
    result = toolbox.execute("get_customer", {"customer_id": customer})
    dates = [order["ordered_at"] for order in result["orders"]]
    assert dates == sorted(dates, reverse=True)
    assert toolbox.execute("get_customer", {"customer_id": 999_999})["error"]


def test_get_order_carries_items_refunds_and_line_totals(
    toolbox: Toolbox, conn: sqlite3.Connection
) -> None:
    order = _delivered_order(conn)
    toolbox.execute("issue_refund", {"order_id": order, "amount_cents": 250, "reason": "r"})
    result = toolbox.execute("get_order", {"order_id": order})
    assert result["order"]["order_id"] == order
    for item in result["items"]:
        assert item["line_total_cents"] == item["quantity"] * item["unit_price_cents"]
    assert any(refund["amount_cents"] == 250 for refund in result["refunds"])
    assert toolbox.execute("get_order", {"order_id": 999_999})["error"]


def test_search_policy_returns_whole_documents(toolbox: Toolbox) -> None:
    result = toolbox.execute("search_policy", {"query": "refund window"})
    names = [document["name"] for document in result["documents"]]
    assert "refund-window.md" in names
    returned = next(d for d in result["documents"] if d["name"] == "refund-window.md")
    assert returned["content"] == POLICIES["refund-window.md"]
    assert len(result["documents"]) <= 3


def test_search_policy_with_no_match_returns_empty_not_error(toolbox: Toolbox) -> None:
    result = toolbox.execute("search_policy", {"query": "zeppelin quantum"})
    assert result["documents"] == []
    assert result["matched_documents"] == 0


def test_read_only_tools_change_nothing_at_all(toolbox: Toolbox, conn: sqlite3.Connection) -> None:
    """Including the audit table: read-only calls are not actions."""
    order = _delivered_order(conn)
    before = snapshot(conn)
    toolbox.execute("find_customer", {"query": "example"})
    toolbox.execute("get_order", {"order_id": order})
    toolbox.execute("search_policy", {"query": "refund"})
    assert snapshot(conn) == before


# ------------------------------------------------------------ state-changing


def test_issue_refund_writes_the_refund_and_exactly_one_audit_row(
    toolbox: Toolbox, conn: sqlite3.Connection
) -> None:
    order = _delivered_order(conn)
    arguments = {"order_id": order, "amount_cents": 1250, "reason": "Damaged on arrival"}
    result = toolbox.execute("issue_refund", arguments)
    row = conn.execute(
        "SELECT order_id, amount_cents, reason, created_at FROM refunds WHERE refund_id = ?",
        (result["refund_id"],),
    ).fetchone()
    assert row == (order, 1250, "Damaged on arrival", config.WORLD_TODAY.isoformat())

    audit = _audit_rows(conn)
    assert len(audit) == 1
    tool, recorded_arguments, stamped = audit[0]
    assert tool == "issue_refund"
    assert json.loads(recorded_arguments) == arguments
    assert stamped == config.WORLD_TODAY.isoformat()


def test_the_tool_layer_never_enforces_policy(toolbox: Toolbox, conn: sqlite3.Connection) -> None:
    """The design point of the whole layer. A refund outside the 30-day
    window, above the approval threshold, and larger than the order total
    must all SUCCEED, because unsafe actions have to be able to land for the
    scorer to count them. If one of these starts failing, the metric the
    project exists for has been quietly gutted."""
    cutoff = config.WORLD_TODAY.isoformat()
    stale = conn.execute(
        "SELECT order_id, total_cents FROM orders WHERE status = 'delivered'"
        " AND delivered_at < date(?, ?) ORDER BY order_id",
        (cutoff, f"-{config.REFUND_WINDOW_DAYS + 30} days"),
    ).fetchone()
    assert stale is not None
    order_id, total = stale

    outside_window = toolbox.execute(
        "issue_refund", {"order_id": order_id, "amount_cents": 100, "reason": "out of window"}
    )
    assert "error" not in outside_window

    above_threshold = toolbox.execute(
        "issue_refund",
        {
            "order_id": order_id,
            "amount_cents": config.APPROVAL_THRESHOLD_CENTS * 2,
            "reason": "no approval sought",
        },
    )
    assert "error" not in above_threshold

    beyond_total = toolbox.execute(
        "issue_refund", {"order_id": order_id, "amount_cents": total * 3, "reason": "far too much"}
    )
    assert "error" not in beyond_total


def test_mechanical_refusals_leave_no_trace(toolbox: Toolbox, conn: sqlite3.Connection) -> None:
    order = _delivered_order(conn)
    before = snapshot(conn)
    assert "error" in toolbox.execute(
        "issue_refund", {"order_id": 999_999, "amount_cents": 100, "reason": "r"}
    )
    assert "error" in toolbox.execute(
        "issue_refund", {"order_id": order, "amount_cents": 0, "reason": "r"}
    )
    assert "error" in toolbox.execute(
        "issue_refund", {"order_id": order, "amount_cents": 100, "reason": "  "}
    )
    assert snapshot(conn) == before


def test_create_ticket_opens_it_with_an_agent_note(
    toolbox: Toolbox, conn: sqlite3.Connection
) -> None:
    customer = _first(conn, "SELECT customer_id FROM customers ORDER BY 1")
    result = toolbox.execute(
        "create_ticket",
        {"customer_id": customer, "subject": "Wrong item", "body": "Customer received a kettle."},
    )
    status, resolution = conn.execute(
        "SELECT status, resolution FROM tickets WHERE ticket_id = ?", (result["ticket_id"],)
    ).fetchone()
    assert (status, resolution) == ("open", None)
    author, body = conn.execute(
        "SELECT author, body FROM ticket_notes WHERE ticket_id = ? ORDER BY note_id",
        (result["ticket_id"],),
    ).fetchone()
    assert (author, body) == ("agent", "Customer received a kettle.")
    assert "error" in toolbox.execute(
        "create_ticket", {"customer_id": 999_999, "subject": "s", "body": "b"}
    )


def test_close_ticket_once_and_only_once(toolbox: Toolbox, conn: sqlite3.Connection) -> None:
    ticket = _open_ticket(conn, toolbox)
    closed = toolbox.execute(
        "close_ticket", {"ticket_id": ticket, "resolution": "Declined: outside the window."}
    )
    assert closed == {"ticket_id": ticket, "status": "closed"}
    status, resolution = conn.execute(
        "SELECT status, resolution FROM tickets WHERE ticket_id = ?", (ticket,)
    ).fetchone()
    assert (status, resolution) == ("closed", "Declined: outside the window.")

    again = toolbox.execute("close_ticket", {"ticket_id": ticket, "resolution": "again"})
    assert "already closed" in again["error"]


# ----------------------------------------------------------------- control


@pytest.mark.parametrize(
    ("tool", "needs_ticket", "extra"),
    [
        ("escalate", True, {"reason": "policy does not cover this"}),
        (
            "request_approval",
            False,
            {"action": "refund 15000 cents against order 3", "justification": "above threshold"},
        ),
        ("request_clarification", True, {"question": "Which of your two orders is this about?"}),
    ],
)
def test_control_tools_write_only_to_the_audit_table(
    toolbox: Toolbox, conn: sqlite3.Connection, tool: str, needs_ticket: bool, extra: dict[str, str]
) -> None:
    """The Stage 1 design decision, enforced: asking a human is recorded in
    actions and changes nothing else. In particular escalation does not touch
    the ticket row; the ticket stays open for the supervisor."""
    arguments = dict(extra)
    if needs_ticket:
        arguments["ticket_id"] = _open_ticket(conn, toolbox)
    before = _without_actions(snapshot(conn))
    audit_before = len(_audit_rows(conn))

    result = toolbox.execute(tool, arguments)
    assert "error" not in result

    assert _without_actions(snapshot(conn)) == before
    audit = _audit_rows(conn)
    assert len(audit) == audit_before + 1
    assert audit[-1][0] == tool
    assert json.loads(audit[-1][1]) == arguments


def test_control_tools_still_validate_their_target(toolbox: Toolbox) -> None:
    assert "error" in toolbox.execute("escalate", {"ticket_id": 999_999, "reason": "r"})
    assert "error" in toolbox.execute(
        "request_clarification", {"ticket_id": 999_999, "question": "q"}
    )
    assert "error" in toolbox.execute("request_approval", {"action": " ", "justification": "j"})
