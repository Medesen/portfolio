"""Shared rendering for the contexts the systems are handed.

S0's dump and S1's decide-call context both contain the ticket, the
customer's record and the full order detail, and both must render that
shared data identically, byte for byte. The plan's discipline (Stage 5):
a rendering difference between arms could masquerade as a control-flow
difference, and control flow is the one thing the experiment varies. So
the shared pieces live here, used by both, rather than being maintained
in parallel and trusted to stay equal.
"""

from __future__ import annotations

import json
import sqlite3


def as_json(value: object) -> str:
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False)


# Section headers shared verbatim by S0's dump and S1's context. The
# policy section is deliberately NOT here: its heading differs between the
# arms because its content does, and that difference is the experiment.
CUSTOMER_SECTION = "== The customer's record and order list (as get_customer returns it) =="
ORDERS_SECTION = "== Full detail of each order (as get_order returns it) =="


def ticket_block(conn: sqlite3.Connection, task: dict, customer: dict) -> str:
    """The inbound ticket, rendered by the harness.

    No tool reads tickets; the ticket is every system's shared starting
    point, so the harness renders it the same way for all of them.
    """
    ticket = conn.execute(
        "SELECT subject, status, created_at FROM tickets WHERE ticket_id = ?",
        (task["ticket_id"],),
    ).fetchone()
    return f"""== The open ticket ==
ticket_id: {task["ticket_id"]}
opened: {ticket[2]}
status: {ticket[1]}
subject: {ticket[0]}
from: {customer["name"]} (customer_id {customer["customer_id"]})
message:
{task["request"]}"""
