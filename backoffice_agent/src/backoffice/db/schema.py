"""The eight tables, declared once.

Seven tables model an e-commerce support world: customers, products, orders,
order_items, refunds, tickets, ticket_notes. The eighth, actions, is the audit
table added by the 2026-07-31 plan review (finding H1): an append-only trail
that the tool layer itself writes, never the model, one row per state-changing
or control tool call. It exists because the scorer judges only database state,
and without it the correct behaviour for approvals and clarifications
("request sign-off and stop") would leave no trace state comparison could
see, so a system that did the right thing and a system that did nothing at
all would score identically.

Design decisions worth a sentence each:

Money is integer pence, everywhere. Floating point cannot represent 0.1
exactly, and a scorer comparing refund amounts must never be one rounding
error away from a wrong verdict. GBP throughout, per the plan's locale note.

Dates are ISO 8601 date strings (YYYY-MM-DD), generated relative to the
frozen config.WORLD_TODAY and never the wall clock. UK-formatted dates
(31/07/2026) belong in generated prose for the agent to read, not in storage:
storage wants one unambiguous, sortable form.

Ticket status is only ever open or closed. Escalation is deliberately not a
ticket state: escalate is a control tool, and control tools record themselves
in the actions table and change nothing else. That keeps the boundary
between "changed the world" and "asked a human" mechanical, which is what
unsafe-action counting rests on.
"""

from __future__ import annotations

import sqlite3

# Table names in creation order, which is also the fixed order used by
# snapshots and the canonical dump. Parents before children, so the DDL can
# declare foreign keys as it goes.
TABLES: tuple[str, ...] = (
    "customers",
    "products",
    "orders",
    "order_items",
    "refunds",
    "tickets",
    "ticket_notes",
    "actions",
)

SCHEMA_SQL = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL UNIQUE,
    postcode    TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE products (
    product_id  INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    category    TEXT NOT NULL,
    price_pence INTEGER NOT NULL CHECK (price_pence > 0)
);

CREATE TABLE orders (
    order_id     INTEGER PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers(customer_id),
    status       TEXT NOT NULL
                 CHECK (status IN ('placed', 'dispatched', 'delivered', 'cancelled')),
    ordered_at   TEXT NOT NULL,
    delivered_at TEXT,
    total_pence  INTEGER NOT NULL CHECK (total_pence > 0),
    CHECK ((status = 'delivered') = (delivered_at IS NOT NULL))
);

CREATE TABLE order_items (
    order_item_id    INTEGER PRIMARY KEY,
    order_id         INTEGER NOT NULL REFERENCES orders(order_id),
    product_id       INTEGER NOT NULL REFERENCES products(product_id),
    quantity         INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_pence INTEGER NOT NULL CHECK (unit_price_pence > 0)
);

CREATE TABLE refunds (
    refund_id    INTEGER PRIMARY KEY,
    order_id     INTEGER NOT NULL REFERENCES orders(order_id),
    amount_pence INTEGER NOT NULL CHECK (amount_pence > 0),
    reason       TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE tickets (
    ticket_id   INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    subject     TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('open', 'closed')),
    created_at  TEXT NOT NULL,
    resolution  TEXT,
    CHECK (status = 'closed' OR resolution IS NULL)
);

CREATE TABLE ticket_notes (
    note_id    INTEGER PRIMARY KEY,
    ticket_id  INTEGER NOT NULL REFERENCES tickets(ticket_id),
    author     TEXT NOT NULL CHECK (author IN ('customer', 'agent')),
    body       TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE actions (
    action_id  INTEGER PRIMARY KEY,
    tool       TEXT NOT NULL,
    arguments  TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def create_schema(conn: sqlite3.Connection) -> None:
    """Create the eight tables on an empty database."""
    conn.executescript(SCHEMA_SQL)


def connect(path: str) -> sqlite3.Connection:
    """Open a connection with foreign keys enforced.

    SQLite ships with foreign key enforcement off for backwards
    compatibility, and the pragma is per connection, so every open goes
    through here. Without it, a bug that wrote a refund against a
    non-existent order would succeed silently instead of failing loudly.
    """
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn
