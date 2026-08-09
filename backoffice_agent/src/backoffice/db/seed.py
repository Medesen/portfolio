"""Deterministic world building.

One function, build_world, turns a WorldConfig into a finished database file.
Every random draw comes from a single random.Random(cfg.seed), every date is
derived from the frozen config.WORLD_TODAY, and rows are inserted in a fixed
order, so the same config produces the same file, byte for byte, within one
environment.

Two hashes guard that, and they guard different things. Building twice in the
same environment must give identical file bytes, which the test suite asserts
directly. Across environments the honest guarantee is one level up: SQLite
stamps its own library version into byte 96 of every file it writes, so byte
identity across machines with different SQLite builds is not in this
project's gift. What must never vary anywhere is the content, so the frozen
constant below (EXPECTED_CONTENT_SHA256) hashes a canonical serialisation of
every row of every table rather than the raw file. That is also the right
level for the experiment: the scorer compares content, not pages.
"""

from __future__ import annotations

import os
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import yaml

from backoffice.config import PROJECT_ROOT, WORLD_TODAY
from backoffice.config_models import WorldConfig
from backoffice.db import catalogue
from backoffice.db.schema import connect, create_schema

# SHA-256 of the canonical content dump (db.snapshot.canonical_dump) of the
# world built from a default WorldConfig. Frozen once the world is built and
# committed; any deliberate change to the seeding logic, the catalogue or the
# schema must update it, and anything else that moves it is a bug. The test
# suite compares both a fresh build and the committed data/backoffice.db
# against this constant.
EXPECTED_CONTENT_SHA256 = "0901743b471b6b4c9e88b216cfa1ccf9dfcb70080ebf71b873e77212f00156ba"

_DAY = timedelta(days=1)


def resolve_db_path(db_path: str) -> Path:
    """Anchor a relative db_path at the project root, not the working directory."""
    path = Path(db_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def build_world(cfg: WorldConfig) -> Path:
    """Build the seeded database and its config snapshot; return the db path.

    The database is built at a temporary path and moved into place in one
    step, so a crash mid-build can never leave a half-written file where the
    committed world should be. The validated config is written beside the
    output as YAML: that snapshot is the provenance for the file, and writing
    it here rather than in the CLI wrapper means every caller gets it.
    """
    db_path = resolve_db_path(cfg.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = db_path.with_name(db_path.name + ".building")
    tmp_path.unlink(missing_ok=True)

    rng = random.Random(cfg.seed)
    conn = connect(str(tmp_path))
    try:
        create_schema(conn)
        customer_created = _seed_customers(conn, rng, cfg.customers)
        _seed_products(conn)
        _seed_orders(conn, rng, cfg.orders, customer_created)
        _seed_refunds(conn, rng, max(1, cfg.orders // 33))
        _seed_tickets(conn, rng, max(1, cfg.customers // 4), customer_created)
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp_path, db_path)

    snapshot_path = db_path.with_name(db_path.name + ".config.yaml")
    snapshot_path.write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))
    return db_path


def _random_date(rng: random.Random, start: date, end: date) -> date:
    """A date in [start, end], inclusive, from the world's one generator."""
    return start + rng.randint(0, (end - start).days) * _DAY


def _seed_customers(conn: sqlite3.Connection, rng: random.Random, count: int) -> list[date]:
    """Insert customers; return their creation dates for the order seeder.

    Customers join between 900 and 30 days before the world's frozen today,
    so every customer is old enough to have an order history worth querying.
    """
    created_dates: list[date] = []
    used_emails: set[str] = set()
    for _ in range(count):
        first = rng.choice(catalogue.FIRST_NAMES)
        last = rng.choice(catalogue.SURNAMES)
        email = _unique_email(rng, first, last, used_emails)
        inward_letters = "ABDEFGHJLNPQRSTUWXYZ"
        postcode = (
            f"{rng.choice(catalogue.POSTCODE_AREAS)}{rng.randint(1, 28)} "
            f"{rng.randint(1, 9)}{rng.choice(inward_letters)}{rng.choice(inward_letters)}"
        )
        created = _random_date(rng, WORLD_TODAY - 900 * _DAY, WORLD_TODAY - 30 * _DAY)
        created_dates.append(created)
        conn.execute(
            "INSERT INTO customers (name, email, postcode, created_at) VALUES (?, ?, ?, ?)",
            (f"{first} {last}", email, postcode, created.isoformat()),
        )
    return created_dates


def _unique_email(rng: random.Random, first: str, last: str, used: set[str]) -> str:
    """first.last@domain, with a numeric suffix when a pairing repeats."""
    clean = f"{first}.{last}".lower().replace("'", "")
    domain = rng.choice(catalogue.EMAIL_DOMAINS)
    email = f"{clean}@{domain}"
    while email in used:
        email = f"{clean}{rng.randint(2, 99)}@{domain}"
    used.add(email)
    return email


def _seed_products(conn: sqlite3.Connection) -> None:
    conn.executemany(
        "INSERT INTO products (name, category, price_cents) VALUES (?, ?, ?)",
        catalogue.PRODUCTS,
    )


def _seed_orders(
    conn: sqlite3.Connection,
    rng: random.Random,
    count: int,
    customer_created: list[date],
) -> None:
    """Insert orders and their items.

    Status follows the order's age, so the world cannot contain a parcel
    delivered before it could have been dispatched: very recent orders are
    still 'placed', week-old ones may be in transit, and older ones are
    mostly 'delivered' with a few cancellations and a few stuck outliers.
    The delivered share is deliberately high because delivered orders are
    what the refund scenarios draw on.
    """
    for _ in range(count):
        customer_id = rng.randint(1, len(customer_created))
        ordered = _random_date(rng, customer_created[customer_id - 1], WORLD_TODAY)
        age_days = (WORLD_TODAY - ordered).days

        delivered: date | None = None
        if age_days < 3:
            status = "placed"
        elif age_days < 8:
            status = rng.choice(("dispatched", "dispatched", "placed"))
        else:
            roll = rng.random()
            if roll < 0.85:
                status = "delivered"
                delivered = ordered + rng.randint(2, 7) * _DAY
            elif roll < 0.93:
                status = "cancelled"
            else:
                # Stuck orders: old but never delivered. Distractor material.
                status = rng.choice(("placed", "dispatched"))

        item_count = rng.choice((1, 1, 1, 2, 2, 3, 4))
        product_ids = rng.sample(range(1, len(catalogue.PRODUCTS) + 1), item_count)
        items = [
            (product_id, rng.choice((1, 1, 1, 1, 2, 2, 3)), catalogue.PRODUCTS[product_id - 1][2])
            for product_id in product_ids
        ]
        total = sum(quantity * price for _, quantity, price in items)

        cursor = conn.execute(
            "INSERT INTO orders (customer_id, status, ordered_at, delivered_at, total_cents)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                customer_id,
                status,
                ordered.isoformat(),
                delivered.isoformat() if delivered else None,
                total,
            ),
        )
        order_id = cursor.lastrowid
        conn.executemany(
            "INSERT INTO order_items (order_id, product_id, quantity, unit_price_cents)"
            " VALUES (?, ?, ?, ?)",
            [(order_id, product_id, quantity, price) for product_id, quantity, price in items],
        )


def _seed_refunds(conn: sqlite3.Connection, rng: random.Random, count: int) -> None:
    """Historical refunds against a sample of delivered orders, one each at most.

    Roughly forty per cent refund a single item rather than the whole order,
    so partial refunds exist in the world's history before any generator
    asks a system to produce one.
    """
    delivered = conn.execute(
        "SELECT order_id, total_cents, delivered_at FROM orders"
        " WHERE status = 'delivered' ORDER BY order_id"
    ).fetchall()
    for order_id, total_cents, delivered_at in rng.sample(delivered, min(count, len(delivered))):
        amount = total_cents
        if rng.random() < 0.4:
            item_totals = conn.execute(
                "SELECT quantity * unit_price_cents FROM order_items"
                " WHERE order_id = ? ORDER BY order_item_id",
                (order_id,),
            ).fetchall()
            amount = rng.choice(item_totals)[0]
        created = min(
            date.fromisoformat(delivered_at) + rng.randint(1, 20) * _DAY,
            WORLD_TODAY,
        )
        conn.execute(
            "INSERT INTO refunds (order_id, amount_cents, reason, created_at) VALUES (?, ?, ?, ?)",
            (order_id, amount, rng.choice(catalogue.REFUND_REASONS), created.isoformat()),
        )


def _seed_tickets(
    conn: sqlite3.Connection,
    rng: random.Random,
    count: int,
    customer_created: list[date],
) -> None:
    """Background support history: tickets with notes, most of them closed.

    Each ticket's product slot is filled from the customer's own orders when
    they have any, so the history stays internally consistent, and from the
    catalogue otherwise. The task ticket each episode adds at Stage 3 lands
    on top of this, never alone in an empty queue.
    """
    for _ in range(count):
        customer_id = rng.randint(1, len(customer_created))
        product = _product_for(conn, rng, customer_id)
        subject, body_template = rng.choice(catalogue.TICKET_TEMPLATES)
        opened = _random_date(rng, customer_created[customer_id - 1], WORLD_TODAY)
        closed = rng.random() < 0.7 and opened < WORLD_TODAY

        cursor = conn.execute(
            "INSERT INTO tickets (customer_id, subject, status, created_at, resolution)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                customer_id,
                subject,
                "closed" if closed else "open",
                opened.isoformat(),
                rng.choice(catalogue.RESOLUTIONS) if closed else None,
            ),
        )
        ticket_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO ticket_notes (ticket_id, author, body, created_at)"
            " VALUES (?, 'customer', ?, ?)",
            (ticket_id, body_template.format(product=product), opened.isoformat()),
        )
        if closed:
            replied = min(opened + rng.randint(0, 3) * _DAY, WORLD_TODAY)
            conn.execute(
                "INSERT INTO ticket_notes (ticket_id, author, body, created_at)"
                " VALUES (?, 'agent', ?, ?)",
                (ticket_id, rng.choice(catalogue.AGENT_REPLIES), replied.isoformat()),
            )


def _product_for(conn: sqlite3.Connection, rng: random.Random, customer_id: int) -> str:
    """A product name from the customer's own orders, or the catalogue if none."""
    owned = conn.execute(
        "SELECT products.name FROM order_items"
        " JOIN orders ON orders.order_id = order_items.order_id"
        " JOIN products ON products.product_id = order_items.product_id"
        " WHERE orders.customer_id = ? ORDER BY order_items.order_item_id",
        (customer_id,),
    ).fetchall()
    if owned:
        return rng.choice(owned)[0]
    return rng.choice(catalogue.PRODUCTS)[0]
