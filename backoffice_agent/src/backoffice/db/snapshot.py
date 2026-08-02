"""State snapshots: the whole database as plain data, in a fixed order.

This is the primitive the Stage 4 scorer is built on. An episode is scored by
comparing a snapshot taken before it ran against one taken after, against the
generator's expected end state, so the representation has to be exact,
ordered, and independent of anything but content.

The same representation, serialised canonically, is what the world's frozen
content hash is computed over, and what scripts/measure_dump_tokens.py counts
tokens on. One representation, three uses, no way for them to drift.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from backoffice.db.schema import TABLES, connect

# Rows are plain column-name-to-value mappings; values are whatever SQLite
# stored (int, str, None). Tables are keyed by name.
Snapshot = dict[str, list[dict[str, object]]]


def snapshot(conn: sqlite3.Connection) -> Snapshot:
    """Every row of every table, tables in schema order, rows in key order."""
    result: Snapshot = {}
    for table in TABLES:
        # Interpolating the table name is safe here: it comes from the fixed
        # TABLES tuple in schema.py, never from input.
        cursor = conn.execute(f"SELECT * FROM {table} ORDER BY 1")
        columns = [description[0] for description in cursor.description]
        result[table] = [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
    return result


def canonical_dump(conn: sqlite3.Connection) -> str:
    """The snapshot as one deterministic JSON string.

    Keys sorted, separators fixed, non-ASCII kept readable. Two databases
    with the same content produce the same string regardless of the SQLite
    build that wrote their files, which is exactly the property the frozen
    content hash needs and raw file bytes cannot give.
    """
    return json.dumps(snapshot(conn), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def content_sha256(db_path: Path) -> str:
    """SHA-256 of the canonical dump of the database at db_path."""
    conn = connect(str(db_path))
    try:
        return hashlib.sha256(canonical_dump(conn).encode("utf-8")).hexdigest()
    finally:
        conn.close()


def file_sha256(path: Path) -> str:
    """SHA-256 of raw file bytes; used to assert same-environment determinism."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
