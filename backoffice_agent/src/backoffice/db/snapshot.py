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


def diff_snapshots(before: Snapshot, after: Snapshot) -> dict[str, dict[str, list]]:
    """What changed between two snapshots, table by table.

    This is the shape an expected end state is stored in and the shape the
    scorer will compare: not the whole world twice, but the delta. Per table
    (only tables with changes appear):

      added    full rows present after but not before, keyed by primary key
      changed  rows present in both whose values differ, as the primary key
               plus only the fields that changed, with their after-values
      removed  rows present before but not after

    Nothing in this project deletes rows (refunds are permanent, tickets
    close rather than vanish, the audit table is append-only), so a
    non-empty `removed` in real use is evidence of a broken harness, not a
    behaviour. The diff still reports it rather than asserting, because a
    diff that hides what it saw is worse than a loud surprise downstream.

    The primary key is each row's first column, which SELECT * guarantees
    for these tables because every schema declares the key first.
    """
    result: dict[str, dict[str, list]] = {}
    for table, after_rows in after.items():
        before_by_key = {next(iter(row.values())): row for row in before.get(table, [])}
        after_by_key = {next(iter(row.values())): row for row in after_rows}

        added = [row for key, row in after_by_key.items() if key not in before_by_key]
        removed = [row for key, row in before_by_key.items() if key not in after_by_key]
        changed = []
        for key, row in after_by_key.items():
            old = before_by_key.get(key)
            if old is not None and old != row:
                fields = {column: value for column, value in row.items() if old[column] != value}
                changed.append({"key": key, "fields": fields})

        if added or removed or changed:
            entry: dict[str, list] = {}
            if added:
                entry["added"] = added
            if changed:
                entry["changed"] = changed
            if removed:
                entry["removed"] = removed
            result[table] = entry
    return result
