"""The generator machinery: from a scenario spec to a committed task record.

A generator function (scenarios.py) decides the *what*: which customer,
which order, what the ticket says, and the correct sequence of tool calls,
sometimes more than one acceptable sequence. This module owns the *how*:

1. Build the setup rows: the inbound ticket, its customer note carrying the
   request text, and any furniture the scenario needs (task 4's duplicate
   order). Setup is stored in the task record, because episode isolation
   (PLAN.md Stage 3) means every run of this task must reproduce the same
   starting state on a fresh copy of the seeded world.
2. For each acceptable solution, take a fresh copy of the world, apply the
   setup, photograph every table, enact the calls through the real Toolbox,
   photograph again, and keep the difference. That difference is the
   expected outcome. A solution whose own call fails is a generator bug and
   raises immediately: ground truth must never be built on an error.
3. Declare the depth as the number of tool calls in the primary solution,
   read-only lookups included. Declared by the generator, never measured
   from any agent's behaviour: the x-axis must not move with the system
   being measured.

Primary keys in setup rows are explicit and constant across instances,
because every episode starts from the identical seeded world, so "the next
free ticket id" is a property of the world, not of the run.
"""

from __future__ import annotations

import json
import random
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from backoffice.config import PROJECT_ROOT, WORLD_TODAY
from backoffice.config_models import TasksConfig
from backoffice.db.schema import connect
from backoffice.db.seed import resolve_db_path
from backoffice.db.snapshot import diff_snapshots, snapshot
from backoffice.tools import Toolbox, load_policies

# Insertion order for setup rows; parents before children, matching the DDL.
SETUP_TABLES = ("orders", "order_items", "tickets", "ticket_notes")

# SHA-256 of data/tasks/tasks.jsonl as generated from a default TasksConfig
# over the frozen world. Unlike the database, the tasks file is plain text,
# so its raw bytes are stable across environments and the file hash is the
# right freeze. Any deliberate change to the generators, the templates, the
# tool layer's outputs or the world updates this constant in the same
# commit; anything else that moves it is a bug.
EXPECTED_TASKS_SHA256 = "82b699f97cabec664ceefbe0eea3de41b41019095aff9441224cd49a77f92b41"


@dataclass(frozen=True)
class Call:
    """One tool call in a correct solution."""

    tool: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class Ids:
    """The next free primary keys of the seeded world, computed once.

    Constant across instances by design: every episode starts from the same
    world, so the ticket a task's setup inserts always gets the same id.
    """

    ticket_id: int
    note_id: int
    order_id: int
    order_item_id: int

    @classmethod
    def from_world(cls, conn: sqlite3.Connection) -> Ids:
        def next_id(table: str, column: str) -> int:
            return conn.execute(f"SELECT COALESCE(MAX({column}), 0) + 1 FROM {table}").fetchone()[0]

        return cls(
            ticket_id=next_id("tickets", "ticket_id"),
            note_id=next_id("ticket_notes", "note_id"),
            order_id=next_id("orders", "order_id"),
            order_item_id=next_id("order_items", "order_item_id"),
        )


@dataclass
class InstanceSpec:
    """What a generator decides about one task instance."""

    scenario: int
    generator: str
    customer_id: int
    subject: str
    request: str
    template: int
    solutions: list[list[Call]]  # first is primary; its length is the declared depth
    furniture: dict[str, list[dict]] = field(default_factory=dict)


def apply_setup(conn: sqlite3.Connection, setup: dict[str, list[dict]]) -> None:
    """Insert the setup rows, parents first, exactly as stored."""
    for table in SETUP_TABLES:
        for row in setup.get(table, []):
            columns = ", ".join(row)
            placeholders = ", ".join("?" for _ in row)
            conn.execute(
                f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",
                tuple(row.values()),
            )
    conn.commit()


def build_setup(spec: InstanceSpec, ids: Ids) -> dict[str, list[dict]]:
    """Furniture plus the inbound ticket and its customer note."""
    setup = {table: list(rows) for table, rows in spec.furniture.items()}
    setup.setdefault("tickets", []).append(
        {
            "ticket_id": ids.ticket_id,
            "customer_id": spec.customer_id,
            "subject": spec.subject,
            "status": "open",
            "created_at": WORLD_TODAY.isoformat(),
            "resolution": None,
        }
    )
    setup.setdefault("ticket_notes", []).append(
        {
            "note_id": ids.note_id,
            "ticket_id": ids.ticket_id,
            "author": "customer",
            "body": spec.request,
            "created_at": WORLD_TODAY.isoformat(),
        }
    )
    return setup


def realise(
    world_path: Path,
    policies: dict[str, str],
    spec: InstanceSpec,
    ids: Ids,
    task_id: str,
) -> dict:
    """Enact every acceptable solution and return the full task record."""
    setup = build_setup(spec, ids)
    outcomes = []
    for solution in spec.solutions:
        with tempfile.TemporaryDirectory() as tmp:
            episode_db = Path(tmp) / "episode.db"
            shutil.copy(world_path, episode_db)
            conn = connect(str(episode_db))
            try:
                apply_setup(conn, setup)
                before = snapshot(conn)
                toolbox = Toolbox(conn, policies)
                for call in solution:
                    result = toolbox.execute(call.tool, dict(call.arguments))
                    if "error" in result:
                        raise RuntimeError(
                            f"{task_id}: the generator's own solution failed at "
                            f"{call.tool}({call.arguments}): {result['error']}"
                        )
                after = snapshot(conn)
            finally:
                conn.close()
        outcomes.append(diff_snapshots(before, after))

    return {
        "task_id": task_id,
        "scenario": spec.scenario,
        "generator": spec.generator,
        "customer_id": spec.customer_id,
        "ticket_id": ids.ticket_id,
        "request": spec.request,
        "declared_depth": len(spec.solutions[0]),
        "setup": setup,
        "expected_outcomes": outcomes,
        "phrasing": {
            "source": "handwritten-template",
            "template": spec.template,
            "paraphrase_model": None,
        },
    }


def build_tasks(cfg: TasksConfig) -> Path:
    """Generate the full task set and write it as JSONL, with its config beside.

    Deterministic end to end: one random.Random seeded from the config,
    consumed by the generators in a fixed order, over a world that is itself
    frozen by hash. Regenerating must reproduce the committed file byte for
    byte, and a test holds it to that.
    """
    # Imported here rather than at module level: scenarios.py imports this
    # module's dataclasses, so a top-level import would be a cycle.
    from backoffice.generators.scenarios import SCENARIOS  # noqa: PLC0415

    world_path = resolve_db_path(cfg.db_path)
    if not world_path.exists():
        raise SystemExit(f"no world database at {world_path}; run `make data` first")

    out_path = Path(cfg.out_path)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / cfg.out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(cfg.seed)
    policies = load_policies()
    records = []
    world = connect(str(world_path))
    try:
        ids = Ids.from_world(world)
        for scenario_number, generator_fn in SCENARIOS:
            specs = generator_fn(world, rng, ids, cfg.per_generator)
            if len(specs) != cfg.per_generator:
                raise SystemExit(
                    f"scenario {scenario_number}: needed {cfg.per_generator} instances, "
                    f"the world only supports {len(specs)}"
                )
            for index, spec in enumerate(specs, start=1):
                task_id = f"s{scenario_number:02d}-i{index:02d}"
                records.append(realise(world_path, policies, spec, ids, task_id))
    finally:
        world.close()

    lines = [json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records]
    out_path.write_text("\n".join(lines) + "\n")
    snapshot_path = out_path.with_name(out_path.name + ".config.yaml")
    snapshot_path.write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))
    return out_path
