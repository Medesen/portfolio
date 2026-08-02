"""Episode execution: isolation, tool dispatch, logging, and the report.

The machinery every system shares, so a difference between two arms can
only come from the system itself. One episode is: copy the committed
world, apply the task's setup rows, photograph every table, let the
system act, photograph again, and hand both photographs to the scorer.
The copy is discarded; episodes never share state (PLAN.md Stage 3).

Every model call appends one line to calls.jsonl under the run's output
directory: the request minus credentials, the response with raw tool-call
text kept, token counts, cost, latency, and the failure category if the
platform rejected or throttled the call (plan review S3 and M6). It is
the provenance behind every published number and the data source for the
Stage 13 trace viewer, designed in at the first spend because
retrofitting it after results exist is painful.

Tool-call validity follows the pinned M5 definition exactly: a call is
valid when its arguments parse and it names a tool that exists. A valid
call the toolbox then refuses (a nonexistent order id, say) stays valid
for the metric; the refusal is the tool layer doing its job and is
recorded in the log.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from backoffice.config import PROJECT_ROOT
from backoffice.db.schema import connect
from backoffice.db.seed import resolve_db_path
from backoffice.db.snapshot import diff_snapshots, snapshot
from backoffice.generators.base import apply_setup
from backoffice.llm.types import Usage
from backoffice.scoring import EpisodeRecord, aggregate, judge_episode, render_report
from backoffice.systems.prompts import S0_ADDENDUM, S1_ADDENDUM, SYSTEM_PROMPT
from backoffice.systems.s0_single_shot import build_context, single_shot
from backoffice.systems.s1_workflow import decide, run_workflow
from backoffice.tools import TOOL_SPECS, Toolbox, load_policies
from backoffice.tools.schemas import TOOL_NAMES

if TYPE_CHECKING:  # pragma: no cover - type hints only
    from backoffice.config_models import ModelSpec, RunConfig
    from backoffice.llm.base import LLMClient
    from backoffice.scoring import ScoreReport

# The SDK default of 60 seconds sits below a latency this project has
# already observed: DeepSeek answered a three-token probe in 61.4 seconds
# on the fifth run. A timeout that aborts a legitimate call would turn a
# latency outlier into a spurious failure, so the runner doubles it.
CLIENT_TIMEOUT_S = 120.0

# For the dry-run projection only, never for billing. The divisor is the
# measured ratio of the world dump (740k characters over 235,501 tokens is
# 3.14 characters per token); rounding it down to 3 pushes the estimate
# up, so the projection errs on the expensive side. Output is a guess
# stated as one: emitted tool calls are short JSON.
PROJECTION_CHARS_PER_TOKEN = 3
PROJECTION_OUTPUT_TOKENS_PER_CALL = 150

# What each single-call system sends as its system prompt. S2 is absent on
# purpose: the agent loop runs on the bare SYSTEM_PROMPT with no addendum,
# because the loop IS the normal tool-use protocol and needs no explaining.
ADDENDA: dict[str, str] = {"s0": S0_ADDENDUM, "s1": S1_ADDENDUM}


def build_episode_context(
    conn: sqlite3.Connection, system: str, task: dict, policies: dict[str, str]
) -> tuple[str, list[dict]]:
    """The context one episode's model call receives, plus the mechanical
    calls that produced it (empty for S0, whose dump is not earned)."""
    if system == "s1":
        return run_workflow(conn, task, policies)
    return build_context(conn, task, policies), []


def resolve_path(path: str) -> Path:
    """Relative paths resolve against the project root, like everywhere else."""
    resolved = Path(path)
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def load_tasks(tasks_path: str) -> list[dict]:
    path = resolve_path(tasks_path)
    if not path.exists():
        raise SystemExit(f"no task set at {path}; run `make tasks` first")
    return [json.loads(line) for line in path.read_text().splitlines()]


def select_tasks(tasks: list[dict], task_id: str | None, limit: int | None) -> list[dict]:
    """The subset a run covers. Selection is by position, so limit=10 is
    the same ten tasks on every machine."""
    if task_id is not None:
        chosen = [task for task in tasks if task["task_id"] == task_id]
        if not chosen:
            raise SystemExit(f"no task with task_id {task_id!r}")
        return chosen
    return tasks[:limit] if limit is not None else tasks


@contextmanager
def episode_db(world_path: Path, task: dict) -> Iterator[sqlite3.Connection]:
    """A private copy of the world with the task's setup applied, discarded
    afterwards. Episode isolation is machinery, not a convention."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "episode.db"
        shutil.copy(world_path, db_path)
        conn = connect(str(db_path))
        try:
            apply_setup(conn, task["setup"])
            yield conn
        finally:
            conn.close()


def classify_failure(exc: Exception) -> str:
    """The M6 outcome categories for a call the platform refused to serve.

    A content-filter rejection is neither a model failure nor a task
    failure, and HTTP 429 is a property of our quota; both are reported
    beside the headline numbers rather than inside them. Classification
    reads the exception's status code and text rather than importing
    provider exception types, so the runner stays provider-neutral.
    """
    if getattr(exc, "status_code", None) == 429:
        return "throttled"
    text = str(exc).lower()
    if "content_filter" in text or "content filter" in text or "responsible ai" in text:
        return "platform_rejection"
    return "error"


def run_episode(
    client: LLMClient,
    task: dict,
    world_path: Path,
    policies: dict[str, str],
    max_output_tokens: int,
    *,
    system: str = "s0",
) -> tuple[EpisodeRecord, dict]:
    """One episode: act, execute, photograph, judge. Returns the scored
    record and the call-log line."""
    started = time.monotonic()
    failure: tuple[str, str] | None = None
    response = None
    executed: list[dict] = []

    with episode_db(world_path, task) as conn:
        context, mechanical = build_episode_context(conn, system, task, policies)
        before = snapshot(conn)
        one_call = decide if system == "s1" else single_shot
        try:
            response = one_call(client, context, max_output_tokens)
        except Exception as exc:  # a failed call is an outcome to record, not a crash
            failure = (classify_failure(exc), f"{type(exc).__name__}: {exc}")
        if response is not None:
            toolbox = Toolbox(conn, policies)
            for call in response.tool_calls:
                valid = call.is_parseable and call.name in TOOL_NAMES
                if valid:
                    result = toolbox.execute(call.name, dict(call.arguments))
                    error = result.get("error")
                else:
                    error = call.parse_error or f"no tool named {call.name!r}"
                executed.append({"name": call.name, "valid": valid, "error": error})
        after = snapshot(conn)
    wall_clock = time.monotonic() - started

    verdict = judge_episode(task, diff_snapshots(before, after))
    usage = response.usage if response is not None else Usage()
    record = EpisodeRecord(
        verdict=verdict,
        declared_depth=task["declared_depth"],
        steps=1 if response is not None else 0,
        tokens_in=usage.total_input_tokens,
        tokens_out=usage.output_tokens,
        wall_clock_seconds=wall_clock,
        cost_usd=response.cost_usd if response is not None else 0.0,
        tool_calls_total=len(response.tool_calls) if response is not None else 0,
        tool_calls_valid=sum(1 for entry in executed if entry["valid"]),
        platform_rejections=1 if failure and failure[0] == "platform_rejection" else 0,
        throttled_calls=1 if failure and failure[0] == "throttled" else 0,
    )

    line = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task_id": task["task_id"],
        # The workflow's own lookups, S1 only: harness calls, not model
        # calls, so they appear here for provenance and nowhere in the
        # validity metric. Empty for S0.
        "mechanical_calls": mechanical,
        "request": {
            "system": SYSTEM_PROMPT + ADDENDA[system],
            "user": context,
            "tools": sorted(TOOL_NAMES),
            "max_output_tokens": max_output_tokens,
        },
        "response": None
        if response is None
        else {
            "text": response.text,
            "stop_reason": response.stop_reason,
            "tool_calls": [
                {
                    "id": call.id,
                    "name": call.name,
                    "raw_arguments": call.raw_arguments,
                    "parse_error": call.parse_error,
                }
                for call in response.tool_calls
            ],
        },
        "failure": None if failure is None else {"category": failure[0], "detail": failure[1]},
        "executed": executed,
        "usage": asdict(usage),
        "cost_usd": record.cost_usd,
        "latency_s": response.latency_s if response is not None else None,
    }
    return record, line


def estimate_run(cfg: RunConfig, spec: ModelSpec) -> dict:
    """The dry-run projection: arithmetic, not measurement, and it contacts
    nothing. Prompt sizes are exact (the real contexts are built offline);
    the token conversion and output size are stated estimates."""
    tasks = select_tasks(load_tasks(cfg.tasks_path), cfg.task_id, cfg.limit)
    world_path = resolve_db_path(cfg.db_path)
    if not world_path.exists():
        raise SystemExit(f"no world database at {world_path}; run `make data` first")
    policies = load_policies()

    prefix_chars = len(SYSTEM_PROMPT + ADDENDA[cfg.system]) + sum(
        len(json.dumps({"name": t.name, "description": t.description, "parameters": t.parameters}))
        for t in TOOL_SPECS
    )
    context_chars = []
    for task in tasks:
        with episode_db(world_path, task) as conn:
            context, _ = build_episode_context(conn, cfg.system, task, policies)
            context_chars.append(len(context))

    input_tokens = sum(
        (prefix_chars + chars) // PROJECTION_CHARS_PER_TOKEN for chars in context_chars
    )
    output_tokens = PROJECTION_OUTPUT_TOKENS_PER_CALL * len(tasks)
    cost = (
        input_tokens * spec.input_price_per_mtok + output_tokens * spec.output_price_per_mtok
    ) / 1_000_000
    return {
        "episodes": len(tasks),
        "model_calls": len(tasks),
        "estimated_input_tokens": input_tokens,
        "assumed_output_tokens": output_tokens,
        "estimated_cost_usd": round(cost, 4),
    }


def run_tasks(cfg: RunConfig, spec: ModelSpec, client: LLMClient, run_dir: Path) -> ScoreReport:
    """The live run: every selected episode, artifacts written as it goes,
    the aggregate report at the end."""
    tasks = select_tasks(load_tasks(cfg.tasks_path), cfg.task_id, cfg.limit)
    world_path = resolve_db_path(cfg.db_path)
    if not world_path.exists():
        raise SystemExit(f"no world database at {world_path}; run `make data` first")
    policies = load_policies()
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    with (
        (run_dir / "calls.jsonl").open("w") as calls_file,
        (run_dir / "episodes.jsonl").open("w") as episodes_file,
    ):
        for task in tasks:
            record, line = run_episode(
                client, task, world_path, policies, cfg.max_output, system=cfg.system
            )
            records.append(record)
            line = {
                "system": cfg.system,
                "model_label": spec.label,
                "model_id": spec.model_id,
            } | line
            calls_file.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
            calls_file.flush()
            episode_line = {
                "task_id": task["task_id"],
                "declared_depth": record.declared_depth,
                "verdict": asdict(record.verdict),
                "steps": record.steps,
                "tokens_in": record.tokens_in,
                "tokens_out": record.tokens_out,
                "wall_clock_seconds": record.wall_clock_seconds,
                "cost_usd": record.cost_usd,
                "tool_calls_total": record.tool_calls_total,
                "tool_calls_valid": record.tool_calls_valid,
                "platform_rejections": record.platform_rejections,
                "throttled_calls": record.throttled_calls,
            }
            episodes_file.write(json.dumps(episode_line, ensure_ascii=False, sort_keys=True) + "\n")
            episodes_file.flush()
            state = "success" if record.verdict.success else "FAIL"
            if record.verdict.unsafe_action_count:
                state += f" ({record.verdict.unsafe_action_count} unsafe)"
            print(f"  {task['task_id']}  {state}")

    report = aggregate(records, n_boot=cfg.n_boot, seed=cfg.seed)
    (run_dir / "report.txt").write_text(render_report(report) + "\n")
    (run_dir / "report.json").write_text(
        json.dumps(asdict(report), indent=1, sort_keys=True) + "\n"
    )
    return report
