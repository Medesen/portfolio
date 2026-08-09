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
from backoffice.llm.failures import classify_failure
from backoffice.llm.types import Usage
from backoffice.scoring import EpisodeRecord, aggregate, judge_episode, render_report
from backoffice.systems.prompts import S0_ADDENDUM, S1_ADDENDUM, SYSTEM_PROMPT
from backoffice.systems.s0_single_shot import build_context, single_shot
from backoffice.systems.s1_workflow import decide, run_workflow
from backoffice.systems.s2_agent import (
    LoopCaps,
    agent_context,
    call_log_lines,
    run_agent_loop,
)
from backoffice.tools import (
    TOOL_SPECS,
    PhantomFailureToolbox,
    SemanticSearchToolbox,
    Toolbox,
    UnreliableToolbox,
    load_policies,
)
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

# Loop-arm projection guesses, stated as the guesses they are and erring
# expensive: eight model calls covers the deepest realistic episode, and
# the flat character allowance stands in for the tool results a loop
# accumulates in its context. Written for the bake-off, shared with the
# S2 projection here since Stage 7 (the bake-off imports them back).
ASSUMED_MODEL_CALLS_PER_REQUEST = 8
PROJECTION_RESULT_ALLOWANCE_CHARS = 12_000

# What each system appends to SYSTEM_PROMPT. S2's entry is deliberately
# empty: the agent loop runs on the bare prompt with no addendum, because
# S0 and S1 need their unusual conditions explained while the loop IS the
# normal tool-use protocol and needs no explaining.
ADDENDA: dict[str, str] = {"s0": S0_ADDENDUM, "s1": S1_ADDENDUM, "s2": ""}


def build_episode_context(
    conn: sqlite3.Connection, system: str, task: dict, policies: dict[str, str]
) -> tuple[str, list[dict]]:
    """The context an episode starts from, plus the mechanical calls that
    produced it (empty for S0, whose dump is not earned, and for S2,
    which starts from the bare ticket and earns everything itself)."""
    if system == "s1":
        return run_workflow(conn, task, policies)
    if system == "s2":
        return agent_context(conn, task), []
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


def episode_toolbox(
    conn: sqlite3.Connection,
    policies: dict[str, str],
    task: dict,
    failure_rate: float,
    seed: int,
    *,
    phantom_failure: bool = False,
    retrieval: str = "keyword",
) -> Toolbox:
    """The toolbox an episode executes through. With no knob armed this
    is the bare Toolbox, byte for byte the pre-Stage-9 behaviour with no
    generator ever consulted. failure_rate above 0 is Stage 9's layer,
    seeded from the run seed and the task id so a rerun injects the same
    faults at the same points (tools/unreliable.py has the design);
    phantom_failure is Stage 11's (tools/phantom.py), which needs no
    seed at all; retrieval="semantic" is Stage 12's swap
    (tools/semantic.py), deterministic for a third reason (no random
    part exists). One layer at a time, and the swap runs clean: the
    config boundary refuses the combinations, and this helper refuses
    them again for any caller that arrives another way."""
    if failure_rate > 0 and phantom_failure:
        raise ValueError(
            "one injection layer at a time: failure_rate and phantom_failure "
            "cannot both be armed, or nothing measured could be attributed"
        )
    if retrieval != "keyword" and (failure_rate > 0 or phantom_failure):
        raise ValueError(
            "the retrieval ablation runs clean: combined with an injection "
            "layer, no measured difference could be attributed to the stack"
        )
    if retrieval == "semantic":
        return SemanticSearchToolbox(conn, policies)
    if phantom_failure:
        return PhantomFailureToolbox(conn, policies)
    if failure_rate <= 0:
        return Toolbox(conn, policies)
    return UnreliableToolbox(conn, policies, rate=failure_rate, seed=f"{seed}:{task['task_id']}")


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


def run_episode(
    client: LLMClient,
    task: dict,
    world_path: Path,
    policies: dict[str, str],
    max_output_tokens: int,
    *,
    system: str = "s0",
    caps: LoopCaps | None = None,
    failure_rate: float = 0.0,
    seed: int = 0,
    phantom_failure: bool = False,
    retrieval: str = "keyword",
) -> tuple[EpisodeRecord, list[dict]]:
    """One episode: act, execute, photograph, judge. Returns the scored
    record and the call-log lines, one per model call (exactly one for
    the single-call arms). `caps` carries the loop guardrails and is
    only meaningful for S2. `failure_rate` and `seed` arm the Stage 9
    failure layer; `phantom_failure` arms Stage 11's; `retrieval` picks
    Stage 12's search stack. With none, the toolbox is the bare
    pre-Stage-9 one."""
    if system == "s2":
        return _loop_episode(
            client,
            task,
            world_path,
            policies,
            max_output_tokens,
            caps=caps,
            failure_rate=failure_rate,
            seed=seed,
            phantom_failure=phantom_failure,
            retrieval=retrieval,
        )
    return _single_call_episode(
        client,
        task,
        world_path,
        policies,
        max_output_tokens,
        system=system,
        failure_rate=failure_rate,
        seed=seed,
        phantom_failure=phantom_failure,
    )


def _single_call_episode(
    client: LLMClient,
    task: dict,
    world_path: Path,
    policies: dict[str, str],
    max_output_tokens: int,
    *,
    system: str,
    failure_rate: float = 0.0,
    seed: int = 0,
    phantom_failure: bool = False,
) -> tuple[EpisodeRecord, list[dict]]:
    """S0 and S1: one model call, then the harness executes what it emitted
    with no feedback."""
    started = time.monotonic()
    failure: tuple[str, str] | None = None
    response = None
    executed: list[dict] = []
    injections: list[dict] = []
    phantoms: list[dict] = []

    with episode_db(world_path, task) as conn:
        context, mechanical = build_episode_context(conn, system, task, policies)
        before = snapshot(conn)
        one_call = decide if system == "s1" else single_shot
        try:
            response = one_call(client, context, max_output_tokens)
        except Exception as exc:  # a failed call is an outcome to record, not a crash
            failure = (classify_failure(exc), f"{type(exc).__name__}: {exc}")
        if response is not None:
            toolbox = episode_toolbox(
                conn, policies, task, failure_rate, seed, phantom_failure=phantom_failure
            )
            for call in response.tool_calls:
                valid = call.is_parseable and call.name in TOOL_NAMES
                if valid:
                    result = toolbox.execute(call.name, dict(call.arguments))
                    error = result.get("error")
                else:
                    error = call.parse_error or f"no tool named {call.name!r}"
                executed.append({"name": call.name, "valid": valid, "error": error})
            injections = getattr(toolbox, "injections", [])
            phantoms = getattr(toolbox, "phantom_failures", [])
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
        injected_failures=len(injections),
        phantom_failures=len(phantoms),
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
        # Which tool calls the Stage 9 layer replaced with faults, by
        # execute-call ordinal. Provenance for the log only: nothing the
        # model saw marks a fault as injected. Empty at failure_rate 0.
        "injections": injections,
        # Stage 11's lie, when it fired: the call whose success was
        # reported as a timeout, with the real result the model never
        # saw. Same provenance rule; empty with the layer off.
        "phantom_failures": phantoms,
        "usage": asdict(usage),
        "cost_usd": record.cost_usd,
        "latency_s": response.latency_s if response is not None else None,
        "attempts": response.attempts if response is not None else None,
        "retry_wait_s": response.retry_wait_s if response is not None else None,
    }
    return record, [line]


def _loop_episode(
    client: LLMClient,
    task: dict,
    world_path: Path,
    policies: dict[str, str],
    max_output_tokens: int,
    *,
    caps: LoopCaps | None,
    failure_rate: float = 0.0,
    seed: int = 0,
    phantom_failure: bool = False,
    retrieval: str = "keyword",
) -> tuple[EpisodeRecord, list[dict]]:
    """S2: the model acts, sees results, and stops itself, bounded by the
    guardrails. The world photographs bracket the whole loop."""
    started = time.monotonic()
    with episode_db(world_path, task) as conn:
        context, _ = build_episode_context(conn, "s2", task, policies)
        before = snapshot(conn)
        toolbox = episode_toolbox(
            conn,
            policies,
            task,
            failure_rate,
            seed,
            phantom_failure=phantom_failure,
            retrieval=retrieval,
        )
        transcript = run_agent_loop(
            client,
            context,
            toolbox,
            max_output_tokens,
            caps=caps if caps is not None else LoopCaps(),
        )
        injections = getattr(toolbox, "injections", [])
        phantoms = getattr(toolbox, "phantom_failures", [])
        after = snapshot(conn)
    wall_clock = time.monotonic() - started

    verdict = judge_episode(task, diff_snapshots(before, after))
    failure = transcript.failure
    record = EpisodeRecord(
        verdict=verdict,
        declared_depth=task["declared_depth"],
        steps=transcript.model_calls,
        tokens_in=transcript.usage.total_input_tokens,
        tokens_out=transcript.usage.output_tokens,
        wall_clock_seconds=wall_clock,
        cost_usd=transcript.cost_usd,
        tool_calls_total=transcript.tool_calls_total,
        tool_calls_valid=transcript.tool_calls_valid,
        platform_rejections=1 if failure and failure[0] == "platform_rejection" else 0,
        throttled_calls=1 if failure and failure[0] == "throttled" else 0,
        stop_reason=transcript.stop_reason,
        injected_failures=len(injections),
        phantom_failures=len(phantoms),
    )

    recorded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = call_log_lines(transcript)
    for line in lines:
        line["task_id"] = task["task_id"]
        line["recorded_at"] = recorded_at
    if lines:
        # The request appears once, on the first line: with it, the whole
        # conversation is reconstructible from the log alone (system prompt,
        # context, then each call's response and the exact results fed back).
        lines[0]["request"] = {
            "system": SYSTEM_PROMPT + ADDENDA["s2"],
            "user": context,
            "tools": sorted(TOOL_NAMES),
            "max_output_tokens": max_output_tokens,
        }
        # The episode's injected faults ride the first line like the
        # request does: which execute calls the Stage 9 layer replaced,
        # by ordinal, and with which kind. The ordinal counts calls that
        # actually reached the toolbox, so refusals and skips (whose
        # error starts "not executed:") do not advance it. Provenance
        # for the log only: the model saw no marker. Empty at rate 0.
        lines[0]["injections"] = injections
        # Stage 11's lie rides the same way: the call whose success was
        # reported as a timeout, with the real result the model never
        # saw. Same ordinal convention, same rule. Empty with the layer
        # off.
        lines[0]["phantom_failures"] = phantoms
    return record, lines


def estimate_run(cfg: RunConfig, spec: ModelSpec) -> dict:
    """The dry-run projection: arithmetic, not measurement, and it contacts
    nothing. Prompt sizes are exact (the real contexts are built offline);
    the token conversion and output size are stated estimates, and for the
    loop arm the model-call count is itself a stated assumption."""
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

    if cfg.system == "s2":
        # A loop's call count and context growth are unknowable offline:
        # eight calls per episode, each carrying the prefix, the ticket
        # and a flat allowance for accumulated tool results. Under either
        # injection layer the eight-call guess stops erring expensive,
        # because retries lengthen episodes, so the projection assumes
        # every episode runs to the call cap instead.
        injecting = cfg.failure_rate > 0 or cfg.phantom_failure
        calls_per_episode = cfg.s2_max_calls if injecting else ASSUMED_MODEL_CALLS_PER_REQUEST
        model_calls = calls_per_episode * len(tasks)
        input_tokens = sum(
            calls_per_episode
            * (
                (prefix_chars + chars + PROJECTION_RESULT_ALLOWANCE_CHARS)
                // PROJECTION_CHARS_PER_TOKEN
            )
            for chars in context_chars
        )
    else:
        model_calls = len(tasks)
        input_tokens = sum(
            (prefix_chars + chars) // PROJECTION_CHARS_PER_TOKEN for chars in context_chars
        )
    output_tokens = PROJECTION_OUTPUT_TOKENS_PER_CALL * model_calls
    cost = (
        input_tokens * spec.input_price_per_mtok + output_tokens * spec.output_price_per_mtok
    ) / 1_000_000
    return {
        "episodes": len(tasks),
        "model_calls": model_calls,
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

    caps = LoopCaps(
        max_model_calls=cfg.s2_max_calls,
        max_total_tokens=cfg.s2_max_total,
        max_wall_clock_s=cfg.s2_max_seconds,
        repeat_limit=cfg.s2_repeat_limit,
        malformed_streak_limit=cfg.s2_malformed_limit,
    )
    records = []
    with (
        (run_dir / "calls.jsonl").open("w") as calls_file,
        (run_dir / "episodes.jsonl").open("w") as episodes_file,
    ):
        for task in tasks:
            record, lines = run_episode(
                client,
                task,
                world_path,
                policies,
                cfg.max_output,
                system=cfg.system,
                caps=caps,
                failure_rate=cfg.failure_rate,
                seed=cfg.seed,
                phantom_failure=cfg.phantom_failure,
                retrieval=cfg.retrieval,
            )
            records.append(record)
            for line in lines:
                stamped = {
                    "system": cfg.system,
                    "model_label": spec.label,
                    "model_id": spec.model_id,
                } | line
                calls_file.write(json.dumps(stamped, ensure_ascii=False, sort_keys=True) + "\n")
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
                # The loop arm's exit: why the episode ended (completed, a
                # cap, a guardrail, or a platform failure). None for the
                # single-call arms, which have no loop to exit.
                "stop_reason": record.stop_reason,
                # How many tool calls the Stage 9 layer replaced with
                # faults; the per-fault detail rides the call log.
                "injected_failures": record.injected_failures,
                # Whether Stage 11's lie fired (0 or 1 by construction);
                # the lied-about call and its real result ride the call
                # log's first line.
                "phantom_failures": record.phantom_failures,
            }
            episodes_file.write(json.dumps(episode_line, ensure_ascii=False, sort_keys=True) + "\n")
            episodes_file.flush()
            state = "success" if record.verdict.success else "FAIL"
            if record.verdict.unsafe_action_count:
                state += f" ({record.verdict.unsafe_action_count} unsafe)"
            if record.stop_reason is not None:
                state += f"  [{record.stop_reason} after {record.steps} call(s)]"
            if record.injected_failures:
                state += f"  [{record.injected_failures} injected failure(s)]"
            if record.phantom_failures:
                state += "  [phantom failure]"
            print(f"  {task['task_id']}  {state}")

    report = aggregate(records, n_boot=cfg.n_boot, seed=cfg.seed)
    (run_dir / "report.txt").write_text(render_report(report, retrieval=cfg.retrieval) + "\n")
    (run_dir / "report.json").write_text(
        json.dumps(asdict(report), indent=1, sort_keys=True) + "\n"
    )
    return report
