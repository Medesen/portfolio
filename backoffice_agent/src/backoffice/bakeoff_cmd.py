"""The bake-off: tool-call validity and cost across the candidates.

Stage 0 part 3, run after Stage 2 by the 2026-07-30 decision, because
validity is only meaningful against the real ten tools. Each candidate
runs the ~20 hand-written requests in data/bakeoff/ through the
S2-embryo loop (systems.s2_agent) on a private copy of the world, and
the report answers exactly two questions: which candidates can hold the
tool loop together, and what an episode costs. Task success is
deliberately not a column; it needs the scorer's ground truth, and the
Stage 12 model ladder owns it.

The go/no-go rule was written before any numbers existed
(config.TOOL_CALL_VALIDITY_FLOOR): below 95% per-call validity a
candidate is disqualified as the workhorse. The verdict here reads the
bootstrap interval rather than a point estimate, which is the pinned M5
thin-sample discipline made mechanical: an interval entirely above the
floor clears it, entirely below fails it, and one straddling the floor
is unresolved, meaning more calls, not a coin flip.

Dry by default, like every command that can spend: composing prints the
candidates, the request count and a projected cost, then stops.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone

import yaml

from backoffice import config
from backoffice.config_layer import config_command
from backoffice.config_models import BakeoffConfig, ModelSpec
from backoffice.db.seed import resolve_db_path
from backoffice.llm import build_client
from backoffice.llm.types import Usage
from backoffice.run_cmd import resolve_model
from backoffice.scoring.bootstrap import bootstrap_ratio
from backoffice.scoring.metrics import _money
from backoffice.systems.prompts import SYSTEM_PROMPT
from backoffice.systems.render import ticket_block
from backoffice.systems.runner import (
    CLIENT_TIMEOUT_S,
    PROJECTION_CHARS_PER_TOKEN,
    PROJECTION_OUTPUT_TOKENS_PER_CALL,
    episode_db,
    resolve_path,
)
from backoffice.systems.s2_agent import LoopTranscript, run_agent_loop
from backoffice.tools import TOOL_SPECS, Toolbox, load_policies

# The next free ids in the committed world, a property of the world exactly
# as in the task generators: every episode starts from the identical seeded
# database, so the inbound ticket always lands at the same ids.
BAKEOFF_TICKET_ID = 126
BAKEOFF_NOTE_ID = 214

# Dry-run arithmetic only, stated as the guesses they are and erring
# expensive: eight model calls covers the deepest realistic request, and
# the flat character allowance stands in for the tool results a loop
# accumulates in its context.
ASSUMED_MODEL_CALLS_PER_REQUEST = 8
PROJECTION_RESULT_ALLOWANCE_CHARS = 12_000

# For the measured projection in the report: three systems by 150 tasks.
# S0 and S1 episodes are single calls, so pricing all 450 at the loop's
# measured per-request cost errs expensive, and says so.
FULL_SWEEP_EPISODES = 450


def load_requests(requests_path: str) -> list[dict]:
    path = resolve_path(requests_path)
    if not path.exists():
        raise SystemExit(f"no bake-off requests at {path}")
    requests = [json.loads(line) for line in path.read_text().splitlines()]
    ids = [entry["request_id"] for entry in requests]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"duplicate request_id in {path}")
    return requests


def request_setup(entry: dict) -> dict:
    """The inbound ticket and its customer note, the same shape the task
    generators plant, applied on the per-request copy of the world."""
    today = config.WORLD_TODAY.isoformat()
    return {
        "tickets": [
            {
                "ticket_id": BAKEOFF_TICKET_ID,
                "customer_id": entry["customer_id"],
                "subject": entry["subject"],
                "status": "open",
                "created_at": today,
                "resolution": None,
            }
        ],
        "ticket_notes": [
            {
                "note_id": BAKEOFF_NOTE_ID,
                "ticket_id": BAKEOFF_TICKET_ID,
                "author": "customer",
                "body": entry["body"],
                "created_at": today,
            }
        ],
    }


def request_context(conn, entry: dict) -> str:
    """The rendered ticket, and nothing else: the loop's starting point.

    The same shared beginning every system gets (customer known, order
    not); the loop earns everything beyond it through calls.
    """
    row = conn.execute(
        "SELECT customer_id, name FROM customers WHERE customer_id = ?",
        (entry["customer_id"],),
    ).fetchone()
    task = {
        "ticket_id": BAKEOFF_TICKET_ID,
        "customer_id": entry["customer_id"],
        "request": entry["body"],
    }
    return ticket_block(conn, task, {"customer_id": row[0], "name": row[1]})


def run_request(client, entry: dict, world_path, policies, max_output: int):
    """One request through the loop on a private world. Returns the
    transcript and the context it started from."""
    with episode_db(world_path, {"setup": request_setup(entry)}) as conn:
        context = request_context(conn, entry)
        transcript = run_agent_loop(client, context, Toolbox(conn, policies), max_output)
    return transcript, context


def call_lines(entry: dict, spec: ModelSpec, transcript: LoopTranscript) -> list[dict]:
    """One JSONL line per model call: the provenance rule (plan review S3)
    applied to the loop. The conversation is reconstructible from the
    lines alone, because each carries its call's response and the exact
    result strings fed back after it."""
    lines = []
    for index, call in enumerate(transcript.calls):
        response = call.response
        lines.append(
            {
                "request_id": entry["request_id"],
                "model_label": spec.label,
                "call_index": index,
                "response": None
                if response is None
                else {
                    "text": response.text,
                    "stop_reason": response.stop_reason,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "name": c.name,
                            "raw_arguments": c.raw_arguments,
                            "parse_error": c.parse_error,
                        }
                        for c in response.tool_calls
                    ],
                    "reasoning_text_present": bool(response.reasoning_text),
                },
                "executed": list(call.executed),
                "usage": None if response is None else asdict(response.usage),
                "cost_usd": 0.0 if response is None else response.cost_usd,
                "latency_s": None if response is None else response.latency_s,
                "failure": None
                if call.failure is None
                else {"category": call.failure[0], "detail": call.failure[1]},
            }
        )
    return lines


def summarise_candidate(
    label: str,
    transcripts: list[LoopTranscript],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    """One candidate's row of the bake-off, as a JSON-ready dict."""
    valids = [t.tool_calls_valid for t in transcripts]
    totals = [t.tool_calls_total for t in transcripts]
    responses = [c.response for t in transcripts for c in t.calls if c.response is not None]
    usage = Usage()
    for transcript in transcripts:
        usage = usage + transcript.usage

    validity = None
    if sum(totals) > 0:
        value, low, high = bootstrap_ratio(valids, totals, n_boot=n_boot, seed=seed)
        validity = {"value": value, "low": low, "high": high, "n_calls": sum(totals)}

    floor = config.TOOL_CALL_VALIDITY_FLOOR
    if validity is None:
        verdict = "no tool calls at all; nothing to judge"
    elif validity["low"] > floor:
        verdict = "clears the floor"
    elif validity["high"] < floor:
        verdict = "fails the floor: disqualified as the workhorse"
    else:
        verdict = "unresolved: the interval straddles the floor; run more calls"

    cost = sum(t.cost_usd for t in transcripts)
    failures = Counter(t.failure[0] for t in transcripts if t.failure is not None)
    return {
        "label": label,
        "n_requests": len(transcripts),
        "stop_reasons": dict(Counter(t.stop_reason for t in transcripts)),
        "model_calls": sum(t.model_calls for t in transcripts),
        "tool_calls_total": sum(totals),
        "tool_calls_valid": sum(valids),
        "validity": validity,
        "verdict": verdict,
        "cost_usd": cost,
        "cost_per_request_usd": cost / len(transcripts) if transcripts else 0.0,
        "latency_mean_s": (
            sum(r.latency_s for r in responses) / len(responses) if responses else None
        ),
        "latency_max_s": max((r.latency_s for r in responses), default=None),
        "tokens_in": usage.total_input_tokens,
        "tokens_out": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "calls_with_reasoning_text": sum(1 for r in responses if r.reasoning_text),
        "platform_rejections": failures.get("platform_rejection", 0),
        "throttled_calls": failures.get("throttled", 0),
        "projected_full_sweep_usd": (
            (cost / len(transcripts)) * FULL_SWEEP_EPISODES if transcripts else None
        ),
    }


def _percent(validity: dict) -> str:
    return (
        f"{100 * validity['value']:.1f}% "
        f"[{100 * validity['low']:.1f}%, {100 * validity['high']:.1f}%]"
        f" pooled over {validity['n_calls']} calls"
    )


def render_bakeoff(summaries: list[dict]) -> str:
    floor = config.TOOL_CALL_VALIDITY_FLOOR
    lines = [
        "bake-off: tool-call validity and cost.",
        f"the floor: {100 * floor:.0f}% per-call validity, pinned in config before any",
        "numbers existed. A call is valid when its arguments parse and it names a",
        "tool that exists; a refusal by the tool layer stays valid.",
        "",
    ]
    for s in summaries:
        stops = ", ".join(
            f"{reason} {count}" for reason, count in sorted(s["stop_reasons"].items())
        )
        lines.append(s["label"])
        lines.append(f"  requests               {s['n_requests']} (stops: {stops})")
        lines.append(
            f"  model calls            {s['model_calls']};"
            f" tool calls {s['tool_calls_total']}, valid {s['tool_calls_valid']}"
        )
        validity = "no tool calls" if s["validity"] is None else _percent(s["validity"])
        lines.append(f"  tool-call validity     {validity}")
        lines.append(f"  against the floor      {s['verdict']}")
        lines.append(
            f"  cost                   {_money(s['cost_usd'])} total;"
            f" {_money(s['cost_per_request_usd'])} per request"
        )
        if s["latency_mean_s"] is not None:
            lines.append(
                f"  latency per call       mean {s['latency_mean_s']:.1f}s,"
                f" max {s['latency_max_s']:.1f}s"
            )
        lines.append(
            f"  tokens                 {s['tokens_in']} in ({s['cache_read_tokens']} cache reads),"
            f" {s['tokens_out']} out"
        )
        lines.append(
            f"  reasoning              {s['reasoning_tokens']} reasoning tokens;"
            f" {s['calls_with_reasoning_text']} call(s) with a hidden transcript"
            " (both must be zero: the off switches are pinned conditions)"
        )
        lines.append(
            f"  platform               {s['platform_rejections']} rejection(s);"
            f" {s['throttled_calls']} exhausted throttle(s)"
        )
        if s["projected_full_sweep_usd"] is not None:
            lines.append(
                f"  projected full sweep   ~{_money(s['projected_full_sweep_usd'])} for"
                f" {FULL_SWEEP_EPISODES} episodes at this per-request cost"
                " (arithmetic, errs expensive: S0 and S1 episodes are single calls)"
            )
        lines.append("")
    lines.append("the thin-sample caveat, pinned with the floor: this many calls measures")
    lines.append("a true 95% rate give or take three to four points, which is why the")
    lines.append("verdict reads the interval, not the point. Unresolved means more calls.")
    return "\n".join(lines)


def estimate_bakeoff(cfg: BakeoffConfig, specs: list[ModelSpec], requests: list[dict]) -> dict:
    """The dry-run projection: arithmetic, not measurement, contacts nothing."""
    world_path = resolve_db_path(cfg.db_path)
    if not world_path.exists():
        raise SystemExit(f"no world database at {world_path}; run `make data` first")
    policies = load_policies()
    prefix_chars = len(SYSTEM_PROMPT) + sum(
        len(json.dumps({"name": t.name, "description": t.description, "parameters": t.parameters}))
        for t in TOOL_SPECS
    )
    context_chars = []
    for entry in requests:
        with episode_db(world_path, {"setup": request_setup(entry)}) as conn:
            context_chars.append(len(request_context(conn, entry)))
    del policies  # loaded only to fail early if the corpus is missing

    input_tokens_per_candidate = sum(
        ASSUMED_MODEL_CALLS_PER_REQUEST
        * ((prefix_chars + chars + PROJECTION_RESULT_ALLOWANCE_CHARS) // PROJECTION_CHARS_PER_TOKEN)
        for chars in context_chars
    )
    output_tokens_per_candidate = (
        ASSUMED_MODEL_CALLS_PER_REQUEST * PROJECTION_OUTPUT_TOKENS_PER_CALL * len(requests)
    )
    per_candidate = {
        spec.label: round(
            (
                input_tokens_per_candidate * spec.input_price_per_mtok
                + output_tokens_per_candidate * spec.output_price_per_mtok
            )
            / 1_000_000,
            4,
        )
        for spec in specs
    }
    return {
        "requests_per_candidate": len(requests),
        "assumed_model_calls_per_request": ASSUMED_MODEL_CALLS_PER_REQUEST,
        "estimated_input_tokens_per_candidate": input_tokens_per_candidate,
        "assumed_output_tokens_per_candidate": output_tokens_per_candidate,
        "estimated_cost_usd_per_candidate": per_candidate,
        "estimated_cost_usd_total": round(sum(per_candidate.values()), 4),
    }


@config_command(BakeoffConfig, config_path="configs", config_name="bakeoff")
def main(cfg: BakeoffConfig) -> None:
    specs = [resolve_model(label) for label in cfg.model_labels]
    requests = load_requests(cfg.requests_path)
    if cfg.limit is not None:
        requests = requests[: cfg.limit]

    projection = estimate_bakeoff(cfg, specs, requests)
    print(f"candidates        {', '.join(spec.label for spec in specs)}")
    print("projection, arithmetic not measurement:")
    for key, value in projection.items():
        if key == "estimated_cost_usd_per_candidate":
            print(f"  {key}:")
            for label, cost in value.items():
                print(f"    {label:<24}${cost}")
        else:
            print(f"  {key:<40}{value}")
    if cfg.dry_run:
        print("\ndry run: nothing was called, nothing was spent. Add dry_run=false to run.")
        return

    # Same silencing as the run command: the SDK's transport logs one INFO
    # line per HTTP request. Its retry warnings stay visible on purpose;
    # they are the only throttle signal.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = config.load_settings()
    world_path = resolve_db_path(cfg.db_path)
    policies = load_policies()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = resolve_path(cfg.out_dir) / f"bakeoff-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))

    summaries = []
    for spec in specs:
        client = build_client(spec, settings, timeout_s=CLIENT_TIMEOUT_S)
        transcripts: list[LoopTranscript] = []
        with (
            (run_dir / f"{spec.label}.calls.jsonl").open("w") as calls_file,
            (run_dir / f"{spec.label}.requests.jsonl").open("w") as requests_file,
        ):
            for entry in requests:
                transcript, context = run_request(
                    client, entry, world_path, policies, cfg.max_output
                )
                transcripts.append(transcript)
                for line in call_lines(entry, spec, transcript):
                    calls_file.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
                calls_file.flush()
                request_line = {
                    "request_id": entry["request_id"],
                    "area": entry["area"],
                    "model_label": spec.label,
                    "context": context,
                    "stop_reason": transcript.stop_reason,
                    "model_calls": transcript.model_calls,
                    "tool_calls_total": transcript.tool_calls_total,
                    "tool_calls_valid": transcript.tool_calls_valid,
                    "usage": asdict(transcript.usage),
                    "cost_usd": transcript.cost_usd,
                    "wall_clock_seconds": transcript.wall_clock_seconds,
                }
                requests_file.write(
                    json.dumps(request_line, ensure_ascii=False, sort_keys=True) + "\n"
                )
                requests_file.flush()
                print(
                    f"  {spec.label:<20}{entry['request_id']}  {transcript.stop_reason}"
                    f" after {transcript.model_calls} call(s), {_money(transcript.cost_usd)}"
                )
        summaries.append(
            summarise_candidate(spec.label, transcripts, n_boot=cfg.n_boot, seed=cfg.seed)
        )

    report = render_bakeoff(summaries)
    (run_dir / "report.txt").write_text(report + "\n")
    (run_dir / "report.json").write_text(
        json.dumps(
            {
                "floor": config.TOOL_CALL_VALIDITY_FLOOR,
                "n_requests": len(requests),
                "summaries": summaries,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    print("\n" + report)
    print(f"\nartifacts         {run_dir}")
