"""S2 through the runner: config to caps to loop to scored end state.

The loop itself is tested in test_agent_loop.py; this file covers the
plumbing Stage 7 added around it. The two things most worth holding are
the conditions: the caps a run actually used come from RunConfig and
land in its artifacts, and the loop runs on the bare system prompt with
a context that is byte-identical to the ticket section every other
system starts from.
"""

from __future__ import annotations

import json
from pathlib import Path

from conftest import (
    POLICIES,
    FakeClient,
    FakeStatusError,
    calls_from,
    first_of_scenario,
    make_response,
)

from backoffice import config
from backoffice.config_models import RunConfig
from backoffice.llm.types import ToolCall
from backoffice.systems import s2_agent
from backoffice.systems.prompts import SYSTEM_PROMPT
from backoffice.systems.render import CUSTOMER_SECTION, ORDERS_SECTION
from backoffice.systems.runner import (
    ASSUMED_MODEL_CALLS_PER_REQUEST,
    build_episode_context,
    episode_db,
    estimate_run,
    run_episode,
    run_tasks,
)
from backoffice.systems.s0_single_shot import build_context


def tool_call(name: str, arguments: dict, call_id: str = "c1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments, raw_arguments=json.dumps(arguments))


def test_the_s2_context_is_the_ticket_alone_and_shares_s0s_bytes(tasks: list[dict]) -> None:
    """The shared-rendering discipline extended to the third arm: S2's
    whole context is the exact opening bytes of S0's dump, so the arms
    differ in what they are handed, never in how it is rendered."""
    task = first_of_scenario(tasks, 1)
    with episode_db(config.DATABASE_PATH, task) as conn:
        dump = build_context(conn, task, POLICIES)
        context, mechanical = build_episode_context(conn, "s2", task, POLICIES)
    assert mechanical == []
    assert dump.startswith(context)
    assert context.startswith("== The open ticket ==")
    # The ticket and nothing else: what the other systems are handed, S2
    # must earn through calls.
    assert CUSTOMER_SECTION not in context
    assert ORDERS_SECTION not in context


def test_the_loop_config_defaults_are_the_pinned_constants() -> None:
    """RunConfig cannot import s2_agent (the import would be a cycle), so
    its defaults are literals and this pin keeps them honest, the same
    arrangement as the seed and the dev-model label."""
    cfg = RunConfig()
    assert cfg.s2_max_calls == s2_agent.MAX_MODEL_CALLS
    assert cfg.s2_max_total == s2_agent.MAX_TOTAL_TOKENS
    assert cfg.s2_max_seconds == s2_agent.MAX_WALL_CLOCK_S
    assert cfg.s2_repeat_limit == s2_agent.REPEAT_LIMIT
    assert cfg.s2_malformed_limit == s2_agent.MALFORMED_STREAK_LIMIT


def test_an_s2_episode_scores_the_end_state_the_loop_produced(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    correct = make_response(calls_from(task["expected_outcomes"][0]))
    client = FakeClient(responses=[correct, make_response(())])
    record, lines = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024, system="s2")

    assert record.verdict.success
    assert record.steps == 2
    assert record.stop_reason == "completed"
    assert record.tool_calls_total == record.tool_calls_valid == 2
    assert record.cost_usd > 0
    # One log line per model call, the request once on the first, and the
    # bare system prompt: the pinned S2 condition, now through the runner.
    assert len(lines) == 2
    assert lines[0]["request"]["system"] == SYSTEM_PROMPT
    assert lines[0]["request"]["user"].startswith("== The open ticket ==")
    assert "request" not in lines[1]
    assert all(line["task_id"] == task["task_id"] for line in lines)
    assert client.seen[0]["system"] == SYSTEM_PROMPT


def test_a_platform_failure_mid_loop_reaches_the_record(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    lookup = tool_call("get_customer", {"customer_id": task["customer_id"]})
    client = FakeClient(
        responses=[make_response((lookup,))],
        error=FakeStatusError("too many requests", 429),
        error_on_call=2,
    )
    record, lines = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024, system="s2")
    assert record.throttled_calls == 1
    assert record.steps == 1  # the first call survives as data
    assert record.stop_reason == "platform_failure"
    assert lines[-1]["failure"]["category"] == "throttled"


def test_the_caps_flow_from_config_through_the_run_to_the_artifacts(tmp_path: Path) -> None:
    """A run's guardrails are the config's guardrails: s2_max_calls=2 must
    actually stop the loop at two calls, and the exit must land in
    episodes.jsonl where the free compare command can read it."""
    spinner = [
        make_response((tool_call("search_policy", {"query": f"topic {i}"}),)) for i in range(5)
    ]
    client = FakeClient(responses=spinner)
    cfg = RunConfig(system="s2", limit=1, n_boot=100, s2_max_calls=2)
    run_dir = tmp_path / "run"
    report = run_tasks(cfg, config.DEV_MODEL, client, run_dir)

    assert report.n_episodes == 1
    assert report.mean_steps == 2
    episodes = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()]
    assert episodes[0]["stop_reason"] == "max_model_calls"
    assert episodes[0]["steps"] == 2
    calls = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 2  # one line per model call, not per episode
    assert all(call["system"] == "s2" for call in calls)
    assert all(call["model_label"] == config.DEV_MODEL.label for call in calls)
    assert "request" in calls[0]
    assert "request" not in calls[1]


def test_the_s2_projection_states_its_call_assumption() -> None:
    """Offline arithmetic cannot know how long a loop runs, so the dry
    run projects the stated eight calls per episode and prices each with
    the result allowance, erring expensive."""
    projection = estimate_run(RunConfig(system="s2", limit=2), config.DEV_MODEL)
    assert projection["episodes"] == 2
    assert projection["model_calls"] == 2 * ASSUMED_MODEL_CALLS_PER_REQUEST
    single = estimate_run(RunConfig(limit=2), config.DEV_MODEL)
    assert projection["estimated_cost_usd"] > single["estimated_cost_usd"]
