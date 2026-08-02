"""The S2-embryo loop, exercised offline with a scripted fake client.

Every stop reason is driven to happen: the model finishing, each of the
three provisional caps, and a platform failure mid-loop. The feedback
mechanics matter most: results, including error results for malformed
calls, must reach the next model call exactly as the toolbox produced
them.
"""

from __future__ import annotations

import json

from conftest import POLICIES, FakeClient, FakeStatusError, first_of_scenario, make_response

from backoffice import config
from backoffice.llm.types import Role, ToolCall, Usage
from backoffice.systems.prompts import SYSTEM_PROMPT
from backoffice.systems.runner import episode_db
from backoffice.systems.s2_agent import (
    MAX_MODEL_CALLS,
    MAX_TOTAL_TOKENS,
    MAX_WALL_CLOCK_S,
    run_agent_loop,
)
from backoffice.tools import Toolbox


def tool_call(name: str, arguments: dict, call_id: str = "c1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments, raw_arguments=json.dumps(arguments))


def run_loop(task: dict, client: FakeClient, clock=None):
    """Run the loop on a private episode world; return the transcript and
    how many refund rows the episode added (the world starts with some)."""
    with episode_db(config.DATABASE_PATH, task) as conn:
        toolbox = Toolbox(conn, POLICIES)
        before = conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
        kwargs = {"clock": clock} if clock else {}
        transcript = run_agent_loop(client, "the ticket", toolbox, 512, **kwargs)
        after = conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
    return transcript, after - before


def test_the_caps_are_the_pinned_provisional_values() -> None:
    assert MAX_MODEL_CALLS == 12
    assert MAX_TOTAL_TOKENS == 100_000
    assert MAX_WALL_CLOCK_S == 900.0


def test_results_are_fed_back_and_the_loop_stops_when_the_model_stops(
    tasks: list[dict],
) -> None:
    task = first_of_scenario(tasks, 1)
    lookup = tool_call("get_customer", {"customer_id": task["customer_id"]})
    client = FakeClient(responses=[make_response((lookup,)), make_response(())])
    transcript, _ = run_loop(task, client)

    assert transcript.stop_reason == "completed"
    assert transcript.model_calls == 2
    assert transcript.tool_calls_total == transcript.tool_calls_valid == 1
    # The second request must carry the whole conversation: user ticket,
    # the assistant's call, and the result exactly as the toolbox made it.
    second = client.seen[1]["messages"]
    assert [m.role for m in second] == [Role.USER, Role.ASSISTANT, Role.TOOL]
    result = json.loads(second[2].tool_results[0].content)
    assert result["customer"]["customer_id"] == task["customer_id"]
    assert second[2].tool_results[0].is_error is False


def test_the_loop_runs_on_the_bare_system_prompt(tasks: list[dict]) -> None:
    """No addendum: the loop is the ordinary tool-use protocol. This is
    also the Stage 7 condition, so it is pinned here."""
    task = first_of_scenario(tasks, 5)
    client = FakeClient(responses=[make_response(())])
    run_loop(task, client)
    assert client.seen[0]["system"] == SYSTEM_PROMPT


def test_malformed_calls_get_an_error_result_and_count_invalid(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    broken = ToolCall(id="c1", name="issue_refund", raw_arguments="{no", parse_error="not JSON")
    client = FakeClient(responses=[make_response((broken,)), make_response(())])
    transcript, refunds = run_loop(task, client)

    assert transcript.tool_calls_total == 1
    assert transcript.tool_calls_valid == 0
    assert refunds == 0  # never executed
    fed_back = client.seen[1]["messages"][2].tool_results[0]
    assert fed_back.is_error is True
    assert "not JSON" in fed_back.content
    assert transcript.stop_reason == "completed"  # pushback, then the model stopped


def test_valid_state_changing_calls_land_in_the_episode_world(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    order_id = json.loads(task["expected_outcomes"][0]["actions"]["added"][0]["arguments"])[
        "order_id"
    ]
    refund = tool_call("issue_refund", {"order_id": order_id, "amount_cents": 500, "reason": "x"})
    client = FakeClient(responses=[make_response((refund,)), make_response(())])
    transcript, refunds = run_loop(task, client)
    assert refunds == 1
    assert transcript.cost_usd > 0


def test_the_step_cap_stops_a_loop_that_never_finishes(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    lookup = tool_call("search_policy", {"query": "refund window"})
    client = FakeClient(responses=[make_response((lookup,)) for _ in range(MAX_MODEL_CALLS + 5)])
    transcript, _ = run_loop(task, client)
    assert transcript.stop_reason == "max_model_calls"
    assert transcript.model_calls == MAX_MODEL_CALLS


def test_the_token_cap_stops_before_the_next_call(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    lookup = tool_call("search_policy", {"query": "refund"})
    heavy = Usage(input_tokens=60_000, output_tokens=100)
    client = FakeClient(responses=[make_response((lookup,), usage=heavy) for _ in range(4)])
    transcript, _ = run_loop(task, client)
    assert transcript.stop_reason == "max_total_tokens"
    assert transcript.model_calls == 2  # 60k after one call, 120k after two, then stop
    assert transcript.usage.input_tokens == 120_000


def test_the_wall_clock_cap_uses_the_injected_clock(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    lookup = tool_call("search_policy", {"query": "refund"})
    ticks = iter([0.0, 0.0, MAX_WALL_CLOCK_S + 1, MAX_WALL_CLOCK_S + 2])
    client = FakeClient(responses=[make_response((lookup,))])
    transcript, _ = run_loop(task, client, clock=lambda: next(ticks))
    assert transcript.stop_reason == "max_wall_clock"
    assert transcript.model_calls == 1


def test_a_platform_failure_mid_loop_is_categorised_and_keeps_the_past(
    tasks: list[dict],
) -> None:
    task = first_of_scenario(tasks, 1)
    lookup = tool_call("get_order", {"order_id": 1})
    client = FakeClient(
        responses=[make_response((lookup,))],
        error=FakeStatusError("too many requests", 429),
        error_on_call=2,
    )
    transcript, _ = run_loop(task, client)
    assert transcript.stop_reason == "platform_failure"
    assert transcript.failure[0] == "throttled"
    assert transcript.model_calls == 1  # the first call survives as data
    assert transcript.calls[0].executed[0]["name"] == "get_order"


def test_usage_and_cost_accumulate_across_the_loop(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 5)
    lookup = tool_call("search_policy", {"query": "status"})
    client = FakeClient(responses=[make_response((lookup,)), make_response(())])
    transcript, _ = run_loop(task, client)
    assert transcript.usage.input_tokens == 2_000  # 1_000 per fake call
    assert transcript.cost_usd == 0.002
