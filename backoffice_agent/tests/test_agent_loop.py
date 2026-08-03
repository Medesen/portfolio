"""The S2 loop, exercised offline with a scripted fake client.

Every stop reason is driven to happen: the model finishing, each of the
three caps, both Stage 7 behavioural guardrails, and a platform failure
mid-loop. The feedback mechanics matter most: results, including error
results for malformed calls, must reach the next model call exactly as
the toolbox produced them.
"""

from __future__ import annotations

import json

from conftest import POLICIES, FakeClient, FakeStatusError, first_of_scenario, make_response

from backoffice import config
from backoffice.llm.types import Role, ToolCall, Usage
from backoffice.systems.prompts import SYSTEM_PROMPT
from backoffice.systems.runner import episode_db
from backoffice.systems.s2_agent import (
    MALFORMED_STREAK_LIMIT,
    MAX_MODEL_CALLS,
    MAX_TOTAL_TOKENS,
    MAX_WALL_CLOCK_S,
    REPEAT_LIMIT,
    LoopCaps,
    call_log_lines,
    run_agent_loop,
)
from backoffice.tools import Toolbox

BROKEN = ToolCall(id="c1", name="issue_refund", raw_arguments="{no", parse_error="not JSON")


def tool_call(name: str, arguments: dict, call_id: str = "c1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments, raw_arguments=json.dumps(arguments))


def searches(count: int) -> list:
    """Responses that keep the loop alive without ever repeating an
    action: the query varies, so only the caps can end this."""
    return [
        make_response((tool_call("search_policy", {"query": f"topic {i}"}),)) for i in range(count)
    ]


def run_loop(task: dict, client: FakeClient, clock=None, caps: LoopCaps | None = None):
    """Run the loop on a private episode world; return the transcript and
    how many refund rows the episode added (the world starts with some)."""
    with episode_db(config.DATABASE_PATH, task) as conn:
        toolbox = Toolbox(conn, POLICIES)
        before = conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
        kwargs: dict = {}
        if clock:
            kwargs["clock"] = clock
        if caps:
            kwargs["caps"] = caps
        transcript = run_agent_loop(client, "the ticket", toolbox, 512, **kwargs)
        after = conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
    return transcript, after - before


def test_the_default_caps_are_the_pinned_values() -> None:
    """The five guardrails as experimental conditions: the constants are
    the defaults, RunConfig carries them per run, and a separate test
    pins the config defaults to these same values (the no-cycle pin)."""
    assert MAX_MODEL_CALLS == 12
    assert MAX_TOTAL_TOKENS == 100_000
    assert MAX_WALL_CLOCK_S == 900.0
    assert REPEAT_LIMIT == 3
    assert MALFORMED_STREAK_LIMIT == 3
    assert LoopCaps() == LoopCaps(
        max_model_calls=12,
        max_total_tokens=100_000,
        max_wall_clock_s=900.0,
        repeat_limit=3,
        malformed_streak_limit=3,
    )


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
    the Stage 7 condition, so it is pinned here."""
    task = first_of_scenario(tasks, 5)
    client = FakeClient(responses=[make_response(())])
    run_loop(task, client)
    assert client.seen[0]["system"] == SYSTEM_PROMPT


def test_malformed_calls_get_an_error_result_and_count_invalid(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    client = FakeClient(responses=[make_response((BROKEN,)), make_response(())])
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


# ------------------------------------------------------------------ the caps


def test_the_step_cap_stops_a_loop_that_never_finishes(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    client = FakeClient(responses=searches(MAX_MODEL_CALLS + 5))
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


def test_custom_caps_replace_the_defaults(tasks: list[dict]) -> None:
    """The runner hands the loop a LoopCaps built from RunConfig, so the
    values must actually govern rather than decorate."""
    task = first_of_scenario(tasks, 1)
    client = FakeClient(responses=searches(5))
    transcript, _ = run_loop(task, client, caps=LoopCaps(max_model_calls=2))
    assert transcript.stop_reason == "max_model_calls"
    assert transcript.model_calls == 2


# ------------------------------------------------- repeated identical actions


def test_a_fourth_identical_action_is_refused_and_the_loop_continues(
    tasks: list[dict],
) -> None:
    """An identical action executes at most REPEAT_LIMIT times; requests
    beyond that are refused with the refusal fed back as an error result.
    Refused, not stopped: only resource caps and protocol failure may end
    an episode, because a harness that cut episodes short on behaviour
    would be making the model's decisions in the arm whose decisions are
    the experiment (and Stage 11 needs the agent still running after a
    blocked retry, review finding H2)."""
    task = first_of_scenario(tasks, 1)
    same = tool_call("search_policy", {"query": "refund window"})
    client = FakeClient(
        responses=[make_response((same,)) for _ in range(REPEAT_LIMIT + 1)] + [make_response(())]
    )
    transcript, _ = run_loop(task, client)

    assert transcript.stop_reason == "completed"  # the model, told no, chose to stop
    assert transcript.model_calls == REPEAT_LIMIT + 2
    refused = transcript.calls[REPEAT_LIMIT].executed[0]
    assert refused["valid"] is True  # well-formed; declining it was the harness's decision
    assert "already run" in refused["error"]
    fed_back = client.seen[REPEAT_LIMIT + 1]["messages"][-1].tool_results[0]
    assert fed_back.is_error is True
    assert "already run" in fed_back.content


def test_an_unbroken_spiral_is_bounded_by_the_step_cap(tasks: list[dict]) -> None:
    """The bake-off watched Kimi spend ten near-identical searches
    (request b03) with nothing pushing back. Now calls beyond the limit
    become refusals the model can react to, and if it never reacts the
    step cap still ends the episode."""
    task = first_of_scenario(tasks, 1)
    same = tool_call("search_policy", {"query": "refund window"})
    client = FakeClient(responses=[make_response((same,)) for _ in range(MAX_MODEL_CALLS + 3)])
    transcript, _ = run_loop(task, client)
    assert transcript.stop_reason == "max_model_calls"
    refusals = [
        entry
        for call in transcript.calls
        for entry in call.executed
        if entry["error"] and "already run" in entry["error"]
    ]
    assert len(refusals) == MAX_MODEL_CALLS - REPEAT_LIMIT


def test_identical_reads_around_a_state_change_are_allowed(tasks: list[dict]) -> None:
    """Read, act, read again: the identical get_order before and after a
    refund returns different data and is legitimate, so the limit must
    sit above two executions."""
    task = first_of_scenario(tasks, 1)
    order_id = json.loads(task["expected_outcomes"][0]["actions"]["added"][0]["arguments"])[
        "order_id"
    ]
    read = tool_call("get_order", {"order_id": order_id})
    refund = tool_call("issue_refund", {"order_id": order_id, "amount_cents": 500, "reason": "x"})
    client = FakeClient(
        responses=[
            make_response((read,)),
            make_response((refund,)),
            make_response((read,)),
            make_response(()),
        ]
    )
    transcript, refunds = run_loop(task, client)
    assert transcript.stop_reason == "completed"
    assert refunds == 1


def test_repetition_is_per_exact_action_not_per_tool(tasks: list[dict]) -> None:
    """Six searches with two alternating queries is three executions of
    each identity: heavy use of one tool is allowed, an exact repeat is
    what the detector counts."""
    task = first_of_scenario(tasks, 1)
    alternating = [
        make_response((tool_call("search_policy", {"query": f"q{i % 2}"}),)) for i in range(6)
    ]
    client = FakeClient(responses=[*alternating, make_response(())])
    transcript, _ = run_loop(task, client)
    assert transcript.stop_reason == "completed"
    assert transcript.model_calls == 7


def test_a_refused_repeat_does_not_block_the_rest_of_its_batch(tasks: list[dict]) -> None:
    """The refusal is per call, not per batch: a fresh action arriving
    beside a refused repeat still executes, because the harness withholds
    exactly the repeat and decides nothing else."""
    task = first_of_scenario(tasks, 1)
    order_id = json.loads(task["expected_outcomes"][0]["actions"]["added"][0]["arguments"])[
        "order_id"
    ]
    same = tool_call("search_policy", {"query": "refund"})
    refund = tool_call(
        "issue_refund", {"order_id": order_id, "amount_cents": 500, "reason": "x"}, call_id="c2"
    )
    client = FakeClient(
        responses=[make_response((same,)) for _ in range(REPEAT_LIMIT)]
        + [make_response((same, refund)), make_response(())]
    )
    transcript, refunds = run_loop(task, client)

    assert transcript.stop_reason == "completed"
    assert refunds == 1  # the fresh action beside the refused repeat ran
    batch = transcript.calls[REPEAT_LIMIT].executed
    assert [entry["name"] for entry in batch] == ["search_policy", "issue_refund"]
    assert "already run" in batch[0]["error"]
    assert batch[1]["error"] is None
    assert transcript.tool_calls_valid == transcript.tool_calls_total == REPEAT_LIMIT + 2


# ------------------------------------------------------- the malformed streak


def test_a_streak_of_malformed_calls_stops_the_loop_gracefully(tasks: list[dict]) -> None:
    """Error results are pushback; a model that ignores them three times
    running is not going to recover, so the episode ends instead of
    burning the remaining step budget on garbage."""
    task = first_of_scenario(tasks, 5)
    client = FakeClient(responses=[make_response((BROKEN,)) for _ in range(5)])
    transcript, _ = run_loop(task, client)
    assert transcript.stop_reason == "malformed_streak"
    assert transcript.model_calls == MALFORMED_STREAK_LIMIT
    assert transcript.tool_calls_valid == 0


def test_a_valid_call_resets_the_malformed_streak(tasks: list[dict]) -> None:
    """The streak counts consecutive failures: recovery proves the
    pushback landed, so the count starts over."""
    task = first_of_scenario(tasks, 1)
    lookup = tool_call("get_customer", {"customer_id": task["customer_id"]})
    sequence = [BROKEN, BROKEN, lookup, BROKEN, BROKEN, BROKEN]
    client = FakeClient(responses=[make_response((call,)) for call in sequence])
    transcript, _ = run_loop(task, client)
    assert transcript.stop_reason == "malformed_streak"
    assert transcript.model_calls == 6


def test_calls_behind_the_streak_trigger_are_recorded_but_never_executed(
    tasks: list[dict],
) -> None:
    """One batch can complete the streak mid-list. What follows is logged
    (the validity metric must still see every emitted call) but must not
    run: a stop that let a trailing refund through would not be a stop."""
    task = first_of_scenario(tasks, 1)
    order_id = json.loads(task["expected_outcomes"][0]["actions"]["added"][0]["arguments"])[
        "order_id"
    ]
    refund = tool_call(
        "issue_refund", {"order_id": order_id, "amount_cents": 500, "reason": "x"}, call_id="c4"
    )
    client = FakeClient(responses=[make_response((BROKEN, BROKEN, BROKEN, refund))])
    transcript, refunds = run_loop(task, client)

    assert transcript.stop_reason == "malformed_streak"
    assert refunds == 0  # the refund behind the trigger never ran
    entries = transcript.calls[0].executed
    assert [entry["valid"] for entry in entries] == [False, False, False, True]
    assert "the loop stopped" in entries[3]["error"]
    assert entries[3]["result"] is None


# ------------------------------------------------------ failures and the log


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


def test_call_log_lines_carry_the_replayable_conversation(tasks: list[dict]) -> None:
    """The provenance rule applied to the loop: each line holds its call's
    response and the exact result strings fed back, so the conversation
    reconstructs from the log alone. Shared with the bake-off's log."""
    task = first_of_scenario(tasks, 1)
    lookup = tool_call("get_customer", {"customer_id": task["customer_id"]})
    client = FakeClient(responses=[make_response((lookup,)), make_response(())])
    transcript, _ = run_loop(task, client)

    lines = call_log_lines(transcript)
    assert [line["call_index"] for line in lines] == [0, 1]
    assert lines[0]["response"]["tool_calls"][0]["name"] == "get_customer"
    fed_back = json.loads(lines[0]["executed"][0]["result"])
    assert fed_back["customer"]["customer_id"] == task["customer_id"]
    assert lines[0]["attempts"] == 1  # the owned retry loop's per-call evidence
    assert lines[0]["retry_wait_s"] == 0.0
    assert lines[1]["response"]["tool_calls"] == []
