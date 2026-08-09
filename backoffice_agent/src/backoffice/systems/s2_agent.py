"""S2: the hand-written tool loop, at full Stage 7 strength.

The model chooses which tool to call, sees the result, decides what to do
next, and decides when to stop. Written for the bake-off (PLAN.md 3.0.2)
as an embryo with three caps; grown at Stage 7 into the plan's full set
of five guardrails: the step cap, the token cap, the wall-clock timeout,
detection of repeated identical actions, and a graceful stop after a
streak of malformed calls.

The guardrails are experimental conditions, not scaffolding: the caps
change the cost and time numbers directly, so their values ride in
RunConfig, land in every run's config snapshot, and belong in the README
beside the results. The constants below are the defaults; a test pins
the config defaults to them so the two cannot drift apart.

The loop is hand-written rather than an SDK tool runner, and that is the
point, not thrift: S2's control flow is the thing the whole experiment
varies, so it must be instrumentable and cappable, and SDK runners vary
across providers, which would make the model comparison less clean.

Three mechanics worth stating:

Every tool call gets a result message, including malformed ones. The wire
protocol requires a result for every call id, and an error fed back is
pushback the model can use; a malformed call still counts invalid in the
metric, exactly as in the single-shot arms.

The loop runs on the bare SYSTEM_PROMPT, no addendum. S0 and S1 need
their conditions explained because those conditions are unusual; the loop
IS the ordinary tool-use protocol and needs no explaining.

A platform failure mid-loop ends the episode but keeps everything before
it: the calls already made are data, and the failure is categorised (M6)
rather than blamed on the model.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from backoffice.llm.base import LLMClient
from backoffice.llm.failures import classify_failure
from backoffice.llm.types import ChatResponse, Message, Role, ToolResult, Usage
from backoffice.systems.prompts import SYSTEM_PROMPT
from backoffice.systems.render import ticket_block
from backoffice.tools import Toolbox
from backoffice.tools.schemas import TOOL_NAMES

# The three caps, unchanged since the bake-off. Reasoning for the values:
# the deepest declared depth is 8 tool calls and one model call may carry
# several, so 12 model calls is roomy without letting a spiral run; 100k
# tokens is a few cents on the cheap candidates and under half a dollar
# on Kimi in the worst case; 900 seconds clears twelve repeats of the
# worst latency this project has observed (61.4s) while still bounding a
# hung episode.
MAX_MODEL_CALLS = 12
MAX_TOTAL_TOKENS = 100_000
MAX_WALL_CLOCK_S = 900.0

# The two behavioural guardrails, added at Stage 7, with deliberately
# different consequences. An action is the same action when its tool name
# and its exact parsed arguments match. It may execute REPEAT_LIMIT times
# per episode; requests beyond that are refused, with the refusal fed
# back as an error result, and the loop continues. Refusal rather than
# stopping, because only resource caps and protocol failure may end an
# episode: a harness that cut episodes short on behaviour would be making
# the model's decisions in the arm whose decisions are the experiment,
# and Stage 11 needs the agent still running after a blocked retry
# (review finding H2; its guardrail-off arm is s2_repeat_limit set high,
# its strict arm is 1). Three executions allow the legitimate
# read-act-read-again pattern (the identical get_order before and after a
# refund returns different data) with one spare; the bake-off watched
# Kimi spend ten calls re-searching (request b03) with nothing to push
# back, and this turns calls four onward of such a spiral into refusals
# while the step cap still bounds the episode. A streak of malformed
# calls is different: the model is failing to speak the protocol at all,
# error feedback is demonstrably not landing, and continuing is pure
# waste, so after MALFORMED_STREAK_LIMIT consecutive malformed calls the
# loop stops gracefully.
REPEAT_LIMIT = 3
MALFORMED_STREAK_LIMIT = 3


@dataclass(frozen=True)
class LoopCaps:
    """The five guardrails as one value, defaulting to the pinned
    constants. The runner builds one of these from RunConfig, so every
    run's snapshot records the exact conditions its numbers were
    measured under."""

    max_model_calls: int = MAX_MODEL_CALLS
    max_total_tokens: int = MAX_TOTAL_TOKENS
    max_wall_clock_s: float = MAX_WALL_CLOCK_S
    repeat_limit: int = REPEAT_LIMIT
    malformed_streak_limit: int = MALFORMED_STREAK_LIMIT


DEFAULT_CAPS = LoopCaps()


@dataclass(frozen=True)
class LoopCall:
    """One model call inside the loop, with what the harness did about it.

    `executed` entries carry the same name/valid/error shape the runner
    logs, plus `result`: the exact content string produced for feedback,
    kept so a transcript can be replayed from the log alone. (When the
    loop stops on this batch, the batch's results never reach the model;
    the strings are kept regardless.) `result` is None only for calls
    behind a mid-batch stop, which were never executed at all.
    """

    response: ChatResponse | None
    executed: tuple[dict, ...]
    failure: tuple[str, str] | None  # (category, detail) when the platform failed


@dataclass(frozen=True)
class LoopTranscript:
    """One episode of the loop: every call, why it stopped, and the totals."""

    calls: tuple[LoopCall, ...]
    stop_reason: str  # completed | max_model_calls | max_total_tokens
    #                 | max_wall_clock | malformed_streak | platform_failure
    usage: Usage
    cost_usd: float
    wall_clock_seconds: float

    @property
    def model_calls(self) -> int:
        return sum(1 for call in self.calls if call.response is not None)

    @property
    def tool_calls_total(self) -> int:
        return sum(len(call.response.tool_calls) for call in self.calls if call.response)

    @property
    def tool_calls_valid(self) -> int:
        return sum(1 for call in self.calls for entry in call.executed if entry["valid"])

    @property
    def failure(self) -> tuple[str, str] | None:
        return self.calls[-1].failure if self.calls else None


def agent_context(conn: sqlite3.Connection, task: dict) -> str:
    """The rendered ticket, and nothing else: the loop's starting point.

    The same shared beginning every system gets (customer known, order
    not); the loop earns everything else through calls. Rendered through
    the shared ticket_block, so S2's opening bytes are identical to the
    ticket section of S0's dump and S1's context, held by test.
    """
    row = conn.execute(
        "SELECT customer_id, name FROM customers WHERE customer_id = ?",
        (task["customer_id"],),
    ).fetchone()
    return ticket_block(conn, task, {"customer_id": row[0], "name": row[1]})


@dataclass
class _Guards:
    """Mutable per-episode state behind the two behavioural guardrails."""

    caps: LoopCaps
    execution_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    malformed_streak: int = 0


def _execute_batch(
    response: ChatResponse, toolbox: Toolbox, guards: _Guards
) -> tuple[list[dict], list[ToolResult], str | None]:
    """Execute one response's calls in order, guardrails checked per call.

    Returns the executed entries, the results to feed back, and the stop
    reason the malformed-streak guardrail raised (None when the loop may
    continue). A repeat beyond the limit is refused rather than executed,
    the refusal fed back like any other error, and the loop carries on: a
    refused call is well-formed and still counts valid in the metric,
    because declining to run it is the harness's decision, not a defect
    in the model's call. Only the streak stops the loop, and calls behind
    that trigger are recorded but never executed.
    """
    executed: list[dict] = []
    results: list[ToolResult] = []
    stopping: str | None = None
    for call in response.tool_calls:
        valid = call.is_parseable and call.name in TOOL_NAMES
        if stopping is not None:
            skip = f"not executed: the loop stopped ({stopping})"
            executed.append({"name": call.name, "valid": valid, "error": skip, "result": None})
            continue
        if not valid:
            guards.malformed_streak += 1
            error = call.parse_error or f"no tool named {call.name!r}"
            content = json.dumps({"error": error}, ensure_ascii=False, sort_keys=True)
            executed.append({"name": call.name, "valid": False, "error": error, "result": content})
            results.append(ToolResult(tool_call_id=call.id, content=content, is_error=True))
            if guards.malformed_streak >= guards.caps.malformed_streak_limit:
                stopping = "malformed_streak"
            continue
        guards.malformed_streak = 0
        action = (call.name, json.dumps(call.arguments, sort_keys=True))
        if guards.execution_counts.get(action, 0) >= guards.caps.repeat_limit:
            refusal = (
                f"not executed: {call.name} with these exact arguments has"
                f" already run {guards.caps.repeat_limit} times in this episode"
                " and is not executed again"
            )
            content = json.dumps({"error": refusal}, ensure_ascii=False, sort_keys=True)
            executed.append({"name": call.name, "valid": True, "error": refusal, "result": content})
            results.append(ToolResult(tool_call_id=call.id, content=content, is_error=True))
            continue
        guards.execution_counts[action] = guards.execution_counts.get(action, 0) + 1
        result = toolbox.execute(call.name, dict(call.arguments))
        error = result.get("error")
        content = json.dumps(result, ensure_ascii=False, sort_keys=True)
        executed.append({"name": call.name, "valid": True, "error": error, "result": content})
        results.append(
            ToolResult(tool_call_id=call.id, content=content, is_error=error is not None)
        )
    return executed, results, stopping


def run_agent_loop(  # noqa: PLR0913 - the episode's parts plus two injection seams
    client: LLMClient,
    context: str,
    toolbox: Toolbox,
    max_output_tokens: int,
    *,
    clock: Callable[[], float] = time.monotonic,
    caps: LoopCaps = DEFAULT_CAPS,
) -> LoopTranscript:
    """Run one episode of the loop against one episode's toolbox.

    `context` is the rendered ticket, the shared starting point of every
    system; the loop earns everything else through calls. `clock` is
    injectable so the wall-clock cap is testable without waiting, and
    `caps` carries the run's stated guardrail conditions.
    """
    conversation: list[Message] = [Message(role=Role.USER, content=context)]
    calls: list[LoopCall] = []
    guards = _Guards(caps=caps)
    usage = Usage()
    cost = 0.0
    started = clock()
    stop_reason = "completed"

    while True:
        if len(calls) >= caps.max_model_calls:
            stop_reason = "max_model_calls"
            break
        if usage.total_input_tokens + usage.output_tokens >= caps.max_total_tokens:
            stop_reason = "max_total_tokens"
            break
        if clock() - started >= caps.max_wall_clock_s:
            stop_reason = "max_wall_clock"
            break

        try:
            response = client.chat(
                messages=conversation,
                # The toolbox's own specs, not the module constant: a layer
                # that changes a tool's mechanics (Stage 12's semantic
                # search) also changes what the model is told about it.
                # For the bare toolbox this is TOOL_SPECS, byte for byte.
                tools=toolbox.wire_specs,
                system=SYSTEM_PROMPT,
                max_tokens=max_output_tokens,
            )
        except Exception as exc:  # a failed call is an outcome to record, not a crash
            failure = (classify_failure(exc), f"{type(exc).__name__}: {exc}")
            calls.append(LoopCall(response=None, executed=(), failure=failure))
            stop_reason = "platform_failure"
            break

        usage = usage + response.usage
        cost += response.cost_usd

        executed, results, stopping = _execute_batch(response, toolbox, guards)
        calls.append(LoopCall(response=response, executed=tuple(executed), failure=None))

        if stopping is not None:
            stop_reason = stopping
            break
        if not response.tool_calls:
            stop_reason = "completed"
            break
        conversation.append(
            Message(role=Role.ASSISTANT, content=response.text, tool_calls=response.tool_calls)
        )
        conversation.append(Message(role=Role.TOOL, tool_results=tuple(results)))

    return LoopTranscript(
        calls=tuple(calls),
        stop_reason=stop_reason,
        usage=usage,
        cost_usd=cost,
        wall_clock_seconds=clock() - started,
    )


def call_log_lines(transcript: LoopTranscript) -> list[dict]:
    """One JSON-ready dict per model call: the provenance rule (plan
    review S3) applied to the loop. The conversation is reconstructible
    from the lines alone, because each carries its call's response and
    the exact result strings fed back after it. Shared by the bake-off
    and the run command, so the two logs cannot drift apart."""
    lines = []
    for index, call in enumerate(transcript.calls):
        response = call.response
        lines.append(
            {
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
                "attempts": None if response is None else response.attempts,
                "retry_wait_s": None if response is None else response.retry_wait_s,
                "failure": None
                if call.failure is None
                else {"category": call.failure[0], "detail": call.failure[1]},
            }
        )
    return lines
