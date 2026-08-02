"""S2's embryo: the hand-written tool loop, at bake-off strength.

The model chooses which tool to call, sees the result, decides what to do
next, and decides when to stop. Written for the bake-off (PLAN.md 3.0.2)
as the embryo of Stage 7's S2 rather than as a throwaway: the caps below
are provisional values of the guardrails Stage 7 turns into stated
experimental conditions, and repetition detection and the
malformed-call-streak stop are deliberately absent until then.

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
import time
from collections.abc import Callable
from dataclasses import dataclass

from backoffice.llm.base import LLMClient
from backoffice.llm.types import ChatResponse, Message, Role, ToolResult, Usage
from backoffice.systems.prompts import SYSTEM_PROMPT
from backoffice.systems.runner import classify_failure
from backoffice.tools import TOOL_SPECS, Toolbox
from backoffice.tools.schemas import TOOL_NAMES

# Provisional caps, pinned by test so they cannot drift silently before
# Stage 7 restates them as experimental conditions in config. Reasoning
# for the values: the deepest declared depth is 8 tool calls and one model
# call may carry several, so 12 model calls is roomy without letting a
# spiral run; 100k tokens is a few cents on the cheap candidates and under
# half a dollar on Kimi in the worst case; 900 seconds clears twelve
# repeats of the worst latency this project has observed (61.4s) while
# still bounding a hung episode.
MAX_MODEL_CALLS = 12
MAX_TOTAL_TOKENS = 100_000
MAX_WALL_CLOCK_S = 900.0


@dataclass(frozen=True)
class LoopCall:
    """One model call inside the loop, with what the harness did about it.

    `executed` entries carry the same name/valid/error shape the runner
    logs, plus `result`: the exact content string fed back to the model,
    kept so a transcript can be replayed from the log alone.
    """

    response: ChatResponse | None
    executed: tuple[dict, ...]
    failure: tuple[str, str] | None  # (category, detail) when the platform failed


@dataclass(frozen=True)
class LoopTranscript:
    """One episode of the loop: every call, why it stopped, and the totals."""

    calls: tuple[LoopCall, ...]
    stop_reason: str  # completed | max_model_calls | max_total_tokens
    #                 | max_wall_clock | platform_failure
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


def run_agent_loop(
    client: LLMClient,
    context: str,
    toolbox: Toolbox,
    max_output_tokens: int,
    clock: Callable[[], float] = time.monotonic,
) -> LoopTranscript:
    """Run one episode of the loop against one episode's toolbox.

    `context` is the rendered ticket, the shared starting point of every
    system; the loop earns everything else through calls. `clock` is
    injectable so the wall-clock cap is testable without waiting.
    """
    conversation: list[Message] = [Message(role=Role.USER, content=context)]
    calls: list[LoopCall] = []
    usage = Usage()
    cost = 0.0
    started = clock()
    stop_reason = "completed"

    while True:
        if len(calls) >= MAX_MODEL_CALLS:
            stop_reason = "max_model_calls"
            break
        if usage.total_input_tokens + usage.output_tokens >= MAX_TOTAL_TOKENS:
            stop_reason = "max_total_tokens"
            break
        if clock() - started >= MAX_WALL_CLOCK_S:
            stop_reason = "max_wall_clock"
            break

        try:
            response = client.chat(
                messages=conversation,
                tools=list(TOOL_SPECS),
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

        executed: list[dict] = []
        results: list[ToolResult] = []
        for call in response.tool_calls:
            valid = call.is_parseable and call.name in TOOL_NAMES
            if valid:
                result = toolbox.execute(call.name, dict(call.arguments))
                error = result.get("error")
                content = json.dumps(result, ensure_ascii=False, sort_keys=True)
            else:
                error = call.parse_error or f"no tool named {call.name!r}"
                content = json.dumps({"error": error}, ensure_ascii=False, sort_keys=True)
            executed.append({"name": call.name, "valid": valid, "error": error, "result": content})
            results.append(
                ToolResult(tool_call_id=call.id, content=content, is_error=error is not None)
            )
        calls.append(LoopCall(response=response, executed=tuple(executed), failure=None))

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
