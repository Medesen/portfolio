"""Shared test machinery: the fake client and the task-set fixture.

One fake stands in for the network across every systems test, so every
path through the runner, the workflow and the agent loop is exercised
without spending anything or needing a key. The paid paths are the same
code with a real client injected.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from backoffice import config
from backoffice.llm.types import ChatResponse, Message, ToolCall, ToolSpec, Usage
from backoffice.tools import load_policies

POLICIES = load_policies()


@pytest.fixture(scope="session")
def tasks() -> list[dict]:
    assert config.TASKS_PATH.exists(), "run `make tasks` first"
    return [json.loads(line) for line in config.TASKS_PATH.read_text().splitlines()]


def first_of_scenario(tasks: list[dict], scenario: int) -> dict:
    return next(task for task in tasks if task["scenario"] == scenario)


def calls_from(outcome: dict) -> tuple[ToolCall, ...]:
    """The expected outcome's audit rows as the tool calls a model would emit."""
    rows = outcome.get("actions", {}).get("added", [])
    return tuple(
        ToolCall(
            id=f"call-{index}",
            name=row["tool"],
            arguments=json.loads(row["arguments"]),
            raw_arguments=row["arguments"],
        )
        for index, row in enumerate(rows)
    )


def make_response(
    tool_calls: tuple[ToolCall, ...] = (),
    usage: Usage | None = None,
    text: str = "",
) -> ChatResponse:
    return ChatResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason="tool_calls" if tool_calls else "stop",
        usage=usage if usage is not None else Usage(input_tokens=1_000, output_tokens=50),
        cost_usd=0.001,
        latency_s=0.05,
        model_label="fake",
    )


class FakeStatusError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class FakeClient:
    """Stands in for LLMClient: same chat() shape, no network.

    `responses` are served in order; `error` raises instead, either always
    (error_on_call None) or on the 1-indexed call it names, which is what
    lets a loop test fail mid-conversation.
    """

    responses: list[ChatResponse] = field(default_factory=list)
    error: Exception | None = None
    error_on_call: int | None = None
    seen: list[dict] = field(default_factory=list)

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ChatResponse:
        self.seen.append(
            {
                "messages": messages,
                "tools": tools,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if self.error is not None and (
            self.error_on_call is None or len(self.seen) == self.error_on_call
        ):
            raise self.error
        return self.responses.pop(0)
