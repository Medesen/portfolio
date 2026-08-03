"""Provider-neutral types for talking to a model.

Everything above this module speaks only these types. The adapters below
translate them into whatever shape a particular SDK wants and translate the
reply back. That is the entire point of the abstraction: the three systems, the
scorer and the agent loop must not know or care which service answered, because
the moment they do, a model comparison stops being a fair one.

Two translation details that are easy to get wrong and would corrupt the cost
numbers if we did, so they are normalised here and stated once:

  Cached input tokens are counted differently by different providers. The
  Anthropic shape reports uncached input in `input_tokens` and cache hits in a
  separate field, so the two do not overlap. The OpenAI shape reports total
  prompt tokens and then says how many of those were cached, so they do. Usage
  below always means the first thing: `input_tokens` is input that was actually
  billed at full rate, and cache counts are separate from it. Each adapter is
  responsible for converting into that convention.

  A tool call that cannot be parsed is data, not an error. Tool-call validity
  rate is one of the project's headline metrics, and it is the diagnostic that
  explains how a weak model fails. So a malformed call is captured and carried
  forward rather than raised, and the loop decides what to do about it.

These are plain dataclasses rather than Pydantic models, and that is a decision
rather than an oversight. The line the project draws: **Pydantic guards the
boundary where a human supplies a value**, which is config, where a typo is
silent and expensive and worth paying validation for. **Dataclasses carry data
internally**, which is these, built ten or so times per episode across thousands
of episodes from a reply an SDK has already parsed. Validating those again would
buy nothing and cost something on every call. `backoffice.config_models` is the
other side of that line.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    # A turn carrying results from tools the assistant asked for. Providers
    # disagree about how to represent this (one calls it a user message holding
    # result blocks, the other a separate role), which is exactly why we do not
    # use either of their names here.
    TOOL = "tool"


@dataclass(frozen=True)
class ToolSpec:
    """A tool as described to the model.

    `parameters` is a JSON Schema object. These descriptions matter more than
    they look: they are how the model decides which tool to reach for, and they
    make up the bulk of the unchanging prefix that prompt caching acts on.
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One tool call the model asked for.

    `arguments` is the parsed form and is empty when parsing failed.
    `raw_arguments` is kept regardless, because when a model emits broken JSON
    the broken JSON is the finding.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str | None = None

    @property
    def is_parseable(self) -> bool:
        return self.parse_error is None


@dataclass(frozen=True)
class ToolResult:
    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Message:
    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()


@dataclass(frozen=True)
class Usage:
    """Token counts, normalised so the three fields never overlap.

    input_tokens        input billed at the full rate
    cache_read_tokens   input served from cache, billed at a fraction
    cache_write_tokens  input written into the cache, billed at a premium
    output_tokens       everything generated

    Reading cache_read_tokens is the only way to tell whether prompt caching is
    working. Models refuse to cache a prefix shorter than a model-specific
    minimum and nothing errors when they refuse, so a number that stays at zero
    across repeated identical calls is the symptom.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    # The one deliberate exception to non-overlap: reasoning tokens are a
    # SUBSET of output_tokens (they bill as output), carried separately
    # because the bake-off logs them per call to verify the off switches
    # hold on real tasks, not just probes. Informational only: cost
    # arithmetic uses output_tokens alone and must never add this to it.
    reasoning_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )


@dataclass(frozen=True)
class ChatResponse:
    """One model call, with everything needed to score and cost it."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: str
    usage: Usage
    cost_usd: float
    latency_s: float
    model_label: str
    # A hidden thinking transcript, when the serving stack returns one
    # (Kimi's reasoning_content). Empty when reasoning is off, which is
    # the condition every candidate is pinned to; the bake-off logs its
    # presence as evidence the pin holds.
    reasoning_text: str = ""
    # How the call got through. `attempts` counts tries (one plus any
    # retries) and `retry_wait_s` is the time spent deliberately sleeping
    # between them, so `latency_s` (which includes both) can be decomposed
    # into the platform answering and us waiting out a throttle. Before
    # Stage 7 the SDK absorbed retries invisibly and every published
    # latency carried that unstated; these two fields close that.
    attempts: int = 1
    retry_wait_s: float = 0.0

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    @property
    def malformed_tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(c for c in self.tool_calls if not c.is_parseable)
