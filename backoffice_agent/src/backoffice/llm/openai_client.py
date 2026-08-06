"""The OpenAI wire protocol, over Foundry or a local Ollama.

Three of the four bake-off candidates are served this way, and Ollama exposes
an OpenAI-compatible endpoint too, so the Stage 12 local arm is this same
adapter pointed at localhost rather than a separate backend. That is worth
saying out loud: the local arm being cheap to add is a property of the
protocol, not evidence that a 3B model will cope with a nine-tool loop.

Two differences from the Anthropic adapter are not cosmetic and are handled
carefully below, because getting either wrong would corrupt published numbers
rather than raise an error.
"""

from __future__ import annotations

import json
import logging
import time
from functools import cached_property
from typing import Any

from backoffice.llm.base import LLMClient, MissingCredentialError
from backoffice.llm.entra import TokenSource
from backoffice.llm.types import (
    ChatResponse,
    Message,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
)

_LOGGER = logging.getLogger(__name__)

# This adapter runs its own retry loop rather than the SDK's (the Stage 7
# wall-clock decision). The SDK retries invisibly: a 429 costs up to a
# minute of waiting that lands inside latency_s with nothing to say it
# happened, which made every published latency "indicative, not
# comparable". Owning the loop makes the waiting a measured number
# (ChatResponse.retry_wait_s) instead of an unstated bias. The statuses
# retried are the SDK's own list: request timeout, conflict, throttle,
# and every server-side failure; connection drops and timeouts arrive
# with no status at all and are retried too.
_RETRYABLE_STATUSES = frozenset({408, 409, 429})

# A seam for tests: the retry loop sleeps through this name, so a test
# can observe the waits without actually waiting.
_sleep = time.sleep


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        # Timeouts and connection drops carry no HTTP status. The SDK
        # raises APIConnectionError for exactly these (APITimeoutError is
        # a subclass), and they are the transient kind retrying exists for.
        from openai import APIConnectionError  # noqa: PLC0415

        return isinstance(exc, APIConnectionError)
    return status in _RETRYABLE_STATUSES or status >= 500


def _wait_before_retry(exc: Exception, retry_index: int) -> float:
    """Seconds to wait: the server's Retry-After header when it sends one
    in seconds form, otherwise deterministic exponential backoff (1, 2, 4).
    Deterministic on purpose: jitter exists to desynchronise fleets, and
    this project is one client whose tests want predictable waits."""
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header is not None:
        try:
            return max(float(header), 0.0)
        except ValueError:
            pass  # the HTTP-date form of the header; fall back to the schedule
    return float(2**retry_index)


def _tool_schema(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _to_wire(messages: list[Message], system: str | None) -> list[dict[str, Any]]:
    """Translate neutral messages into this protocol's shape.

    Difference one: the system prompt is a message here rather than a separate
    top-level field, and tool results are their own role rather than user
    turns. One neutral tool message therefore becomes several wire messages.
    """
    wire: list[dict[str, Any]] = []
    if system:
        wire.append({"role": "system", "content": system})

    for message in messages:
        if message.role is Role.TOOL:
            wire.extend(
                {
                    "role": "tool",
                    "tool_call_id": result.tool_call_id,
                    "content": result.content,
                }
                for result in message.tool_results
            )
        elif message.role is Role.ASSISTANT:
            entry: dict[str, Any] = {"role": "assistant", "content": message.content or None}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.raw_arguments or json.dumps(call.arguments),
                        },
                    }
                    for call in message.tool_calls
                ]
            wire.append(entry)
        else:
            wire.append({"role": "user", "content": message.content})
    return wire


class OpenAICompatibleClient(LLMClient):
    """Talks the OpenAI protocol, whoever is actually serving it."""

    @cached_property
    def _token_source(self) -> TokenSource | None:
        """None means key mode, and chat() leaves the SDK's credential alone.

        Armed from settings, not from _build_client, deliberately: chat()
        reads this before its first self.client access, and when an earlier
        version left the arming to the lazily built client, the first call
        of a fresh process skipped the token swap and sent the placeholder
        key to the wire. The 2026-08-06 token-mode smoke failed with 401 on
        exactly that; two lazy attributes must not order-depend on each
        other."""
        if self.spec.backend == "foundry" and self.settings.azure_foundry_auth == "token":
            return TokenSource()
        return None

    def _build_client(self) -> Any:
        # Imported on first use. See the note in anthropic_client.
        from openai import OpenAI  # noqa: PLC0415

        if self.spec.backend == "foundry":
            if not self.settings.azure_foundry_resource:
                raise MissingCredentialError(
                    "AZURE_FOUNDRY_RESOURCE is not set, so there is no Foundry resource to call."
                )
            if self._token_source is not None:
                # The Stage 8 story, proven per deployment by the owner's
                # probe on 2026-08-03: an Entra ID token where the key
                # would go, minted from whatever identity the environment
                # holds (the job's managed identity, or az login). The SDK
                # sends api_key as a Bearer header, which is exactly how a
                # token is presented; chat() swaps the real token in before
                # every call, so this placeholder never reaches the wire.
                api_key = "entra-token-minted-per-call"
            elif not self.settings.azure_foundry_api_key:
                raise MissingCredentialError("AZURE_FOUNDRY_API_KEY is not set.")
            else:
                # See the note in anthropic_client: unwrapping a SecretStr
                # is deliberate and greppable rather than accidental.
                api_key = self.settings.azure_foundry_api_key.get_secret_value()
            return OpenAI(
                api_key=api_key,
                base_url=self.settings.foundry_openai_base_url,
                # Zero on purpose, not an oversight: chat() runs this
                # adapter's own retry loop so throttle waits are measured
                # and reported per call rather than vanishing into latency.
                # self.max_retries governs that loop instead.
                max_retries=0,
                timeout=self.timeout_s,
            )

        if self.spec.backend == "ollama":
            # Ollama needs no credential but the SDK insists on a non-empty
            # string, so this is a placeholder rather than a secret. It carries
            # no allowlist marker on purpose: the checker does not flag it, and
            # an unnecessary marker reads as a real key that someone excused.
            return OpenAI(
                api_key="ollama-needs-no-key",
                base_url=f"{self.settings.ollama_host.rstrip('/')}/v1",
                # Zero for the same reason as the Foundry branch above.
                max_retries=0,
                timeout=self.timeout_s,
            )

        raise ValueError(
            f"{type(self).__name__} cannot serve backend {self.spec.backend!r}; "
            "it handles foundry and ollama."
        )

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ChatResponse:
        request: dict[str, Any] = {
            "model": self.spec.model_id,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
            "messages": _to_wire(messages, system),
        }
        if tools:
            request["tools"] = [_tool_schema(t) for t in tools]
        if self.spec.extra_params:
            # Where a reasoning-off setting lives for this family. Left empty
            # until Stage 0 has established what each candidate actually needs.
            request.update(self.spec.extra_params)

        started = time.monotonic()
        attempts = 0
        retry_wait = 0.0
        while True:
            attempts += 1
            try:
                if self._token_source is not None:
                    # Refresh the bearer credential before the attempt; the
                    # SDK reads api_key per request, so assigning here is
                    # enough. Inside the loop on purpose: a token that
                    # expires during a backoff wait is re-minted rather
                    # than presented dead.
                    self.client.api_key = self._token_source.token()
                response = self.client.chat.completions.create(**request)
                break
            except Exception as exc:
                if attempts > self.max_retries or not _is_retryable(exc):
                    raise
                wait = _wait_before_retry(exc, attempts - 1)
                # A warning, not info, so it survives the runners' httpx
                # silencing: these lines are the live throttle visibility.
                _LOGGER.warning(
                    "%s: %s; retrying in %.1fs (attempt %d of %d)",
                    self.spec.label,
                    type(exc).__name__,
                    wait,
                    attempts,
                    self.max_retries + 1,
                )
                _sleep(wait)
                retry_wait += wait
        latency = time.monotonic() - started

        choice = response.choices[0]
        calls = tuple(self._to_tool_call(c) for c in (choice.message.tool_calls or []))
        usage = self._to_usage(response.usage)

        return ChatResponse(
            text=choice.message.content or "",
            tool_calls=calls,
            stop_reason=choice.finish_reason or "",
            usage=usage,
            cost_usd=self.spec.cost_usd(usage),
            latency_s=latency,
            model_label=self.spec.label,
            # Kimi's serving stack attaches the hidden thinking transcript
            # here when reasoning is on. With the off switch pinned in
            # extra_params this stays empty, and the bake-off checks that.
            reasoning_text=getattr(choice.message, "reasoning_content", "") or "",
            attempts=attempts,
            retry_wait_s=retry_wait,
        )

    @staticmethod
    def _to_tool_call(raw: Any) -> ToolCall:
        """Difference two: arguments arrive as a JSON string, not an object.

        So the model can emit something unparseable, and on a weak model it
        will. That is captured rather than raised, because how a weak model
        fails is the finding, not an inconvenience: "valid tool calls 40% of
        the time, so the loop never got far enough to be wrong about policy"
        says something, and a stack trace does not.
        """
        raw_arguments = raw.function.arguments or ""
        try:
            parsed = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError as exc:
            return ToolCall(
                id=raw.id,
                name=raw.function.name,
                raw_arguments=raw_arguments,
                parse_error=f"arguments were not valid JSON: {exc}",
            )
        if not isinstance(parsed, dict):
            return ToolCall(
                id=raw.id,
                name=raw.function.name,
                raw_arguments=raw_arguments,
                parse_error="arguments parsed to something other than an object",
            )
        return ToolCall(
            id=raw.id,
            name=raw.function.name,
            arguments=parsed,
            raw_arguments=raw_arguments,
        )

    @staticmethod
    def _to_usage(raw: Any) -> Usage:
        """Convert into the non-overlapping convention Usage requires.

        This protocol reports total prompt tokens and then says how many of
        those were cached, so the two overlap. Copying the numbers across
        unchanged would bill every cache hit twice and quietly inflate every
        cost figure the project publishes, with nothing to signal the error.
        Subtracting is the whole job, and it is why Usage documents the
        convention rather than leaving it to each adapter to guess.
        """
        if raw is None:
            return Usage()
        prompt_tokens = getattr(raw, "prompt_tokens", 0) or 0
        details = getattr(raw, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        completion_details = getattr(raw, "completion_tokens_details", None)
        reasoning = (
            (getattr(completion_details, "reasoning_tokens", 0) or 0) if completion_details else 0
        )
        return Usage(
            input_tokens=max(prompt_tokens - cached, 0),
            output_tokens=getattr(raw, "completion_tokens", 0) or 0,
            cache_read_tokens=cached,
            # This protocol has no separate cache-write count: writes are
            # billed as ordinary input, so they are already inside the figure
            # above and must not be counted again here.
            cache_write_tokens=0,
            # A subset of completion_tokens, informational (see Usage): the
            # per-call evidence that a candidate's reasoning-off switch held.
            reasoning_tokens=reasoning,
        )
