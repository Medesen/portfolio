"""The Anthropic wire protocol, over Foundry or the first-party API.

One adapter serves both, because the difference between them is entirely in
how the client is constructed. After that the calls are identical, which is the
single most useful property of this backend: the dev/prod split costs nothing
in code.
"""

from __future__ import annotations

import json
import time
from typing import Any

from backoffice.llm.base import LLMClient, MissingCredentialError
from backoffice.llm.types import (
    ChatResponse,
    Message,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
)


def _tool_schema(tool: ToolSpec) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters,
    }


def _to_blocks(message: Message) -> list[dict[str, Any]]:
    """Turn one neutral message into Anthropic content blocks."""
    if message.role is Role.TOOL:
        return [
            {
                "type": "tool_result",
                "tool_use_id": result.tool_call_id,
                "content": result.content,
                "is_error": result.is_error,
            }
            for result in message.tool_results
        ]

    blocks: list[dict[str, Any]] = []
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": call.arguments,
            }
        )
    return blocks


def _to_wire(messages: list[Message]) -> list[dict[str, Any]]:
    """Tool results ride as user turns here, which is this protocol's shape."""
    wire: list[dict[str, Any]] = []
    for message in messages:
        role = "user" if message.role in (Role.USER, Role.TOOL) else "assistant"
        wire.append({"role": role, "content": _to_blocks(message)})
    return wire


class AnthropicClient(LLMClient):
    """Talks the Anthropic protocol. Constructed differently per backend."""

    def _build_client(self) -> Any:
        # Imported on first use, not at module level. Importing backoffice.llm
        # would otherwise load both SDKs whichever one is in play, and doctor
        # and the tests need neither.
        import anthropic  # noqa: PLC0415

        if self.spec.backend == "direct":
            if not self.settings.anthropic_api_key:
                raise MissingCredentialError(
                    "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in, "
                    "or switch BACKOFFICE_LLM_BACKEND to foundry."
                )
            return anthropic.Anthropic(
                # Keys are SecretStr, whose printed form is asterisks, so
                # unwrapping one is deliberate and greppable rather than
                # something that happens by accident in a log line.
                api_key=self.settings.anthropic_api_key.get_secret_value(),
                max_retries=self.max_retries,
                timeout=self.timeout_s,
            )

        if self.spec.backend == "foundry":
            if not self.settings.azure_foundry_resource:
                raise MissingCredentialError(
                    "AZURE_FOUNDRY_RESOURCE is not set, so there is no Foundry resource to call."
                )
            if not self.settings.azure_foundry_api_key:
                raise MissingCredentialError(
                    "AZURE_FOUNDRY_API_KEY is not set. In the Azure job this is not needed: "
                    "pass azure_ad_token_provider instead, so the job authenticates with its "
                    "managed identity and never handles a key at all."
                )
            return anthropic.AnthropicFoundry(
                resource=self.settings.azure_foundry_resource,
                api_key=self.settings.azure_foundry_api_key.get_secret_value(),
                max_retries=self.max_retries,
                timeout=self.timeout_s,
            )

        raise ValueError(
            f"{type(self).__name__} cannot serve backend {self.spec.backend!r}; "
            "it handles direct and foundry."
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
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": _to_wire(messages),
        }
        if system:
            request["system"] = system
        if tools:
            request["tools"] = [_tool_schema(t) for t in tools]
        if self.spec.extra_params:
            request.update(self.spec.extra_params)

        # Note what is absent: no `thinking` parameter. Reasoning is off by
        # omission rather than by an explicit switch, and config asserts no
        # candidate has it on. See ModelSpec.reasoning for why it would
        # contaminate the S0-to-S2 comparison rather than merely cost money.

        started = time.monotonic()
        response = self.client.messages.create(**request)
        latency = time.monotonic() - started

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(self._to_tool_call(block))

        usage = self._to_usage(response.usage)
        return ChatResponse(
            text="".join(text_parts),
            tool_calls=tuple(calls),
            stop_reason=response.stop_reason or "",
            usage=usage,
            cost_usd=self.spec.cost_usd(usage),
            latency_s=latency,
            model_label=self.spec.label,
        )

    @staticmethod
    def _to_tool_call(block: Any) -> ToolCall:
        """Arguments arrive already parsed here, so a parse error is rare.

        It is still represented rather than assumed away, because tool-call
        validity is a headline metric and the two adapters must agree on how a
        broken call looks or the model comparison is not comparing like with
        like.
        """
        arguments = block.input if isinstance(block.input, dict) else {}
        error = None if isinstance(block.input, dict) else "tool input was not an object"
        return ToolCall(
            id=block.id,
            name=block.name,
            arguments=arguments,
            raw_arguments=json.dumps(block.input, default=str),
            parse_error=error,
        )

    @staticmethod
    def _to_usage(raw: Any) -> Usage:
        """Already in the convention Usage wants: the counts do not overlap."""
        return Usage(
            input_tokens=getattr(raw, "input_tokens", 0) or 0,
            output_tokens=getattr(raw, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(raw, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(raw, "cache_creation_input_tokens", 0) or 0,
        )
