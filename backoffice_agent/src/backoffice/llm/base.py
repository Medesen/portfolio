"""The shape every backend has to fit, and nothing more.

One method. `chat()` sends messages plus tool descriptions and returns either
text or tool calls, with token counts, a cost and a latency attached.

What is deliberately not here is a loop. No `run_until_done`, no tool
dispatch, no retry-on-refusal. S2's control flow is the thing the whole
experiment varies, so it belongs in the systems layer where it can be
instrumented, capped and compared, not hidden inside a client where it would
quietly differ between providers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, Any

from backoffice.llm.types import ChatResponse, Message, ToolSpec

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters to type checkers
    from backoffice.config_models import ModelSpec, Settings


class MissingCredentialError(RuntimeError):
    """Raised before any network call when a required credential is absent.

    Separate from the SDKs' own auth errors on purpose. Those arrive after a
    round trip and say the key was rejected; this one arrives immediately and
    says which variable to set. The difference matters when the answer is
    "you have not created .env yet".
    """


class LLMClient(ABC):
    """Base for every backend.

    The underlying SDK client is built lazily. Constructing one of these is
    therefore free and needs no credential, which is what lets `make doctor`
    and the whole test suite run without a key.
    """

    def __init__(
        self,
        spec: ModelSpec,
        settings: Settings,
        max_retries: int = 3,
        timeout_s: float = 60.0,
    ) -> None:
        self.spec = spec
        self.settings = settings
        # Stated rather than left at the SDK default, because retries change
        # both wall-clock and money per episode, and those are headline
        # numbers. Anything that moves them is an experimental condition.
        # Since Stage 7 the OpenAI adapter runs the retries itself so the
        # waits are timed and reported; the Anthropic adapter, which no
        # configured model uses, still hands this count to its SDK.
        self.max_retries = max_retries
        self.timeout_s = timeout_s

    @cached_property
    def client(self) -> Any:
        return self._build_client()

    @abstractmethod
    def _build_client(self) -> Any:
        """Construct the underlying SDK client. Called once, on first use."""

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ChatResponse:
        """One model call. One round trip. No loop."""
