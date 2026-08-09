"""Model access, with the service hidden behind one interface.

    from backoffice import config
    from backoffice.llm import build_client

    client = build_client(config.DEV_MODEL, config.load_settings())
    reply = client.chat(messages=[...], tools=[...])

Everything above this package sees `chat()` and the neutral types in
`backoffice.llm.types`, and never learns which service answered. That is not
tidiness. The bake-off and the Stage 12 model ladder both compare models
against each other, and a comparison is only fair if the code path either side
of the call is identical.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from backoffice.llm.anthropic_client import AnthropicClient
from backoffice.llm.base import LLMClient, MissingCredentialError
from backoffice.llm.openai_client import OpenAICompatibleClient
from backoffice.llm.types import (
    ChatResponse,
    Message,
    Role,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
)

if TYPE_CHECKING:  # pragma: no cover
    from backoffice.config_models import ModelSpec, Settings

__all__ = [
    "AnthropicClient",
    "ChatResponse",
    "LLMClient",
    "Message",
    "MissingCredentialError",
    "OpenAICompatibleClient",
    "Role",
    "ToolCall",
    "ToolResult",
    "ToolSpec",
    "Usage",
    "build_client",
]

# Which adapter speaks which protocol. The dispatch is on the wire protocol
# rather than on the backend, because Foundry serves Claude over one and the
# rest of its catalogue over the other, so backend alone does not determine it.
_ADAPTERS: dict[str, type[LLMClient]] = {
    "anthropic": AnthropicClient,
    "openai": OpenAICompatibleClient,
}


def build_client(
    spec: ModelSpec,
    settings: Settings,
    max_retries: int = 3,
    timeout_s: float = 60.0,
) -> LLMClient:
    """Return a client for one model.

    Cheap, and needs no credential: the underlying SDK client is not built
    until the first call, so this can be exercised in tests and by `doctor`
    without contacting anything.
    """
    try:
        adapter = _ADAPTERS[spec.api]
    except KeyError:
        raise ValueError(
            f"{spec.label} declares api={spec.api!r}, expected one of {sorted(_ADAPTERS)}"
        ) from None
    return adapter(spec=spec, settings=settings, max_retries=max_retries, timeout_s=timeout_s)
