"""The provider abstraction, tested without a network or a key.

The translation layer is where a model comparison quietly stops being fair, so
most of what is checked here is that the two adapters agree with each other:
same neutral types in, same neutral types out, same treatment of a broken tool
call, same meaning attached to a token count.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError

from backoffice.config_models import ModelSpec, Settings
from backoffice.llm import (
    AnthropicClient,
    MissingCredentialError,
    OpenAICompatibleClient,
    build_client,
)
from backoffice.llm import anthropic_client as anth
from backoffice.llm import openai_client as oai
from backoffice.llm.entra import ENTRA_SCOPE, REFRESH_MARGIN_S, TokenSource
from backoffice.llm.types import Message, Role, ToolCall, ToolResult, ToolSpec, Usage

TOOL = ToolSpec(
    name="issue_refund",
    description="Refund an order.",
    parameters={
        "type": "object",
        "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}},
        "required": ["order_id", "amount"],
    },
)

CONVERSATION = [
    Message(role=Role.USER, content="Refund order A-1."),
    Message(
        role=Role.ASSISTANT,
        content="Looking that up.",
        tool_calls=(
            ToolCall(
                id="call_1",
                name="issue_refund",
                arguments={"order_id": "A-1"},
                raw_arguments='{"order_id": "A-1"}',
            ),
        ),
    ),
    Message(
        role=Role.TOOL,
        tool_results=(ToolResult(tool_call_id="call_1", content="refunded"),),
    ),
]

EMPTY_SETTINGS = Settings(backend="direct")


def _spec(**overrides) -> ModelSpec:
    base = {
        "label": "test-model",
        "backend": "direct",
        "api": "anthropic",
        "model_id": "test-model-id",
        "reasoning": False,
        "input_price_per_mtok": 1.00,
        "output_price_per_mtok": 5.00,
        "price_checked": "2026-07-29",
    }
    base.update(overrides)
    return ModelSpec(**base)


# --- the factory -----------------------------------------------------------


@pytest.mark.parametrize(
    ("api", "expected"),
    [("anthropic", AnthropicClient), ("openai", OpenAICompatibleClient)],
)
def test_factory_dispatches_on_wire_protocol(api: str, expected: type) -> None:
    client = build_client(_spec(api=api, backend="foundry"), EMPTY_SETTINGS)
    assert isinstance(client, expected)


def test_factory_refuses_an_unknown_protocol() -> None:
    """Reaches the factory's own guard, which the schema now shields.

    ModelSpec refuses an unknown protocol at construction, so this defensive
    branch is unreachable through the normal path. `model_construct` skips
    validation, which is the honest way to test code that exists in case the
    schema is ever bypassed rather than pretending it cannot be.
    """
    bad = ModelSpec.model_construct(**{**_spec().model_dump(), "api": "carrier-pigeon"})
    with pytest.raises(ValueError, match="expected one of"):
        build_client(bad, EMPTY_SETTINGS)


def test_building_a_client_needs_no_credential() -> None:
    """Construction must stay free, or doctor and the tests need a real key."""
    build_client(_spec(), EMPTY_SETTINGS)
    build_client(_spec(api="openai", backend="ollama"), EMPTY_SETTINGS)


@pytest.mark.parametrize(
    ("spec_kwargs", "expected"),
    [
        ({"backend": "direct", "api": "anthropic"}, "ANTHROPIC_API_KEY"),
        ({"backend": "foundry", "api": "anthropic"}, "AZURE_FOUNDRY_RESOURCE"),
        ({"backend": "foundry", "api": "openai"}, "AZURE_FOUNDRY_RESOURCE"),
    ],
)
def test_missing_credentials_are_named_before_any_round_trip(
    spec_kwargs: dict, expected: str
) -> None:
    client = build_client(_spec(**spec_kwargs), EMPTY_SETTINGS)
    with pytest.raises(MissingCredentialError, match=expected):
        _ = client.client


@pytest.mark.parametrize(
    ("api", "unservable"),
    [("anthropic", "ollama"), ("openai", "direct")],
)
def test_an_adapter_refuses_a_backend_it_does_not_serve(api: str, unservable: str) -> None:
    """The adapter's own check, which is implementation rather than policy.

    SUPPORTED_ROUTES says what is permitted; each adapter says what is actually
    built. They are allowed to disagree, and when they do this is the error you
    want: a clear refusal rather than a confusing network failure. Reached via
    model_construct because the schema refuses this combination outright.
    """
    bad = ModelSpec.model_construct(**{**_spec().model_dump(), "backend": unservable, "api": api})
    with pytest.raises(ValueError, match="cannot serve backend"):
        _ = build_client(bad, EMPTY_SETTINGS).client


# --- translating messages outwards -----------------------------------------


def test_anthropic_wire_puts_tool_results_in_a_user_turn() -> None:
    wire = anth._to_wire(CONVERSATION)
    assert [m["role"] for m in wire] == ["user", "assistant", "user"]
    assert wire[1]["content"][0]["type"] == "text"
    assert wire[1]["content"][1]["type"] == "tool_use"
    assert wire[2]["content"][0]["type"] == "tool_result"
    assert wire[2]["content"][0]["tool_use_id"] == "call_1"


def test_openai_wire_gives_tool_results_their_own_role_and_hoists_system() -> None:
    wire = oai._to_wire(CONVERSATION, system="You are a back-office agent.")
    assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool"]
    assert wire[2]["tool_calls"][0]["function"]["name"] == "issue_refund"
    assert wire[3]["tool_call_id"] == "call_1"


def test_one_tool_message_becomes_one_wire_message_per_result() -> None:
    """The counts differ between protocols, which is why translation exists."""
    message = Message(
        role=Role.TOOL,
        tool_results=(
            ToolResult(tool_call_id="a", content="1"),
            ToolResult(tool_call_id="b", content="2"),
        ),
    )
    assert len(oai._to_wire([message], system=None)) == 2
    assert len(anth._to_wire([message])) == 1


def test_tool_schemas_differ_by_protocol_but_carry_the_same_content() -> None:
    a = anth._tool_schema(TOOL)
    o = oai._tool_schema(TOOL)
    assert a["input_schema"] == o["function"]["parameters"] == TOOL.parameters
    assert a["name"] == o["function"]["name"] == TOOL.name


# --- translating replies back ----------------------------------------------


def _anthropic_response(blocks, usage) -> SimpleNamespace:
    return SimpleNamespace(content=blocks, stop_reason="tool_use", usage=usage)


def _openai_response(content, tool_calls, usage) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        usage=usage,
    )


def test_anthropic_reply_becomes_neutral_types() -> None:
    client = build_client(_spec(), EMPTY_SETTINGS)
    response = _anthropic_response(
        blocks=[
            SimpleNamespace(type="text", text="Refunding."),
            SimpleNamespace(
                type="tool_use",
                id="c1",
                name="issue_refund",
                input={"order_id": "A-1", "amount": 10.0},
            ),
        ],
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=500,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )
    client.__dict__["client"] = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **_: response)
    )

    reply = client.chat(messages=[Message(role=Role.USER, content="hi")], tools=[TOOL])
    assert reply.text == "Refunding."
    assert reply.tool_calls[0].name == "issue_refund"
    assert reply.tool_calls[0].arguments == {"order_id": "A-1", "amount": 10.0}
    assert reply.tool_calls[0].is_parseable
    assert reply.malformed_tool_calls == ()


def test_openai_reply_becomes_the_same_neutral_types() -> None:
    client = build_client(_spec(api="openai", backend="ollama"), EMPTY_SETTINGS)
    response = _openai_response(
        content="Refunding.",
        tool_calls=[
            SimpleNamespace(
                id="c1",
                function=SimpleNamespace(
                    name="issue_refund", arguments='{"order_id": "A-1", "amount": 10.0}'
                ),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=1000, completion_tokens=500, prompt_tokens_details=None
        ),
    )
    client.__dict__["client"] = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response))
    )

    reply = client.chat(messages=[Message(role=Role.USER, content="hi")], tools=[TOOL])
    assert reply.text == "Refunding."
    assert reply.tool_calls[0].arguments == {"order_id": "A-1", "amount": 10.0}
    assert reply.tool_calls[0].is_parseable


def test_broken_tool_arguments_are_recorded_not_raised() -> None:
    """How a weak model fails is the finding, so it must survive as data.

    "Valid tool calls 40% of the time, so the loop never got far enough to be
    wrong about policy" is a result. A stack trace is not.
    """
    call = oai.OpenAICompatibleClient._to_tool_call(
        SimpleNamespace(
            id="c1", function=SimpleNamespace(name="issue_refund", arguments="{not json")
        )
    )
    assert not call.is_parseable
    assert call.raw_arguments == "{not json"
    assert call.name == "issue_refund"
    assert call.arguments == {}


def test_tool_arguments_that_are_not_an_object_are_malformed() -> None:
    call = oai.OpenAICompatibleClient._to_tool_call(
        SimpleNamespace(id="c1", function=SimpleNamespace(name="t", arguments="[1, 2]"))
    )
    assert not call.is_parseable


# --- token counting and money ----------------------------------------------


def test_openai_cached_tokens_are_subtracted_not_double_counted() -> None:
    """The trap this convention exists to avoid.

    This protocol reports total prompt tokens and then says how many were
    cached, so the two overlap. Copying them across unchanged would bill every
    cache hit twice, inflating every published cost figure with nothing to
    signal the error. The invariant is that the parts still sum to the whole.
    """
    usage = oai.OpenAICompatibleClient._to_usage(
        SimpleNamespace(
            prompt_tokens=5000,
            completion_tokens=200,
            prompt_tokens_details=SimpleNamespace(cached_tokens=4000),
        )
    )
    assert usage.input_tokens == 1000
    assert usage.cache_read_tokens == 4000
    assert usage.total_input_tokens == 5000


def test_anthropic_counts_do_not_overlap_and_are_carried_across_as_is() -> None:
    usage = anth.AnthropicClient._to_usage(
        SimpleNamespace(
            input_tokens=1000,
            output_tokens=200,
            cache_read_input_tokens=4000,
            cache_creation_input_tokens=300,
        )
    )
    assert usage.input_tokens == 1000
    assert usage.cache_read_tokens == 4000
    assert usage.cache_write_tokens == 300
    assert usage.total_input_tokens == 5300


def test_missing_usage_is_zero_rather_than_an_error() -> None:
    assert oai.OpenAICompatibleClient._to_usage(None) == Usage()


def test_cost_uses_the_cheap_rate_for_cache_hits() -> None:
    spec = _spec()  # $1.00 in, $5.00 out, cache reads at 0.1x
    usage = Usage(input_tokens=1000, output_tokens=500, cache_read_tokens=4000)
    expected = (1000 * 1e-6) + (4000 * 1e-6 * 0.1) + (500 * 5e-6)
    assert spec.cost_usd(usage) == pytest.approx(expected)


def test_caching_is_cheaper_than_not_caching_for_the_same_total_input() -> None:
    """A sanity check on the arithmetic, not on the provider.

    If this ever failed, the multipliers would be the wrong way round and the
    project would be reporting that caching costs more.
    """
    spec = _spec()
    uncached = Usage(input_tokens=5000, output_tokens=100)
    cached = Usage(input_tokens=1000, cache_read_tokens=4000, output_tokens=100)
    assert cached.total_input_tokens == uncached.total_input_tokens
    assert spec.cost_usd(cached) < spec.cost_usd(uncached)


def test_usage_adds_up_across_a_multi_step_episode() -> None:
    total = Usage(input_tokens=10, output_tokens=1) + Usage(input_tokens=20, cache_read_tokens=5)
    assert total == Usage(input_tokens=30, output_tokens=1, cache_read_tokens=5)


def test_zero_cache_reads_is_the_symptom_of_caching_not_working() -> None:
    """Documents the silent failure mode rather than testing a provider.

    Models refuse to cache a prefix shorter than a model-specific minimum, and
    nothing errors when they refuse. Haiku 4.5 needs 4096 tokens. So the only
    way to know is to read this number on a repeated identical call.
    """
    assert Usage(input_tokens=5000).cache_read_tokens == 0


# --- constructing the real SDK clients -------------------------------------
#
# Constructing a client makes no network call, so the wiring is testable
# offline: which address it will talk to, and whether our retry setting
# actually lands. Nothing checked any of this before, which meant a typo in a
# base URL would first show up at the moment we started spending money.

FAKE = "fake-key-for-construction"


def _settings(**overrides) -> Settings:
    base = {"backend": "direct", "anthropic_api_key": FAKE, "azure_foundry_api_key": FAKE}
    base.update(overrides)
    return Settings(**base)


def test_direct_client_talks_to_the_first_party_api() -> None:
    client = build_client(_spec(backend="direct", api="anthropic"), _settings())
    assert "api.anthropic.com" in str(client.client.base_url)


def test_foundry_anthropic_client_addresses_the_named_resource() -> None:
    """The SDK builds this address itself from `resource`, so this pins that
    our resource name reaches it rather than pinning a URL we wrote."""
    settings = _settings(backend="foundry", azure_foundry_resource="example-resource")
    client = build_client(_spec(backend="foundry", api="anthropic"), settings)
    url = str(client.client.base_url)
    assert "example-resource.services.ai.azure.com" in url
    assert "/anthropic" in url


def test_foundry_openai_client_uses_the_openai_shaped_path() -> None:
    """The one address this project builds by hand, so the one worth pinning."""
    settings = _settings(backend="foundry", azure_foundry_resource="example-resource")
    client = build_client(_spec(backend="foundry", api="openai"), settings)
    assert str(client.client.base_url).rstrip("/") == (
        "https://example-resource.services.ai.azure.com/openai/v1"
    )


def test_ollama_client_points_at_the_local_host() -> None:
    settings = _settings(backend="ollama", ollama_host="http://localhost:11434/")
    client = build_client(_spec(backend="ollama", api="openai"), settings)
    assert str(client.client.base_url).rstrip("/") == "http://localhost:11434/v1"


def test_the_anthropic_sdk_still_gets_our_retry_setting() -> None:
    """Retries change wall-clock and money per episode, which are headline
    numbers, so the value has to be ours rather than the SDK default of 2.
    No configured model uses this adapter, so it still delegates the
    retrying to its SDK; the recorded limitation (invisible waits inside
    latency) applies to it alone."""
    settings = _settings(backend="foundry", azure_foundry_resource="example-resource")
    client = build_client(_spec(backend="foundry", api="anthropic"), settings, max_retries=7)
    assert client.client.max_retries == 7


def test_the_openai_sdk_retries_are_off_because_the_adapter_owns_them() -> None:
    """The Stage 7 wall-clock decision: the SDK retried invisibly, so a
    throttled afternoon inflated every latency with nothing to say so.
    The adapter now runs its own loop, governed by our max_retries, and
    reports the waits per call; the SDK's loop must stay dead or calls
    would be retried twice over."""
    settings = _settings(backend="foundry", azure_foundry_resource="example-resource")
    client = build_client(_spec(backend="foundry", api="openai"), settings, max_retries=7)
    assert client.client.max_retries == 0  # the SDK's loop, deliberately off
    assert client.max_retries == 7  # ours, run inside chat()


@pytest.mark.parametrize("api", ["anthropic", "openai"])
def test_a_missing_foundry_key_is_named_before_any_round_trip(api: str) -> None:
    """The resource check fires first, so this branch needs a resource set."""
    settings = Settings(backend="foundry", azure_foundry_resource="example-resource")
    client = build_client(_spec(backend="foundry", api=api), settings)
    with pytest.raises(MissingCredentialError, match="AZURE_FOUNDRY_API_KEY"):
        _ = client.client


# --- Entra ID token auth (the Stage 8 cloud path) ---------------------------


class _FakeCredential:
    """get_token hands out the given (token, expires_on) pairs in order,
    repeating the last one, and counts how often it was asked to mint."""

    def __init__(self, tokens: list[tuple[str, float]]) -> None:
        self._tokens = tokens
        self.mints = 0

    def get_token(self, scope: str) -> SimpleNamespace:
        assert scope == ENTRA_SCOPE
        self.mints += 1
        token, expires_on = self._tokens[min(self.mints - 1, len(self._tokens) - 1)]
        return SimpleNamespace(token=token, expires_on=expires_on)


def test_token_source_caches_until_near_expiry() -> None:
    """One mint per hour, not one per model call. On a laptop get_token
    shells out to az and costs a second, so the sweep's viability under
    token auth rests on this cache."""
    credential = _FakeCredential([("tok-1", 3600.0), ("tok-2", 7200.0)])
    now = {"t": 0.0}
    source = TokenSource(credential, clock=lambda: now["t"])
    assert source.token() == "tok-1"
    now["t"] = 3600.0 - REFRESH_MARGIN_S - 1  # comfortably before the margin
    assert source.token() == "tok-1"
    assert credential.mints == 1
    now["t"] = 3600.0 - REFRESH_MARGIN_S  # the margin's edge: refresh
    assert source.token() == "tok-2"
    assert credential.mints == 2


def test_token_mode_needs_no_key() -> None:
    """The point of the 2026-08-03 probe: with auth=token a missing
    AZURE_FOUNDRY_API_KEY is not an error, because there is no key in the
    story at all."""
    settings = Settings(
        backend="foundry", azure_foundry_resource="example-resource", azure_foundry_auth="token"
    )
    client = build_client(_spec(backend="foundry", api="openai"), settings)
    assert client.client.max_retries == 0  # construction succeeded, SDK loop off
    assert client._token_source is not None


def test_auth_defaults_to_key_so_laptop_behaviour_is_unchanged() -> None:
    assert Settings(backend="direct").azure_foundry_auth == "key"


def test_token_mode_presents_a_fresh_token_on_every_attempt() -> None:
    """chat() re-reads the token source before each attempt, so a token
    that expires mid-episode (or during a backoff wait) is re-minted
    rather than presented dead."""
    settings = Settings(
        backend="foundry", azure_foundry_resource="example-resource", azure_foundry_auth="token"
    )
    client = build_client(_spec(backend="foundry", api="openai"), settings)
    credential = _FakeCredential([("tok-1", 3600.0), ("tok-2", 7200.0)])
    now = {"t": 0.0}
    client._token_source = TokenSource(credential, clock=lambda: now["t"])
    presented: list[str] = []

    def record(**_kwargs):
        presented.append(client.client.api_key)
        return _openai_response(
            content="",
            tool_calls=[],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, prompt_tokens_details=None),
        )

    client.__dict__["client"] = SimpleNamespace(
        api_key="entra-token-minted-per-call",
        chat=SimpleNamespace(completions=SimpleNamespace(create=record)),
    )
    client.chat([Message(role=Role.USER, content="hi")])
    now["t"] = 3600.0  # past expiry; the next call must not reuse tok-1
    client.chat([Message(role=Role.USER, content="hi")])
    assert presented == ["tok-1", "tok-2"]


def test_the_first_call_of_a_fresh_client_presents_a_token_not_the_placeholder(
    monkeypatch,
) -> None:
    """Regression: the 2026-08-06 token-mode smoke failed with 401 because
    chat() read _token_source before the first self.client access had armed
    it, so the placeholder key reached the wire on the process's first call
    (and only that call, which would have made a full sweep fail quietly on
    one episode). Unlike the test above, nothing here pre-arms the source
    or pre-builds the client: this is the production wiring, first call."""
    presented: list[str] = []

    class _FakeSDK:
        def __init__(self, *, api_key: str, **_kwargs) -> None:
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_kwargs):
            presented.append(self.api_key)
            return _openai_response(
                content="",
                tool_calls=[],
                usage=SimpleNamespace(
                    prompt_tokens=1, completion_tokens=1, prompt_tokens_details=None
                ),
            )

    monkeypatch.setattr("openai.OpenAI", _FakeSDK)
    monkeypatch.setattr(
        "backoffice.llm.openai_client.TokenSource",
        lambda: TokenSource(_FakeCredential([("tok-1", 3600.0)]), clock=lambda: 0.0),
    )
    settings = Settings(
        backend="foundry", azure_foundry_resource="example-resource", azure_foundry_auth="token"
    )
    client = build_client(_spec(backend="foundry", api="openai"), settings)
    client.chat([Message(role=Role.USER, content="hi")])
    assert presented == ["tok-1"]


# --- request assembly -------------------------------------------------------


def _capture(client) -> dict:
    """Swap in a fake SDK client that records the request and returns nothing."""
    seen: dict = {}

    def record(**kwargs):
        seen.update(kwargs)
        return _anthropic_response(
            blocks=[],
            usage=SimpleNamespace(
                input_tokens=1,
                output_tokens=1,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        )

    def record_openai(**kwargs):
        seen.update(kwargs)
        return _openai_response(
            content="",
            tool_calls=[],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, prompt_tokens_details=None),
        )

    if isinstance(client, AnthropicClient):
        client.__dict__["client"] = SimpleNamespace(messages=SimpleNamespace(create=record))
    else:
        client.__dict__["client"] = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=record_openai))
        )
    return seen


def test_anthropic_sends_the_system_prompt_as_its_own_field() -> None:
    """This protocol keeps it top-level; the other makes it a message. Both
    paths need covering or the system prompt could go missing on one."""
    client = build_client(_spec(), EMPTY_SETTINGS)
    seen = _capture(client)
    client.chat(messages=[Message(role=Role.USER, content="hi")], system="be careful")
    assert seen["system"] == "be careful"


def test_anthropic_omits_system_and_tools_when_there_are_none() -> None:
    client = build_client(_spec(), EMPTY_SETTINGS)
    seen = _capture(client)
    client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert "system" not in seen
    assert "tools" not in seen


def test_no_thinking_parameter_is_ever_sent() -> None:
    """Reasoning is off by omission. If this ever appears, S0 stops being
    single-step and the S0-to-S2 gap closes for the wrong reason."""
    client = build_client(_spec(), EMPTY_SETTINGS)
    seen = _capture(client)
    client.chat(messages=[Message(role=Role.USER, content="hi")], tools=[TOOL])
    assert "thinking" not in seen


@pytest.mark.parametrize("api", ["anthropic", "openai"])
def test_extra_params_reach_the_provider(api: str) -> None:
    """Where a per-model reasoning-off setting will live once Stage 0 has
    established what each candidate needs. Untested until now, so it would
    have failed silently at exactly the wrong moment."""
    spec = _spec(backend="foundry", api=api, extra_params={"reasoning_effort": "none"})
    client = build_client(spec, EMPTY_SETTINGS)
    seen = _capture(client)
    client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert seen["reasoning_effort"] == "none"


def test_has_tool_calls_reports_whether_the_model_asked_for_anything() -> None:
    client = build_client(_spec(), EMPTY_SETTINGS)
    seen = _capture(client)
    reply = client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert seen  # the fake was actually called
    assert reply.has_tool_calls is False


def test_reasoning_tokens_and_transcript_are_captured_when_present() -> None:
    """The bake-off's per-call evidence that a candidate's reasoning-off
    switch held: the token sub-count from usage, and Kimi's hidden
    transcript from the message. Both default to empty when absent."""
    usage = oai.OpenAICompatibleClient._to_usage(
        SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=90,
            prompt_tokens_details=None,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=64),
        )
    )
    assert usage.reasoning_tokens == 64
    assert usage.output_tokens == 90  # reasoning is a subset, not an addition

    client = build_client(_spec(api="openai", backend="ollama"), EMPTY_SETTINGS)
    response = _openai_response(
        content="ok",
        tool_calls=None,
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None),
    )
    response.choices[0].message.reasoning_content = "hidden thinking"
    client.__dict__["client"] = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response))
    )
    reply = client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert reply.reasoning_text == "hidden thinking"


def test_reasoning_tokens_ride_along_when_usage_is_summed() -> None:
    total = Usage(output_tokens=10, reasoning_tokens=4) + Usage(output_tokens=3)
    assert total.reasoning_tokens == 4
    assert total.output_tokens == 13


# --- the owned retry loop ---------------------------------------------------
# The Stage 7 wall-clock decision: this adapter retries for itself so that
# time spent waiting out a throttle is measured per call (attempts and
# retry_wait_s on the response) rather than vanishing into latency. These
# tests fake the SDK and the sleep, so nothing waits and nothing connects.


class _Status(Exception):
    """A provider-shaped status error: status_code plus, optionally, a
    response carrying a Retry-After header."""

    def __init__(self, status_code: int, retry_after: str | None = None) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        if retry_after is not None:
            self.response = SimpleNamespace(headers={"retry-after": retry_after})


def _flaky_openai(failures: list[Exception], max_retries: int = 3) -> tuple:
    """An OpenAI-protocol client whose SDK raises the queued failures
    first, then answers; plus the waits the retry loop asked for."""
    client = build_client(_spec(api="openai", backend="ollama"), EMPTY_SETTINGS, max_retries)

    def create(**_kwargs):
        if failures:
            raise failures.pop(0)
        return _openai_response(
            content="ok",
            tool_calls=None,
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, prompt_tokens_details=None),
        )

    client.__dict__["client"] = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return client


def test_a_throttled_call_is_retried_and_the_wait_is_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(oai, "_sleep", waits.append)
    client = _flaky_openai([_Status(429)])
    reply = client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert reply.text == "ok"
    assert reply.attempts == 2
    assert waits == [1.0]  # the deterministic schedule's first step
    assert reply.retry_wait_s == 1.0


def test_the_servers_retry_after_header_is_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the platform says how long, waiting less just earns another
    429 and waiting the schedule could wait too long."""
    waits: list[float] = []
    monkeypatch.setattr(oai, "_sleep", waits.append)
    client = _flaky_openai([_Status(429, retry_after="7")])
    reply = client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert waits == [7.0]
    assert reply.retry_wait_s == 7.0


def test_retries_exhaust_and_the_last_error_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    """max_retries retries, then the failure is the caller's to record:
    the runner classifies it (M6) rather than the adapter hiding it."""
    waits: list[float] = []
    monkeypatch.setattr(oai, "_sleep", waits.append)
    client = _flaky_openai([_Status(500), _Status(500), _Status(500)], max_retries=2)
    with pytest.raises(_Status):
        client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert waits == [1.0, 2.0]  # two retries on the schedule, then surrender


def test_a_client_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 400 will fail identically every time; retrying it is three more
    round trips of the same answer at three more waits of cost."""
    waits: list[float] = []
    monkeypatch.setattr(oai, "_sleep", waits.append)
    client = _flaky_openai([_Status(400)])
    with pytest.raises(_Status):
        client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert waits == []


def test_a_connection_drop_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """Timeouts and drops carry no HTTP status; they are the transient
    kind retrying exists for, and the SDK's own list includes them."""
    waits: list[float] = []
    monkeypatch.setattr(oai, "_sleep", waits.append)
    dropped = APIConnectionError(request=httpx.Request("POST", "http://localhost/v1"))
    client = _flaky_openai([dropped])
    reply = client.chat(messages=[Message(role=Role.USER, content="hi")])
    assert reply.attempts == 2
    assert waits == [1.0]
