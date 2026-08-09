"""Schema tests: constraints, the route table, and the credential boundary.

The point of a validation layer in this project is not tidiness. A bad setting
here does not crash. It produces a sweep that runs to completion, costs money
and answers a slightly different question, with nothing signalling it. So the
tests worth having are the ones that prove bad settings are refused *before*
anything runs.
"""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from backoffice.config_models import (
    CREDENTIAL_SHAPED,
    HYDRA_FACING_MODELS,
    SUPPORTED_ROUTES,
    ModelSpec,
    Settings,
)

VALID = {
    "label": "test-model",
    "backend": "direct",
    "api": "anthropic",
    "model_id": "test-model-id",
    "reasoning": False,
    "input_price_per_mtok": 1.0,
    "output_price_per_mtok": 5.0,
    "price_checked": "2026-07-29",
}


def spec(**overrides) -> ModelSpec:
    return ModelSpec.model_validate({**VALID, **overrides})


# --- the credential boundary ------------------------------------------------
# The pattern lives in config_models next to the validator that uses it, and
# is imported here so the test and the runtime guard cannot drift apart.


@pytest.mark.parametrize("model", HYDRA_FACING_MODELS, ids=lambda m: m.__name__)
def test_no_hydra_facing_model_can_hold_a_credential(model: type[BaseModel]) -> None:
    """The one that would be expensive to get wrong.

    Hydra writes the composed config to disk with every run, and this project
    deliberately commits its outputs so a reader can verify published numbers
    without running anything. A credential in a composed config therefore
    travels: config -> snapshot -> outputs/ -> git history -> public repo.

    Two good practices, each doing its job, arriving at the exact outcome the
    first commit of this project exists to prevent. So the boundary is checked
    mechanically rather than remembered.
    """
    offenders = [name for name in model.model_fields if CREDENTIAL_SHAPED.search(name)]
    assert offenders == [], (
        f"{model.__name__} is composed by Hydra and written to disk with every run, "
        f"so it must not carry credential-shaped fields: {offenders}"
    )


def test_settings_is_deliberately_not_hydra_facing() -> None:
    """Settings holds the keys, so it must never join that tuple."""
    assert Settings not in HYDRA_FACING_MODELS


def test_extra_params_refuses_credential_shaped_keys() -> None:
    """The field-name test above cannot see inside an open dict (review M11).

    extra_params is a field on a Hydra-facing model, so a credential-shaped
    key inside it would ride the same path the field names are guarded
    against: config -> snapshot -> outputs/ -> git history -> public repo.
    The guard walks nested structures, because provider params nest.
    """
    with pytest.raises(ValidationError, match="credential-shaped"):
        spec(extra_params={"api_key": "sk-live-oops"})
    with pytest.raises(ValidationError, match="credential-shaped"):
        spec(extra_params={"thinking": {"access_token": "oops"}})
    # The benign params the candidates actually carry must keep working.
    assert spec(extra_params={"temperature": 1, "reasoning_effort": "none"})


def test_keys_do_not_appear_in_printed_or_dumped_settings() -> None:
    """SecretStr, so a stray log line or traceback cannot leak the value."""
    secret = "sk-ant-" + "api03-x7Kd9mQ2vL4nR8tP1wZ6yB3cF5hJ0aS"
    settings = Settings(backend="direct", anthropic_api_key=secret)

    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert secret not in str(settings.model_dump(mode="json"))
    # Reaching the real value has to be explicit, which is what makes every
    # place that handles a raw credential findable with one search.
    assert settings.anthropic_api_key.get_secret_value() == secret


# --- routes -----------------------------------------------------------------


@pytest.mark.parametrize(("backend", "api"), sorted(SUPPORTED_ROUTES))
def test_every_declared_route_is_accepted(backend: str, api: str) -> None:
    assert spec(backend=backend, api=api).backend == backend


@pytest.mark.parametrize(
    ("backend", "api"),
    [("ollama", "anthropic"), ("direct", "openai")],
)
def test_unsupported_routes_are_refused(backend: str, api: str) -> None:
    """Ollama does not speak the Anthropic protocol, and `direct` means the
    first-party Anthropic API. Neither combination has anywhere to go."""
    with pytest.raises(ValidationError, match="no route for backend"):
        spec(backend=backend, api=api)


def test_unknown_backend_is_refused() -> None:
    with pytest.raises(ValidationError):
        spec(backend="openrouter")


def test_unknown_wire_protocol_is_refused() -> None:
    with pytest.raises(ValidationError):
        spec(api="carrier-pigeon")


# --- field constraints ------------------------------------------------------


def test_a_misspelled_field_is_an_error_not_a_shrug() -> None:
    """The reason `extra="forbid"` is set.

    A mistyped override that is silently ignored is worse than one that fails,
    because the run completes and the numbers look fine.
    """
    with pytest.raises(ValidationError):
        spec(reasonning=True)


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_price_per_mtok": 0},
        {"input_price_per_mtok": -1.0},
        {"output_price_per_mtok": 0},
        {"label": ""},
        {"model_id": ""},
    ],
    ids=["zero-input-price", "negative-price", "zero-output-price", "no-label", "no-model-id"],
)
def test_nonsense_values_are_refused(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        spec(**overrides)


def test_price_date_is_parsed_not_just_stored() -> None:
    assert spec().price_checked == date(2026, 7, 29)


def test_an_impossible_date_is_refused() -> None:
    """A plain string field would have stored this happily."""
    with pytest.raises(ValidationError):
        spec(price_checked="2026-13-45")


def test_a_cache_read_must_be_cheaper_and_a_write_no_cheaper() -> None:
    """Bounds encode the trade-off rather than trusting the numbers.

    If a cache read were not cheaper than a fresh token there would be no
    reason to cache, and the project would be reporting that caching costs
    more. The multipliers being the wrong way round is a plausible typo.
    A write of exactly 1.0 is allowed: no Foundry page publishes a write
    price, so the candidates bill writes as plain input.
    """
    with pytest.raises(ValidationError):
        spec(cache_read_multiplier=1.25)
    with pytest.raises(ValidationError):
        spec(cache_write_multiplier=0.1)
    assert spec(cache_write_multiplier=1.0).cache_write_multiplier == 1.0


def test_a_spec_cannot_be_mutated_after_construction() -> None:
    """Conditions that changed mid-run would make a result untraceable."""
    with pytest.raises(ValidationError):
        spec().label = "something-else"


def test_zero_prices_belong_to_the_local_backend_alone() -> None:
    """Stage 12 relaxed the price floor for exactly one backend: a model
    served by Ollama on this machine costs nothing per token, and a
    nominal fake price would corrupt every cost aggregate. Every paid
    backend keeps the original guarantee: zero is refused before a run
    could silently report free tokens."""
    with pytest.raises(ValidationError, match="prices must be positive"):
        spec(input_price_per_mtok=0)
    with pytest.raises(ValidationError, match="prices must be positive"):
        spec(backend="foundry", api="openai", output_price_per_mtok=0)
    local = spec(backend="ollama", api="openai", input_price_per_mtok=0, output_price_per_mtok=0)
    assert local.input_price_per_mtok == 0
    with pytest.raises(ValidationError):  # negative is nonsense everywhere
        spec(backend="ollama", api="openai", input_price_per_mtok=-1)


# --- Settings ---------------------------------------------------------------


def test_settings_defaults_to_the_foundry_route() -> None:
    """Foundry serves both development and published runs since 2026-07-31."""
    assert Settings().backend == "foundry"


def test_settings_refuses_an_unknown_backend() -> None:
    with pytest.raises(ValidationError):
        Settings(backend="openrouter")


def test_foundry_openai_base_url_is_built_from_the_resource_name() -> None:
    """The only Foundry address this project builds itself.

    There is deliberately no matching property for the Anthropic path: that
    client takes `resource=` and assembles its own address. A second copy
    would drift, and the one that used to exist already had, returning
    `.../anthropic/v1` where the SDK uses `.../anthropic/`.
    """
    settings = Settings(backend="foundry", azure_foundry_resource="example-resource")
    assert settings.foundry_openai_base_url == (
        "https://example-resource.services.ai.azure.com/openai/v1"
    )


def test_foundry_openai_base_url_is_none_without_a_resource() -> None:
    assert Settings(backend="foundry").foundry_openai_base_url is None


def test_secret_str_is_the_declared_type_for_every_key() -> None:
    """Guards against a future field being added as a plain string."""
    for name in ("azure_foundry_api_key", "anthropic_api_key"):
        annotation = Settings.model_fields[name].annotation
        assert SecretStr in getattr(annotation, "__args__", (annotation,)), (
            f"{name} must be SecretStr so it cannot be printed by accident"
        )
