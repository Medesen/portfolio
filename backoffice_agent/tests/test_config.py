"""The fixed values, and reading the environment.

Schema behaviour lives in test_config_models.py. What is left here is the
project's actual settings: the candidate list, the pass mark, the paths, and
the one function that turns environment variables into a validated Settings.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from backoffice import config
from backoffice.config_models import SUPPORTED_ROUTES


def test_paths_hang_off_the_project_root() -> None:
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()
    for path in (config.DATA_DIR, config.OUTPUTS_DIR, config.TASKS_PATH):
        assert config.PROJECT_ROOT in path.parents


def test_the_workhorse_is_the_bakeoff_winner_with_reasoning_off() -> None:
    """Filled from the 2026-08-02 bake-off table, the owner's decision.

    All three candidates tied at exactly 100% tool-call validity, so the
    pinned rule fell through to cost and speed, where gpt-5-mini measured
    cheapest and fastest. The assertions the plan requires of the winner:
    it is one of the candidates, by identity rather than by copy, so its
    prices and reasoning switch cannot drift from the candidate entry;
    and it does not reason, because a reasoning workhorse would collapse
    the S0-to-S2 gap for reasons unrelated to control flow.
    """
    assert any(config.WORKHORSE is candidate for candidate in config.BAKEOFF_CANDIDATES)
    assert config.WORKHORSE.label == "gpt-5-mini"
    assert config.WORKHORSE.reasoning is False
    assert config.WORKHORSE.extra_params.get("reasoning_effort") == "minimal"


def test_reasoning_flags_match_what_the_probe_established() -> None:
    """The whole experiment varies control flow and nothing else.

    A reasoning model plans across several internal steps inside a single call,
    so S0 would stop being genuinely single-step and the S0-to-S2 gap would
    close for reasons unrelated to autonomy. The 2026-07-30 probes found Kimi
    K2.6 reasons by default and then verified its off switch, so every
    candidate is configured not to reason. Changing a flag here requires a
    probe result, not an edit.
    """
    reasoning = {c.label for c in config.BAKEOFF_CANDIDATES if c.reasoning}
    assert reasoning == set()


def test_default_reasoners_carry_their_verified_off_switch() -> None:
    """Two candidates reason unless told not to, and the telling is config.

    Both settings were verified on the wire on 2026-07-30. Dropping either
    would silently reintroduce hidden reasoning: the flag above would still
    read False, the numbers would quietly change, and nothing would error.
    """
    by_label = {c.label: c for c in config.BAKEOFF_CANDIDATES}
    assert by_label["Kimi-K2.6"].extra_params.get("reasoning_effort") == "none"
    assert by_label["gpt-5-mini"].extra_params.get("reasoning_effort") == "minimal"
    assert by_label["gpt-5-mini"].extra_params.get("temperature") == 1


def test_candidate_labels_are_unique() -> None:
    labels = [c.label for c in config.BAKEOFF_CANDIDATES]
    assert len(labels) == len(set(labels))


def test_every_candidate_has_a_route_that_exists() -> None:
    for candidate in (*config.BAKEOFF_CANDIDATES, config.DEV_MODEL):
        assert (candidate.backend, candidate.api) in SUPPORTED_ROUTES


def test_the_dev_model_is_the_cheapest_candidate() -> None:
    """The dev route is Foundry, decided 2026-07-31 (plan review, M1).

    Development runs use the same deployments, gateway and key as published
    numbers, on the cheapest candidate so a mistake in a dev loop costs cents.
    Identity with a candidate matters: a hand-copied spec would let the dev
    model's prices or reasoning switch drift from the real entry's.
    """
    assert config.DEV_MODEL in config.BAKEOFF_CANDIDATES
    cheapest = min(
        config.BAKEOFF_CANDIDATES,
        key=lambda c: (c.input_price_per_mtok, c.output_price_per_mtok),
    )
    assert cheapest == config.DEV_MODEL
    assert all(c.backend == "foundry" for c in config.BAKEOFF_CANDIDATES)


def test_validity_floor_is_the_agreed_number() -> None:
    assert config.TOOL_CALL_VALIDITY_FLOOR == 0.95


# --- the Stage 12 ladder ----------------------------------------------------


def test_the_ladder_is_the_stage12_line_up() -> None:
    """Four rungs, decided with the owner 2026-08-07: the ceiling twice
    (platform defaults, then reasoning at minimal), nano as the bottom
    rung now that quota exists, and the local llama row. Rungs, never
    candidates: the workhorse decision is not reopened by their arrival,
    so no ladder label may collide with a candidate label."""
    labels = [spec.label for spec in config.LADDER_MODELS]
    assert labels == ["gpt-5", "gpt-5-minimal", "gpt-5-nano", "llama3.2:3b"]
    assert {spec.label for spec in config.BAKEOFF_CANDIDATES}.isdisjoint(labels)
    for spec in config.LADDER_MODELS:
        assert (spec.backend, spec.api) in SUPPORTED_ROUTES


def test_the_two_ceiling_arms_share_one_deployment() -> None:
    """The label names the condition, the id names the deployment. The
    default arm is the project's one honest reasoning=True: hidden
    reasoning is the condition being measured there, not a confound.
    The minimal arm carries the family switch verified on gpt-5-mini
    (and to be re-verified on this deployment by the probe before any
    arm spends)."""
    by_label = {spec.label: spec for spec in config.LADDER_MODELS}
    ceiling, minimal = by_label["gpt-5"], by_label["gpt-5-minimal"]
    assert ceiling.model_id == minimal.model_id == "gpt-5"
    assert ceiling.reasoning is True
    assert "reasoning_effort" not in ceiling.extra_params
    assert minimal.reasoning is False
    assert minimal.extra_params["reasoning_effort"] == "minimal"
    assert by_label["gpt-5-nano"].extra_params["reasoning_effort"] == "minimal"


def test_ladder_prices_are_the_price_sheet_reads() -> None:
    """Read 2026-08-07 from the Azure Retail Prices API (GlobalStandard,
    Sweden Central, the plain consumption meters, not the near-miss
    priority-processing ones); the same query reproduced gpt-5-mini's
    committed prices exactly, which is what makes the source trusted."""
    by_label = {spec.label: spec for spec in config.LADDER_MODELS}
    for label in ("gpt-5", "gpt-5-minimal"):
        assert by_label[label].input_price_per_mtok == 1.25
        assert by_label[label].output_price_per_mtok == 10.00
        assert by_label[label].cache_read_multiplier == pytest.approx(0.1)
    nano = by_label["gpt-5-nano"]
    assert (nano.input_price_per_mtok, nano.output_price_per_mtok) == (0.05, 0.40)
    assert nano.cache_read_multiplier == pytest.approx(0.1)


def test_the_local_rung_is_free_local_and_alone_in_that() -> None:
    """Zero prices are the ollama backend's truth (nothing bills) and
    would be an accounting bug anywhere else; the ModelSpec validator
    holds that line and the ladder relies on it exactly once."""
    llama = next(spec for spec in config.LADDER_MODELS if spec.label == "llama3.2:3b")
    assert llama.backend == "ollama"
    assert llama.input_price_per_mtok == 0.0
    assert llama.output_price_per_mtok == 0.0
    others = [spec for spec in config.LADDER_MODELS if spec.label != "llama3.2:3b"]
    assert all(spec.backend == "foundry" for spec in others)
    assert all(spec.input_price_per_mtok > 0 for spec in others)


# --- reading the environment ------------------------------------------------


def test_backend_defaults_to_the_foundry_dev_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decided 2026-07-31 (plan review, M1): development and published runs
    share the Foundry route, so the default follows the dev route rather than
    pointing at an adapter no configured model uses."""
    monkeypatch.delenv("BACKOFFICE_LLM_BACKEND", raising=False)
    settings = config.load_settings(env_file=config.PROJECT_ROOT / "nonexistent")
    assert settings.backend == "foundry"


def test_unknown_backend_in_the_environment_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BACKOFFICE_LLM_BACKEND", "openrouter")
    with pytest.raises(ValidationError):
        config.load_settings()


def test_backend_is_read_case_and_whitespace_insensitively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trailing space in a .env file is invisible and would otherwise fail."""
    monkeypatch.setenv("BACKOFFICE_LLM_BACKEND", "  Foundry ")
    assert config.load_settings().backend == "foundry"


def test_keys_arrive_from_the_environment_as_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = "sk-ant-" + "api03-x7Kd9mQ2vL4nR8tP1wZ6yB3cF5hJ0aS"
    monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    settings = config.load_settings()
    assert isinstance(settings.anthropic_api_key, SecretStr)
    assert value not in repr(settings)
    assert settings.anthropic_api_key.get_secret_value() == value


def test_an_empty_variable_is_treated_as_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A .env with `ANTHROPIC_API_KEY=` and nothing after it is not a key.

    Without this, the missing-credential check further down would pass and the
    failure would arrive as a rejection from the provider instead.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert config.load_settings().anthropic_api_key is None


def test_foundry_base_url_is_built_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKOFFICE_LLM_BACKEND", "foundry")
    monkeypatch.setenv("AZURE_FOUNDRY_RESOURCE", "example-resource")
    assert config.load_settings().foundry_openai_base_url == (
        "https://example-resource.services.ai.azure.com/openai/v1"
    )
