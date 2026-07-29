"""Config is small, but three things in it are load-bearing enough to pin down.

A silently wrong backend name, a placeholder workhorse that becomes the answer
by accident, and a bake-off field that drifts away from the go/no-go rule are
all failures that show up much later as a confusing result rather than as an
error.
"""

from __future__ import annotations

import pytest

from backoffice import config


def test_paths_hang_off_the_project_root() -> None:
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()
    for path in (config.DATA_DIR, config.OUTPUTS_DIR, config.TASKS_PATH):
        assert config.PROJECT_ROOT in path.parents


def test_workhorse_is_unset_until_the_bakeoff_has_run() -> None:
    """A placeholder here would quietly become the chosen model.

    When Stage 0 sets it, this test changes to assert the chosen model is one
    of the candidates and has reasoning switched off. Until then, the useful
    assertion is that nobody guessed.
    """
    assert config.WORKHORSE is None


def test_no_candidate_reasons_internally() -> None:
    """The whole experiment varies control flow and nothing else.

    A reasoning model plans across several internal steps inside a single call,
    so S0 would stop being genuinely single-step and the S0-to-S2 gap would
    close for reasons unrelated to autonomy.
    """
    reasoning = [c.label for c in config.BAKEOFF_CANDIDATES if c.reasoning]
    assert reasoning == [], f"these would contaminate the signal: {reasoning}"


def test_candidate_labels_are_unique() -> None:
    labels = [c.label for c in config.BAKEOFF_CANDIDATES]
    assert len(labels) == len(set(labels))


def test_candidates_carry_prices_and_the_date_they_were_checked() -> None:
    for candidate in config.BAKEOFF_CANDIDATES:
        assert candidate.input_price_per_mtok > 0
        assert candidate.output_price_per_mtok > 0
        assert candidate.price_checked, f"{candidate.label} has no price date"


def test_validity_floor_is_the_agreed_number() -> None:
    assert config.TOOL_CALL_VALIDITY_FLOOR == 0.95


def test_unknown_backend_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BACKOFFICE_LLM_BACKEND", "openrouter")
    with pytest.raises(ValueError, match="expected one of"):
        config.load_settings()


def test_backend_defaults_to_direct_for_local_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BACKOFFICE_LLM_BACKEND", raising=False)
    assert config.load_settings(env_file=config.PROJECT_ROOT / "nonexistent").backend == "direct"


def test_foundry_endpoint_is_built_from_the_resource_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKOFFICE_LLM_BACKEND", "foundry")
    monkeypatch.setenv("AZURE_FOUNDRY_RESOURCE", "example-resource")
    settings = config.load_settings()
    assert settings.foundry_endpoint == (
        "https://example-resource.services.ai.azure.com/anthropic/v1"
    )


def test_foundry_endpoint_is_none_without_a_resource(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BACKOFFICE_LLM_BACKEND", "foundry")
    monkeypatch.delenv("AZURE_FOUNDRY_RESOURCE", raising=False)
    assert config.load_settings().foundry_endpoint is None
