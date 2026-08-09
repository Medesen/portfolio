"""The Hydra boundary: composition in, validated Pydantic model out.

What Stage 1's Done-when demands is tested here directly: overrides compose,
a mistyped override is refused rather than ignored, and a bad value exits
with a readable message rather than a stack trace.
"""

from __future__ import annotations

import pytest
from hydra import compose, initialize
from hydra.errors import ConfigCompositionException
from pydantic import BaseModel

from backoffice import config
from backoffice.config_layer import pydantic_to_node, validate_config
from backoffice.config_models import WorldConfig


@pytest.fixture
def hydra_ctx():
    with initialize(config_path="../src/backoffice/configs", version_base=None):
        yield


@pytest.mark.usefixtures("hydra_ctx")
def test_default_composition_validates() -> None:
    cfg = compose(config_name="data")
    validated = validate_config(WorldConfig, cfg)
    assert validated.customers == 500
    assert validated.orders == 2000
    assert validated.db_path == "data/backoffice.db"


@pytest.mark.usefixtures("hydra_ctx")
def test_overrides_reach_the_validated_model() -> None:
    cfg = compose(config_name="data", overrides=["seed=123", "customers=50"])
    validated = validate_config(WorldConfig, cfg)
    assert validated.seed == 123
    assert validated.customers == 50


@pytest.mark.usefixtures("hydra_ctx")
def test_a_mistyped_override_is_refused_not_ignored() -> None:
    """The whole point of the layer: `custmers=50` must fail loudly. The
    silent alternative is a paid sweep that ran at the default and produced
    plausible numbers answering a different question."""
    with pytest.raises(ConfigCompositionException):
        compose(config_name="data", overrides=["custmers=50"])


@pytest.mark.usefixtures("hydra_ctx")
def test_an_invalid_value_exits_cleanly() -> None:
    cfg = compose(config_name="data", overrides=["customers=-5"])
    with pytest.raises(SystemExit, match="Invalid configuration"):
        validate_config(WorldConfig, cfg)


def test_the_world_seed_default_is_the_project_seed() -> None:
    """WorldConfig cannot import config.SEED without a cycle, so its default
    is a literal; this is the pin that stops the two drifting apart."""
    assert WorldConfig().seed == config.SEED


def test_required_fields_become_hydras_missing_sentinel() -> None:
    """A field without a default must compose to `???` so composition fails
    loudly unless something supplies a value."""

    class Demanding(BaseModel):
        must_be_set: str
        has_default: int = 3

    node = pydantic_to_node(Demanding)
    assert node == {"must_be_set": "???", "has_default": 3}
