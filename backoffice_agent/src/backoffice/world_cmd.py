"""The data command: build the seeded world through the Hydra boundary.

Thin on purpose, matching config_driven_ml's command modules: Hydra composes
configs/data.yaml plus any command-line overrides, the result is validated
once into a typed WorldConfig, and the work happens in db.seed. A mistyped
override fails at the boundary with a readable message instead of building a
world that answers a slightly different question.
"""

from __future__ import annotations

from backoffice.config_layer import config_command
from backoffice.config_models import WorldConfig
from backoffice.db.seed import build_world
from backoffice.db.snapshot import content_sha256


@config_command(WorldConfig, config_path="configs", config_name="data")
def main(cfg: WorldConfig) -> None:
    db_path = build_world(cfg)
    print(f"world built       {db_path}")
    print(f"config snapshot   {db_path.with_name(db_path.name + '.config.yaml')}")
    print(f"content sha256    {content_sha256(db_path)}")
