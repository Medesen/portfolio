"""Settings for the whole project, in one place.

The dividing line this file draws, and the reason it exists:

  Secrets and machine-specific choices come from the environment. Which
  backend to talk to, which resource, which key. These differ between a laptop
  and the Azure job, and one of them must never be written down.

  Experimental conditions live here, in version control. Which model, whether
  reasoning is switched off, the step cap, the seed. These are not secrets,
  and every one of them changes the numbers. Keeping them in a tracked file is
  what lets a published result be tied back to the exact settings that
  produced it.

If a setting ever needs to move from the second group to the first, that is a
signal it stopped being an experimental condition, so think before doing it.

The schemas themselves live in `config_models.py`, separately, because at
Stage 1 they get registered with Hydra for composition and sweeps and that
registration belongs next to the models. This file holds the fixed values and
the one function that reads the environment.
"""

from __future__ import annotations

import os
from pathlib import Path

# Imported for this module's own use, not re-exported. Schemas are imported
# from backoffice.config_models directly, matching config_driven_ml. A facade
# here would give every schema two import paths for no gain, and a half-built
# facade, some names forwarded and some not, is worse than either.
from backoffice.config_models import ModelSpec, Settings

# Resolved from this file's own location rather than the working directory, so
# it does not matter where a command is run from. Note the matching entry in
# .dockerignore: host __pycache__ copied into an image bakes in absolute host
# paths and breaks exactly this kind of resolution.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
POLICIES_DIR = DATA_DIR / "policies"
TASKS_PATH = DATA_DIR / "tasks" / "tasks.jsonl"
DATABASE_PATH = DATA_DIR / "backoffice.db"

# One seed for everything that draws a random number: database seeding, task
# generation, bootstrap resampling. Changing it changes every published number,
# so it is a condition rather than a convenience.
SEED = 20260729

# The go/no-go rule, written down before any numbers exist so a weak model
# cannot be talked into acceptability afterwards: anything below 95% tool-call
# validity is disqualified as the workhorse. A model emitting malformed calls
# makes S2 fail for the wrong reason, and a finding about autonomy would be
# contaminated by a finding about parsing. Pick on validity first, cost second.
# A disqualified candidate can still earn a row in the Stage 12 table, where
# its failure mechanism is the interesting part.
TOOL_CALL_VALIDITY_FLOOR = 0.95

# UNVERIFIED until Stage 0 part 2, and deliberately marked as such: the exact
# model_id strings, and which of the two wire protocols Foundry serves each
# candidate over, are assumptions from documentation rather than things this
# project has observed. Regional availability moves too. Confirm all three
# against a live resource before reading anything into a bake-off result, and
# correct these entries in place rather than working around them.
BAKEOFF_CANDIDATES: tuple[ModelSpec, ...] = (
    ModelSpec(
        label="gpt-5-nano",
        backend="foundry",
        api="openai",
        model_id="gpt-5-nano",
        reasoning=False,
        input_price_per_mtok=0.05,
        output_price_per_mtok=0.40,
        price_checked="2026-07-29",
    ),
    ModelSpec(
        label="deepseek-v4-flash",
        backend="foundry",
        api="openai",
        model_id="deepseek-v4-flash",
        reasoning=False,
        input_price_per_mtok=0.14,
        output_price_per_mtok=0.28,
        price_checked="2026-07-29",
    ),
    ModelSpec(
        label="gemini-3.1-flash-lite",
        backend="foundry",
        api="openai",
        model_id="gemini-3.1-flash-lite",
        reasoning=False,
        input_price_per_mtok=0.25,
        output_price_per_mtok=1.50,
        price_checked="2026-07-29",
    ),
    ModelSpec(
        label="claude-haiku-4.5",
        backend="foundry",
        api="anthropic",
        model_id="claude-haiku-4-5",
        reasoning=False,
        input_price_per_mtok=1.00,
        output_price_per_mtok=5.00,
        price_checked="2026-07-29",
    ),
)

# The local-development twin of the Claude candidate. Same model, same wire
# protocol, reached through the first-party API instead of Foundry, which is
# the dev half of the dev/prod split: seconds of feedback while building,
# rather than a container upload per attempt.
DEV_MODEL = ModelSpec(
    label="claude-haiku-4.5-direct",
    backend="direct",
    api="anthropic",
    model_id="claude-haiku-4-5",
    reasoning=False,
    input_price_per_mtok=1.00,
    output_price_per_mtok=5.00,
    price_checked="2026-07-29",
)

# Set once the bake-off has run. Left as None on purpose: the workhorse is a
# measurement, not a guess, and a placeholder here would quietly become the
# answer. Stage 0 fills it in and the README states which one won and why.
WORKHORSE: ModelSpec | None = None


def load_settings(env_file: Path | None = None) -> Settings:
    """Read settings from the environment, loading a .env file if one exists.

    Real environment variables win over the file. That is what makes the Azure
    job work unchanged: it has no .env at all and gets its credential injected
    from Azure, so there is nothing to override.

    Validation is Pydantic's job rather than this function's. An unrecognised
    backend name is refused by the Literal type on the field, with a message
    naming what was expected.
    """
    try:
        # Imported here, not at module level, so the project still runs if
        # python-dotenv is absent: the Azure job has no .env to read.
        from dotenv import load_dotenv  # noqa: PLC0415
    except ImportError:  # pragma: no cover - only when deps are not installed
        pass
    else:
        load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

    def _get(name: str) -> str | None:
        return os.environ.get(name) or None

    return Settings.model_validate(
        {
            "backend": (os.environ.get("BACKOFFICE_LLM_BACKEND") or "direct").strip().lower(),
            "azure_foundry_resource": _get("AZURE_FOUNDRY_RESOURCE"),
            "azure_foundry_api_key": _get("AZURE_FOUNDRY_API_KEY"),
            "anthropic_api_key": _get("ANTHROPIC_API_KEY"),
            "ollama_host": os.environ.get("OLLAMA_HOST") or "http://localhost:11434",
        }
    )
