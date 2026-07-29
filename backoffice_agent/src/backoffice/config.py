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
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class ModelSpec:
    """One model, as this project talks to it.

    `label` is our short name for it and is what appears in results tables.
    `model_id` is whatever the provider calls it, which is not stable across
    providers for the same underlying model.

    `reasoning` records whether the model plans internally across several steps
    before answering. It must be False for the workhorse. A reasoning model in
    S0 plans internally inside its single call, so S0 stops being genuinely
    single-step and the gap between S0 and S2 closes for reasons that have
    nothing to do with control flow, which is the one thing the experiment
    varies. Reasoning does not sit beside the signal as noise; it leaks into it.

    Prices are per million tokens and exist so cost per successful task can be
    computed from token counts without a second lookup. They move, so they
    carry the date they were checked.
    """

    label: str
    backend: str
    model_id: str
    reasoning: bool
    input_price_per_mtok: float
    output_price_per_mtok: float
    price_checked: str


# The Stage 0 bake-off field. Every candidate can call tools and can have
# internal reasoning switched off or does not have it at all.
#
# The go/no-go rule, written down before any numbers exist so a weak model
# cannot be talked into acceptability afterwards: anything below 95% tool-call
# validity is disqualified as the workhorse. A model emitting malformed calls
# makes S2 fail for the wrong reason, and a finding about autonomy would be
# contaminated by a finding about parsing. Pick on validity first, cost second.
# A disqualified candidate can still earn a row in the Stage 12 table, where
# its failure mechanism is the interesting part.
TOOL_CALL_VALIDITY_FLOOR = 0.95

BAKEOFF_CANDIDATES: tuple[ModelSpec, ...] = (
    ModelSpec(
        label="gpt-5-nano",
        backend="foundry",
        model_id="gpt-5-nano",
        reasoning=False,
        input_price_per_mtok=0.05,
        output_price_per_mtok=0.40,
        price_checked="2026-07-29",
    ),
    ModelSpec(
        label="deepseek-v4-flash",
        backend="foundry",
        model_id="deepseek-v4-flash",
        reasoning=False,
        input_price_per_mtok=0.14,
        output_price_per_mtok=0.28,
        price_checked="2026-07-29",
    ),
    ModelSpec(
        label="gemini-3.1-flash-lite",
        backend="foundry",
        model_id="gemini-3.1-flash-lite",
        reasoning=False,
        input_price_per_mtok=0.25,
        output_price_per_mtok=1.50,
        price_checked="2026-07-29",
    ),
    ModelSpec(
        label="claude-haiku-4.5",
        backend="foundry",
        model_id="claude-haiku-4-5",
        reasoning=False,
        input_price_per_mtok=1.00,
        output_price_per_mtok=5.00,
        price_checked="2026-07-29",
    ),
)

# Set once the bake-off has run. Left as None on purpose: the workhorse is a
# measurement, not a guess, and a placeholder here would quietly become the
# answer. Stage 0 fills it in and the README states which one won and why.
WORKHORSE: ModelSpec | None = None


@dataclass(frozen=True)
class Settings:
    """Everything read from the environment, resolved once."""

    backend: str
    azure_foundry_resource: str | None
    azure_foundry_api_key: str | None
    anthropic_api_key: str | None
    ollama_host: str

    @property
    def foundry_endpoint(self) -> str | None:
        if not self.azure_foundry_resource:
            return None
        return f"https://{self.azure_foundry_resource}.services.ai.azure.com/anthropic/v1"


VALID_BACKENDS = ("foundry", "direct", "ollama")


def load_settings(env_file: Path | None = None) -> Settings:
    """Read settings from the environment, loading a .env file if one exists.

    Real environment variables win over the file. That is what makes the Azure
    job work unchanged: it has no .env at all and gets its key injected from
    Key Vault, so there is nothing to override.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - only when deps are not installed
        pass
    else:
        load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

    backend = os.environ.get("BACKOFFICE_LLM_BACKEND", "direct").strip().lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"BACKOFFICE_LLM_BACKEND is {backend!r}, expected one of {VALID_BACKENDS}. "
            "See .env.example."
        )

    return Settings(
        backend=backend,
        azure_foundry_resource=os.environ.get("AZURE_FOUNDRY_RESOURCE") or None,
        azure_foundry_api_key=os.environ.get("AZURE_FOUNDRY_API_KEY") or None,
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") or None,
        ollama_host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
    )
