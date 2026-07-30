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

# Three candidates, not the four the plan started with, and each exclusion is
# a finding rather than a preference; PLAN.md 3.0.1 records them in full.
#
#   Gemini 3.1 Flash-Lite: Microsoft does not carry Google's models on
#   Foundry, in any region. Kimi K2.6 took the slot.
#   gpt-5-nano: zero quota, like every nano-tier OpenAI model on a new
#   subscription. gpt-5-mini stands in; see its note below.
#   Claude Haiku 4.5: dropped on its retirement date, 19 November 2026, with
#   five failed deployments as the prompt. Two different findings, never to
#   be blurred: "could not be deployed" is not "scored badly". If all three
#   survivors fail the 95% validity floor, the fallback is a Claude Sonnet or
#   a larger GPT-5, retirement date checked first this time.
#
# The model_id strings are the deployment names on the Foundry resource,
# deliberately identical to the model names, because the deployment name is
# what an API call passes as `model=`. Confirmed against the live catalogue
# on 2026-07-30, including the capitalisation of DeepSeek-V4-Flash, which
# this file previously had wrong.
#
# STILL UNVERIFIED, marked here rather than quietly assumed:
#   - Prices. Foundry bills these models through the Marketplace, so no token
#     meter exists in the CLI or the retail-price API. The figures below are
#     the publishers' published rates as at price_checked. Read the real ones
#     from the Foundry portal model pages before running anything, and
#     correct these entries in place.
#   - Cache multipliers. All three entries sit on the Anthropic-ratio
#     defaults; no provider-specific figure has been confirmed.
#   - The api column for DeepSeek-V4-Flash and Kimi-K2.6. The catalogue's
#     `format` field names the publisher, not the protocol. OpenAI protocol
#     is the sensible assumption, since Foundry serves both through an
#     OpenAI-compatible endpoint, and it stays an assumption until one real
#     call to each has succeeded.
#   - Whether Kimi K2.6 reasons internally, and whether that can be switched
#     off, which the design requires. Settle from its Foundry model page.
BAKEOFF_CANDIDATES: tuple[ModelSpec, ...] = (
    # Stand-in for gpt-5-nano, the model the plan wanted, which carries zero
    # quota on a new subscription. If a later quota request succeeds, deploy
    # nano and swap this entry back; if not, the README says the cheapest
    # OpenAI tier was unavailable rather than untested. The price is OpenAI's
    # published first-party rate; one aggregator lists Azure at half of it,
    # so the portal read may well move this entry, in a pleasant direction.
    ModelSpec(
        label="gpt-5-mini",
        backend="foundry",
        api="openai",
        model_id="gpt-5-mini",
        reasoning=False,
        input_price_per_mtok=0.25,
        output_price_per_mtok=2.00,
        price_checked="2026-07-30",
    ),
    # Cheapest output by a distance. The capitalisation is the deployment
    # name's, and it matters.
    ModelSpec(
        label="DeepSeek-V4-Flash",
        backend="foundry",
        api="openai",
        model_id="DeepSeek-V4-Flash",
        reasoning=False,
        input_price_per_mtok=0.14,
        output_price_per_mtok=0.28,
        price_checked="2026-07-29",
    ),
    # Replaces Gemini: Moonshot AI, a third publisher, and one of the few
    # non-OpenAI models carrying Foundry's agentsV2 flag. Not cheap-tier:
    # Moonshot's published rate is Haiku-class, which settles half of the
    # caveat PLAN.md holds against it. The reasoning half is still open.
    ModelSpec(
        label="Kimi-K2.6",
        backend="foundry",
        api="openai",
        model_id="Kimi-K2.6",
        reasoning=False,
        input_price_per_mtok=0.95,
        output_price_per_mtok=4.00,
        price_checked="2026-07-30",
    ),
)

# The local development model. It is no longer any candidate's twin: Claude
# left the bake-off on 2026-07-30, but the first-party Anthropic API still
# serves Haiku 4.5, and it stays here because it is the only route the
# `direct` backend has an adapter for. Development runs publish nothing, so
# the mismatch with the candidates costs nothing yet. Revisit once the
# bake-off has picked a workhorse, which will need a direct route for the
# OpenAI protocol before it can have a local twin, and note that Haiku's own
# retirement date is 19 November 2026. The prices and the default cache
# multipliers were confirmed against Anthropic's pricing page on 2026-07-30.
DEV_MODEL = ModelSpec(
    label="claude-haiku-4.5-direct",
    backend="direct",
    api="anthropic",
    model_id="claude-haiku-4-5",
    reasoning=False,
    input_price_per_mtok=1.00,
    output_price_per_mtok=5.00,
    price_checked="2026-07-30",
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
