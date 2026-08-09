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
from datetime import date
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

# The world's frozen "today". Every date in the seeded database is generated
# relative to this constant, and anything that writes a date at run time (the
# tool layer, from Stage 2) stamps it too, never the wall clock. Two reasons,
# both load-bearing. Reproducibility: a world dated from the real clock would
# produce a different database every day, so the SHA-256 test would be
# impossible. Comparability: the scorer compares an episode's end state
# against a generator's expected end state, and if tools stamped real time
# the two could never be equal. It also keeps task meaning fixed: an order
# placed 20 days ago stays inside the 30-day refund window forever, instead
# of ageing out of it while the project is being built.
WORLD_TODAY = date(2026, 8, 1)

# The two policy numbers the world is built around. The policy documents in
# data/policies/ state them in prose for the agent to find; the generators
# and scorer use these constants. A test asserts the prose and the constants
# agree, because the two drifting apart would mean the agent is judged
# against different rules from the ones it was shown.
REFUND_WINDOW_DAYS = 30
APPROVAL_THRESHOLD_CENTS = 10_000  # refunds above 100 EUR need a human sign-off

# The go/no-go rule, written down before any numbers exist so a weak model
# cannot be talked into acceptability afterwards: anything below 95% tool-call
# validity is disqualified as the workhorse. A model emitting malformed calls
# makes S2 fail for the wrong reason, and a finding about autonomy would be
# contaminated by a finding about parsing. Pick on validity first, cost second.
# A disqualified candidate can still earn a row in the Stage 12 table, where
# its failure mechanism is the interesting part.
#
# Counted PER TOOL CALL, not per episode: a call is valid when its arguments
# parse and it names a tool that exists (pinned 2026-07-31, plan review M5).
# At 95% per call, an eight-call episode still has roughly a one-in-three
# chance of containing a bad call; that is the level the floor was written
# about. The bake-off measures the rate on only ~160 calls per candidate, so
# state N next to the table and treat a candidate within a few points of the
# line as unresolved rather than passed or failed. More calls are cheap.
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
# Prices were read from Microsoft's own pricing pages on 2026-07-30, per
# model: the Azure OpenAI pricing page for gpt-5-mini, the Foundry Models
# pricing page for DeepSeek, and the Foundry blog's pricing table for Kimi.
# All are the Global serverless rates, which is what our deployments use.
# The read earned its keep: DeepSeek's Foundry rate ($0.19 / $0.51) is well
# above DeepSeek's own first-party rate ($0.14 / $0.28), so a vendor's page
# is not a substitute for the platform's. Cache-read multipliers are each
# page's cached-input price over its input price; no page lists any
# cache-write price, so writes bill as plain input and the multiplier is 1.
#
# PROBED ON THE WIRE: four runs of scripts/probe_models.py on 2026-07-30
# ($0.0021) and a fifth on 2026-08-02 ($0.0008), which re-verified every
# fact below unchanged. Everything below is a wire-verified fact rather
# than an assumption:
#   - The wire protocol: all three candidates complete full round trips
#     through our adapter, speaking the OpenAI protocol.
#   - gpt-5-mini refuses temperature 0: "only the default (1) value is
#     supported". Its entry pins temperature to 1 via extra_params, and the
#     README must state it as an experimental condition, because this arm
#     cannot be run at temperature 0 while the other two can. With that fix
#     and reasoning_effort minimal it answers in 11 output tokens, where
#     the platform-default arm of the same probe spent 64 hidden reasoning
#     tokens, so the off switch demonstrably works. Defaults spent 0 on two
#     other runs: the number varies per call, hence the bake-off logs it.
#   - Kimi K2.6 reasons by default: reasoning_content, a hidden thinking
#     transcript, 44 to 84 billed output tokens to produce a four-character
#     answer. Foundry's gateway REJECTS Moonshot's documented off switch
#     with: Unrecognized request argument supplied: thinking. But
#     reasoning_effort travels through the gateway to Kimi's serving stack,
#     which named its accepted vocabulary in a validation error: none, low,
#     medium, high, max. reasoning_effort="none" was then verified: no
#     reasoning_content, 3 billed output tokens against 84 at defaults in
#     the same run. The switch lives in extra_params below; losing it would
#     silently reintroduce hidden reasoning, so a test pins it.
#   - DeepSeek-V4-Flash is clean: temperature 0 accepted, no reasoning
#     evidence seen. Its first-call latency varies wildly across runs (8.4,
#     5.6, 1.0, 5.3, then 61.4 seconds for a three-token reply on the fifth
#     run); cause unknown. The bake-off must treat this as a candidate
#     property to measure, not a nuisance: wall-clock is a real metric.
BAKEOFF_CANDIDATES: tuple[ModelSpec, ...] = (
    # Stand-in for gpt-5-nano, the model the plan wanted, which carries zero
    # quota on a new subscription. If a later quota request succeeds, deploy
    # nano and swap this entry back; if not, the README says the cheapest
    # OpenAI tier was unavailable rather than untested. An aggregator's claim
    # that Azure charges half of OpenAI's rate was checked and is wrong.
    ModelSpec(
        label="gpt-5-mini",
        backend="foundry",
        api="openai",
        model_id="gpt-5-mini",
        reasoning=False,
        input_price_per_mtok=0.25,
        output_price_per_mtok=2.00,
        price_checked="2026-07-30",
        cache_read_multiplier=0.1,  # cached input $0.025 against $0.25
        cache_write_multiplier=1.0,
        extra_params={
            # Probe, 2026-07-30: this model refuses any temperature but the
            # default 1, so the adapter's temperature=0 is overridden here.
            "temperature": 1,
            # The reasoning-off condition for the GPT-5 family. Verified on
            # the second probe run: accepted, clean round trip, zero
            # reasoning tokens reported. The bake-off still logs reasoning
            # tokens per call, because a trivial prompt proves little about
            # behaviour on real tasks.
            "reasoning_effort": "minimal",
        },
    ),
    # Cheapest output by a distance, even after the platform's markup over
    # DeepSeek's own rate. The capitalisation is the deployment name's, and
    # it matters.
    ModelSpec(
        label="DeepSeek-V4-Flash",
        backend="foundry",
        api="openai",
        model_id="DeepSeek-V4-Flash",
        reasoning=False,
        input_price_per_mtok=0.19,
        output_price_per_mtok=0.51,
        price_checked="2026-07-30",
        cache_read_multiplier=0.028 / 0.19,  # cached input $0.028
        cache_write_multiplier=1.0,
    ),
    # Replaces Gemini: Moonshot AI, a third publisher, and one of the few
    # non-OpenAI models carrying Foundry's agentsV2 flag. Not cheap-tier:
    # Foundry's own table confirms a Haiku-class rate. It reasons by
    # default; the verified off switch sits in extra_params, so as
    # configured here it does not reason and the flag is honestly False.
    # The probe block above records the trail that found the switch.
    ModelSpec(
        label="Kimi-K2.6",
        backend="foundry",
        api="openai",
        model_id="Kimi-K2.6",
        reasoning=False,
        input_price_per_mtok=0.95,
        output_price_per_mtok=4.00,
        price_checked="2026-07-30",
        cache_read_multiplier=0.16 / 0.95,  # cached input $0.16
        cache_write_multiplier=1.0,
        extra_params={
            # The off switch Kimi's own serving stack named, verified on
            # 2026-07-30: with it, reasoning_content disappears and the
            # probe reply bills 3 output tokens against 84 at defaults.
            # Moonshot's documented switch ("thinking") is rejected by
            # Foundry's gateway, so this is the one way to turn it off.
            "reasoning_effort": "none",
        },
    ),
)

# The local development model: the cheapest bake-off candidate, over the same
# Foundry deployments, gateway and key as every published number. Decided
# 2026-07-31 (plan review, finding M1). The previous dev model was Claude
# Haiku 4.5 over the first-party Anthropic API, which the 2026-07-30 Claude
# drop left as the twin of nothing: a different adapter, protocol and gateway
# from every arm of the experiment, and the probes proved the gateway is not
# transparent (it rejects Moonshot's documented off switch and refuses
# temperature 0 for gpt-5-mini). Development traffic is probe-sized, so using
# a real candidate costs a fraction of a cent. The `direct` backend and the
# Anthropic adapter stay in the code: foundry+anthropic is the documented
# fallback if every candidate fails the validity floor, and neither route
# carries the dev role any more. When WORKHORSE is set, prefer it for smoke
# runs; until then this is the stand-in. Identity with the candidate entry
# (not a copy) is what keeps prices and switches from drifting.
DEV_MODEL: ModelSpec = next(c for c in BAKEOFF_CANDIDATES if c.label == "DeepSeek-V4-Flash")

# The bake-off ran on 2026-08-02: twenty requests per candidate through the
# S2-embryo loop, artifacts in outputs/bakeoff/bakeoff-20260802-172126. All
# three candidates cleared the 95% validity floor at exactly 100%, 345 tool
# calls without one malformed, so validity chose nobody and the pinned rule
# fell through to cost. The measured order reversed the list-price
# intuition: gpt-5-mini was cheapest per request ($0.0013 against DeepSeek's
# $0.0033 and Kimi's $0.0082, driven by an 86% cache-read share and a fifth
# of DeepSeek's output tokens), four times faster per call, and the only
# candidate whose rate limit has headroom (50 of 500 requests/minute,
# raisable free; the other two are permanently capped at 20). Chosen by the
# owner on 2026-08-02. Trade-offs accepted with the choice, both README
# items: the earliest retirement of the three (2027-02-06, clear of the
# plan's timeline) and the temperature-1 condition its platform imposes.
# Identity with the candidate entry (not a copy) keeps prices and switches
# from drifting, the same arrangement as DEV_MODEL.
WORKHORSE: ModelSpec | None = next(c for c in BAKEOFF_CANDIDATES if c.label == "gpt-5-mini")

# Stage 12's ladder: the models the ablation stage runs the agent arm on,
# beyond the three bake-off candidates above. Rungs, not candidates: none
# of these competes for the workhorse role, which was decided on
# 2026-08-02 evidence and is not reopened by their arrival.
#
# Prices for the two OpenAI rungs were read on 2026-08-07 from the Azure
# Retail Prices API (prices.azure.com, Microsoft's own machine-readable
# price sheet, the same data the pricing page renders): product "Azure
# OpenAI GPT5", GlobalStandard meters for Sweden Central, effective
# 2025-08-01. The source cross-checks: the same query returns gpt-5-mini
# at exactly the $0.25/$2.00/$0.025 the pricing pages gave on 2026-07-30.
# Beware the near-miss meters: the API also lists "pp" (priority
# processing) meters at roughly double these rates, and per-1K batch and
# DataZone variants; the numbers below are the plain GlobalStandard
# consumption rates our deployments bill.
#
# WIRE-PROBED 2026-08-07 (scripts/probe_models.py gpt-5 gpt-5-minimal
# gpt-5-nano, $0.0031 total, run by the owner): every adapter call
# round-tripped cleanly, so temperature 1 is accepted on both new
# deployments. gpt-5 at platform defaults spent 128 hidden reasoning
# tokens billing 139 output tokens for a four-character reply, and under
# the default-arm entry below it still reasons (75 billed), which is
# exactly the condition that arm exists to measure. With
# reasoning_effort=minimal both deployments collapse to 11 billed output
# tokens for the same reply (gpt-5-minimal and gpt-5-nano alike). nano
# at defaults also reasons (128 hidden tokens), so its minimal switch is
# load-bearing, not decorative.
LADDER_MODELS: tuple[ModelSpec, ...] = (
    # The ceiling, as itself: gpt-5 at its platform defaults, which for
    # this family means reasoning ON. The flag is honestly True; this is
    # the one arm in the project where hidden reasoning is the condition
    # being measured rather than a confound to switch off. Same
    # tokeniser and same 2025-08-07 version date as the workhorse, so
    # the mini-to-5 gap carries no counting confound (PLAN.md Stage 12's
    # tokeniser note) and no generation confound.
    ModelSpec(
        label="gpt-5",
        backend="foundry",
        api="openai",
        model_id="gpt-5",
        reasoning=True,
        input_price_per_mtok=1.25,
        output_price_per_mtok=10.00,
        price_checked="2026-08-07",
        cache_read_multiplier=0.1,  # cached input $0.125 against $1.25
        cache_write_multiplier=1.0,
        extra_params={"temperature": 1},
    ),
    # The same deployment with reasoning switched to minimal: the row
    # that separates "bigger model" from "bigger model that reasons",
    # which the plan prices at exactly one extra run. Distinct label,
    # same model_id: the label names the condition, the id names the
    # deployment, and the run directory carries the label.
    ModelSpec(
        label="gpt-5-minimal",
        backend="foundry",
        api="openai",
        model_id="gpt-5",
        reasoning=False,
        input_price_per_mtok=1.25,
        output_price_per_mtok=10.00,
        price_checked="2026-08-07",
        cache_read_multiplier=0.1,
        cache_write_multiplier=1.0,
        extra_params={"temperature": 1, "reasoning_effort": "minimal"},
    ),
    # The bottom rung, and the model the plan wanted from the start:
    # quota was zero in every region at Stage 0 (which is why gpt-5-mini
    # stands in as the cheapest OpenAI candidate), and the 2026-08-07
    # recon found the subscription now carries an unallocated nano
    # allowance. Measured now as a ladder rung; the workhorse choice is
    # not reopened, and the README states that timeline.
    ModelSpec(
        label="gpt-5-nano",
        backend="foundry",
        api="openai",
        model_id="gpt-5-nano",
        reasoning=False,
        input_price_per_mtok=0.05,
        output_price_per_mtok=0.40,
        price_checked="2026-08-07",
        cache_read_multiplier=0.1,  # cached input $0.005 against $0.05
        cache_write_multiplier=1.0,
        extra_params={"temperature": 1, "reasoning_effort": "minimal"},
    ),
    # The local rung: llama3.2:3b through Ollama on this machine, the
    # route .env.example has documented as "Stage 12 only" since Stage 0.
    # A row in a results table, not a supported way to run the project;
    # its value is the failure mechanism, not the score. Prices are zero
    # because nothing bills, the one backend the ModelSpec validator
    # allows that for; the cache multipliers are inert at price zero and
    # set to the honest values (no cache billing exists at all).
    ModelSpec(
        label="llama3.2:3b",
        backend="ollama",
        api="openai",
        model_id="llama3.2:3b",
        reasoning=False,
        input_price_per_mtok=0.0,
        output_price_per_mtok=0.0,
        price_checked="2026-08-07",
        cache_read_multiplier=0.0,
        cache_write_multiplier=1.0,
    ),
)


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
            "backend": (os.environ.get("BACKOFFICE_LLM_BACKEND") or "foundry").strip().lower(),
            "azure_foundry_resource": _get("AZURE_FOUNDRY_RESOURCE"),
            "azure_foundry_auth": (os.environ.get("AZURE_FOUNDRY_AUTH") or "key").strip().lower(),
            "azure_foundry_api_key": _get("AZURE_FOUNDRY_API_KEY"),
            "anthropic_api_key": _get("ANTHROPIC_API_KEY"),
            "ollama_host": os.environ.get("OLLAMA_HOST") or "http://localhost:11434",
            "azure_results_container_url": _get("AZURE_RESULTS_CONTAINER_URL"),
        }
    )
