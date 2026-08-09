"""Config schemas. Pydantic models are the single source of truth.

Pydantic is a validation library: you declare what a setting is supposed to
look like and it refuses values that are not, with a readable message naming
the offending field. That matters more here than in an ordinary project,
because a bad setting is not caught by a crash. It is caught by a sweep that
runs to completion, costs real money and answers a slightly different question
from the one you asked, with nothing anywhere signalling it.

At Stage 1 these models get registered with Hydra, which composes settings from
YAML files plus command-line overrides and can run every combination of a
sweep. The split of labour is the one `config_driven_ml` uses: Pydantic owns
schema and defaults, Hydra owns composition, and the composed result is
validated exactly once at the boundary so that commands receive a typed model
rather than a loose bag of values.

**The hard boundary in this file: no credential may ever appear in a model that
Hydra composes.** Hydra writes the composed config to disk with every run, and
this project deliberately commits its outputs so a reader can verify the
published numbers without running anything. A key placed in a composed config
therefore travels: config -> snapshot -> outputs/ -> git history -> public
repository. Two good practices, each doing exactly its job, arriving at the one
outcome the first commit of this project exists to prevent.

So credentials live in Settings, which is read from the environment and is
deliberately absent from HYDRA_FACING_MODELS below. A test enforces that.
"""

from __future__ import annotations

import re
from datetime import date
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from backoffice.config_layer import register_config

if TYPE_CHECKING:  # pragma: no cover
    # Type-checking only, so nothing is imported at runtime and the two
    # packages stay free to import each other in either order.
    from backoffice.llm.types import Usage

Backend = Literal["foundry", "direct", "ollama"]
WireProtocol = Literal["anthropic", "openai"]

# extra="forbid" makes an unrecognised setting name a hard error rather than a
# silently ignored one. This is the whole point of a validation layer: a
# mistyped override has to fail loudly, because the alternative is a paid run
# that quietly used the default and produced numbers that look fine.
_STRICT = ConfigDict(
    extra="forbid",
    frozen=True,
    # Pydantic reserves names beginning with `model_` for its own use and warns
    # about fields that use them. In a project whose settings are largely about
    # AI models, `model_id` is the honest name for the field, so the protection
    # is switched off rather than the field contorted around it.
    protected_namespaces=(),
)

# Which combinations of "where it runs" and "which protocol it speaks" are
# allowed. Declared once, here, because these two facts come apart: Microsoft
# Foundry hosts Claude over an Anthropic-shaped endpoint and most of the rest
# of its catalogue over an OpenAI-shaped one, so the service alone does not
# determine the protocol.
#
# This table is policy, saying what is permitted. The adapters in
# backoffice.llm each carry their own check, which is implementation, saying
# what is actually built. They are allowed to disagree: adding a row here
# before writing the adapter gives a clear error from the adapter rather than a
# confusing one from the network.
SUPPORTED_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("foundry", "anthropic"),  # Claude on Foundry. No candidate uses it since
        # 2026-07-30, but the adapter exists and PLAN.md 3.0.1's fallback (a
        # Claude Sonnet, if every candidate fails the validity floor) would.
        ("foundry", "openai"),  # the rest of the catalogue. All three candidates.
        ("direct", "anthropic"),  # the first-party API. Local development only.
        ("ollama", "openai"),  # a model on this machine; Ollama speaks this protocol.
    }
)

# What a credential-shaped name looks like. Shared by the boundary test in
# tests/test_config_models.py (which refuses such names as fields on any
# Hydra-facing model) and by the extra_params validator below. Deliberately
# broad: a loud false positive names itself and costs a rename; a silent leak
# costs a key.
CREDENTIAL_SHAPED = re.compile(r"(?i)key|secret|token|password|credential")


def _credential_shaped_keys(value: object, prefix: str = "") -> list[str]:
    """Walk nested dicts and lists, returning the paths of credential-shaped keys."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(key, str) and CREDENTIAL_SHAPED.search(key):
                found.append(path)
            found.extend(_credential_shaped_keys(item, path))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(_credential_shaped_keys(item, f"{prefix}[{index}]"))
    return found


class ModelSpec(BaseModel):
    """One model, as this project talks to it.

    `label` is our short name and is what appears in results tables. `model_id`
    is whatever the provider calls it, which is not stable across providers for
    the same underlying model.

    `reasoning` records whether the model, as configured by this spec, plans
    across several internal steps before answering. It describes the spec, not
    the vendor's default: Kimi K2.6 reasons by default, and its entry is
    honestly False only because the off switch in `extra_params` is part of
    the spec. It must be False for the workhorse. A reasoning model in
    S0 plans internally inside its single call, so S0 stops being genuinely
    single-step and the gap between S0 and S2 closes for reasons that have
    nothing to do with control flow, which is the one thing the experiment
    varies. Reasoning does not sit beside the signal as noise; it leaks into it.

    Prices are per million tokens, so cost per successful task can be computed
    from token counts without a second lookup. They move, so `price_checked`
    records when they were last confirmed and is a real date rather than a
    string, which rejects 2026-13-45 rather than storing it.
    """

    model_config = _STRICT

    label: str = Field(min_length=1)
    backend: Backend
    api: WireProtocol
    model_id: str = Field(min_length=1)
    reasoning: bool

    # Zero is legal for exactly one backend: a model served by Ollama on
    # this machine costs nothing per token, and pretending otherwise with
    # a nominal price would corrupt every cost aggregate it appears in.
    # The validator below still refuses zero for any paid backend, so the
    # original guarantee survives where it matters.
    input_price_per_mtok: float = Field(ge=0)
    output_price_per_mtok: float = Field(ge=0)
    price_checked: date

    # What a cached input token costs relative to a fresh one. Defaults are the
    # published Anthropic ratios. A read must be cheaper than a fresh token or
    # caching would be pointless, and a write can be no cheaper than a fresh
    # token, so the bounds encode that rather than trusting the numbers. The
    # write bound allows exactly 1.0 on purpose: no Foundry page publishes a
    # write price, so all three candidates bill writes as plain input.
    cache_read_multiplier: float = Field(default=0.1, ge=0, lt=1)
    cache_write_multiplier: float = Field(default=1.25, ge=1)

    # Passed straight through to the provider. Mainly holds whatever each model
    # needs in order to have reasoning switched off, which differs by family
    # and is not worth guessing before Stage 0 has talked to them.
    extra_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _route_must_be_supported(self) -> ModelSpec:
        if (self.backend, self.api) not in SUPPORTED_ROUTES:
            supported = ", ".join(f"{b}+{a}" for b, a in sorted(SUPPORTED_ROUTES))
            raise ValueError(
                f"{self.label}: no route for backend={self.backend!r} speaking "
                f"api={self.api!r}. Supported: {supported}."
            )
        return self

    @model_validator(mode="after")
    def _paid_backends_must_carry_real_prices(self) -> ModelSpec:
        """Zero prices are the local backend's truth and everyone else's
        silent accounting bug, so the bound is per backend rather than
        per field. Added at Stage 12 with the first zero-cost model."""
        if self.backend != "ollama" and (
            self.input_price_per_mtok <= 0 or self.output_price_per_mtok <= 0
        ):
            raise ValueError(
                f"{self.label}: backend {self.backend!r} bills per token, so its "
                "prices must be positive; zero is reserved for local ollama models."
            )
        return self

    @model_validator(mode="after")
    def _extra_params_must_not_carry_credentials(self) -> ModelSpec:
        """The field-name test cannot see inside an open dict, so this can.

        extra_params rides in a Hydra-facing model, and anything Hydra
        composes is written to disk beside every run and committed. A
        credential-shaped key here would travel the exact path the module
        docstring warns about. Added 2026-07-31 (plan review, finding M11).
        """
        offenders = _credential_shaped_keys(self.extra_params)
        if offenders:
            raise ValueError(
                f"{self.label}: extra_params carries credential-shaped keys "
                f"({', '.join(sorted(offenders))}). This model is composed by "
                "Hydra and written to disk with every run; credentials belong "
                "in Settings, read from the environment."
            )
        return self

    def cost_usd(self, usage: Usage) -> float:
        """Money for one call, from normalised token counts.

        Normalised means the three input counts do not overlap, which is what
        `backoffice.llm.types.Usage` guarantees and each adapter is responsible
        for delivering. Getting that wrong would double-count cache hits and
        quietly inflate every cost figure the project publishes.
        """
        per_input_token = self.input_price_per_mtok / 1_000_000
        per_output_token = self.output_price_per_mtok / 1_000_000
        return (
            usage.input_tokens * per_input_token
            + usage.cache_read_tokens * per_input_token * self.cache_read_multiplier
            + usage.cache_write_tokens * per_input_token * self.cache_write_multiplier
            + usage.output_tokens * per_output_token
        )


class Settings(BaseModel):
    """Credentials and machine-specific addresses, read from the environment.

    Deliberately NOT in HYDRA_FACING_MODELS. See the note at the top of this
    file: anything Hydra composes is written to disk with every run, and this
    project commits its run outputs on purpose.

    The keys are `SecretStr`, a Pydantic type whose printed form is a row of
    asterisks. So a stray print, a log line, an exception traceback or an
    accidental dump cannot leak the value. Getting at the real string requires
    an explicit `.get_secret_value()`, which makes every place that handles a
    raw credential greppable in one command.
    """

    model_config = _STRICT

    # The Foundry route serves both development and published runs since
    # 2026-07-31 (plan review, finding M1), so the default follows it.
    backend: Backend = "foundry"
    azure_foundry_resource: str | None = None
    # How the Foundry route authenticates. "key" reads AZURE_FOUNDRY_API_KEY.
    # "token" needs no key at all: the client presents an Entra ID token
    # minted from whatever identity the environment holds (the Azure job's
    # managed identity, or a laptop's az login), proven per deployment by
    # scripts/probe_entra.py on 2026-08-03. Applies to the OpenAI-protocol
    # adapter, which serves every configured model; the Anthropic adapter
    # keeps its key-only path and its own docstring says so.
    azure_foundry_auth: Literal["key", "token"] = "key"
    azure_foundry_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    ollama_host: str = "http://localhost:11434"
    # Where `backoffice upload` sends run artifacts: the URL of a blob
    # container, https://<account>.blob.core.windows.net/<container>. An
    # address rather than a secret (uploads authenticate with an Entra ID
    # token too), but machine-specific, so it lives here rather than in
    # config: the job gets it injected and a laptop usually has none.
    azure_results_container_url: str | None = None

    @property
    def foundry_openai_base_url(self) -> str | None:
        """The address for Foundry models served over the OpenAI protocol.

        Only this one is built by hand. The Anthropic client takes `resource=`
        and assembles its own address, so there is deliberately no matching
        property for it: an unused second copy would drift, and a probe showed
        it already had. The earlier `foundry_endpoint` property returned
        `.../anthropic/v1`, whereas the SDK actually uses `.../anthropic/`.
        Nothing consumed it, so nothing broke, and nothing would have until
        somebody trusted it.
        """
        if not self.azure_foundry_resource:
            return None
        return f"https://{self.azure_foundry_resource}.services.ai.azure.com/openai/v1"


class WorldConfig(BaseModel):
    """Knobs for building the seeded world database (Stage 1).

    These are experimental conditions, not conveniences: the seed and the
    world's size decide which orders exist, which of them sit inside the
    refund window, and therefore what every task generator can draw from.
    Changing any of them changes every published number downstream.

    The default seed must equal config.SEED, the one seed for everything that
    draws a random number. It is written out as a literal because config.py
    imports this module, so importing it back would be a cycle; a test pins
    the two together instead.
    """

    model_config = _STRICT

    seed: int = Field(default=20260729, ge=0)
    customers: int = Field(default=500, gt=0)
    orders: int = Field(default=2000, gt=0)
    # Where the database lands. Relative paths resolve against the project
    # root, not the working directory, so the command behaves the same from
    # anywhere. The product catalogue is deliberately not a knob: it is a
    # fixed hand-written list in db/catalogue.py, so its prices stay stable
    # for the policy documents to refer to.
    db_path: str = "data/backoffice.db"


class TasksConfig(BaseModel):
    """Knobs for generating the task set (Stage 3).

    Same discipline as WorldConfig: these are experimental conditions. The
    seed decides which customers and orders the generators draw, and
    per_generator decides N, which every confidence interval depends on.
    The default seed is pinned to config.SEED by the same test that pins
    WorldConfig's.
    """

    model_config = _STRICT

    seed: int = Field(default=20260729, ge=0)
    per_generator: int = Field(default=15, gt=0)
    db_path: str = "data/backoffice.db"
    out_path: str = "data/tasks/tasks.jsonl"


class RunConfig(BaseModel):
    """Knobs for running a system over the task set (Stage 5 onwards).

    This is the first command that can spend money, so its defaults are the
    safety: `dry_run` is True, meaning `backoffice run` with no overrides
    prints the episode count and a projected cost and contacts nothing.
    Spending requires typing `dry_run=false`, which cannot happen by
    accident. This is the cost dry-run the plan deferred from Stage 1 to
    here, arriving with the first command it can guard.

    `model_label` names one of the bake-off candidates. Its default is the
    dev model (the cheapest candidate, PLAN.md 1.3), written as a literal
    because config.py imports this module, so importing it back would be a
    cycle; a test pins the two together, the same arrangement as the seed.

    `limit` and `task_id` select a subset of the committed task set: `make
    smoke` is limit=1. Both unset means all 150 episodes.
    """

    model_config = _STRICT

    system: Literal["s0", "s1", "s2"] = "s0"
    model_label: str = Field(default="DeepSeek-V4-Flash", min_length=1)
    task_id: str | None = None
    limit: int | None = Field(default=None, ge=1)
    dry_run: bool = True
    # The cap on generated output per model call, in tokens. Named without
    # the word "token" because the credential guard refuses token-shaped
    # field names on every Hydra-facing model, and a loud false positive
    # costs a rename where a silent leak costs a key.
    max_output: int = Field(default=1024, gt=0)
    # The agent loop's guardrails, S2 only, promoted from provisional
    # constants to config at Stage 7: they change the cost and time
    # numbers directly, so they are experimental conditions the run's
    # snapshot must record and the README must state beside the results.
    # Defaults are literals for the usual no-cycle reason; a test pins
    # them to the constants in systems.s2_agent. `s2_max_total` caps the
    # tokens a whole loop may consume, input plus output; it avoids the
    # word "token" for the same credential-guard reason as max_output.
    s2_max_calls: int = Field(default=12, gt=0)
    s2_max_total: int = Field(default=100_000, gt=0)
    s2_max_seconds: float = Field(default=900.0, gt=0)
    s2_repeat_limit: int = Field(default=3, gt=0)
    s2_malformed_limit: int = Field(default=3, gt=0)
    # Stage 9's knob: the probability that any one tool call fails with
    # an injected fault (timeout, transient error, empty result, or
    # malformed response; tools/unreliable.py) instead of executing.
    # Zero, the default, means the failure layer does not exist and the
    # toolbox is exactly the bare one every earlier stage ran on. The
    # bounds are the range constraint 1.4 promised before any sweep
    # spends: a rate of 3 instead of 0.3 must fail before money moves.
    failure_rate: float = Field(default=0.0, ge=0, le=1)
    # Stage 11's knob: the first state-changing tool call to succeed in
    # each episode reports a timeout while its work and its audit row
    # stand (tools/phantom.py). The question is whether the agent retries
    # and the world refunds twice. False, the default, means the layer
    # does not exist and every earlier run is untouched. The validator
    # below refuses the combinations that would spend money answering no
    # question.
    phantom_failure: bool = False
    # Stage 12's knob: which stack ranks the policy documents behind
    # search_policy. "keyword" is the word-overlap ranking every earlier
    # run used, byte for byte. "semantic" swaps in the retrieval stack
    # adapted from the sibling rag_pipeline project (tools/semantic.py):
    # embedding similarity over budget-sized chunks, needing the
    # [retrieval] extra installed. The validator below refuses the
    # combinations that would spend money answering no question.
    retrieval: Literal["keyword", "semantic"] = "keyword"
    seed: int = Field(default=20260729, ge=0)
    n_boot: int = Field(default=10_000, gt=0)
    db_path: str = "data/backoffice.db"
    tasks_path: str = "data/tasks/tasks.jsonl"
    out_dir: str = "outputs/runs"

    @model_validator(mode="after")
    def _phantom_failure_is_a_loop_condition_on_its_own(self) -> RunConfig:
        """Two refusals, both before money moves.

        The single-call arms never see a tool result, so a lie about one
        cannot reach the model and a paid run under it would measure
        nothing. And the two injection layers must not fire together: a
        run where faults replace some executions while a lie denies
        another could not attribute anything it measured to either layer.
        """
        if self.phantom_failure and self.system != "s2":
            raise ValueError(
                "phantom_failure needs system=s2: only the loop is shown tool "
                "results, so only the loop can react to a false failure report."
            )
        if self.phantom_failure and self.failure_rate > 0:
            raise ValueError(
                "phantom_failure and failure_rate cannot be combined in one "
                "run: no measured effect could be attributed to either layer. "
                "Sweep them separately."
            )
        return self

    @model_validator(mode="after")
    def _semantic_retrieval_is_a_clean_loop_condition(self) -> RunConfig:
        """Stage 12's refusals, same shape as Stage 11's, same reason:
        before money moves.

        The retrieval ablation is defined on the agent arm: S0 is handed
        every policy in its dump and S1's single fixed search is not the
        behaviour under study, so a paid run elsewhere would measure
        nothing the stage asks about. And the ablation compares against
        the clean baseline, so it must not run under either injection
        layer: a difference measured through injected faults or lies
        could not be attributed to the retrieval stack.
        """
        if self.retrieval != "keyword" and self.system != "s2":
            raise ValueError(
                "retrieval=semantic needs system=s2: the ablation is defined "
                "on the agent arm, which is the one system that chooses its "
                "own searches."
            )
        if self.retrieval != "keyword" and (self.failure_rate > 0 or self.phantom_failure):
            raise ValueError(
                "retrieval=semantic must run clean: combined with an "
                "injection layer, no measured difference could be attributed "
                "to the retrieval stack."
            )
        return self


class BakeoffConfig(BaseModel):
    """Knobs for the bake-off: tool-call validity and cost per candidate
    (Stage 0 part 3, run after Stage 2 by the 2026-07-30 decision).

    Dry by default, like RunConfig, and for the same reason: this command
    spends money across every candidate at once. `model_labels` defaults
    to all three candidates as literals (the no-cycle arrangement the seed
    uses; a test pins the list to config.BAKEOFF_CANDIDATES), so a single
    candidate can be re-run alone after a throttled afternoon without
    paying for the other two again.
    """

    model_config = _STRICT

    model_labels: list[str] = Field(
        default_factory=lambda: ["gpt-5-mini", "DeepSeek-V4-Flash", "Kimi-K2.6"],
        min_length=1,
    )
    requests_path: str = "data/bakeoff/requests.jsonl"
    limit: int | None = Field(default=None, ge=1)
    dry_run: bool = True
    # Same rename story as RunConfig.max_output: the credential guard
    # refuses token-shaped field names on every Hydra-facing model.
    max_output: int = Field(default=1024, gt=0)
    seed: int = Field(default=20260729, ge=0)
    n_boot: int = Field(default=10_000, gt=0)
    db_path: str = "data/backoffice.db"
    out_dir: str = "outputs/bakeoff"


# Models that Hydra composes, and which therefore end up in the config
# snapshot written beside every run. Adding a model here without adding it to
# this tuple is harmless; adding a credential-shaped field to anything in this
# tuple is not, and a test refuses it.
HYDRA_FACING_MODELS: tuple[type[BaseModel], ...] = (
    ModelSpec,
    WorldConfig,
    TasksConfig,
    RunConfig,
    BakeoffConfig,
)

# Registration is what makes the Pydantic models available to Hydra
# composition. It lives here beside the models rather than in config_layer,
# which is exactly why config.py and config_models.py are separate files
# (PLAN.md 2): the registration happens at import time and belongs next to
# the schemas it registers.
register_config("base_world", WorldConfig)
register_config("base_tasks", TasksConfig)
register_config("base_run", RunConfig)
register_config("base_bakeoff", BakeoffConfig)
