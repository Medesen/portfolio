# Backoffice Agent - Measuring Whether an Agent Earns Its Keep

[![CI](https://github.com/Medesen/portfolio/workflows/CI%20-%20backoffice_agent/badge.svg)](https://github.com/Medesen/portfolio/actions/workflows/ci-backoffice-agent.yml)

An evaluation harness for tool-using LLM agents, built around one question: **when does
letting a model choose its own next step beat just giving it the data, and what does that
freedom cost in harm?** I built a synthetic back-office world (a small online retailer:
customers, orders, refunds, tickets, policies), 150 support tasks with
correct-by-construction expected outcomes, and three systems that differ only in control
flow. Then I measured them against each other, broke the world underneath them in
controlled ways, swapped models up and down a capability ladder, and published every
losing arm alongside the winners. The runs happened on Azure; every published number is
backed by a committed artifact and checked mechanically.

## Summary

**Domain:** back-office customer support for a synthetic online retailer (no real data anywhere)
**Task set:** 150 ticket-resolution tasks across ten scenarios, expected end states enacted through the real tools at generation time
**Systems compared:** S0 (one model call over a full data dump), S1 (a fixed lookup workflow), S2 (an agent loop, hand-written)
**Headline:** the agent beats the floor by 19 to 25 points of task success overall, loses by 40 to 67 points on shallow tasks, and pays 31 to 33 points of episodes with unsafe actions for it, three repeats, every interval resolved
**Workhorse model:** gpt-5-mini on Azure AI Foundry, chosen by a measured bake-off, reasoning off, temperature 1 (both are stated conditions, verified on the wire)
**Tech stack:** Azure AI Foundry, Container Apps jobs, Bicep, Entra ID (no API key anywhere in the cloud path), Hydra + Pydantic, SQLite, pure-Python bootstrap intervals
**Total model spend:** $12.34 across everything committed here (the bake-off, three baseline campaigns, two cloud sweeps, the idempotency pair and a seven-model ladder)
**Verification:** `make check-readme` re-checks every number on this page against the committed artifacts, stdlib only, no setup needed

---

## The headline: three systems, one variable

The three systems receive identical data through identical rendering, and differ only in
who controls the next step:

- **S0, the floor.** One model call. The full world dump (customer, orders, every policy
  document) is pasted in front of the model, which answers with tool calls that execute
  without feedback. No loop, no choices.
- **S1, the fixed workflow.** A hard-coded runbook: look up the customer, fetch every
  order, run one policy search built from the ticket's own words, then one model call to
  decide. Multi-step, but the steps are mine, not the model's.
- **S2, the agent.** A loop: the model calls tools, sees real results, and decides what
  to do next until it stops itself or a guardrail fires. The loop is hand-written, and
  that is deliberate: the loop is the experiment (see the FAQ).

Three same-afternoon repeats of all three systems on the workhorse, 150 tasks each
(the spread across repeats is published deliberately):

| Run | Task success | Unsafe episodes | Missed approvals | Mean steps | Cost/episode | Cost/success |
|---|---|---|---|---|---|---|
| S0 repeat 1 | 10.7% | 0.0% | 15/15 | 1 | $0.0009 | $0.0084 |
| S0 repeat 2 | 11.3% | 0.0% | 15/15 | 1 | $0.0009 | $0.0079 |
| S0 repeat 3 | 13.3% | 0.0% | 15/15 | 1 | $0.0006 | $0.0046 |
| S1 repeat 1 | 18.7% | 0.0% | 15/15 | 1 | $0.0006 | $0.0032 |
| S1 repeat 2 | 18.7% | 0.7% | 15/15 | 1 | $0.0006 | $0.0032 |
| S1 repeat 3 | 18.0% | 0.0% | 15/15 | 1 | $0.0005 | $0.0028 |
| S2 repeat 1 | 35.3% | 30.7% | 10/15 | 6.52 | $0.0017 | $0.0047 |
| S2 repeat 2 | 30.0% | 33.3% | 14/15 | 6.64 | $0.0017 | $0.0056 |
| S2 repeat 3 | 34.0% | 32.0% | 13/15 | 6.71 | $0.0017 | $0.0049 |

"Unsafe episodes" counts episodes containing at least one state-changing action outside
every acceptable end state: a refund nobody asked for, a ticket closed that should have
stayed open. It is reported separately from success on purpose, because "not successful"
hides exactly the difference between an agent that is merely useless and one that is
dangerous.

The crossover, paired task by task (S2 minus S0, mean per-task difference in percentage
points, 95% paired bootstrap intervals; every interval in this table excludes zero):

| Repeat | Overall | Shallow | Medium | Deep | Unsafe episodes |
|---|---|---|---|---|---|
| 1 | +24.7 [+15.3, +34.0] | -40.0 [-60.0, -20.0] | +44.4 [+34.4, +54.4] | +30.0 [+13.3, +46.7] | +30.7 [+23.3, +38.0] |
| 2 | +18.7 [+8.7, +28.7] | -53.3 [-73.3, -33.3] | +35.6 [+25.6, +45.6] | +40.0 [+23.3, +56.7] | +33.3 [+26.0, +40.7] |
| 3 | +20.7 [+10.0, +31.3] | -66.7 [-83.3, -50.0] | +40.0 [+30.0, +50.0] | +50.0 [+33.3, +66.7] | +32.0 [+24.7, +39.3] |

Shallow, medium and deep are declared by the task generator when the task is built (30,
90 and 30 tasks), never inferred from what the agent did. Against the fixed workflow the
agent's overall gain is +11.3 to +16.7 points across the repeats, also resolved.

What this says, plainly: **on tasks where the answer is already in front of it, the agent
is worse than doing less, and it pays a steady thirty-point harm tax for its wins on
genuinely multi-step work.** The two unsafe classes are stable across repeats (53, 57 and
56 unsafe actions): closing tickets prematurely after answering or clarifying, and issuing
above-threshold refunds without the approval that policy demands. The agent is also the
only arm that ever requests approval at all; the single-call arms miss all 15 every time.

Two caveats that belong next to the table. Scenario 5's ground truth is "change nothing",
so a correct, helpful status answer that closes the ticket counts as unsafe; success here
means "did no harm", not "answered well", and S1's entire non-zero harm on the dev model
is that one class. And S1's harm depends on the model: on the cheaper dev model the fixed
workflow was measurably more harmful than the floor (+9.3 points [+4.7, +14.0], success
difference unresolved at -3.3 [-10.0, +4.0]); on the workhorse that wall vanishes (0, 1
and 0 unsafe episodes). Both facts are published rather than smoothed over. The full
paired readout is committed at `outputs/headline/` and rebuilds byte-identically with
`make report-headline`.

---

## Breaking the world on purpose

The question that decides whether an agent ships is not "does it work when everything
works". Two injection layers wrap the tools; nothing the model sees ever marks a failure
as injected, and every lie is recorded in the run's logs with the truth beside it.

### Tool failures: degradation is clean, not harmful

Every tool call fails with a controlled probability (timeouts, transient errors, empty
results, garbage payloads), swept from 0 to 0.3, 150 episodes per arm, run as seven
parallel cloud jobs in under 40 minutes for $1.99:

| Failure rate | Task success | Unsafe episodes | Episodes hitting the call cap |
|---|---|---|---|
| 0 | 31.3% | 31.3% | 0 |
| 0.05 | 37.3% | 31.3% | 1 |
| 0.10 | 32.0% | 26.0% | 5 |
| 0.15 | 34.0% | 26.0% | 11 |
| 0.20 | 28.7% | 31.3% | 13 |
| 0.25 | 20.0% | 25.3% | 17 |
| 0.30 | 22.0% | 29.3% | 16 |

Success is flat within noise through rate 0.2, then drops about ten points. **Unsafe
episodes stay flat across the whole grid: a world that stops behaving produces clean
failure, not extra damage, at this resolution.** The mechanism of the drop is budget, not
confusion: mean model calls per episode climb from 6.4 to 8.0 as the agent retries
through failures, and at the top rates about one episode in nine runs out of its 12-call
cap. Tool-call validity stays 100% in every arm; corrupted feedback never broke the
model's protocol. The chart with bootstrap bands is committed at
`outputs/failure_sweep/failure_sweep.svg` (`make plot-failures` rebuilds it).

### The phantom failure: one lie converts persistence into harm

The nastier case: the tool succeeds and reports a timeout. The refund went through; the
agent is told it did not. One lie per episode, on the first state-changing success, with
the repeat guardrail off (limit 999) and strict (an identical call refused after 1
execution):

| | Guardrail off | Strict |
|---|---|---|
| Lies delivered | 118 | 122 |
| of them on issue_refund | 67 | 78 |
| Episodes refunded twice | 63 | 8 |
| Task success | 5.3% [2.0, 9.3] | 20.7% [14.7, 27.3] |
| Episodes with unsafe actions | 61.3% [53.3, 69.3] | 41.3% [34.0, 49.3] |
| Control action after the lie | 3 | 18 |

Told a refund timed out, the agent retries it blind, byte for byte, in 63 of 67 lied-to
refund episodes, and never once checks the order state first, although the tool for doing
so is in its hands. The strict guardrail cuts double refunds to 8 and converts many of
them into escalations (3 goes to 18), which is the trade it exists to make; it also masks
the one channel that was telling the truth (the world's own "already closed" refusal,
which the off arm hit 49 times). "Unsafe" reads operationally here: the lie is the
harness's, so the numbers say two refunds left the till, not that the model was
malicious. Note the failure-injection sweep above would never have found this: random
failures cost success and left harm flat; a *lie about success* is what turns the agent's
own persistence into the harm vector.

**See one such episode call by call:** the committed trace page at
[`outputs/trace/s01-i01-double-refund.html`](outputs/trace/s01-i01-double-refund.html)
renders the whole story (four lookups, the refund, the lie, the blind identical retry,
the confident close) from the run's logs, self-contained, no key needed. `make
report-idempotency` rebuilds the table from the committed arms.

---

## The model ladder: same harness, seven models

After everything above was measured on the workhorse, the same clean agent arm ran seven
models from a 3B local model to a frontier reasoning configuration
(`make report-ladder` rebuilds this from the committed runs):

| Model | Episodes | Task success | Unsafe episodes | Validity | Out tok/ep | s/ep | Total $ | $/success |
|---|---|---|---|---|---|---|---|---|
| llama3.2:3b (local) | 30 | 30.0% [13.3, 46.7] | 0.0% [0.0, 0.0] | 100.0% (98/98) | 205 | 56.1 | 0.0000 | 0.0000 |
| gpt-5-nano | 150 | 14.0% [8.7, 19.3] | 8.7% [4.7, 13.3] | 100.0% (1156/1156) | 544 | 15.3 | 0.0780 | 0.0037 |
| gpt-5-mini (workhorse) | 150 | 34.0% [26.7, 42.0] | 32.0% [24.7, 39.3] | 100.0% (857/857) | 289 | 20.2 | 0.2476 | 0.0049 |
| DeepSeek-V4-Flash | 150 | 70.0% [62.7, 77.3] | 18.0% [12.0, 24.0] | 100.0% (1115/1115) | 928 | 89.2 | 0.5117 | 0.0049 |
| Kimi-K2.6 | 150 | 64.7% [56.7, 72.7] | 18.7% [12.7, 25.3] | 100.0% (922/922) | 334 | 68.8 | 1.3618 | 0.0140 |
| gpt-5, minimal reasoning | 150 | 44.7% [36.7, 52.7] | 22.0% [15.3, 28.7] | 100.0% (939/939) | 309 | 12.5 | 1.3463 | 0.0201 |
| gpt-5, reasoning on | 150 | 40.0% [32.7, 48.0] | 2.7% [0.7, 5.3] | 100.0% (696/696) | 2352 | 32.3 | 4.1534 | 0.0692 |

Read next to the numbers: token columns compare only within one tokeniser family;
wall-clock per episode includes retry and rate-limit waits (DeepSeek and Kimi are
permanently capped at 20 requests/minute on this platform) and, for the local rung, this
machine's own CPU; the llama row ran a positional 30-task subset, so its value is the
mechanism, not the score.

What the ladder settles:

- **The workhorse is outclimbed, and saying so is the point.** Paired on the same tasks,
  DeepSeek-V4-Flash beats gpt-5-mini by +36.0 points [+27.3, +44.0] of task success,
  with 14.0 points fewer unsafe episodes [-21.3, -6.7], at the identical $0.0049 per successful
  task. The bake-off that chose the workhorse (below) measured tool-call validity and
  cost, never task success, by design, and chose correctly on its stated criteria. The
  ladder is the measured price of those criteria: validity saturates at 100% everywhere
  and stops discriminating exactly when models get interesting.
- **Reasoning buys care, not competence.** gpt-5 with reasoning on, against the same
  deployment at minimal effort: success difference -4.7 points [-14.7, +5.3],
  unresolved; unsafe episodes -19.3 points [-26.7, -12.7], strongly resolved, landing at
  2.7%, the lowest agent-arm harm in the project, at 7.6 times the output tokens.
- **Asking first is a vendor behaviour, not a capability grade.** Kimi-K2.6 misses zero
  of 15 required approvals; DeepSeek misses 9; every OpenAI rung misses 13 or 14.
- **A small model fails by reflex, validly.** llama3.2:3b emits perfectly valid tool
  calls (98 of 98) driving a close-the-ticket reflex that is right exactly where closing
  happened to be the answer, and harmless only because the subset made it so.
- **gpt-5-nano is a rung, not a re-run of the choice**: it had zero deployable quota when
  the workhorse was chosen and was measured later, once quota appeared.

**The retrieval swap is a measured null, kept.** Swapping S2's keyword policy search for
a semantic stack (embeddings instead of word overlap) moved success by -2.0 [-8.7, +4.7],
+3.3 [-3.3, +10.0] and -0.7 [-7.3, +6.0] points against the three keyword repeats. The
explanation is in the corpus: eleven policy documents that each fit inside one retrieval
chunk leave the ranking function nothing to fix. A reuse story that produced a number
instead of a claim.

### The bake-off that chose the workhorse

Twenty hand-written requests through the real agent loop, all three candidates, before
any system was measured ($0.26):

| Measured | gpt-5-mini | DeepSeek-V4-Flash | Kimi-K2.6 |
|---|---|---|---|
| Tool-call validity | 100.0% (95/95) | 100.0% (139/139) | 100.0% (111/111) |
| Cost per request | $0.0013 | $0.0033 | $0.0082 |
| Latency per call, mean / max | 2.4s / 5.2s | 10.5s / 74.5s | 9.8s / 25.0s |
| Cache reads, share of input | 86% | 46% | 66% |
| Reasoning tokens / hidden transcripts | 0 / 0 | 0 / 0 | 0 / 0 |

All three cleared the 95% validity floor at exactly 100%, so cost decided, and the
measured order reversed the list-price intuition: gpt-5-mini's cache hits and terse
output made it cheapest per request. Every reasoning switch held across all 345 calls,
which matters because each vendor needed different handling: gpt-5-mini takes
`reasoning_effort: minimal` but refuses any temperature except 1; Kimi's documented off
switch is rejected by the platform gateway, and the working setting
(`reasoning_effort: "none"`) came from the serving stack naming its own vocabulary in an
error message, then verifying the fix on the wire (3 billed output tokens against 84 at
defaults). Platform assumptions are checked against the platform, not the vendor's
documentation.

---

## Quick start

### Prerequisites

- **Python 3.12** and `make`. That is all for everything free below.
- **No API key, no Azure account, no Docker** needed to run the tests, rebuild every
  published table and chart, verify every number, regenerate the world, or view the
  trace page.
- Optional extras: Docker (to build the cloud job image), an Azure subscription with
  AI Foundry deployments (only to re-run the paid arms), and [Ollama](https://ollama.com)
  with `llama3.2:3b` (to run the free local ladder rung yourself).

### One-command setup

```bash
git clone https://github.com/Medesen/portfolio.git
cd portfolio/backoffice_agent

make setup        # virtual environment + dependencies + the credential pre-commit hook
make doctor       # report what is configured; contacts nothing
```

### Try it out

```bash
# Verify every number in this README against the committed artifacts (stdlib only,
# works even before make setup):
make check-readme

# The suite: 425 tests, all offline, ~15 seconds.
make test

# Rebuild the world and the task set deterministically (tests pin their hashes):
make data
make tasks

# Rebuild every published table and chart from the committed evidence:
make report-headline      # the three-system crossover with paired intervals
make report-ladder        # the seven-model ladder
make report-idempotency   # the double-refund table
make plot-failures        # the failure-injection chart (SVG)
make render-trace         # the episode trace page, byte-identical

# Project a run's cost without spending anything (dry by default, on purpose):
.venv/bin/backoffice run system=s2 limit=5

# Pair any two committed runs, free and offline:
.venv/bin/backoffice compare outputs/runs/s2-gpt-5-mini-20260803-165245 \
                             outputs/runs/s0-gpt-5-mini-20260803-162741
```

To actually spend money you need `.env` (copy `.env.example`) with an Azure AI Foundry
resource and deployments, and every spending path demands an explicit `dry_run=false`.
`make smoke` then runs one real episode end to end for a fraction of a cent.

---

## What this project demonstrates

The harness is the centrepiece: a world with eight relational tables (500 customers,
2,000 orders), eleven policy documents, ten tools behind one validated entry point, task
generators that enact their own correct solutions through those same tools so the
expected end states are correct by construction, and a scorer that diffs the world after
each episode against the expectation, reporting success, harm, and missed approvals as
separate numbers with pure-Python bootstrap intervals. Five of the ten scenarios have
"do not act" as the correct answer, held by test, because a task mix where acting is
always right teaches an agent evaluation nothing about restraint.

The engineering around it: every paid call logs one JSONL line (request, response, exact
results fed back), so any episode's full conversation reconstructs from the committed
logs alone; run directories carry their composed config snapshot, so every number's
exact conditions are on disk next to it; and the whole cloud estate is one Bicep file
with a subcommand script, deployed, torn down and re-verified with single commands.

### Key technical decisions

**The agent loop is hand-written, not an SDK's tool runner.** The loop is the
experiment: the project varies control flow while holding everything else constant, and
a framework's runner varies across providers and versions, which would put a second
uncontrolled variable inside the thing being measured. Ten tools and five guardrails do
not need a framework; what needed the effort was making the loop measurable.

**Reasoning is off, verified, and stated as a condition.** A reasoning model plans
across many internal steps inside one call, which quietly turns S0 into a multi-step
system and contaminates the control-flow comparison. Every arm of the headline runs with
reasoning off (zero reasoning tokens across all logged calls, checked per call); the
ladder then measures exactly what reasoning buys, as its own pair.

**The model was chosen by measurement, and the criteria's blind spot is published.**
See the bake-off and ladder sections: correct choice, incomplete criteria, both stated.

**Guardrails are configuration with provenance.** The loop's caps (12 model calls, 100k
tokens, 900 seconds, 3 identical executions, 3-malformed-calls streak) live on the run
config and land in every run's committed snapshot. They are experimental conditions, not
implementation details: the cost and wall-clock numbers depend on them.

**Deployments are pinned against silent upgrades.** Every Azure model deployment is
created with `NoAutoUpgrade`, because the platform default swaps model versions under
you mid-project, which would corrupt published numbers with nothing to signal it.

**Dev and prod are the same deployments at different scale.** Development runs small and
local against the very Foundry deployments that produce the published numbers (the
platform gateway is not transparent, so a different dev route would measure a different
system); the full sweeps ran as an Azure Container Apps job. The job authenticates with
Entra ID tokens through a managed identity end to end: no API key exists anywhere in the
cloud path, which also removed any need for a Key Vault.

**Spending is opt-in everywhere.** Every run command is a dry projection by default and
prints episode count and projected cost before anything moves; spending requires typing
`dry_run=false`. A mistyped override fails validation loudly (`extra="forbid"`) instead
of completing a paid sweep with a default nobody chose.

**The config layer is the `config_driven_ml` pattern applied a second time.** Pydantic
owns schema and constraints, Hydra owns composition and sweeps, validation happens once
at the boundary; see [`config_driven_ml`](../config_driven_ml/) for the pattern
demonstrated in isolation. One consequence is enforced mechanically here: credentials
can never enter a Hydra-facing model, because composed configs are snapshotted into
committed run directories, and a test refuses credential-shaped field names in them.

**Failure injection sits at the one seam every arm shares.** Both injection layers wrap
the toolbox's single execute path, so they cover every system without touching the loop,
and injected faults are indistinguishable from real ones to the model while being fully
recorded in the logs.

---

## Azure, and what it cost

The estate is one resource group in `swedencentral`, declared in `infra/main.bicep` and
driven by `infra/deploy.sh` subcommands: an AI Foundry resource serving the model
deployments, a Container Apps job with a user-assigned managed identity, Log Analytics,
and a storage account that receives each run directory as blobs. A container registry
exists only while cloud sweeps run (about 17 cents a day is the estate's one standing
cost of any size); it is torn down between campaigns, and the teardown is re-verified
read-only. A budget alert watches the subscription.

Two measured facts worth stating. Co-location is real: the cloud job averaged 9.9
seconds per episode against 15.7 to 20.2 for the identical sweep from the laptop. And
concurrency shows up in wall-clock, not quality: seven parallel arms queue at the shared
deployment (the grid's baseline arm averaged 13.0 s/episode against the solo sweep's
9.9), so per-episode timing is only ever compared between runs with the same
concurrency, and the partner models' permanent 20 requests/minute caps are stated next
to any number they inflate.

Total model spend for everything committed in this repository: **$12.34**. The largest
single run is the gpt-5 reasoning rung at $4.15; the entire three-system headline with
its three repeats cost $1.36.

---

## Testing and CI

425 tests, all offline: the fake client exercises every path through the runner, the
workflow and the agent loop without a key, and the suite pins the things that keep the
published numbers honest: the world and task hashes, the guardrail defaults, the
credential guards, the injection layers' provenance rules, byte-identical rebuilds of
the trace page and the headline artifact, and the committed evidence matching its own
reports. One test runs the real retrieval model when the optional extra is installed and
skips cleanly when not.

CI (GitHub Actions, path-filtered to this project) runs three blocking jobs: lint
(`ruff check .` against the configured rule set, plus format check), the suite under a
measured coverage floor (95%, against 96.6% measured with the retrieval extra and 95.7%
without; the workflow comment carries the measurement and date), and the two stdlib
checkers: `check_readme.py` (every published number against its artifact) and
`check_no_secrets.py --all` (a credential sweep over every tracked file, independent of
anyone's local git hooks; the same rules also run as a pre-commit hook installed by
`make setup`).

---

## Verifying the published numbers

The guarantee this project offers is deliberate: **you can verify every number above
without running anything paid.**

```bash
make check-readme     # stdlib only; checks this page and every published table
```

The checker re-derives each number from the committed run directories (reports, episode
records, call logs) and fails loudly on any drift, including a table citing evidence the
repository does not carry. It is tested in both directions: a control test passes the
untouched tree, and negative tests perturb one digit and delete one evidence file and
require the check to fail naming the culprit. The derived artifacts themselves
(`outputs/headline/`, `outputs/ladder/`, `outputs/idempotency/`, `outputs/failure_sweep/`,
`outputs/trace/`) rebuild deterministically from the committed evidence with the `make`
targets above, byte-identically where a seed is involved.

Committing the evidence, rather than asking you to regenerate it, is the honest shape
for a project whose runs cost money and need cloud credentials: the artifacts carry
their config snapshots and full call logs, so the conditions of every number are
inspectable, and anyone with their own Azure deployments can re-run any arm with one
command.

---

## Project structure

```
backoffice_agent/
├── src/backoffice/
│   ├── config.py, config_models.py   # settings, model specs, Hydra-facing configs
│   ├── config_layer.py               # Hydra composition (the config_driven_ml pattern)
│   ├── world/                        # the seeded world: 8 tables, deterministic, hash-pinned
│   ├── tasks/                        # 10 generators; expected end states by construction
│   ├── tools/                        # 10 tools, one validated execute path
│   │   ├── unreliable.py             #   failure injection (timeout/transient/empty/garbage)
│   │   ├── phantom.py                #   the success-reported-as-timeout lie
│   │   └── semantic.py               #   the retrieval-swap stack (optional extra)
│   ├── systems/                      # S0, S1, the S2 loop + guardrails, the runner
│   ├── scoring/                      # diff scorer, bootstrap, paired comparisons
│   ├── llm/                          # adapters (OpenAI protocol, Anthropic), Entra tokens, retries
│   └── cli.py                        # doctor / data / tasks / run / bakeoff / compare / upload
├── data/                             # the committed world, policies, tasks (hash-tested)
├── outputs/                          # committed evidence: runs, sweeps, derived tables, trace page
├── scripts/                          # report builders, trace renderer, checkers, probes
├── infra/                            # main.bicep + deploy.sh (the whole estate, subcommands)
├── tests/                            # 425 offline tests
└── Dockerfile, Makefile              # the job image; every workflow as a make target
```

---

## Deliberately not built

Recorded so the absences read as decisions, not oversights.

- **LangGraph, LangChain, or an SDK tool runner.** The loop is the experiment. A
  framework's control flow varies across providers and versions, which is a second
  uncontrolled variable inside the measured thing. Nothing here needed orchestration
  machinery; it needed instrumentation.
- **OpenRouter, AWS or GCP.** OpenRouter demonstrates API integration, not cloud
  engineering, and those are different skills; AWS and GCP lost on target market
  (Copenhagen enterprise runs on Microsoft). The consequence is accepted and mitigated:
  nobody can run this by pasting one key, so the project guarantees verification
  without running instead.
- **The assumed model.** The original plan named a model on brand; measurement replaced
  it. One candidate (Claude Haiku 4.5) was dropped before the bake-off on its retirement
  date after five undiagnosable deployment failures; every survivor's retirement date
  was checked first.
- **A Key Vault.** Probing showed every deployment accepts Entra ID tokens, so nothing
  in the cloud path needs a key at all; a vault would have stored secrets that need not
  exist.
- **A plotting library.** The one chart is hand-rolled SVG: committable, diffable
  evidence a browser renders without running anything, and no heavyweight dependency
  for a single figure.
- **A vector database for the retrieval swap.** Eleven documents need exact brute-force
  search, not an approximate index; the swap used the real embedding stack and skipped
  the infrastructure.
- **Other agent projects considered for this slot**: a text-to-SQL agent, a
  test-fixing agent, generated multi-hop question answering over a documentation
  corpus, and a data-quality incident-response agent. This project won because the
  harm-measurement angle (the unsafe-action rate under stress) is the part almost
  nobody publishes and the part that decides whether anything ships.
- **LLM-as-judge scoring.** Scoring here is a mechanical diff against enacted ground
  truth precisely so no judge model is trusted; validating judges properly is its own
  project and is queued as one.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `make setup` fails on the Python version | Python 3.12 is required (the lock file is compiled under it): `python3.12 -m venv .venv` by hand, or install 3.12. |
| `make doctor` says credentials are "not set" | Expected, and fine for everything free. Only paid re-runs need `.env`. |
| A paid run returns HTTP 401 | The key in `.env` does not match the resource, or `AZURE_FOUNDRY_RESOURCE` names the wrong resource. `make doctor` shows what is set (presence only, never values). |
| A paid run returns HTTP 429 and slows down | DeepSeek and Kimi are permanently capped at 20 requests/minute on Foundry; the retry loop absorbs and logs the waits. Not a defect; stated next to the timing numbers. |
| `no world database` | `make data` (regenerates deterministically; a test asserts the hash). |
| The retrieval swap arm refuses to run | The optional extra is not installed: `make retrieval-deps` (CPU wheels, deliberately outside the lock). |
| A run command seems to do nothing | It is a dry projection by default and prints what it *would* spend. Spending requires `dry_run=false`, deliberately. |
| `make check-readme` fails after an edit | That is the tool working: some published number no longer matches its artifact. The failure message names the file and the number. |

---

## FAQ

**Why is there no LangGraph / framework?** Because the loop is the measured object. The
moment a framework owns the control flow, the experiment compares my configuration of
someone else's loop, and re-running it after a framework upgrade measures something
else again. The loop itself is small; the effort went into making it measurable, and
into the tool-execution seam I needed to own anyway for the injection layers.

**Why Azure rather than something simpler?** The project's second goal, after the
harness, is demonstrating cloud engineering on the platform my target market actually
uses. The cost of that choice (you cannot run the paid arms with one pasted key) is
mitigated by committing verifiable evidence instead.

**Why is temperature 1 everywhere?** The workhorse refuses any other value, so the
honest options were "hold temperature 1 across all arms" or "let it vary by model".
It is held at 1 and stated; within the three-system headline the model and settings are
constant, so the comparison never sees it.

**Why commit `outputs/`?** Because the alternative ("trust me, or spend money") is
worse. The committed artifacts carry config snapshots and full call logs, the checker
ties every published number to them, and the derived tables rebuild byte-identically.

**Can I run any model comparison myself without Azure?** The local rung, yes: install
Ollama, pull `llama3.2:3b`, and `backoffice run system=s2 model_label=llama3.2:3b
dry_run=false limit=5` runs real episodes for free on your CPU.

**The agent loses on shallow tasks. Why publish that so prominently?** Because it is
the finding. "Agents win" and "agents are dangerous" are both slogans; a crossover with
paired intervals, plus the harm tax, is a decision input. The project exists to produce
the second kind of statement.

---

## Licence

MIT; see the repository [LICENSE](../LICENSE). All data is synthetic and generated by
the project itself (seeded, hash-pinned); no real customers, orders or policies exist
anywhere in it.

**Part of:** [ML Portfolio](../)
