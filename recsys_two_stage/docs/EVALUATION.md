# Evaluation method, corrections, and the deep dives

Reference material for [`recsys_two_stage`](../README.md). The README carries every headline
result and everything needed to run the project. This document carries the parts you read
once you want to know *how* a number was arrived at, or *why* it changed.

Nothing here is a summary of the README. It is the material the README points at.

**Contents**

- [The two corrections, in full](#the-two-corrections-in-full)
  - [Correction 1: this project's own ALS baseline was under-tuned](#correction-1-this-projects-own-als-baseline-was-under-tuned)
  - [Correction 2: the warm-target protocol was selecting the wrong target](#correction-2-the-warm-target-protocol-was-selecting-the-wrong-target)
- [Are the ablation gaps just one lucky seed?](#are-the-ablation-gaps-just-one-lucky-seed)
- [The nested-window ranker training design](#the-nested-window-ranker-training-design)
- [Approximate nearest neighbours, measured in full](#approximate-nearest-neighbours-measured-in-full)
- [What production would change](#what-production-would-change)
- [How the claims are tested](#how-the-claims-are-tested)
- [Deliberately not built, and why](#deliberately-not-built-and-why)

---

## The two corrections, in full

Both are kept visible rather than quietly fixed. Each one is the project's own thesis
landing on the project itself, which is why they are worth more than the tidy results they
replaced.

### Correction 1: this project's own ALS baseline was under-tuned

An earlier version of this project reported ALS at **0.264 NDCG@20**, a distant third, and
concluded that its two-stage system did not beat a good single model. Both claims were
artifacts of a tuning bug found while remediating a code review.

The trigger was mundane: an ablation to check whether ALS's repeat-*count* confidence
weighting actually helped (the code claimed it did; it turned out the count never reached
the model). Building that ablation forced a proper sweep of ALS's confidence scale **α**,
and revealed that the original grid had capped α at 40, while the validation optimum is
**α = 640** (interior: validation NDCG@20 climbs to α = 640 and falls again beyond it).
ItemKNN and EASE had been tuned properly; ALS's single most important hyperparameter had
not. That is precisely the Dacrema et al. (2019) failure mode, *baselines lose only when
under-tuned*, that this whole project is built to expose.

Re-tuning ALS (selected on the validation window, never on test) moved four things:

- **ALS became competitive.** Re-tuning α (40 → 640) lifted it from a distant third (0.264
  as reported then) to within a hair of the neighbourhood leaders and the *best of all four
  on HitRate@20*; on the current warm-target cohort tuned ALS scores **0.328 NDCG@20** at
  **0.612 HitRate@20**. It is no longer the concentrated, popularity-biased outlier the
  beyond-accuracy table used to show (58% → 91% coverage).
- **The count question resolved cleanly, the other way.** Once α is properly tuned, the
  repeat-count signal is already captured by the confidence scale: count weighting *loses*
  on validation, and its test paired-difference includes zero. So the headline ALS is plain
  binary implicit feedback, and the "counts help" intuition simply did not survive a fair
  comparison. That is reported as the finding it is, not buried.
- **Stage 3 inverted.** With a strong retriever, the two-stage system now beats the best
  single model, where the under-tuned version made two-stage look pointless. The reranker
  had lifted a weak 0.264 retriever to 0.298, short of ItemKNN, and the honest-but-wrong
  conclusion was "two-stage doesn't pay off here".
- **The central thesis got stronger, not weaker.** "How you measure changes the answer"
  survives intact: the sampled shortcut still disagrees with the honest metric, the
  protocols still disagree, and it now sits beside a live demonstration that one mis-set
  hyperparameter can rewrite a project's conclusions.

Everything in the README reflects the corrected model. The prior numbers are preserved in
git history, and the finding is documented rather than quietly overwritten.

### Correction 2: the warm-target protocol was selecting the wrong target

This one came from an external code review. The warm-target evaluation protocol had been
filtering test interactions to the training vocabulary *before* selecting the held-out final
item, which on ~14% of the evaluated cohort silently moved the target back from a cold final
item onto an earlier warm one. In effect the protocol was quietly making itself an easier
exam.

The fix selects the raw final item first, then reports the full cohort flow and an
operational metric beside the headline. It shifted every headline number a little and,
tellingly, dissolved the razor-thin ItemKNN-over-EASE result the paired test had resolved on
the looser cohort. Same lesson as the first correction, applied to the evaluation protocol
rather than a hyperparameter.

That dissolution is worth dwelling on. On the looser cohort, a paired bootstrap *did* resolve
an ItemKNN edge over EASE. On the corrected cohort it does not: the interval includes zero.
The point estimate barely moved; what changed was whether the difference survived a correct
population. This is the clearest available argument for trusting the paired test over the
point estimate, and it is an argument the project can make because it got the population
wrong first.

---

## Are the ablation gaps just one lucky seed?

The neural models, the reranker, and their negative sampling are all seeded, so a single run
could make a small margin look real by chance. Bootstrap confidence intervals elsewhere in
this project quantify *evaluation-sample* uncertainty: they resample sessions, holding the
trained model fixed. They say nothing about whether retraining the same configuration would
land somewhere else.

Retraining the reported configurations across **three seeds**
(`reclab seed-sensitivity` → `outputs/seed_sensitivity_deltas.csv`) separates out that
*training* variance. The headline gaps are seed-robust: the direction never flips and every
range stays clear of zero.

| Claim (paired within each seed) | Mean Δ NDCG@20 | Range across seeds |
|---|---|---|
| logQ on − off (two-tower) | **+0.043** | [+0.041, +0.047] |
| reranker − retriever (Stage 3) | **+0.017** | [+0.016, +0.017] |
| LambdaMART − pointwise (Stage 3) | **+0.004** | [+0.004, +0.004] |

The two-tower's logQ lift is ~18% of its NDCG and never dips below +0.041; the two-stage
reranker's edge over its own retriever is stable to the third decimal. So the neural and
reranker claims rest on both kinds of uncertainty, not just the cheaper one.

Three seeds is a small number, and it is reported as a robustness check rather than as a
variance estimate. It is enough to catch a margin that only exists on one lucky run, which is
the failure it is there to catch. It is not enough to put an interval on training variance,
and no interval is claimed.

---

## The nested-window ranker training design

This is the subtle part of Stage 3, and the part most likely to be got wrong quietly.

A reranker trains on *candidates a retriever produced*, labelled by what the user did next.
The quiet failure: if that retriever was fit on the very interactions used as labels, its
scores are in-sample during training and out-of-sample at serving. The ranker learns to trust
a signal that will be weaker in production, and nothing crashes. The model simply
underperforms once deployed, for a reason that does not appear anywhere in the training
metrics.

The fix is a nested temporal split:

- fit the candidate-generating retriever on period **A**
- label on period **B**
- keep the Stage 1/2 test window **C** untouched, with retrieval refit on `[start, T2)` for
  the final pass

So the retriever that generates candidates has never seen the interactions that label them,
and the reported test window has never been touched by either.

The [`test_ranker_data.py`](../tests/test_ranker_data.py) feature-leakage test (permute the
labels, assert every feature is bit-identical) was written *before* the ranker existed, along
with an assertion of the A ≺ B ≺ C ordering itself.

---

## Approximate nearest neighbours, measured in full

ANN applies only to the **embedding** retrievers (ALS, two-tower). EASE and ItemKNN produce
item-item similarity, not a metric space, so fast vector search does not apply to them at
all. This compounds EASE's disadvantages: quadratic memory, no cold start, *and* no ANN
serving path.

HNSW over the ALS embeddings:

![ANN recall vs latency](../assets/ann_recall_latency.png)

HNSW recovers **~93% of the exact top-200 at ~5× the query speed** (p95 ≈ 0.11 ms against
exact search's 0.58 ms).

**And it is unnecessary here.** At 13,754 items exact search is already sub-millisecond, so
there is nothing to rescue. It is built and measured for the *shape* of the trade-off, whose
crossover is a property of catalogue size rather than of this dataset. Overselling it would
undercut a project whose premise is not overselling things.

The honest reading is that this section demonstrates the engineering and then declines to
claim a benefit from it. A catalogue an order of magnitude larger would change that, which is
exactly what the scaling sweep in the README is about.

---

## What production would change

Documented, not built. The `/recommend` endpoint is a latency-measurement instrument, not a
product.

- **Features from a feature store** rather than in-memory assembly. Feature assembly is 58%
  of served latency, so this is where the engineering effort would go first.
- **The ANN index rebuilt on a schedule**, with an atomic swap so queries never see a
  half-built index.
- **Model artifacts in a registry**, rather than files produced by a make target.
- **The ranker retrained on a different cadence from retrieval.** They have different
  staleness profiles, and coupling them wastes compute on whichever needs it less.
- **Request-level logging of served candidates.** This is the prerequisite for the
  off-policy evaluation the project declines to fake: without logged propensities, off-policy
  estimates would be fiction.

---

## How the claims are tested

154 tests, all runnable in Docker, run on pushes to `main` and pull requests by a GitHub
Actions workflow (lint + full suite + `check_readme.py` against the committed result tables +
a package smoke test). Run them with `make test`.

The README lists the four that carry the most weight. Here is the full set worth calling out.

**Tests that assert a published finding, so the claim fails if the effect stops reproducing:**

- **The Krichene-Rendle reversal, as a test.** On synthetic data with a known true model
  ordering, full-catalogue evaluation recovers it and sampled evaluation **reverses** it. The
  paper's result turned into a property (`test_sampled_bias.py`).
- **Paired-bootstrap inference, and where marginal CIs mislead.** A synthetic case where two
  models' marginal CIs overlap but their paired per-session difference clearly excludes zero:
  the exact failure mode behind the old "tie (CIs overlap)" claim (`test_evaluation.py`).
- **The two-tower's cold-start claim, as a property.** The content path lets a cold item find
  its cluster; the `id_only` ablation demonstrably cannot. The architectural claim asserted,
  not just asserted about (`test_two_tower.py`).

**Anti-leakage tests, which is where a recommender quietly cheats:**

- **Temporal leakage.** Corrupt every post-cutoff interaction and assert the trained matrix is
  bit-identical; straddling sessions are dropped, not truncated (`test_splitting.py`).
- **Ranker feature leakage, written before the ranker.** Permute the held-out labels and
  assert every ranker feature is bit-identical, plus the nested-window A ≺ B ≺ C ordering
  (`test_ranker_data.py`).
- **SASRec causal masking.** Perturb the item at a later sequence position and assert every
  earlier output is bit-identical. A causal-masking bug would let the model see the future it
  is predicting: the transformer-shaped analogue of the temporal-leakage test
  (`test_sasrec.py`).
- **The cold-start baseline cannot see the future.** Popularity is counted strictly before
  each session's prediction time; adding an interaction *after* a session leaves its ranking
  unchanged (`test_cold_start.py`).
- **Target preservation, as a regression.** A test session whose true final item is cold must
  be *excluded* from the warm headline, never relabelled onto an earlier warm item, and the
  cohort-flow counts must account for every post-cutoff session. This is the property
  Correction 2 turns on (`test_splitting.py`).

**Correctness tests against an independent implementation or a known answer:**

- **EASE against a brute-force solve.** The closed form is checked against an independent,
  column-wise ridge regression: the same optimisation attacked a different way
  (`test_models.py`).
- **Neural sanity.** On a trivially learnable clustered world both neural models must reach
  near-perfect recall, catching the silent failure of a model that trains cleanly but learns
  nothing (`test_neural_sanity.py`).
- **ALS counts change the factorisation only when counts exist.** `use_counts` alters the fit
  on a count-valued matrix but is a no-op on binary input: the property the headline binary
  ALS and the count ablation both rely on (`test_models.py`, `test_splitting.py`).

**Contract and invariant tests:**

- **The `/recommend` contract, structure not wall-clock.** Per-stage timings exist and sum to
  the reported total; bad `k` returns 422 not 500; seen items never appear in the output.
  Timing *values* are never asserted, because those are flaky (`test_api.py`).
- **Seen-item masking is central, not per-model**, and **k-core reaches a genuine fixed
  point**: a second application is a no-op.

---

## Deliberately not built, and why

- **LLM-based recommenders**: no settled evaluation methodology; including one would dilute a
  project whose entire point is honest measurement.
- **Bandits / off-policy evaluation**: genuinely important, and a separate project. This
  dataset carries no logged propensities, so off-policy estimates would be fiction.
- **Graph neural networks (LightGCN etc.)**: already covered by the "tuned baselines win"
  literature this project builds on; adding one would restate the finding.
- **A Kubernetes / monitoring stack, and a feature store**: the churn work in the sibling
  [`end2end_churn`](../../end2end_churn/) project already demonstrates serving, metrics, and
  deployment. The `/recommend` endpoint here is a *latency-measurement instrument*, not a
  second product.

---

**Back to the [project README](../README.md).**
