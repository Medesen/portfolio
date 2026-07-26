# Evaluation: method, full results, and how to reproduce them

The README carries the headline numbers. This file carries the method behind them, the
results the README does not have room for, the limitations, and the exact protocol for
regenerating and verifying every published figure.

- [What is measured, and what the metrics mean](#what-is-measured-and-what-the-metrics-mean)
- [The test set](#the-test-set)
- [Chunking comparison](#chunking-comparison)
- [Why the chunking ranking reversed in 1.6.0](#why-the-chunking-ranking-reversed-in-160)
- [Component ablation](#component-ablation)
- [Measured and rejected](#measured-and-rejected)
- [Where the system fails](#where-the-system-fails)
- [Reproducing and verifying the numbers](#reproducing-and-verifying-the-numbers)
- [Limitations](#limitations)
- [Retired: LLM-as-judge](#retired-llm-as-judge)

---

## What is measured, and what the metrics mean

Everything published here measures **retrieval**: whether the system finds the right
documents. It does not measure the quality of the sentences the language model writes
afterwards. That is deliberate, and the reason is in [Retired: LLM-as-judge](#retired-llm-as-judge).

Relevance labels are at **document** level, not passage level: each test question names
the scikit-learn documentation pages that answer it, and a retrieved chunk counts as a hit
if it came from one of those pages.

| Metric | In plain terms |
|---|---|
| **Recall@k** | Of the documents that should have been found, what fraction appeared in the top k results. Answers "did it find them at all". |
| **MRR** (Mean Reciprocal Rank) | 1 divided by the rank of the first correct document, averaged over questions. A first-place hit scores 1.0, second place 0.5, tenth place 0.1. Answers "did it put a right answer near the top". |
| **NDCG@10** (Normalised Discounted Cumulative Gain) | Rewards correct documents for being high in the list, with the reward shrinking the further down they appear, then normalises against the best possible ordering. The most complete of the three, and the hardest to move. |
| **topic_coverage** | Fraction of the question's topic keywords that appear anywhere in the retrieved text. A loose sanity check rather than a headline metric, since matching a keyword is not the same as answering a question. |

Recall@k rises with k by definition, so quoting Recall@5, @10 and @20 together shows
whether a strategy finds documents early or merely eventually.

## The test set

35 questions in `data/evaluation/test_set.json`, hand written against the corpus and
tagged by category (factual, how-to, comparison, troubleshooting) and by expected
difficulty (easy, medium, hard). Each carries the document IDs that should be retrieved.

The test set is validated by the unit suite, not just by inspection.
`test_shipped_test_set_gold_ids_all_resolve` asserts that every gold document ID names a
document preprocessing actually emits. An ID that matches nothing cannot be retrieved by
any system, so it silently caps the achievable recall and makes a labelling mistake look
like a retrieval failure. That defect shipped once (CHANGELOG 1.5.0); the test is why it
cannot ship again.

**35 questions is a small benchmark.** One question is worth 1/35 = 0.029 of any mean, so
a single borderline question moves Recall@10 by about 0.03. Treat gaps of that size as
noise unless a confidence interval says otherwise.

## Chunking comparison

Three strategies, evaluated under plain semantic retrieval with no BM25 fusion, no query
rewriting and no reranking. Holding the rest of the pipeline at its simplest setting is
what keeps this a comparison of chunking rather than of everything at once.

| Strategy | Recall@5 | Recall@10 | Recall@20 | MRR | NDCG@10 | topic_coverage | Chunks |
|---|---|---|---|---|---|---|---|
| Fixed | 0.633 | 0.714 | 0.743 | 0.553 | 0.525 | 0.864 | 4,088 |
| **Semantic** | **0.686** | **0.757** | **0.767** | **0.622** | **0.593** | 0.865 | 4,291 |
| Hierarchical | 0.619 | 0.714 | 0.729 | 0.606 | 0.567 | **0.878** | 4,667 |

Semantic chunking wins on all five retrieval metrics, so it is the shipped default
(`retrieval.strategy: "semantic"`). Hierarchical takes topic_coverage, which is the one
metric that rewards returning more surrounding text rather than better-targeted text.

**This is selection on the test set.** There is no separate validation split, so read the
table as "best of three, measured here", not as a tuned optimum. The chunking comparison
also carries no significance testing across strategies; the gaps are small for 35
questions. The component ablation below does use confidence intervals, and the difference
in rigour between the two is intentional and worth noting rather than hiding.

**How the three differ:**

- **Fixed** cuts every `chunking.strategies.fixed.chunk_size` tokens with an overlap,
  regardless of what the text is doing at that point. Simple, predictable, and it cuts
  mid-explanation.
- **Semantic** splits on sentence boundaries and packs whole sentences up to the token
  budget, so a chunk tends to be about one idea.
- **Hierarchical** follows the document's heading structure, then packs paragraphs,
  falling back to token boundaries when a section has no internal structure left to use.

## Why the chunking ranking reversed in 1.6.0

Fixed chunking led this table in every version before 1.6.0. It was winning partly for a
reason that had nothing to do with chunking, and the story is worth telling in full
because it took three attempts to get right.

**The defect.** Chunk sizes were specified in words while the embedding model measures
tokens. `FixedSizeChunker` converted between them at a hard-coded 1 token = 0.75 words.
The measured ratio on this corpus is **1.71 tokens per word**, because identifiers such as
`sklearn.preprocessing.StandardScaler` shred into many sub-word pieces. Separately, the
embedder never set `max_seq_length`, so it inherited all-MiniLM-L6-v2's default window of
**256 tokens**. sentence-transformers truncates anything longer without reporting it.

Measured against the 1.5.0 index, before the fix:

| Strategy | Median chunk (tokens) | % truncated | Mean fraction actually embedded |
|---|---|---|---|
| Fixed | 607 | 90% | 50% |
| Semantic | 1,291 | 90% | 35% |
| Hierarchical | 217 | 47% | 73% |

So roughly half the indexed text never reached the model. BM25 indexed the full text
throughout, which means keyword search could match content that semantic search was
structurally blind to.

**Why that flattered fixed chunking.** Only the *opening* of each chunk was embedded,
while the *whole* chunk was still returned. That is accidentally a known technique
sometimes called small-to-big retrieval: match on a small, focused vector, then return the
larger passage around it. Fixed chunking benefited from it most, because its chunks were
uniformly oversized. Sizing chunks to the window removed the accident, and the ordering
changed.

**Three versions of this explanation exist, and all three are kept on purpose:**

1. An earlier note guessed truncation was a mechanism for fixed chunking *winning*.
2. That was then corrected to fixed chunking winning *despite* truncation.
3. The 1.6.0 measurement shows fixed was winning *partly because of* it, so the original
   guess was closer than its correction.

Knowing that a previous explanation had been wrong is what made the 1.6.0 work possible,
which is the argument for keeping superseded explanations rather than quietly replacing
them.

**Paired deltas against the 1.5.0 configuration** (10,000 paired bootstrap resamples):
semantic gained Recall@5 **+0.138 [+0.02, +0.27]** and Recall@10 **+0.086 [+0.01, +0.19]**;
fixed **lost** MRR **−0.086 [−0.16, −0.01]** and NDCG@10 **−0.055 [−0.11, −0.01]**;
hierarchical changed by no significant amount. Chunk counts roughly tripled, from
1,712 / 791 / 1,757 to 4,088 / 4,291 / 4,667.

**The obvious objection, and why it does not hold.** Three times as many chunks means more
chances to hit a gold document, so the gain could be an artifact of counting rather than
of quality. It is not: the fixed configuration returns **fewer** unique documents per query
(semantic went from 17.3 to 11.7) while scoring **higher** recall. It finds the right
documents with fewer guesses, so the improvement survives the objection and is in fact
understated by it.

## Component ablation

Dense retrieval can be layered with BM25 keyword fusion, cross-encoder reranking and LLM
query rewriting. Each was added stepwise on the same 35 questions, with semantic chunking
and retrieval depth 20 (`scripts/ablation_eval.py --seed 42`).

**Confidence intervals are 95%, from 10,000 paired bootstrap resamples.** Bootstrapping
means resampling the 35 questions with replacement thousands of times and watching how much
the metric moves; the interval is the middle 95% of those outcomes. *Paired* means each
resample draws the same questions for both configurations being compared, which cancels out
the fact that some questions are simply harder than others and leaves only the difference
the component makes. An interval that includes zero means the evidence does not establish
an effect in either direction.

| Configuration | Recall@10 | MRR | NDCG@10 | Median latency |
|---|---|---|---|---|
| Dense semantic-only (shipped default) | 0.757 [0.638, 0.867] | 0.622 [0.503, 0.740] | 0.593 [0.492, 0.688] | 0.01s |
| + BM25 fusion (RRF) | 0.733 [0.614, 0.848] | 0.584 [0.466, 0.707] | 0.548 [0.450, 0.647] | 0.02s |
| + cross-encoder reranking | 0.705 [0.586, 0.814] | 0.572 [0.454, 0.689] | 0.536 [0.439, 0.630] | 0.99s |
| + LLM query rewriting | 0.686 [0.567, 0.800] | 0.502 [0.381, 0.630] | 0.478 [0.380, 0.579] | 2.29s |

Per-step marginal contributions (each row against the row above it):

| Step | ΔRecall@10 | ΔMRR | ΔNDCG@10 |
|---|---|---|---|
| BM25 fusion | −0.024 [−0.062, +0.000] | −0.039 [−0.148, +0.070] | −0.045 [−0.112, +0.019] |
| Cross-encoder reranking | −0.029 [−0.071, +0.000] | −0.012 [−0.110, +0.086] | −0.012 [−0.060, +0.037] |
| LLM query rewriting | −0.019 [−0.129, +0.081] | −0.070 [−0.204, +0.062] | −0.058 [−0.156, +0.033] |

Cumulative, against the plain dense baseline:

| Comparison | ΔRecall@10 | ΔMRR | ΔNDCG@10 |
|---|---|---|---|
| Hybrid + reranking vs dense | **−0.052 [−0.105, −0.010]** | −0.051 [−0.178, +0.075] | −0.057 [−0.134, +0.013] |
| Full stack vs dense | −0.071 [−0.171, +0.014] | −0.120 [−0.269, +0.032] | **−0.115 [−0.218, −0.015]** |

### What this showed, and what changed because of it

- **Every elaboration made retrieval worse on this corpus.** No single step's interval
  excludes zero, so taken individually each step is inconclusive rather than proven
  harmful. But they all lean the same way and they accumulate, and the cumulative
  comparisons do clear zero: the hybrid-plus-reranking path loses 0.052 Recall@10 against
  dense alone, and the full stack loses 0.115 NDCG@10. **BM25 fusion and reranking are
  therefore both off by default**, which also takes a query from about a second down to a
  hundredth of one.
- **Reporting the cumulative comparison is the methodological point.** Reading only the
  per-step rows would have justified keeping every component enabled, since not one of them
  is individually significant. Several small, individually inconclusive losses can still
  add up to a real one, and a ladder of measurements only shows that if you compare its
  ends. `hybrid_rerank - dense` and `full_stack - dense` were added to the ablation script
  for exactly this reason.
- **Why query rewriting hurts** is the clearest mechanism here. The 3B rewriter paraphrases
  away the exact API names (`fit_transform`, `GridSearchCV`) that retrieval on technical
  documentation depends on. Its effect was larger and unambiguously significant before
  chunk sizing was fixed; it has since softened to "no evidence it helps, at real cost".
- **This is not a claim that hybrid search and reranking do not work.** It is a claim that
  on 442 documents of one library's API reference, with 35 questions, they do not earn their
  cost. All three components remain implemented, tested and measured, which is a more
  useful thing to be able to show than either leaving them enabled unexamined or never
  building them.
- The dense arm reproduces the chunking table's semantic row exactly (0.757 in both
  places), because both run the same deterministic exhaustive search. That agreement is a
  cheap consistency check on the whole harness.

## Measured and rejected

The obvious fix for the truncation defect was to raise the embedder's window to 512, the
architectural ceiling of all-MiniLM-L6-v2 (the size of its position embedding table). It
was measured, and **it is significantly worse** than shrinking the chunks:

- Fixed lost Recall@10 −0.062 [−0.13, −0.01] and Recall@20 −0.067 [−0.14, −0.01].
- Semantic lost MRR −0.111 [−0.22, −0.00].

The reason is that the model is *trained* at 256 tokens even though its architecture
permits 512, and it mean-pools every token into a single vector. Feeding it more text
mostly dilutes the resulting description rather than enriching it. Recording the losing
arm matters as much as recording the winner, because the losing arm is the one a reader
would otherwise assume was never tried.

## Where the system fails

Aggregate numbers hide the failure modes, so here they are. Recall@10 by question
category and by expected difficulty:

| Category | Fixed | Semantic | Hierarchical |
|---|---|---|---|
| How-to (n=10) | 0.950 | 0.950 | 0.950 |
| Comparison (n=8) | 0.750 | 0.938 | 0.813 |
| Factual (n=10) | 0.700 | 0.750 | 0.700 |
| **Troubleshooting (n=7)** | **0.357** | **0.286** | **0.286** |

| Difficulty | Fixed | Semantic | Hierarchical |
|---|---|---|---|
| Easy (n=15) | 0.722 | 0.756 | 0.722 |
| Medium (n=16) | 0.802 | 0.833 | 0.771 |
| **Hard (n=4)** | **0.333** | **0.458** | **0.458** |

**Troubleshooting questions are the clear weak spot**, and no chunking strategy rescues
them: semantic chunking, which wins overall, is actually the worst of the three here. The
likely reason is that troubleshooting questions describe a *symptom* ("why does my model
score badly on new data") while the documentation describes a *feature*, so there is little
shared vocabulary for an embedding model to latch onto and no exact API name for keyword
search to catch either. This is the failure mode a production system would address first,
and it is not a chunking problem.

Two cautions on reading these breakdowns. The difficulty split has only **4 hard
questions**, so that row is an observation and not a result; one question is worth 0.25 of
it. And the rankings are not uniform: hierarchical chunking matches semantic on hard
questions despite losing overall, and loses to fixed on troubleshooting. That
non-uniformity is itself a reason to publish a five-metric table rather than a single
headline number.

## Reproducing and verifying the numbers

**No generated results are shipped in this repository.** What is shipped instead is a
command that checks every published number against results *you* generate:

```bash
make setup          # once: builds containers, processes the corpus, builds the index
make reproduce      # regenerates both canonical artifacts (~5 min, mostly the ablation)
make check-readme   # verifies 172 published numbers against them
```

`make check-readme` must run after `make reproduce`, because there is nothing to check
against until then. That ordering is deliberate: a results file committed to the repository
would prove nothing anyway, since whoever committed it could have edited it.

The checker needs neither Docker nor the project's dependencies. It is a stdlib-only
script, so it also runs directly as `python3 scripts/check_readme.py`. It covers the
project README, this file, the two figures quoted in DESIGN.md, and the RAG numbers on the
portfolio root README.

**What the 172 checked numbers do and do not include.** They are the current chunking table,
the current ablation arms and deltas, and the prose claims that restate them. Three groups
of numbers on this page are *not* re-derived, because they are records of one-off
measurements rather than outputs of the shipped pipeline: the pre-fix truncation table, the
paired deltas against the 1.5.0 configuration, and the rejected 512-token window arm. Each
compares against a configuration this repository no longer contains, so reproducing them
would mean reverting the fix. They are dated and attributed to CHANGELOG 1.6.0 instead.
Chunk counts come from the index build rather than the evaluation artifacts, and are
reportable with `make status`.

### Two kinds of result file

Both live in `data/evaluation/results/`, and **none of them are tracked in git.**

- `make reproduce` writes the **canonical** artifacts under a plain date
  (`evaluation_2026-07-26.md`), overwriting them in place. These are what `check-readme`
  reads.
- Plain `make eval` and `make ablation` stamp the date *and time* into the filename
  (`evaluation_20260726_185747.json`), so an exploratory run never clobbers an earlier one.
  These accumulate; `make clean-results` removes them and leaves the canonical pair alone.
  `make clean-data` does the same as part of its wider cleanup.

### What reproduces exactly, and what does not

The chunking table and the first three ablation arms are **deterministic**, so the checker
compares them at rounding tolerance: anything beyond half a unit in the last published
decimal is treated as a real discrepancy. Two things make that possible:

- The vector index is configured for **exhaustive** search (`indexing.hnsw_ef_search`)
  rather than ChromaDB's default approximate search, which removed the run-to-run
  disagreement described in CHANGELOG 1.5.0. This setting must exceed the largest
  collection's chunk count; indexing logs a warning if it stops doing so.
- **Every chunk now fits the embedder's window**, so nothing depends on where a truncation
  happens to land.

Three consecutive evaluation runs agree bit for bit on all three strategies.

The `+ LLM query rewriting` arm runs a language model, so it is only as reproducible as
that model is. It decodes greedily (`query_rewriting.temperature: 0.0`) and repeated local
runs now agree exactly, where at temperature 0.3 they had disagreed by up to 0.08 MRR,
which is comparable to the effect being measured. Those rows are still checked against a
wider tolerance, because another machine may pull a different build of llama3.2:3b:

| Tolerance | Value | Rationale |
|---|---|---|
| `LLM_MEAN_TOL` | 0.05 | Absorbs one or two questions changing outcome entirely, each being worth 0.029 of the mean. |
| `LLM_CI_TOL` | 0.10 | Percentile bootstrap bounds move roughly twice as much as the mean does. |

That still leaves the check with teeth: the full stack's reported loss against dense is
ΔNDCG@10 −0.115, and a ±0.05 band would fail loudly if that halved or reversed sign.

**Latency columns are deliberately not checked at all.** They are wall-clock measurements
of the machine that produced them, so on any other CPU they are expected to differ, and
checking them would guarantee a spurious failure.

## Limitations

Stated plainly, because they bound every number above:

- **One benchmark, one corpus.** 35 questions against a single library's documentation.
  Nothing here generalises to other corpora without re-measuring.
- **Document-level relevance labels.** A chunk counts as relevant if its source page is
  relevant, so the metrics cannot distinguish a chunk that answers the question from a
  chunk that merely comes from the right page.
- **Gold labels are hand curated** and may be incomplete. A correct document that nobody
  labelled counts as a miss.
- **Selection on the test set.** The shipped chunking strategy was chosen using the same
  questions that report its score, with no validation split.
- **No answer-quality metric.** Retrieval is measured; generated text is not. See below.
- **Latency figures are from one CPU** and are indicative only.

## Retired: LLM-as-judge

The project originally scored answer quality with the local LLM acting as a judge. It was
withdrawn in 1.3.0 because Llama 3.2 3B lacked the discriminative power for the job: it
scored answers 3.5 to 4.0 out of 5 more or less regardless of actual quality. Reporting a
metric that does not vary with the thing it claims to measure is worse than reporting no
metric, so the evaluation moved to retrieval metrics, which are objective and reproducible.

The module still ships, still imports, and is enabled with `evaluation.judge_answers: true`,
so it is maintained rather than abandoned. Two defects in it were fixed in 1.6.0, and both
illustrate the failure mode that makes a judge hard to trust in the first place:

- **An unreadable judgment became a neutral 3 out of 5.** The score parser tries four
  patterns and returned 3.0 when all four failed, which is the exact middle of the scale.
  That dragged every average toward the middle and, in the output, was indistinguishable
  from a genuine 3. It now returns nothing at all and keeps the raw response as its
  explanation, so a parse failure stays visible and diagnosable.
- **Aggregation had the mirror-image bug and crashed.** It tried to default a missing score
  to 0.0 with `.get("average_score", 0.0)`, but the key is always present and set to
  `None` when every criterion fails, so the default never applied and the `None` reached
  `sum()`. Unscored questions are now excluded and counted in `questions_scored` /
  `questions_unscored`, so the exclusion is visible. Averaging them as 0.0 would have been
  wrong even had it worked: a question the judge could not read is missing data, not a zero.

Neither defect would have surfaced as an error. The first would simply have flattened every
average toward the middle. A judge you cannot audit is a judge whose numbers you should not
publish, which is much the same reason this one was retired. `tests/test_llm_judge.py` is
the module's first test coverage, added in 1.6.0.

---

**See also:** [README](../README.md) for the headline results |
[DESIGN.md](../DESIGN.md) for the trade-off reasoning behind each component |
[CHANGELOG.md](../CHANGELOG.md) for the version history | [OPERATIONS.md](OPERATIONS.md)
for commands, configuration and troubleshooting
