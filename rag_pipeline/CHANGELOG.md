# Changelog

All notable changes to the RAG Pipeline project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.6.0] - 2026-07-26 (Chunk sizes in the units the embedder actually uses)

The pipeline sized chunks in words and the embedder measures tokens, so every
chunk it produced was larger than the embedder's window and the excess was
discarded before embedding, silently. Fixing that changed **every published
number**, reversed the chunking comparison's result, and reversed two shipped
defaults. It also turned out to be why fixed chunking had been winning.

### Fixed

- **The embedder discarded roughly half the text it indexed.** `Embedder` never
  set `max_seq_length`, so it inherited all-MiniLM-L6-v2's default of 256
  tokens. Measured against the 1.5.0 index: 90% of fixed chunks and 90% of
  semantic chunks were truncated, with a mean of 50% and 35% of each chunk
  respectively actually reaching the model. Nothing reported this; the only
  symptom was quietly worse retrieval. BM25 indexed the full text throughout, so
  keyword search could match content semantic search was structurally blind to.

- **Chunk sizes were approximated in words rather than counted in tokens.**
  `FixedSizeChunker` converted its token budget at a fixed 1 token = 0.75 words.
  The measured ratio on this corpus is 1.71 tokens per word, because identifiers
  like `sklearn.preprocessing.StandardScaler` split into many sub-word pieces. A
  chunk configured as 512 tokens therefore came out at about 607, against a
  window of 256. Semantic and hierarchical were configured in words outright, at
  1000 words ≈ 1710 tokens. All three now count with the embedding model's own
  tokeniser via the new `TokenCounter`, so a chunk configured at 256 tokens
  encodes to 256 tokens and nothing overflows.

- **The hierarchical chunker ignored its own size limit.** `_split_large_section`
  split oversized sections on blank lines, which the HTML parser strips during
  preprocessing, so a section with none left was emitted whole however large it
  was: the largest chunk in the corpus reached 12,943 tokens against a stated
  limit of 1000 words. Splitting now falls back to token boundaries when
  paragraph boundaries are unavailable, so the limit always holds.

- **`indexing.hnsw_ef_search` had silently stopped making search exhaustive.**
  It was set to 2000 in 1.5.0 to exceed the largest collection of 1,760 chunks,
  which is what made retrieval reproducible. Sizing chunks to the embedder
  tripled chunk counts to 4,667 for the largest collection, quietly returning
  the index to approximate search. Raised to 6000, and indexing now logs a
  warning if any collection outgrows it.

- **The query rewriter was not deterministic despite a config comment saying so.**
  It sampled at temperature 0.3, labelled "low temperature for deterministic
  rewrites"; repeated ablation runs disagreed by up to 0.08 MRR on that arm,
  comparable to the effect being measured. It now decodes greedily at
  temperature 0.0, and every ablation arm is exactly reproducible.

- **An unreadable LLM judgment became a neutral 3 out of 5.**
  `LLMJudge._parse_judgment` tries four patterns to find a score and returned
  3.0 when all four failed, which is the exact middle of the 1-5 scale. That
  dragged every average toward the middle and was indistinguishable in the
  output from a genuine 3. It now returns None, which the callers already
  excluded from their averages, and the raw response is kept as the explanation
  so a parse failure stays diagnosable.

- **`summarize_judgments` crashed on a question the judge could not score.** Its
  overall mean read `judgments[i].get("average_score", 0.0)`, but
  `judge_answer` always sets that key and uses None when every criterion fails,
  so the default never applied and `sum()` raised `TypeError`. Unscored
  questions are now excluded, and counted in new `questions_scored` /
  `questions_unscored` fields so the exclusion is visible rather than silent.
  Averaging them in as 0.0 would have been wrong even had it worked: a question
  the judge could not read is missing data, not a zero.

  Both of these are in retired code - LLM-as-judge was withdrawn in 1.3.0 and
  `evaluation.judge_answers` is off by default - but the module still ships and
  still imports, and both defects produce plausible numbers rather than errors.

### Changed

- **All published metrics.** Chunk boundaries changed, so every stored vector
  changed. Chunk counts went from 1712 / 791 / 1757 to 4088 / 4291 / 4667
  (fixed / semantic / hierarchical).

- **Semantic chunking now wins the comparison; fixed previously won.** Paired
  bootstrap against the 1.5.0 configuration: semantic gained Recall@5 +0.138
  [+0.02, +0.27] and Recall@10 +0.086 [+0.01, +0.19], while fixed lost MRR
  −0.086 [−0.16, −0.01] and NDCG@10 −0.055 [−0.11, −0.01]. **`retrieval.strategy`
  is now `semantic`.**

  The reason fixed had been winning is worth recording: with chunks at ~607
  tokens and a 256-token window, only each chunk's opening was embedded while
  the whole chunk was still returned. That is accidentally "small-to-big"
  retrieval - match on a small focused vector, return the larger passage around
  it - and fixed chunking benefited from it most. A 2026-07-23 note had guessed
  the opposite, that truncation was helping fixed *lose*; the measurement says
  fixed was winning partly *because* of it.

- **BM25 fusion and cross-encoder reranking are now off by default**
  (`retrieval.search_mode: semantic`, `reranking.enabled: false`). With chunks
  sized correctly, every step of the retrieval ladder measured negative. No
  single step's interval excludes zero, but they accumulate: the
  hybrid-plus-reranking path loses 0.052 Recall@10 [−0.105, −0.010] against
  plain dense retrieval, and the full stack loses 0.115 NDCG@10 [−0.218, −0.015].
  Median query latency drops from ~1s to 0.01s. All three components remain
  implemented, tested and reported in the ablation.

- **The ablation now reports cumulative comparisons, not only per-step deltas.**
  Reading the per-step rows alone would have justified keeping every component
  enabled, since none is individually significant. `hybrid_rerank - dense` and
  `full_stack - dense` were added because several small, individually
  inconclusive losses can still add up to a real one.

- **Config keys.** `chunking.strategies.semantic.max_chunk_size` and
  `.hierarchical.max_chunk_size` are renamed to `max_chunk_tokens`, because
  their unit changed from words to tokens. Renamed rather than reinterpreted so
  an old config fails loudly on the unknown-key check instead of silently
  meaning something different. `chunking.strategies.fixed.chunk_size` keeps its
  name: it always claimed to be tokens, and now is.

- The ablation's `full_default` arm is renamed `full_stack`, since it stopped
  being the default in 1.4.0. Its `--strategy` now defaults to
  `retrieval.strategy` rather than a hard-coded `fixed`, so the published
  ablation always describes the configuration that actually ships.

### Added

- `src/chunking/token_counter.py` - `TokenCounter`, which measures and splits
  text in the embedding model's own tokens. Splits are taken from the
  tokeniser's character offsets in one pass, pulled back to whitespace
  boundaries so a cut never lands inside a word, and verified against a
  re-tokenisation of the finished piece, because slicing by offset and
  re-tokenising the slice can disagree by a token or two.

- `embeddings.max_seq_length` config key, stated explicitly rather than
  inherited from the model, and validated against the model's architectural
  ceiling.

- **Config validation rejects any chunk size larger than
  `embeddings.max_seq_length`.** Nothing downstream can detect this: the
  embedder truncates without reporting it. Validation is the only place it can
  be caught, which is why it shipped undetected for five versions.

- `tests/test_token_counter.py` (12 tests) and chunking tests asserting no
  strategy can emit a chunk exceeding the window, including a regression test
  for the blank-line splitting bug.

- `tests/test_llm_judge.py` (17 tests), the module's first coverage: every score
  format it claims to parse, clamping, and both defects above. Verified against
  the pre-fix code, where 6 of them fail. Suite: 124 → 161 tests.

### Documentation

- **The README is now an overview rather than a manual: 803 lines to 429.** Two
  reference documents absorbed the detail, following the pattern `end2end_churn`
  already uses. The README keeps a complete, runnable command set: everything
  needed to install the project, query it three ways, compare all three chunking
  strategies, run both evaluations, reproduce and verify every published number,
  and tear the whole thing down again, with no other document required.
  - `docs/EVALUATION.md` - what each metric means in plain terms, the test set,
    the full chunking and ablation results including the per-step and cumulative
    delta tables, the reversal story in full, the rejected 512-token arm, a new
    failure analysis by question category and difficulty, the reproducibility
    protocol with both tolerance classes, and the limitations.
  - `docs/OPERATIONS.md` - platform-specific setup, the full command reference,
    the annotated configuration reference, how to run the tests, and all the
    troubleshooting.

  Nothing was dropped in the move. The README keeps every number a reader needs
  to judge the project (both headline tables, the two significant cumulative
  losses, the caveats about selection on the test set and about 35 questions),
  every command they need to run it, and a troubleshooting table covering the
  seven failures they are actually likely to hit. What moved out was reference
  material: exhaustive flag documentation, the full annotated config, the
  per-platform setup variants, and the long tail of troubleshooting.

- **New in the split, not merely relocated:** a failure analysis by question type.
  Troubleshooting questions score Recall@10 0.286 to 0.357 against 0.95 for
  how-to questions, and no chunking strategy rescues them, which is a more useful
  thing to know about this system than any aggregate. The per-category numbers
  were already generated in the evaluation report and had never been published.

- **`check_readme.py` now covers `docs/EVALUATION.md` as well**, so the numbers
  that moved out of the README are still verified: 116 checks became **172**. The
  chunking table and ablation arms appear in both files and both copies are
  checked, deliberately, because duplicated numbers are the kind that drift
  apart. Prose patterns are now matched with whitespace-insensitive regexes, so
  reflowing a paragraph no longer reports a missing claim.

- Fixed two broken README anchors (`#platform-specific-notes`, linked twice,
  named a section that did not exist) and one piece of stale advice (lowering
  `retrieval.min_similarity`, which already ships at 0.0). `DESIGN.md` and
  `ARCHITECTURE.md` still said "Version: 1.4"; both now say 1.6.0, and both point
  at the new documents.

### Measured and rejected

- **Raising the embedder's window to 512, its architectural maximum, instead of
  shrinking chunks.** This is the obvious fix and it is worse: fixed lost
  Recall@10 −0.062 [−0.13, −0.01] and Recall@20 −0.067 [−0.14, −0.01], semantic
  lost MRR −0.111 [−0.22, −0.00]. all-MiniLM-L6-v2 is *trained* at 256 tokens
  even though its position embeddings run to 512, and it mean-pools every token
  into one vector, so reading more of a chunk mostly dilutes its description.
  Recorded here because "we tried the obvious thing and measured it losing" is
  the part usually left out.

---

## [1.5.0] - 2026-07-25 (Evaluation correctness: unmatchable gold labels, and non-deterministic retrieval)

Every retrieval number in this project was previously understated, and none of
them were exactly reproducible. Both causes are fixed here, so **all published
metrics have changed**. The headline finding from 1.4.0 (LLM query rewriting
hurts ranking) survives unchanged and is slightly stronger.

### Fixed

- **24% of the evaluation's gold labels named documents that did not exist**,
  which capped the achievable recall at a mean of 0.757 and made a labelling
  error look like a retrieval failure. 17 of the 70 `relevant_doc_ids` in
  `data/evaluation/test_set.json` could never be matched by any system. Two
  independent causes:
  1. **Naming mismatch** (10 instances). The test set used an
     `api__sklearn_preprocessing_StandardScaler` form; the preprocessing stage
     emits `modules__generated__sklearn.preprocessing.StandardScaler`. Scoring
     is an exact set intersection, so these silently scored zero.
  2. **Pruned-away pages** (7 instances). `scripts/prune_sklearn_corpus.py`
     kept generated API pages for only five namespaces, but the test set asks
     about PCA, Pipeline, `make_pipeline` and ColumnTransformer, which live in
     `sklearn.decomposition`, `sklearn.pipeline` and `sklearn.compose`.

  Gold labels of the first kind were corrected. For the second, the prune rules
  were extended to keep those three namespaces (+26 pages, corpus 420 → 446
  HTML files, 416 → 442 processed). The expansion corrects the prune list to
  match its own stated intent: the dataset card describes the corpus as
  covering "core scikit-learn topics", and these are core topics, rather than
  being fitted to the answer key. One label, `modules__scaling_strategies`,
  referenced `computing/scaling_strategies.html`, a page the prune removes
  wholesale; it was dropped, leaving that question its other gold document.

  **Mean recall ceiling is now 1.000, up from 0.757.** The test set is versioned
  1.1 and records the change in its own metadata.

- **Retrieval was not deterministic.** Identical `make eval` runs disagreed:
  Recall@10 on the fixed strategy alternated between 0.7238 and 0.7524
  depending on nothing but index state. ChromaDB's HNSW is an *approximate*
  index, no search parameters were configured, and every collection here
  exceeds ChromaDB's `sync_threshold` of 1,000 vectors, so the graph re-syncs
  and borderline results reorder. One question (q026) sits exactly on the
  rank-10 boundary and flipped. `indexing.hnsw_ef_search` now sets `ef_search`
  above the largest collection (~1,760 chunks), making the search exhaustive;
  at this corpus size the cost is negligible. The fixed and semantic strategies
  are now bit-stable across runs. One residual wobble survives: hierarchical
  MRR varies by ~0.0003 between separate processes (observed 0.5749-0.5752),
  three orders of magnitude below any claim made from it, but enough to straddle
  a two-decimal rounding boundary, which is why the chunking table is published
  to three decimals. The distance space is deliberately left at ChromaDB's
  default `l2`, because `distance_to_similarity` converts l2 distances
  specifically.

- **`make test`, `make test-cov` and `make test-file` never worked.** They ran
  pytest inside the runtime image, which installs only `requirements.lock`;
  the test toolchain lives in `requirements-dev.txt`, which CI installs on the
  host. Added a `dev` Dockerfile stage (runtime image + dev requirements) and a
  `rag-pipeline-tests` Compose service behind a `dev` profile. It mounts the
  source rather than using the baked copy, so edits need no rebuild, and it does
  not depend on Ollama because the unit suite mocks the LLM.

- **Evaluation results were silently discarded.** `data/evaluation/` was not a
  mounted volume, so the evaluator and `scripts/ablation_eval.py` wrote their
  JSON and markdown artifacts inside the container, where `--rm` deleted them.
  Now mounted.

- Misleading log line: a question that retrieved chunks but skipped generation
  was reported as "No chunks retrieved".

### Changed

- **Answer generation during evaluation is now opt-in**
  (`evaluation.generate_answers`, default `false`; `evaluate --generate-answers`
  to enable). LLM-as-judge was retired in an earlier iteration, so nothing
  scored the generated text, yet producing it consumed roughly 95% of the
  evaluation runtime. A full three-strategy evaluation went from **~100 minutes
  to under 2 seconds**. Retrieval metrics are computed before generation and are
  unaffected.

- **All published metrics updated.** Chunking comparison, fixed strategy:
  Recall@10 0.51 → 0.724, MRR 0.51 → 0.639, NDCG@10 0.40 → 0.580. Fixed still
  wins every metric except Recall@20, where hierarchical now edges ahead (0.771
  vs 0.767).

- **The ablation's conclusions moved.** Query rewriting remains significantly
  harmful and is the only step whose CIs exclude zero (ΔMRR −0.243
  [−0.388, −0.091], ΔNDCG@10 −0.175 [−0.268, −0.079]), so it stays disabled by
  default. Cross-encoder reranking's apparent MRR gain has vanished: it was
  +0.080 [−0.025, +0.189], it is now +0.002 [−0.102, +0.102], for ~2s of CPU
  latency per query. Reranking remains enabled by default, but the README no
  longer claims a positive point estimate for it.

- The chunking table and the ablation's dense arm now agree exactly (0.724),
  where previously they differed (0.51 vs 0.54). The old explanation, that the
  index had been rebuilt between runs, was wrong: they were both measuring an
  approximate index whose results varied.

### Added

- `validate_test_set` now checks that every gold `doc_id` resolves to a document
  the preprocessing stage actually emitted, and `load_test_set` calls it and
  raises by default. The method previously existed but **had no callers**, so
  the test set was never validated at all.
- `tests/test_test_loader.py`: 11 tests, including
  `test_shipped_test_set_gold_ids_all_resolve`, a data-integrity guard against
  the committed test set. Unit suite: 113 → 124.
- `make ablation`, `make reproduce` and `make check-readme`, bringing this
  project in line with the reproduce/verify convention the other portfolio
  projects already follow. `scripts/check_readme.py` (stdlib only, no Docker)
  parses 98 published numbers out of README.md, DESIGN.md and the portfolio root
  README and compares each against the artifacts in
  `data/evaluation/results/`. Deterministic rows are checked at rounding
  tolerance; the LLM-dependent ablation arm gets an explicit wider tolerance
  (0.05 on means, 0.10 on CI bounds) because the query rewriter samples at
  temperature 0.3 and cannot reproduce exactly. Latency columns are not checked,
  being properties of the machine that measured them.
- **No generated results are tracked in git any more.** `data/evaluation/results/`
  is ignored wholesale, and the two previously-committed `ablation_2026-07-17.*`
  files were removed. Results are something you produce by running the project,
  not something shipped with it, which is how `demand_forecasting` and
  `causal_uplift` already work. `make check-readme` therefore runs after
  `make reproduce`, and reads the chunking numbers from the generated markdown
  report rather than the 202 KB JSON behind it.
  `make reproduce` overwrites them in place under a fixed date-stamped name,
  while plain `make eval` / `make ablation` keep writing date-and-time-stamped
  files so exploratory runs never clobber each other.
- `make clean-results` removes those accumulated ad-hoc runs, matching only the
  date-and-time filename pattern so the canonical artifacts can never be caught
  by it. Nothing previously cleaned them: `make clean-data` skipped
  `data/evaluation/results/` entirely, so every evaluation ever run was still on
  disk (~205 KB each). `clean-data` now depends on it.

---

## [1.4.0] - 2026-07-17 (Retrieval ablation; query rewriting off by default)

### Added

- `scripts/ablation_eval.py`: stepwise ablation of the default query path
  (dense → +BM25 fusion → +cross-encoder reranking → +LLM query rewriting) on
  the 35-question benchmark, fixed chunking, retrieval depth 20, with paired
  bootstrap 95% CIs (10,000 resamples, seed 42). Results and tables saved to
  `data/evaluation/results/` (generated, not tracked) and published in
  the README summary: the shipped pipeline's components are now measured, not
  just the chunking.
- Unit suite now at 113 tests (LLM calls mocked), run in a path-filtered
  GitHub Actions workflow on every push, installing from the pinned
  `requirements.lock`.

### Fixed

- `SemanticChunker` guarantees no emitted chunk exceeds the configured size
  limit (oversized units are split at word boundaries). Verified against a
  rebuilt index: the published retrieval metrics are unchanged.

### Changed

- **Query rewriting is disabled by default** (`query_rewriting.enabled:
  false`). The ablation measured it significantly harmful on this corpus
  (ΔMRR −0.274 [−0.419, −0.117] and ΔNDCG@10 −0.163 [−0.253, −0.068] on top
  of hybrid+rerank; the full previous default was significantly worse than
  plain dense retrieval on MRR) while adding ~1s latency per query. The 3B
  rewriter paraphrases away exact API tokens ("fit_transform",
  "GridSearchCV") that retrieval on technical documentation depends on. The
  component stays available via config; the code is unchanged.
- BM25 fusion and reranking remain enabled by default: both are within noise
  on this benchmark (reranking's point estimate positive on MRR/NDCG at
  ~1.9s CPU latency); the README documents that a dense-only configuration
  is defensible when latency matters.

---

## [1.3.0] - 2026-07-16 (Correctness hardening & claim hygiene)

### Added
- `config.yaml` is validated on load: unknown sections/keys and out-of-range
  values fail immediately with the offending key path.

### Fixed
- Hardened chunking, indexing, and evaluation edge cases, each covered by a
  regression test.

### Changed
- Package `__init__` files import lazily (PEP 562), so importing e.g.
  `src.evaluation.metrics` no longer pulls in sentence-transformers/ChromaDB.
- Query-rewrite cache uses LRU eviction (reads refresh recency).
- Test suite expanded to 111 tests (LLM calls mocked).

---

## [1.2.0] - 2025-12-05 (Advanced Retrieval Features)

### Added

**Hybrid Search with RRF:**
- Implemented Reciprocal Rank Fusion (RRF) combining BM25 keyword search with semantic embeddings
- BM25 index using rank-bm25 with Porter stemming and stopword removal
- Configurable alpha parameter for semantic/keyword balance (default: 0.7 = 70% semantic)
- Three search modes: `hybrid`, `semantic`, `keyword`
- New module: `src/retrieval/bm25_index.py` - BM25 inverted index implementation
- New module: `src/retrieval/hybrid_searcher.py` - RRF fusion logic

**Query Rewriting:**
- LLM-based query rewriting for improved retrieval quality
- Expands abbreviations (e.g., "PCA" → "Principal Component Analysis PCA")
- Adds scikit-learn synonyms and technical terms
- Removes conversational filler words
- LRU caching to avoid redundant LLM calls (configurable cache size: 128)
- Graceful fallback to original query on LLM failure
- New module: `src/retrieval/query_rewriter.py`

**Cross-Encoder Reranking:**
- Cross-encoder reranking using `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Over-fetches 50 candidates, reranks, returns top 10
- Lazy model loading to avoid startup overhead
- Graceful fallback if reranking fails
- New module: `src/retrieval/reranker.py`

**Benchmark Script:**
- Script to benchmark different overfetch_k values for reranking
- Measures latency vs quality trade-offs
- Usage: `make benchmark ARGS="--overfetch-values 30 50 60"`
- New script: `scripts/benchmark_overfetch.py`

**Unit Tests:**
- Added 75 new tests (93 total, up from 18)
  - `tests/test_hybrid_search.py` - BM25, RRF fusion, alpha weighting (24 tests)
  - `tests/test_query_rewriter.py` - LLM integration, caching, fallback (23 tests)
  - `tests/test_reranker.py` - Score reordering, fallback behavior (18 tests)
  - `tests/test_bm25_strategy_switching.py` - Strategy loading (10 tests)

### Changed
- `QueryProcessor` now integrates hybrid search, query rewriting, and reranking
- Makefile: `make query` now includes LLM generation by default
- Makefile: Added `make query-retrieve` for retrieval-only (no LLM)
- Makefile: Added `make benchmark` for reranking benchmarks
- Configuration: Added `query_rewriting` and `reranking` sections to config.yaml

### Configuration Options
```yaml
# Hybrid search
retrieval:
  search_mode: "hybrid"  # "semantic", "keyword", or "hybrid"
  hybrid_alpha: 0.7      # 1.0 = pure semantic, 0.0 = pure keyword
  rrf_k: 60              # RRF dampening factor

# Query rewriting
query_rewriting:
  enabled: true
  temperature: 0.3
  max_tokens: 100
  cache_size: 128

# Reranking
reranking:
  enabled: true
  model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  overfetch_k: 50
  final_top_k: 10
```

---

## [1.1.0] - 2025-10-21 (Portfolio Preparation)

### Added

**Unit Testing Infrastructure:**
- Created comprehensive test suite with 18 unit tests demonstrating testing patterns
  - `tests/test_config.py` - Configuration loading and path resolution (4 tests)
  - `tests/test_chunking.py` - Fixed and semantic chunking strategies (4 tests)  
  - `tests/test_metrics.py` - Recall@k, MRR, NDCG calculations (6 tests)
  - `tests/test_embedder.py` - Embedding generation with mocking (4 tests)
  - `tests/conftest.py` - Pytest fixtures for reusable test data
- Added `pytest>=7.4.0` and `pytest-cov>=4.1.0` to requirements.txt
- All tests run via Docker: `make test`, `make test-cov`, `make test-file F=<file>`
- Test coverage: 21% (focused on core components)

**Makefile Build System:**
- Added comprehensive `Makefile` with 30+ command shortcuts
  - Setup: `make setup`, `make build`, `make up`, `make down`
  - Testing: `make test`, `make test-cov`, `make test-file`
  - Operations: `make preprocess`, `make index`, `make query`, `make eval`
  - Utilities: `make status`, `make logs`, `make shell`
  - Cleanup: `make clean`, `make clean-data`, `make clean-all`
- Built-in help system: `make help` shows all commands with examples
- Cross-platform compatible (Linux, macOS, Windows with make installed)

**Windows Support:**
- Added `setup.ps1` PowerShell script for native Windows setup
- No Git Bash or WSL2 required (though still supported as alternative)
- Updated README with Windows-specific installation instructions
- All Docker commands work identically across platforms

**Documentation:**
- Consolidated documentation to four core files: `README.md`, `ARCHITECTURE.md`,
  `DESIGN.md`, and `CHANGELOG.md`.

### Changed
- README standardised on `make` commands, with expanded Windows and testing
  guidance.

### Notes
- This version focuses on portfolio presentation quality.
- The systematic evaluation framework (35 questions) remains the primary
  validation mechanism.
- Unit tests demonstrate patterns without being exhaustive (intentional for
  portfolio scope).

---

## [1.0.0] - 2025-10-21

### First complete release

All five build phases integrated into a working RAG system with systematic
retrieval evaluation.

---

## Iteration 5: Evaluation Framework - 2025-10-20

### Added
- **35-question curated test set** (`data/evaluation/test_set.json`)
  - 10 factual questions (e.g., "What does StandardScaler do?")
  - 10 how-to questions (e.g., "How do I use GridSearchCV?")
  - 8 comparison questions (e.g., "StandardScaler vs RobustScaler?")
  - 7 troubleshooting questions (e.g., "Why am I getting NaN values?")
- **Comprehensive retrieval metrics:**
  - Recall@k (k=5, 10, 20) - Coverage of relevant documents
  - MRR (Mean Reciprocal Rank) - Ranking quality
  - NDCG@k - Position-weighted relevance
  - Topic Coverage - Semantic keyword matching
- **Evaluation modules:**
  - `src/evaluation/evaluator.py` - Main orchestrator (511 lines)
  - `src/evaluation/metrics.py` - Metric implementations (272 lines)
  - `src/evaluation/llm_judge.py` - LLM-based judging (optional) (518 lines)
  - `src/evaluation/test_loader.py` - Test set loading (105 lines)
  - `src/evaluation/results_analyzer.py` - Statistical analysis (181 lines)
- **CLI command:** `evaluate --strategy STRAT --max-questions N --no-judge --report`
- **Analysis notebook:** `notebooks/evaluation_analysis.ipynb`

### Results
- **Winner: Fixed chunking**
  - Recall@10: **0.51** (best)
  - MRR: **0.51** (best)
  - NDCG@10: **0.40** (best)
- Semantic: Recall@10: 0.46, MRR: 0.48, NDCG@10: 0.36
- Hierarchical: Recall@10: 0.50, MRR: 0.47, NDCG@10: 0.37
- All strategies achieve 90%+ topic coverage
- Scope: strategies compared under plain semantic retrieval (no hybrid
  BM25, query rewriting, or reranking) to isolate the chunking variable

### Changed
- **Critical design decision:** Pivoted from LLM-based answer judging to retrieval-focused evaluation
  - Reason: Llama 3.2 3B lacked discriminative capability (scores 3.5-4.0 for all answers)
  - Solution: Focus on objective retrieval metrics
  - Impact: More reliable and reproducible evaluation
- Set `evaluation.judge_answers: false` in config (by design)

---

## Iteration 4: Answer Generation & Docker - 2025-10-19

### Added
- **LLM integration** via Ollama
  - `src/generation/llm_client.py` - Ollama API client (210 lines)
  - `src/generation/prompt_builder.py` - RAG prompt templates (180 lines)
  - `src/generation/answer_generator.py` - Generation pipeline (200 lines)
- **Multi-container Docker setup:**
  - Ollama service (separate container)
  - RAG pipeline service
  - Healthchecks for service dependencies
  - Named volumes for model persistence
- **Automated setup script:** `setup.sh` (75 lines)
  - One-command deployment: Build → Start Ollama → Download model → Preprocess → Index
- **CLI flag:** `--generate` for LLM-powered answers
- **Answer features:**
  - Natural language generation
  - Inline citations [1][2][3]
  - Source attribution
  - Metadata (timing, tokens, model info)

### Changed
- Ollama runs as Docker service (no manual installation)
- File permissions fixed (no root-owned files)
- Updated `config/config.yaml` with generation settings
- Modified `docker-compose.yml` for multi-service orchestration

---

## Iteration 3: Query & Retrieval - 2025-10-18

### Added
- **Query processing infrastructure:**
  - `src/retrieval/query_processor.py` - Complete query pipeline (440 lines)
  - Natural language query input
  - Query embedding generation
  - Vector similarity search
  - Result merging across strategies
  - Deduplication by doc_id
- **CLI command:** `query "QUESTION" --strategy STRAT --top-k N --show-content --output FILE`
- **Result formatting:**
  - Rich console output with similarity scores
  - JSON export support
  - Configurable content display (excerpts vs full)
- **Multi-strategy querying:**
  - Query single strategy: `fixed`, `semantic`, `hierarchical`
  - Query all strategies: `all` (with merging)
  - Merge strategies: `interleave` or `top_scores`

### Changed
- Updated `config/config.yaml` with retrieval settings
- Enhanced `main.py` with query command

---

## Iteration 2: Chunking & Indexing - 2025-10-17

### Added
- **Three chunking strategies:**
  - `src/chunking/fixed_chunker.py` - Fixed-size (512 tokens, 50 overlap)
  - `src/chunking/semantic_chunker.py` - Sentence/paragraph boundaries
  - `src/chunking/hierarchical_chunker.py` - Document structure-aware
  - `src/chunking/base_chunker.py` - Abstract base class
- **Embedding generation:**
  - `src/retrieval/embedder.py` - sentence-transformers wrapper (140 lines)
  - Model: `all-MiniLM-L6-v2` (384 dimensions)
  - Batch processing (32 chunks at a time)
- **Vector storage:**
  - `src/retrieval/vector_store.py` - ChromaDB wrapper (180 lines)
  - 3 separate collections (fixed, semantic, hierarchical)
  - Persistent storage in `data/vector_store/`
- **Indexing orchestration:**
  - `src/retrieval/indexer.py` - Build vector indices (250 lines)
  - State tracking for indexing (avoid re-indexing)
  - Validation with exact count checks
- **CLI command:** `index --strategy STRAT --force`

### Results
- Fixed: 1595 chunks, ~384 words each
- Semantic: 736 chunks, ~1000 words each
- Hierarchical: 1675 chunks, variable size
- Total: 4006 chunks across all strategies
- Vector store: ~86 MB

### Changed
- Updated `config/config.yaml` with chunking and embedding settings
- Enhanced `main.py` with index command

---

## Iteration 1: Foundation & Preprocessing - 2025-10-16

### Added
- **Project structure:**
  - Created `src/` directory with module organization
  - Created `config/`, `data/`, `logs/`, `scripts/` directories
- **Configuration system:**
  - `src/utils/config.py` - YAML-based config loading (114 lines)
  - `config/config.yaml` - Centralized configuration
  - Dot-notation access: `config.get('paths.corpus_root')`
  - Automatic path resolution
- **Logging infrastructure:**
  - `src/utils/logger.py` - Structured logging (63 lines)
  - Console + file output
  - Per-module loggers
- **HTML preprocessing:**
  - `src/preprocessing/html_parser.py` - BeautifulSoup-based parsing (229 lines)
  - `src/preprocessing/corpus_processor.py` - Pipeline orchestration (240 lines)
  - Extracts clean content from HTML
  - Classifies document types (api, guide, example, other)
  - Preserves section structure
- **State management:**
  - JSON state files in `data/state/`
  - Idempotent operations (safe to re-run)
  - `--force` flag to override
- **CLI interface:**
  - `main.py` - argparse-based CLI (201 lines)
  - Command: `preprocess --force`
- **Corpus pruning:**
  - `scripts/prune_sklearn_corpus.py` - Reduce corpus to core topics (273 lines)

### Results
- 416 documents processed
  - API: 251 files (60.3%)
  - Guides: 46 files (11.1%)
  - Examples: 82 files (19.7%)
  - Other: 37 files (8.9%)
- Output: ~4 MB JSON files in `data/processed/`
- Processing time: ~35 seconds (first run), <1 second (cached)

---

## [0.0.1] - 2025-10-15 - Initial Setup

### Added
- Basic project structure
- Docker configuration (Dockerfile, docker-compose.yml)
- Requirements file (requirements.txt)
- Helper scripts (setup.sh, scripts/clean.sh)
- Git configuration (.gitignore)

---

## Version History Summary

| Version | Date | Milestone |
|---------|------|-----------|
| 1.4.0 | 2026-07-17 | Retrieval ablation; query rewriting off by default |
| 1.3.0 | 2026-07-16 | Correctness hardening & claim hygiene |
| 1.2.0 | 2025-12-05 | Advanced retrieval (hybrid, rewriting, reranking) |
| 1.1.0 | 2025-10-21 | Portfolio preparation (tests, Makefile, Windows) |
| 1.0.0 | 2025-10-21 | First complete release (all five build phases) |
| 0.5.0 | 2025-10-20 | Iteration 5: Evaluation framework |
| 0.4.0 | 2025-10-19 | Iteration 4: Answer generation & Docker |
| 0.3.0 | 2025-10-18 | Iteration 3: Query & retrieval |
| 0.2.0 | 2025-10-17 | Iteration 2: Chunking & indexing |
| 0.1.0 | 2025-10-16 | Iteration 1: Foundation & preprocessing |
| 0.0.1 | 2025-10-15 | Initial setup |

---

## Notes

- See [ARCHITECTURE.md](ARCHITECTURE.md) for the technical architecture.
- See [DESIGN.md](DESIGN.md) for design decisions and trade-offs.
- See [README.md](README.md) for quick start and usage.

---

**Maintained by:** Mikkel Nielsen  
**Repository:** https://github.com/Medesen/portfolio  
**License:** MIT (see LICENSE file)

