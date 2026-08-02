# RAG Pipeline - Retrieval System with Systematic Evaluation

A RAG (Retrieval-Augmented Generation) system built to compare chunking strategies for
technical documentation Q&A. I implemented three chunking approaches (fixed, semantic,
hierarchical) and evaluated them with standard information retrieval metrics across 35 test
questions, then ablated every optional component to see whether it earned its keep. None of
them did, and all three are now off by default. The system runs entirely locally using
Docker, with no API keys required.

## Summary

**Domain:** Technical documentation Q&A (scikit-learn docs)  
**Corpus:** 446 HTML documents from scikit-learn 1.7.2 (442 processed)  
**Implementation:** Three chunking strategies with comparative evaluation  
**Key Finding:** Semantic chunking achieved the highest retrieval performance (Recall@10: 0.76, MRR: 0.62)  
**Tech Stack:** ChromaDB, sentence-transformers, BM25, Ollama (Llama 3.2), Docker  
**Setup Time:** About 10 minutes for the complete environment  
**Shipped retrieval path:** Dense semantic-only. Hybrid BM25 fusion, cross-encoder reranking and LLM query rewriting are all implemented, measured, and off by default because the measurements did not support them  
**Verification:** `make check-readme` re-checks every number below against freshly generated results

**Chunking comparison** (semantic retrieval only, so this isolates chunking):

| Strategy | Recall@5 | Recall@10 | Recall@20 | MRR | NDCG@10 |
|----------|----------|-----------|-----------|-----|---------|
| Fixed | 0.633 | 0.714 | 0.743 | 0.553 | 0.525 |
| Semantic | **0.686** | **0.757** | **0.767** | **0.622** | **0.593** |
| Hierarchical | 0.619 | 0.714 | 0.729 | 0.606 | 0.567 |

Semantic chunking wins on every metric, so it is the shipped default. This is selection on
the same 35 questions the table reports, with no separate validation set, so read it as
"best of three, measured here" rather than as a tuned optimum. With 35 questions a single
borderline question moves Recall@10 by about 0.03, so treat small gaps as directional.

**This ranking reversed in 1.6.0, and the reason is worth stating.** Fixed chunking led
every earlier version of this table, partly for a reason that had nothing to do with
chunking: chunk sizes were specified in words while the embedder measures tokens, so a
"512-token" chunk was really about 607 tokens against an embedder window of 256. Only the
opening of each chunk was ever embedded, while the whole chunk was still returned. That is
accidentally a known technique, matching on a small focused vector and returning the larger
passage around it, and fixed chunking benefited from it most. Sizing chunks to the embedder
removed the accident and the ordering changed. Full account in
[docs/EVALUATION.md](docs/EVALUATION.md#why-the-chunking-ranking-reversed-in-160).

### What do the other components contribute?

Dense retrieval can be layered with BM25 keyword fusion, cross-encoder reranking and LLM
query rewriting. I ablated each stepwise on the same 35 questions, with 95% confidence
intervals from 10,000 paired bootstrap resamples:

| Configuration | Recall@10 | MRR | NDCG@10 | Median latency |
|---|---|---|---|---|
| Dense semantic-only (shipped default) | 0.757 [0.638, 0.867] | 0.622 [0.503, 0.740] | 0.593 [0.492, 0.688] | 0.01s |
| + BM25 fusion (RRF) | 0.733 [0.614, 0.848] | 0.584 [0.466, 0.707] | 0.548 [0.450, 0.647] | 0.02s |
| + cross-encoder reranking | 0.705 [0.586, 0.814] | 0.572 [0.454, 0.689] | 0.536 [0.439, 0.630] | 0.99s |
| + LLM query rewriting | 0.686 [0.567, 0.800] | 0.502 [0.381, 0.630] | 0.478 [0.380, 0.579] | 2.29s |

- **Every elaboration made retrieval worse on this corpus.** No single step is individually
  significant, but they all lean the same way and they accumulate: the hybrid-plus-reranking
  path loses 0.052 Recall@10 against dense alone, and the full stack loses 0.115 NDCG@10,
  both with intervals that exclude zero. **BM25 fusion and reranking are therefore off by
  default**, which also takes a query from about a second to a hundredth of one.
- **Reporting the cumulative comparison is the point.** Reading only the per-step deltas
  would have justified keeping everything switched on, because not one of them clears zero
  on its own. Several small, individually inconclusive losses can still add up to a real
  one, and a ladder of measurements only shows that if you compare its ends.
- **This is not a claim that hybrid search and reranking do not work.** It is a claim that
  on 442 documents of one library's API reference, with 35 questions, they do not earn their
  cost. All three components stay implemented, tested and measured, which is more useful to
  be able to show than either leaving them on unexamined or never building them.

Per-step and cumulative delta tables, the mechanism behind each result, the failure
analysis by question type, and the full list of limitations are in
[docs/EVALUATION.md](docs/EVALUATION.md).

---

## Quick Start (10 Minutes)

### Prerequisites

- **Docker Desktop** with Docker Compose V2 (`docker compose`, not `docker-compose`)
  ([Get Docker](https://docs.docker.com/get-docker/))
- 4 CPU cores; **8 GB RAM** free (12 GB is more comfortable on the first run); ~10 GB disk
  (2 GB language model, plus images and data)
- No API keys, no accounts, no data downloads: the corpus is bundled
- No GPU required or used: every number here is produced on CPU
- This project runs exclusively via Docker, so no Python, pip or conda setup is needed

### One-Command Setup

```bash
git clone https://github.com/Medesen/portfolio.git
cd portfolio/rag_pipeline

make setup        # Linux/macOS/WSL2/Git Bash
.\setup.ps1       # Windows PowerShell
```

Setup builds the containers (2 to 3 min), starts Ollama, downloads llama3.2:3b (~2 GB),
preprocesses 446 documents (~30 s), and builds the vector indices for all three strategies
(~90 s). It records its progress in `data/state/`, so re-running it skips finished steps.

**Windows:** `make` is not installed by default. Either `choco install make` and use the
commands below as written, or use Git Bash/WSL2 where `make` already works, or run
`.\setup.ps1` and then substitute the Docker commands the Makefile wraps (for example
`docker compose run --rm rag-pipeline query "..."` for `make query Q="..."`).

### Try It Out

```bash
# Ask it something. The first form retrieves and then writes an answer with the
# LLM; the second skips generation, which is faster and shows you what retrieval
# actually returned.
make query Q="How do I use StandardScaler?"
make query-retrieve Q="What is PCA?"
make query-retrieve Q="What is PCA?" ARGS="--show-content"   # print the chunk text

# See the thing this project is actually about: the same question answered from
# three different chunkings of the same corpus.
make query-retrieve Q="How do I handle missing values?" ARGS="--strategy semantic"
make query-retrieve Q="How do I handle missing values?" ARGS="--strategy fixed"
make query-retrieve Q="How do I handle missing values?" ARGS="--strategy hierarchical"

# And the components that measured negative, still available as flags.
make query-retrieve Q="fit_transform preprocessing" ARGS="--search-mode hybrid"
make query-retrieve Q="fit_transform" ARGS="--search-mode keyword"    # BM25 only
make query-retrieve Q="feature scaling" ARGS="--search-mode hybrid --alpha 0.5"
# Save a result to JSON. Note the path: data/evaluation is mounted, so the file
# appears on your machine. A bare filename would be written inside the container
# and lost when it exits.
make query Q="cross-validation" ARGS="--top-k 5 --output data/evaluation/results/my_query.json"

# Evaluation
make eval           # chunking comparison, 35 questions, all metrics (~2 s)
make eval-quick     # same on 5 questions, for a smoke test
make ablation       # the 4-arm component ablation with bootstrap CIs (~5 min)
make benchmark      # reranking overfetch sweep: latency against quality
make test           # the 161 unit tests
make test-cov       # tests with a coverage report

# Reproduce and verify every number published on this page
make reproduce      # regenerate both result artifacts (~5 min)
make check-readme   # check 172 published numbers against them

# Housekeeping
make status         # what is running, what is indexed, what is on disk
make logs           # Ollama service logs
make shell          # a shell inside the container
make preprocess     # re-run preprocessing only
make index          # rebuild the vector indices only
make preprocess-force / make index-force   # same, ignoring the cached state
make help           # every target, straight from the Makefile

# Stop and clean up
make down           # stop the services, keep all data
make clean-data     # remove generated data, keep the corpus and the images
make clean-all      # remove everything, including the downloaded model
```

Every one of these works immediately after `make setup`, with no other setup step and no
network access beyond the model download. Fuller reference, including all flags and the
non-obvious `ARGS` combinations, is in
[docs/OPERATIONS.md](docs/OPERATIONS.md#command-reference).

---

## What This Project Demonstrates

The pipeline separates preprocessing, chunking, retrieval, evaluation and generation into
distinct modules behind clear interfaces (an abstract `BaseChunker`, an injected
`TokenCounter`, a config object resolved from one YAML file). Functions carry type hints,
dependencies are injected so components can be tested in isolation, and state tracking in
JSON lets a repeat run skip work it has already done.

The evaluation is the part I would want to be judged on. It reports five retrieval metrics
rather than one, uses paired bootstrap confidence intervals for every component claim,
publishes the arms that lost as well as the arm that won, and ships a script that re-derives
all 172 published numbers from freshly generated results so a reader never has to take a
number on trust.

Deployment is Docker Compose orchestrating Ollama and the pipeline, with no external API
dependency. Python dependencies are pinned in `requirements.lock` and service images are
version-pinned, so the environment is reproducible; the retrieval metrics are deterministic,
though the LLM's generated answer *text* is not. The unit suite runs in CI on every push via
a path-filtered GitHub Actions workflow.

### Key Technical Decisions

**Chunk sizes counted in the embedding model's own tokens.** All three strategies size
chunks with the embedder's tokeniser, so a chunk configured at 256 tokens is 256 tokens.
That sounds too obvious to mention and was not true until 1.6.0, when it turned out roughly
half of all indexed text was being silently discarded before embedding. Configuration
validation now rejects any chunk size larger than `embeddings.max_seq_length`, because
nothing downstream can detect the problem: the embedder truncates without reporting it.

**Measure before shipping, and keep the losers.** Semantic chunking ships because it won on
five metrics. Reranking and BM25 fusion do not ship, because the cumulative measurement went
the wrong way. Raising the embedder window to 512 was rejected because it measured
significantly worse than shrinking chunks, even though it is the obvious fix. All of it is
recorded, including the reasoning that turned out to be wrong.

**Three optional components, all built properly, all switched off.** Each is a real
implementation rather than a stub, which is what makes the measurements above worth
anything, and each remains available as a flag:

- **Hybrid search** fuses BM25 keyword search with semantic embeddings by Reciprocal Rank
  Fusion, with Porter stemming and stopword removal on the keyword side, to address pure
  semantic search's weakness on exact technical terms like `fit_transform`. `hybrid_alpha`
  controls the balance. Try it with `--search-mode hybrid`.
- **Cross-encoder reranking** over-fetches about 50 candidates, then scores each
  query-document pair jointly with ms-marco-MiniLM-L-6-v2, which is more accurate than
  comparing independently-produced vectors but costs about a second per query on CPU. The
  model is lazy-loaded on first use.
- **LLM query rewriting** expands abbreviations, clarifies ambiguous phrasing and strips
  filler, with caching and graceful fallback to the original query. It is the clearest
  failure of the three: a 3B rewriter paraphrases away the exact API names that retrieval on
  technical documentation depends on.

**Local LLM over a cloud API.** Ollama with Llama 3.2 3B means slower inference and lower
answer quality than a hosted frontier model, but no API keys, no cost, and an environment
anyone can clone and run. For a portfolio project, reproducibility beats answer quality.

**Retrieval metrics over LLM-as-judge.** I implemented LLM-as-judge for answer quality
first, then withdrew it: Llama 3.2 3B scored answers 3.5 to 4.0 out of 5 regardless of
actual quality. A metric that does not vary with what it claims to measure is worse than no
metric. The module still ships and is maintained; see
[docs/EVALUATION.md](docs/EVALUATION.md#retired-llm-as-judge).

---

## Reproducing the published numbers

No generated results are shipped in this repository. What is shipped instead is a command
that checks every published number against results *you* generate:

```bash
make setup          # once
make reproduce      # regenerate both result artifacts (~5 min, mostly the ablation)
make check-readme   # verify 172 published numbers against them
```

`make check-readme` runs after `make reproduce`, because there is nothing to check against
until then. That is deliberate: a results file committed to the repository would prove
nothing anyway, since whoever committed it could have edited it. The checker is stdlib-only,
so it needs neither Docker nor the project's dependencies (`python3 scripts/check_readme.py`),
and it covers this README, `docs/EVALUATION.md`, the two figures quoted in DESIGN.md, and
the RAG numbers on the portfolio root README.

Deterministic rows are checked at rounding tolerance; the one arm that runs a language model
is checked against a wider band, which is still far tighter than the effect being claimed.
The reasoning behind both tolerances is in
[docs/EVALUATION.md](docs/EVALUATION.md#what-reproduces-exactly-and-what-does-not).

---

## Testing

161 unit tests covering configuration loading and cross-section validation, all three
chunking strategies, token counting, evaluation metrics, the embedder, hybrid search (BM25,
RRF fusion, alpha weighting), query rewriting (LLM integration, caching, fallback),
cross-encoder reranking, answer judging, and test-set validation. The 35-question evaluation
framework is the primary end-to-end check.

Two of these tests are worth calling out, because both pin defects that had shipped:

- `test_shipped_test_set_gold_ids_all_resolve` asserts that every gold document ID in the
  evaluation set names a document preprocessing actually emits. An ID that resolves to
  nothing cannot be retrieved by any system, so it silently caps achievable recall and makes
  a labelling error look like a model failure. That shipped once (CHANGELOG 1.5.0).
- A parametrised invariant asserts that **no chunking strategy can emit a chunk larger than
  the embedder's window**, which is the defect that made 1.6.0 necessary.

```bash
make test          # all tests
make test-cov      # with coverage
make test-file F=test_chunking.py
```

Tests run in the `rag-pipeline-tests` service, which mounts source rather than using the
copy baked into the image, so code edits need no rebuild. It sits behind the `dev` Compose
profile. Details, including why testing is Docker-only, are in
[docs/OPERATIONS.md](docs/OPERATIONS.md#running-the-tests).

**Production considerations:** this suite demonstrates patterns but is not exhaustive. For
production I would add integration tests, performance tests, and broader edge-case coverage.

---

## Project Structure

```
rag_pipeline/
├── src/
│   ├── preprocessing/   # HTML → JSON extraction
│   ├── chunking/        # 3 strategies + TokenCounter (sizes in embedder tokens)
│   ├── retrieval/       # Embedder, ChromaDB store, BM25, hybrid fusion, reranker
│   ├── generation/      # Ollama client, RAG prompt building
│   ├── evaluation/      # IR metrics, test-set loader, LLM judge (retired)
│   └── utils/           # Config loading and validation, logging
├── data/
│   ├── corpus/          # scikit-learn HTML docs (446 files, tracked)
│   ├── evaluation/      # Test set (35 Q&A pairs, tracked); results (generated)
│   ├── processed/       # Generated JSON (gitignored)
│   ├── state/           # Preprocessing/indexing state (gitignored)
│   └── vector_store/    # ChromaDB indices (gitignored)
├── config/config.yaml   # All parameters, validated on load
├── docs/                # EVALUATION.md (method + full results), OPERATIONS.md
├── scripts/             # ablation_eval.py, check_readme.py, corpus pruning
├── tests/               # 161 unit tests
├── main.py              # CLI entry point
└── Dockerfile, docker-compose.yml, Makefile, setup.sh, setup.ps1
```

---

## Domain and Dataset

Scikit-learn 1.7.2 documentation: **446 HTML documents**, 442 of which yield usable text
(4 are skipped for having under 50 characters of extractable content). Composition of the
442: API reference 277 (62.7%), example notebooks 82 (18.6%), user guides 46 (10.4%), other
37 (8.4%).

Downloaded from [scikit-learn.org](https://scikit-learn.org/dev/versions.html) as a
documentation ZIP and pruned; the corpus is included in the repository for reproducibility.
Source, licence (BSD 3-Clause) and the exact pruning performed are recorded in the
[dataset card](data/corpus/scikit-learn-1.7.2-docs/DATASET_CARD.md).

---

## Configuration

Everything is in `config/config.yaml`, validated on load so a typo fails with a message
naming the key rather than being silently ignored. An excerpt of the settings that most
affect behaviour, abbreviated for readability rather than meant for copying:

```yaml
chunking:
  strategies:
    semantic: { enabled: true, max_chunk_tokens: 256 }   # sizes are in embedder tokens
embeddings:
  model: "all-MiniLM-L6-v2"
  max_seq_length: 256      # the model's window; chunks may not exceed it
retrieval:
  strategy: "semantic"     # or "fixed", "hierarchical"
  search_mode: "semantic"  # or "hybrid", "keyword"
reranking:
  enabled: false           # measured slightly negative here, and costs ~1s/query
```

Chunking strategy and search mode are overridable per query with `--strategy` and
`--search-mode`, so trying those needs no config edit. Reranking and query rewriting have no
CLI flag: to try them, set `reranking.enabled: true` or `query_rewriting.enabled: true`, then
`docker compose build rag-pipeline` so the container picks the change up.

Full annotated reference, including how to swap the embedding or language model:
[docs/OPERATIONS.md](docs/OPERATIONS.md#configuration-reference).

---

## Documentation

| File | Contents |
|---|---|
| [docs/EVALUATION.md](docs/EVALUATION.md) | Metrics explained, test set, full results, failure analysis, reproducibility protocol, limitations |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Command reference, configuration reference, platform setup, troubleshooting |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design, data flow, Docker and storage architecture |
| [DESIGN.md](DESIGN.md) | Design principles and trade-off analysis, including what would change for production |
| [CHANGELOG.md](CHANGELOG.md) | Version history, and the reasoning behind each iteration |
| [LICENSE](LICENSE) | MIT licence, plus third-party component notes |

---

## Troubleshooting

Everything you are likely to hit while running this, with the fix:

| Symptom | Fix |
|---|---|
| `permission denied ... /var/run/docker.sock` (Linux) | `sudo usermod -aG docker $USER`, then log out and back in (or `newgrp docker`). Do not use `sudo make setup`: generated files end up owned by root and every later command needs sudo too. |
| `docker compose: command not found` | You have Compose V1. Upgrade, or `sed -i 's/docker compose/docker-compose/g' Makefile`. |
| `Cannot connect to Ollama` | `docker compose ps` (ollama should be "healthy"), then `docker compose restart ollama`. `docker compose exec ollama ollama list` confirms the model downloaded. |
| `No indexed strategies found` | The indices are not built yet: `make index` (~90 s). |
| Generation takes 2 to 3 seconds | Normal on CPU for a 3B model. Retrieval-only queries (`make query-retrieve`) are near-instant. |
| Out of disk space | `docker system prune -a` usually frees several GB. |
| **I edited a file and nothing changed** | The image bakes source in with `COPY . .`, and the mounts cover generated data only. Edits to `config/`, `src/`, `scripts/`, `main.py` or `data/corpus/` need `docker compose build rag-pipeline`. Tests are the exception: that service mounts source. |

The longer list, covering port conflicts, volume ownership on Linux, and pytest invocation,
is in [docs/OPERATIONS.md](docs/OPERATIONS.md#troubleshooting-docker).

---

## Frequently Asked Questions

**How did you validate the evaluation metrics?** I implemented the standard IR metrics
(Recall@k, MRR, NDCG) following the literature and ran them against 35 curated questions
with known relevant documents. Semantic chunking won with Recall@10 of 0.76, MRR of 0.62,
and NDCG@10 of 0.59. Honest caveats: the chunking comparison carries no significance testing
and the gaps are small (0.76 vs 0.71 Recall@10 against semantic and fixed), so that ranking
is directional rather than proof. The component ablation *does* use paired bootstrap
intervals, and the difference in rigour between the two is deliberate.

**Why a local LLM instead of OpenAI?** Reproducibility (anyone can clone and run without
API keys), zero cost, and privacy. For production I would use a hosted model for answer
quality, but for a portfolio project a reviewer being able to run the thing matters more.

**What would you change for production?** Replace ChromaDB with a managed vector database,
use a hosted LLM, add monitoring and alerting, a caching layer, authentication and rate
limiting, and expand integration and performance test coverage. Reasoning for each is in
[DESIGN.md](DESIGN.md#what-would-change-for-production).

**Where do the numbers on this page come from?** Every retrieval metric here is re-derived
from artifacts you generate yourself with `make reproduce`, then compared against this page
by `make check-readme`, which fails loudly on any drift. Latency figures are from one CPU
and are indicative only; corpus and test counts come from the pipeline's own output.

**Can I point this at my own corpus?** Yes, with four caveats about the HTML parser and the
test set: see
[docs/OPERATIONS.md](docs/OPERATIONS.md#a-different-corpus).

---

## Licence

MIT. See [LICENSE](LICENSE) for details, including third-party component notes. The
repository-wide [LICENSE](../LICENSE) applies the same terms. The bundled scikit-learn
documentation is BSD 3-Clause and carries its own terms.

**Dataset source:** [scikit-learn.org](https://scikit-learn.org/dev/versions.html) (1.7.2
stable) | **Part of:** [ML Portfolio](../) | **Docker support:** Linux, macOS, Windows
