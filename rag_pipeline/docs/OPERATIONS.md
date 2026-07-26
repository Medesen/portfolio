# Operations: commands, configuration, and troubleshooting

Everything needed to run, configure and debug the pipeline. The README covers the quick
start and the results; this file is the reference you come back to.

- [Platform-specific setup](#platform-specific-setup)
- [Command reference](#command-reference)
- [Configuration reference](#configuration-reference)
- [Running the tests](#running-the-tests)
- [Troubleshooting: Docker](#troubleshooting-docker)
- [Troubleshooting: the application](#troubleshooting-the-application)
- [Swapping the models or the corpus](#swapping-the-models-or-the-corpus)

---

## Platform-specific setup

Docker Desktop works on all three platforms, so the pipeline itself behaves identically.
The only real difference is whether `make` is available.

**Requirements:** Docker Desktop with **Compose V2** (the `docker compose` command, no
hyphen); 4 CPU cores; 8 GB RAM (12 GB is more comfortable on the first run); about 10 GB
free disk (2 GB language model, plus data and images).

### What `make setup` does, and how long each step takes

`setup.sh` announces each step as it runs. Rough timings on a 4-core CPU, so you can tell
the difference between slow and stuck:

| Step | Time |
|---|---|
| 1. Build Docker containers | 2 to 3 min |
| 2. Start the Ollama service | seconds |
| 3. Download llama3.2:3b (~2 GB) | depends on your connection |
| 4. Preprocess 446 documents | ~30 s |
| 5. Build vector indices for all three strategies | ~90 s |

Steps 4 and 5 record their completion in `data/state/`, so a repeat `make setup` skips them.
Use `make preprocess-force` / `make index-force` to override that.

### Windows

`make` is not installed by default. Three options, any of which works:

1. **Install make:** `choco install make`, then follow the README quick start as written.
2. **Use the PowerShell setup script:** `.\setup.ps1` performs the same steps as
   `make setup`. Afterwards, use the underlying Docker commands directly, for example
   `docker compose run --rm rag-pipeline query "..."` in place of `make query Q="..."`.
   The Makefile is the reference for what each target actually runs.
3. **Use Git Bash or WSL2,** where `make` is available and every command in the README
   works unchanged.

Also ensure Docker Desktop is using the **WSL2 backend** rather than Hyper-V.

### macOS and Linux

Both ship with `make`, so no extra setup is needed. On Linux, note that your user must be
in the `docker` group; see
[permission denied on the Docker socket](#setup-fails-with-permission-denied-while-trying-to-connect-to-the-docker-daemon-socket-linux)
below, and do not work around it with `sudo`.

### Compose V1 instead of V2

If a command fails with `docker compose: command not found` or
`docker: 'compose' is not a docker command`, you have Compose V1 (the hyphenated
`docker-compose`). Upgrading is the better fix
([instructions](https://docs.docker.com/compose/install/)), but the Makefile can be
rewritten in place:

```bash
sed -i 's/docker compose/docker-compose/g' Makefile
make setup
```

Remember to use `docker-compose` for any direct commands afterwards as well.

---

## Command reference

`make help` prints this list from the Makefile itself, which is the authoritative version.

```bash
# Setup and testing
make setup              # Complete setup (run once)
make test               # Run all unit tests
make test-cov           # Tests with coverage report
make test-file F=test_metrics.py   # A single test file

# Core operations
make preprocess         # Process the corpus (446 documents)
make index              # Build vector indices (all enabled strategies)
make query Q="..."      # Retrieve, then generate an answer with the LLM
make query-retrieve Q="..."        # Retrieval only, no LLM
make eval               # Chunking comparison, 35 questions (~2s)
make eval-quick         # Same, limited to 5 questions
make ablation           # Component ablation, 4 arms (~5 min, needs Ollama)
make benchmark          # Reranking overfetch sweep (latency vs quality)

# Reproducing the published numbers
make reproduce          # Regenerate both canonical result artifacts
make check-readme       # Verify every published number against those artifacts

# Utilities
make status             # Running services, data directories, index state
make logs               # Ollama service logs
make shell              # Shell inside the container
make build              # Rebuild the images
make up                 # Start services in the background

# Cleanup
make down               # Stop services and remove containers (data is kept)
make clean              # Same as down
make clean-results      # Remove timestamped exploratory results only
make clean-data         # Remove generated data (processed, indices, state, logs)
make clean-docker       # Remove Docker volumes (models will need re-downloading)
make clean-all          # All three of the above
make preprocess-force   # Reprocess, ignoring cached state
make index-force        # Rebuild indices, ignoring cached state
```

The `-force` variants exist because the pipeline tracks what it has already done in
`data/state/` and skips redundant work, which saves about two minutes on a repeat run. That
is the right default and occasionally the wrong one, hence the override.

### Query examples

```bash
# Default: retrieval plus a generated answer
make query Q="How do I use StandardScaler?"

# Retrieval only, useful for debugging what the retriever actually returns
make query-retrieve Q="What is PCA?" ARGS="--show-content"

# Override the configured chunking strategy for one query
make query Q="How to handle missing values?" ARGS="--strategy fixed"
make query Q="NearestNeighbors usage" ARGS="--strategy hierarchical"

# Override the search mode (default is semantic; see the ablation for why)
make query Q="fit_transform preprocessing" ARGS="--search-mode hybrid"
make query Q="cross-validation" ARGS="--search-mode keyword"          # BM25 only
make query Q="StandardScaler" ARGS="--search-mode hybrid --alpha 0.5" # equal weight

# Other useful flags
make query Q="cross-validation" ARGS="--strategy fixed --top-k 10"
# --output must land under a mounted path or the file is lost on container exit:
make query Q="feature scaling" ARGS="--output data/evaluation/results/my_query.json"
```

### Evaluation examples

```bash
make eval                                          # All strategies, 35 questions
make eval-quick                                    # 5 questions, for a smoke test
make ablation                                      # 4-arm component ablation
make benchmark ARGS="--overfetch-values 30 50 60"  # Reranking overfetch sweep
make benchmark ARGS="--strategy fixed --max-questions 10"
```

Results are written to `data/evaluation/results/`. See
[EVALUATION.md](EVALUATION.md#two-kinds-of-result-file) for the difference between the
canonical artifacts and timestamped exploratory runs, and why neither is tracked in git.

---

## Configuration reference

Everything lives in `config/config.yaml`, which is validated on load: unknown keys, wrong
types and out-of-range values are all rejected with a message naming the key, rather than
being silently ignored.

**The most important constraint:** all chunk sizes are in **embedding-model tokens**,
counted with that model's own tokeniser, and none may exceed `embeddings.max_seq_length`.
Configuration validation rejects a chunk size that does not fit, because nothing downstream
can detect the problem: the embedder truncates oversized input without reporting it. That
is exactly how the 1.6.0 defect went unnoticed for five versions, so the check exists to
make the failure loud.

```yaml
# Chunking strategies. Nested under chunking.strategies, and each strategy
# carries its own enabled flag.
chunking:
  strategies:
    fixed:
      enabled: true
      chunk_size: 256      # tokens, framing tokens included
      overlap: 25          # tokens repeated between neighbouring chunks
    semantic:
      enabled: true
      max_chunk_tokens: 256
      method: "sentence"
    hierarchical:
      enabled: true
      max_chunk_tokens: 256

# Embedding model (easy to swap)
embeddings:
  model: "all-MiniLM-L6-v2"
  device: "cpu"            # or "cuda" for GPU
  max_seq_length: 256      # the model's window; anything longer is truncated

# Language model for answer generation (easy to swap)
generation:
  model: "llama3.2:3b"     # or "llama3.1:8b", "mistral:7b", "llama3.2:1b"
  temperature: 0.3
  max_tokens: 512

# Retrieval
retrieval:
  top_k: 20
  strategy: "semantic"     # or "fixed", "hierarchical"
  search_mode: "semantic"  # or "hybrid", "keyword"
  hybrid_alpha: 0.7        # 1.0 = pure semantic, 0.0 = pure keyword
  rrf_k: 60                # Reciprocal Rank Fusion dampening factor
  overfetch_factor: 3      # Fetch 3x candidates before fusion

# Indexing
indexing:
  hnsw_ef_search: 6000     # Must exceed the largest collection's chunk count,
                           # otherwise search becomes approximate and results
                           # stop being reproducible. Raise it if chunk counts
                           # grow; indexing warns when a collection outgrows it.

# LLM query rewriting. Disabled by default: no measured benefit on this corpus.
query_rewriting:
  enabled: false
  temperature: 0.0         # Greedy decoding, so the ablation is reproducible
  max_tokens: 100
  timeout: 30              # Falls back to the original query on failure
  cache_size: 128

# Cross-encoder reranking. Disabled by default: measured slightly negative
# here, and costs about a second per query.
reranking:
  enabled: false
  model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  overfetch_k: 50          # Retrieve this many before reranking
  final_top_k: 10          # Return this many after reranking
  batch_size: 32
  device: "cpu"            # or "cuda" for GPU
  # The first reranking call is slower: the model is lazy-loaded on first use.

# Answer judging. Retired in 1.3.0; see EVALUATION.md for why.
evaluation:
  judge_answers: false
```

`indexing.hnsw_ef_search` deserves the emphasis it gets in the comment. ChromaDB's default
is approximate nearest-neighbour search, which returns slightly different results between
runs. Setting this above the collection size forces an exhaustive scan, which is what makes
the published metrics reproducible. It is a ceiling that has to move when chunk counts
grow.

See [ARCHITECTURE.md](../ARCHITECTURE.md#configuration-architecture) for how configuration
is loaded and resolved, and [DESIGN.md](../DESIGN.md#2-configuration-driven) for why it is
centralised this way.

---

## Running the tests

```bash
make test                          # All 161 tests
make test-cov                      # With a coverage report
make test-file F=test_metrics.py   # One file

# Custom pytest options need the entrypoint overridden explicitly:
docker compose run --rm --entrypoint pytest rag-pipeline-tests tests/ -v -k "test_recall"
```

**Tests run in the `rag-pipeline-tests` service, not `rag-pipeline`.** Both are built from
the same Dockerfile:

- The **runtime** stage installs only `requirements.lock`, so the shipped image carries no
  test toolchain at all.
- The **dev** stage adds `requirements-dev.txt` on top of it, and is what the test service
  uses.

The test service also **mounts the source** rather than using the copy baked into the
image, so code edits take effect without a rebuild, and it does not depend on Ollama
because the unit suite mocks the language model. It sits behind the `dev` Compose profile,
so a plain `docker compose up` never starts it.

**Why tests only run in Docker.** The same environment as deployment, all dependencies
guaranteed present, and no local Python setup for anyone reviewing the project. The
trade-off is that a test run carries container startup overhead, which is a few seconds.

---

## Troubleshooting: Docker

### I edited the config, the corpus or a script, and nothing changed

The image bakes the source in with `COPY . .`. The mounted volumes cover **generated data
only** (`data/processed`, `data/state`, `data/vector_store`, `data/evaluation`, `logs`), so
edits to `config/`, `src/`, `scripts/`, `main.py` or `data/corpus/` are invisible to a
running container until the image is rebuilt:

```bash
docker compose build rag-pipeline
```

The `rag-pipeline-tests` service mounts source instead of baking it, so it picks up code
edits without a rebuild. That makes it a useful shortcut when experimenting with config
changes:

```bash
docker compose run --rm --entrypoint python rag-pipeline-tests main.py index --force
```

Note that this service has no Ollama dependency, so anything needing the language model
(answer generation, the query-rewriting ablation arm) must use `rag-pipeline` instead.

### Setup fails with "permission denied while trying to connect to the Docker daemon socket" (Linux)

Your user is not in the `docker` group. Docker on Linux uses a Unix socket
(`/var/run/docker.sock`) accessible only to root and that group, and a fresh install does
not add you to it.

```bash
sudo usermod -aG docker $USER
# Log out and back in, or activate the group in the current shell:
newgrp docker
groups          # should now list "docker"
make setup
```

**Do not use `sudo make setup` as a workaround.** It works, but every generated file ends
up owned by root, so every subsequent operation needs sudo too. Fix the group membership
instead.

### Setup fails with "Permission denied" on a script

```bash
chmod +x setup.sh scripts/clean.sh    # Linux/macOS only
```

### "Cannot connect to the Docker daemon"

Start Docker Desktop, then confirm with `docker ps`.

### Out of disk space

```bash
docker system prune -a    # typically frees several GB
```

### Models download slowly

Normal on the first run: the language model is about 2 GB. Models are cached in Docker
volumes, so subsequent runs do not re-download them.

### Port conflict (Ollama will not start)

Ollama's port is **not** exposed externally by default, so this only happens if you are
running another Ollama instance locally or have exposed the port manually.

```bash
sudo lsof -i :11434              # Linux/macOS
netstat -ano | findstr :11434    # Windows
```

Either stop the conflicting service and `docker compose up -d ollama`, or remap the port in
`docker-compose.yml`:

```yaml
services:
  ollama:
    ports:
      - "11435:11434"    # different external port
```

### Volume permission problems (Linux)

Files created inside Docker volumes can end up with the wrong ownership. The Dockerfile
defaults to `UID=1000` and `GID=1000`, which is the usual first user on Linux; if yours
differs, set it explicitly.

```bash
# Option 1: fix ownership after the fact (use your own UID:GID)
sudo chown -R 1000:1000 data/processed data/vector_store logs

# Option 2: pass your IDs through
UID=$(id -u) GID=$(id -g) docker compose build
UID=$(id -u) GID=$(id -g) docker compose run --rm rag-pipeline preprocess

# Option 3: make it permanent
echo "UID=$(id -u)" >> .env
echo "GID=$(id -g)" >> .env
```

See [ARCHITECTURE.md](../ARCHITECTURE.md#docker-architecture) for the container layout
behind all of this.

---

## Troubleshooting: the application

### "No indexed strategies found"

The vector indices have not been built yet (about 90 seconds):

```bash
make index
```

### "Cannot connect to Ollama"

```bash
docker compose ps                          # ollama should be "healthy"
docker compose logs ollama                 # if it is not, look here
docker compose restart ollama
docker compose exec ollama ollama list     # confirm the model is present
```

### A query returns no results

- Try a different phrasing or strategy (`ARGS="--strategy fixed"`).
- Check `retrieval.min_similarity`. It ships at 0.0, meaning nothing is filtered out, so if
  results are being dropped then something has raised it.
- Confirm the index exists with `make status`.

### Generation is slow

About 2 to 3 seconds is normal on CPU for the 3B model. `llama3.2:1b` is faster and worse;
`llama3.1:8b` is slower, better, and needs more RAM. Note that Llama 3.2 only ships 1B and
3B sizes, so an 8B means moving to Llama 3.1.

### Tests fail with import errors

Almost always the wrong service or a missing entrypoint override:

```bash
make test    # the reliable path

# Direct equivalent, required for custom pytest options:
docker compose run --rm --entrypoint pytest rag-pipeline-tests tests/ -v
```

Two traps: the service is `rag-pipeline-tests`, not `rag-pipeline` (the runtime image has
no pytest at all), and `docker compose run --rm rag-pipeline-tests pytest tests/` will not
work because it does not override the CLI entrypoint.

---

## Swapping the models or the corpus

### A different language model

```yaml
generation:
  model: "llama3.1:8b"    # or "mistral:7b", or "llama3.2:1b"
```

Then pull it, which may take several minutes:

```bash
docker compose exec ollama ollama pull llama3.1:8b
```

### A different embedding model

Change `embeddings.model`, and **change `embeddings.max_seq_length` to match the new
model's window**, along with the chunk sizes if the window differs. Sizes are counted with
whichever tokeniser the configured model uses, so they follow the model automatically, but
the window itself is yours to set correctly. Then rebuild the index with
`make index-force`: existing vectors came from the old model and are not comparable.

A note from experience: a model's *architectural* ceiling is not always the window you
should use. all-MiniLM-L6-v2 permits 512 tokens but is trained at 256, and using 512
measured significantly worse. See
[EVALUATION.md](EVALUATION.md#measured-and-rejected).

### A different corpus

The pipeline is corpus-agnostic in structure, but four things need attention:

1. Put your HTML or text documents in `data/corpus/`.
2. Adapt the HTML parser if the markup differs substantially from the scikit-learn docs.
   The parser targets their structure for content extraction and heading detection.
3. Write a new test set (`data/evaluation/test_set.json`): questions plus the document IDs
   that should be retrieved for each. Without this there is no evaluation, and the shipped
   defaults were chosen against *this* corpus, so they are not guaranteed to transfer.
4. Run `make preprocess` → `make index` → `make eval`.

Cost, for reference: zero. Everything runs locally. The embedding model is about 90 MB, the
language model about 2 GB, and ChromaDB stores vectors on local disk. The only cost is
compute time, which for the retrieval evaluation is a couple of seconds.

---

**See also:** [README](../README.md) for the quick start |
[EVALUATION.md](EVALUATION.md) for method and full results |
[ARCHITECTURE.md](../ARCHITECTURE.md) for system design |
[DESIGN.md](../DESIGN.md) for trade-offs | [CHANGELOG.md](../CHANGELOG.md) for history
