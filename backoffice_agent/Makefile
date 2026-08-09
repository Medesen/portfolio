.PHONY: help setup test lint doctor data tasks smoke bakeoff plot-failures report-idempotency \
	report-ladder report-headline render-trace retrieval-deps check-secrets check-readme hooks lock clean \
	docker-build docker-doctor

# Most targets run against a local virtual environment. The docker-* targets
# build and exercise the Stage 8 job image. Every target that runs inside the
# container lists docker-build as a prerequisite, or the project silently
# tests whatever was in the tree at the last build and reports green
# regardless. That was portfolio defect 6432866 and it hit all four Docker
# projects at once.

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

help: ## Show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

$(VENV)/bin/activate: pyproject.toml
	python3 -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet -e ".[dev,azure]"
	@touch $(VENV)/bin/activate

setup: $(VENV)/bin/activate hooks ## Create the virtual environment and install the git hook
	@echo
	@echo "Setup complete. Next:"
	@echo "  cp .env.example .env    then fill in a key"
	@echo "  make doctor             report what is configured, contacts nothing"

doctor: $(VENV)/bin/activate ## Report the resolved configuration and what exists on disk
	@$(PY) -m backoffice.cli doctor

data: $(VENV)/bin/activate ## Regenerate the seeded world database (deterministic; test asserts the hash)
	@$(PY) -m backoffice.cli data

tasks: $(VENV)/bin/activate ## Regenerate the task set with expected end states (deterministic)
	@$(PY) -m backoffice.cli tasks

smoke: $(VENV)/bin/activate ## One paid episode end to end against the dev model (a fraction of a cent)
	@$(PY) -m backoffice.cli run limit=1 dry_run=false out_dir=outputs/smoke

bakeoff: $(VENV)/bin/activate ## Project the bake-off's cost (dry; spending needs `backoffice bakeoff dry_run=false`)
	@$(PY) -m backoffice.cli bakeoff

plot-failures: $(VENV)/bin/activate ## Build the Stage 9 chart and CSV from downloaded sweep results
	@$(PY) scripts/plot_failure_sweep.py

report-idempotency: $(VENV)/bin/activate ## Build the Stage 11 table and CSV from downloaded sweep results
	@$(PY) scripts/report_idempotency.py

report-ladder: $(VENV)/bin/activate ## Build the Stage 12 model-ladder table and CSV from local runs
	@$(PY) scripts/report_ladder.py

render-trace: $(VENV)/bin/activate ## Rebuild the committed trace page from committed evidence (byte-identical)
	@$(PY) scripts/render_trace.py

report-headline: $(VENV)/bin/activate ## Rebuild the Stage 7 paired headline table from committed runs
	@$(PY) scripts/report_headline.py

retrieval-deps: $(VENV)/bin/activate ## Install the [retrieval] extra for the Stage 12 semantic arm (CPU torch)
	# The CPU wheel index keeps torch to a few hundred megabytes; on Linux
	# the default index serves the multi-gigabyte CUDA build instead. Not
	# in the lock on purpose: the job image never runs the semantic arm.
	$(PIP) install --quiet -e ".[retrieval]" --extra-index-url https://download.pytorch.org/whl/cpu

test: $(VENV)/bin/activate ## Run the test suite
	$(VENV)/bin/pytest tests/ -v

lint: $(VENV)/bin/activate ## Lint against the rule set configured in pyproject.toml
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

check-secrets: ## Scan every tracked file in the repo for anything credential-shaped
	@python3 scripts/check_no_secrets.py --all

check-readme: ## Verify every published number against the committed artifacts (stdlib only)
	@python3 scripts/check_readme.py

hooks: ## Install the pre-commit hook that blocks credentials (once per clone)
	@./scripts/install_hooks.sh

docker-build: ## Build the Stage 8 job image (tagged backoffice-agent)
	docker build -t backoffice-agent .

docker-doctor: docker-build ## Report the image's resolved configuration (contacts nothing)
	docker run --rm backoffice-agent doctor

lock: $(VENV)/bin/activate ## Regenerate requirements.lock from pyproject.toml (maintainer only)
	# pip-tools 7.6 imports pip internals that pip 26 removed, so this target
	# holds pip below 26 while compiling. Found empirically 2026-08-01; drop
	# the pin when a pip-tools release supports current pip.
	$(PIP) install --quiet pip-tools "pip<26"
	$(VENV)/bin/pip-compile --extra=dev --extra=azure --output-file=requirements.lock pyproject.toml

clean: ## Remove the virtual environment and tooling caches
	rm -rf $(VENV) .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
