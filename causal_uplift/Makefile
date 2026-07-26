.PHONY: help setup build balance ate cuped uplift reproduce refresh-assets check-readme test shell clean

help: ## Show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup: ## Run complete setup (build image, run the A/B analysis)
	@./setup.sh

# Build the image. Every containerised target below lists this as a prerequisite,
# which is deliberate: the Dockerfile COPYs src/ and tests/ into the image rather
# than mounting them, so without it `make test` runs whatever was in the tree at
# the last build and reports green regardless of what you just changed. Layer
# caching makes the no-op case cheap.
build: ## Build the Docker image
	docker compose build

# If the bind-mount source is missing, the Docker daemon creates it root-owned
# and the non-root container user cannot write to it - so create it host-side.
outputs:
	mkdir -p outputs

balance: outputs build ## Covariate-balance check across the randomized arms
	docker compose run --rm upliftlab balance

ate: outputs build ## Average treatment effects with honest inference (CIs, MDE, multiplicity)
	docker compose run --rm upliftlab ate

cuped: outputs build ## CUPED / regression-adjustment variance reduction
	docker compose run --rm upliftlab cuped

uplift: outputs build ## Uplift models (S/T/X-learners), Qini evaluation, targeting simulation
	docker compose run --rm upliftlab uplift $(ARGS)

reproduce: outputs build ## Reproduce every number and figure in the README (~5 min)
	docker compose run --rm upliftlab all

refresh-assets: ## Update the committed Qini figure (assets/) from the regenerated outputs/ copy
	@test -f outputs/qini_curve.png || { echo "outputs/qini_curve.png not found - run 'make reproduce' first"; exit 1; }
	cp outputs/qini_curve.png assets/qini_curve.png
	@echo "assets/qini_curve.png updated from outputs/qini_curve.png"

check-readme: ## Verify README headline numbers against outputs/ (run after make reproduce)
	@python3 scripts/check_readme.py

test: outputs build ## Run the test suite
	docker compose run --rm --entrypoint pytest upliftlab tests/ -v

shell: outputs build ## Open a bash shell in the container
	docker compose run --rm --entrypoint bash upliftlab

clean: ## Remove containers
	docker compose down --remove-orphans
