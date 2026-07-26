.PHONY: help setup build eda tune evaluate als-count-ablation sampled protocols beyond reproduce check-readme test shell clean

help: ## Show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup: ## Run complete setup (build image, run a quick evaluation)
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

eda: outputs build ## Dataset summary + filter-threshold grid
	docker compose run --rm reclab eda

tune: outputs build ## Grid search on the validation window (slowest; regenerates TUNED_PARAMS)
	docker compose run --rm reclab tune

evaluate: outputs build ## Full-catalogue evaluation of all models (the honest protocol)
	docker compose run --rm reclab evaluate

als-count-ablation: outputs build ## ALS repeat-count vs binary confidence weighting (tuned)
	docker compose run --rm reclab als-count-ablation

sampled: outputs build ## Sampled-negative evaluation + the disagreement table
	docker compose run --rm reclab sampled

protocols: outputs build ## Temporal vs leave-one-out comparison
	docker compose run --rm reclab protocols

beyond: outputs build ## Coverage / Gini / popularity-bias metrics
	docker compose run --rm reclab beyond

features: outputs build ## Item content-feature coverage (as-of cutoff)
	docker compose run --rm reclab features

neural: outputs build ## Train + evaluate the two-tower and SASRec models (~14 min, CPU)
	docker compose run --rm reclab neural

ablations: outputs build ## logQ on/off, id vs content, full vs sampled loss
	docker compose run --rm reclab ablations

ceiling: outputs build ## Retrieval-ceiling analysis + blending + figure
	docker compose run --rm reclab ceiling

cold-start: outputs build ## Cold-item evaluation vs the category-popularity baseline
	docker compose run --rm reclab cold-start

evaluate-e2e: outputs build ## End-to-end two-stage reranker evaluation
	docker compose run --rm reclab evaluate-e2e

ann-sweep: outputs build ## HNSW recall/latency sweep + Pareto figure
	docker compose run --rm reclab ann-sweep

scaling: outputs build ## Catalogue-scaling sweep (EASE's memory/time wall, measured)
	docker compose run --rm reclab scaling

build-service: outputs build ## Fit + persist the serving artifacts to outputs/serving
	docker compose run --rm reclab build-service

serve: outputs build ## Launch the FastAPI recommender on port 8000
	docker compose run --rm --service-ports reclab serve

latency: outputs build ## Per-stage serving latency harness
	docker compose run --rm reclab latency

seed-sensitivity: outputs build ## Training-seed robustness of the neural/reranker claims (P1-5)
	docker compose run --rm reclab seed-sensitivity

reproduce: outputs build ## Regenerate every reported number with the frozen tuned params (all 3 stages, ~45 min; tuning is separate, see `make tune`)
	docker compose run --rm reclab all

check-readme: ## Verify README + docs/EVALUATION.md numbers against outputs/ (run after reproduce)
	@python3 scripts/check_readme.py

test: outputs build ## Run the test suite
	docker compose run --rm --entrypoint pytest reclab tests/ -v

shell: outputs build ## Open a bash shell in the container
	docker compose run --rm --entrypoint bash reclab

clean: ## Remove containers
	docker compose down --remove-orphans
