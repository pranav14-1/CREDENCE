# One-command entry points. `make run` is the evaluator path: it builds the pinned
# container and runs the full pipeline end to end, writing artifacts to ./out.

IMAGE   ?= credence:latest
SEED    ?= 42
OUT     ?= $(CURDIR)/out
UID     := $(shell id -u)
GID     := $(shell id -g)

.DEFAULT_GOAL := help
.PHONY: help run price build docker-test setup local-run test test-all lint format typecheck check clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

# ------------------------------------------------------------------ Docker ---

run: build ## Build the container and run the full pipeline (evaluator entry point)
	@mkdir -p "$(OUT)"
	docker run --rm --user $(UID):$(GID) -v "$(OUT):/app/out" $(IMAGE) run --seed $(SEED) --out /app/out

price: ## One bond's valuation card from the last run, e.g. make price BOND=SYN0005B00
	@test -n "$(BOND)" || (echo "usage: make price BOND=<bond id>" && exit 1)
	docker run --rm --user $(UID):$(GID) -v "$(OUT):/app/out" $(IMAGE) price "$(BOND)" --run /app/out

build: ## Build the production image
	docker build --target runtime -t $(IMAGE) .

docker-test: ## Run the full test suite inside the pinned container
	docker build --target test -t $(IMAGE)-test .
	docker run --rm $(IMAGE)-test

# ------------------------------------------------------------------- Local ---

setup: ## Create the local virtualenv exactly from uv.lock
	uv sync --frozen

local-run: setup ## Run the pipeline without Docker
	uv run --frozen credence run --seed $(SEED) --out "$(OUT)"

test: setup ## Fast test suite (skips tests marked slow)
	uv run --frozen pytest -m "not slow"

test-all: setup ## Full test suite with coverage
	HYPOTHESIS_PROFILE=ci uv run --frozen pytest --cov --cov-report=term-missing

lint: setup ## Lint and check formatting
	uv run --frozen ruff check src tests
	uv run --frozen ruff format --check src tests

format: setup ## Auto-format and auto-fix lint
	uv run --frozen ruff format src tests
	uv run --frozen ruff check --fix src tests

typecheck: setup ## Strict static type checking
	uv run --frozen mypy

check: lint typecheck test ## Everything CI runs

clean: ## Remove caches and run outputs
	rm -rf out .pytest_cache .mypy_cache .ruff_cache .hypothesis .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
