# =============================================================================
# gaussx Makefile
# =============================================================================
#
# PREREQUISITES:
#   - uv installed  (https://github.com/astral-sh/uv)
#   - git available in PATH
#   - Copy .env.example to .env and fill in any overrides (optional)
#
# QUICK START:
#   make help          # Show all available commands
#   make install       # Install all dependency groups
#   make test          # Run tests
#   make lint          # Lint with ruff
#   make format        # Format with ruff
#
# =============================================================================

# ---------------------------------------------------------------------------
# .env support
# Silently include the .env file; missing file is fine - guard targets catch it.
# ---------------------------------------------------------------------------
-include .env
ifneq (,$(wildcard .env))
ENV_VARS := $(shell grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env | cut -d= -f1 | xargs)
export $(ENV_VARS)
endif

# ---------------------------------------------------------------------------
# Calculated variables
# ---------------------------------------------------------------------------
GIT_HASH := $(shell git rev-parse --short HEAD 2>/dev/null || echo "unknown")
PKG_VERSION := $(shell grep -E '^version\s*=' packages/gaussx/pyproject.toml 2>/dev/null \
	| sed -E 's/.*"([^"]+)".*/\1/' || echo "unknown")

# ---------------------------------------------------------------------------
# Paths (override via .env or command line)
# ---------------------------------------------------------------------------
PKGROOT ?= packages/gaussx/src packages/gaussx-sketch/src packages/gaussx-linalg/src packages/gaussx-infer/src

# ---------------------------------------------------------------------------
# ANSI colours
# ---------------------------------------------------------------------------
BLUE   := \033[36m
YELLOW := \033[33m
GREEN  := \033[32m
RED    := \033[31m
RESET  := \033[0m

# ---------------------------------------------------------------------------
# Guard pattern — usage: add check-env-VARNAME as a prerequisite
# Example:  my-target: check-env-MY_VAR
# A pattern rule cannot be .PHONY (Make reads .PHONY names literally), so the
# FORCE prerequisite keeps a file named check-env-X from skipping the check.
# ---------------------------------------------------------------------------
check-env-%: FORCE
	@if [ -z "$($*)" ]; then \
		printf "$(RED)❌  $* is not set.$(RESET)\n"; \
		printf "$(YELLOW)   Add it to .env or pass inline: make <target> $*=value$(RESET)\n"; \
		exit 1; \
	fi

# ---------------------------------------------------------------------------
# Phony declarations
# ---------------------------------------------------------------------------
.PHONY: help version install init lint format typecheck test test-fast \
        test-slow test-no-x64 test-cov precommit build clean docs docs-check \
        docs-api docs-serve capabilities skill-shelf FORCE

FORCE:

.DEFAULT_GOAL := help

# ===========================================================================
##@ Meta
# ===========================================================================

help: ## 📚 Show this help menu
	@printf "$(YELLOW)🐍 gaussx$(RESET)\n"
	@printf "%s\n" "-----------------------------------------------------------"
	@awk 'BEGIN {FS = ":.*##"; printf ""} \
	     /^[a-zA-Z0-9_-]+:.*?##/ { printf "  $(BLUE)%-18s$(RESET) %s\n", $$1, $$2 } \
	     /^##@/ { printf "\n$(YELLOW)%s$(RESET)\n", substr($$0, 5) } ' \
	     $(MAKEFILE_LIST)

version: ## 📋 Display package version and git hash
	@printf "$(YELLOW)📋 Version Info$(RESET)\n"
	@printf "%s\n" "-----------------------------------------------------------"
	@printf "$(GREEN)Package : $(PKG_VERSION)$(RESET)\n"
	@printf "$(BLUE)Git hash: $(GIT_HASH)$(RESET)\n"

# ===========================================================================
##@ Setup
# ===========================================================================

install: ## 📦 Install all dependency groups via uv + pre-commit hooks
	@printf "$(YELLOW)>>> Installing all dependencies...$(RESET)\n"
	uv sync --all-groups
	uv run pre-commit install
	@printf "$(GREEN)>>> ✅ Installation complete!$(RESET)\n"

# Convenience: copy .env.example → .env if .env is missing
init: ## 🔧 Bootstrap .env from .env.example (skip if .env already exists)
	@if [ -f .env ]; then \
		printf "$(YELLOW)>>> .env already exists — skipping.$(RESET)\n"; \
	else \
		cp .env.example .env; \
		printf "$(GREEN)>>> ✅ .env created from .env.example$(RESET)\n"; \
	fi

# ===========================================================================
##@ Quality
# ===========================================================================

lint: ## 🧹 Lint code with ruff (no auto-fix) — entire repo
	@printf "$(YELLOW)>>> Running ruff check...$(RESET)\n"
	uv run --group lint ruff check .
	@printf "$(GREEN)>>> ✅ Lint passed!$(RESET)\n"

format: ## 🖊️  Format code with ruff (format + auto-fix) — entire repo
	@printf "$(YELLOW)>>> Running ruff format + fix...$(RESET)\n"
	uv run --group lint ruff format .
	uv run --group lint ruff check --fix .
	@printf "$(GREEN)>>> ✅ Format complete!$(RESET)\n"

typecheck: ## 🔬 Type-check with ty
	@printf "$(YELLOW)>>> Running type checks...$(RESET)\n"
	uv run --group typecheck ty check $(PKGROOT)
	@printf "$(GREEN)>>> ✅ Type check passed!$(RESET)\n"

# ===========================================================================
##@ Testing
# ===========================================================================

test: ## 🧪 Run tests with pytest (no coverage)
	@printf "$(YELLOW)>>> Running tests (no coverage)...$(RESET)\n"
	uv run pytest -v -n auto
	@printf "$(GREEN)>>> ✅ Tests passed!$(RESET)\n"

test-fast: ## ⚡ Run fast unit tests (skips slow + integration; matches PR CI)
	@printf "$(YELLOW)>>> Running fast tests...$(RESET)\n"
	uv run pytest -v -n auto -m "not slow and not integration"
	@printf "$(GREEN)>>> ✅ Fast tests passed!$(RESET)\n"

# Fast tests run with x64 off (JAX's default float32) by test-no-x64 and CI.
NO_X64_TESTS := packages/gaussx-linalg/tests/primitives \
	packages/gaussx-linalg/tests/operators \
	packages/gaussx-linalg/tests/linalg \
	packages/gaussx-infer/tests/structured \
	packages/gaussx-linalg/tests/strategies/test_preconditioner_protocol.py \
	packages/gaussx-linalg/tests/strategies/test_preconditioner_shift.py \
	packages/gaussx-linalg/tests/strategies/test_compose_solver.py \
	packages/gaussx-linalg/tests/strategies/test_fitc_preconditioner.py \
	packages/gaussx-linalg/tests/strategies/test_preconditioned_slq.py \
	packages/gaussx-linalg/tests/strategies/test_logdet_control_variate.py \
	packages/gaussx-infer/tests/approximate/test_natural_gradient.py \
	packages/gaussx-linalg/tests/linalg/test_gauss_newton.py \
	packages/gaussx-linalg/tests/linalg/test_quadratic.py \
	packages/gaussx-infer/tests/approximate/test_site_posterior.py \
	packages/gaussx-infer/tests/approximate/test_site_evidence.py \
	packages/gaussx-infer/tests/gp/test_predictive_variance.py \
	packages/gaussx-infer/tests/quadrature/test_callable_likelihood.py \
	packages/gaussx-infer/tests/gaussians/test_conditional.py \
	packages/gaussx-infer/tests/gaussians/test_information.py \
	packages/gaussx-infer/tests/gaussians/test_gaussian.py \
	packages/gaussx-infer/tests/gaussians/test_gaussian_bbmm.py \
	packages/gaussx-infer/tests/gaussians/test_kl_divergence.py \
	packages/gaussx-infer/tests/gaussians/test_sample_mvn.py \
	packages/gaussx-infer/tests/gaussians/test_sample_dtype.py \
	packages/gaussx-infer/tests/ensemble/test_ensemble_da.py \
	packages/gaussx-infer/tests/ensemble/test_ensemble_smoother.py \
	packages/gaussx-infer/tests/ssm/test_sigma_point_update.py \
	packages/gaussx-infer/tests/ssm/test_kalman.py \
	packages/gaussx-infer/tests/ssm/test_rts_sample.py \
	packages/gaussx-infer/tests/ssm/test_parallel_kalman.py \
	packages/gaussx-infer/tests/ssm/test_infinite_horizon_kalman.py \
	packages/gaussx-infer/tests/ssm/test_sde_kernels.py \
	tests/test_dtype_preservation.py \
	tests/test_doctests.py

test-no-x64: ## 🔢 Run the float32 lane: fast tests with x64 off (matches PR CI)
	@printf "$(YELLOW)>>> Running fast tests with x64 off...$(RESET)\n"
	GAUSSX_TEST_X64=0 uv run pytest -n auto -m "not slow and not integration" $(NO_X64_TESTS)
	@printf "$(GREEN)>>> ✅ No-x64 tests passed!$(RESET)\n"

test-slow: ## 🐢 Run only the slow + integration tests
	@printf "$(YELLOW)>>> Running slow/integration tests...$(RESET)\n"
	uv run pytest -v -n auto -m "slow or integration"
	@printf "$(GREEN)>>> ✅ Slow/integration tests passed!$(RESET)\n"

test-cov: ## 📊 Run tests with coverage report
	@printf "$(YELLOW)>>> Running tests with coverage...$(RESET)\n"
	uv run pytest -v -n auto --cov --cov-report=term-missing --cov-report=xml:coverage.xml
	@printf "$(GREEN)>>> ✅ Coverage report generated!$(RESET)\n"

# ===========================================================================
##@ Pre-commit
# ===========================================================================

precommit: ## 🪝 Run pre-commit hooks on all files
	@printf "$(YELLOW)>>> Running pre-commit...$(RESET)\n"
	uv run pre-commit run --all-files
	@printf "$(GREEN)>>> ✅ Pre-commit passed!$(RESET)\n"

# ===========================================================================
##@ Build
# ===========================================================================

build: ## 🏗️  Build Python wheel and sdist
	@printf "$(YELLOW)>>> Building package...$(RESET)\n"
	uv build
	@printf "$(GREEN)>>> ✅ Build complete — see dist/$(RESET)\n"

clean: ## 🗑️  Remove build artefacts and cache directories
	@printf "$(YELLOW)>>> Cleaning up...$(RESET)\n"
	rm -rf dist/ build/ .eggs/ *.egg-info
	rm -rf .pytest_cache/ .ruff_cache/ .mypy_cache/
	rm -f .coverage coverage.xml
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@printf "$(GREEN)>>> ✅ Clean complete!$(RESET)\n"

# ===========================================================================
##@ Docs
# ===========================================================================

docs: ## 📖 Build the site (MyST prose + Zensical API) into public/ and check its links
	uv run --group docs python scripts/build_docs.py

docs-check: ## 🔎 Validate the docs sources without rendering the MyST theme
	uv run --group docs python scripts/build_docs.py --check

docs-api: ## 📚 Build only the Zensical API reference into site/
	uv run --group docs zensical build --strict

docs-serve: docs ## 🌐 Build, then serve the assembled site at http://127.0.0.1:8000
	uv run python -m http.server 8000 --directory public

capabilities: ## 🗂️  Regenerate docs/capabilities.md (every public name, for reuse)
	uv run python scripts/capabilities.py

skill-shelf: ## 🧭 Regenerate the generated parts of the plugin's skills (plugins/gaussx)
	uv run python scripts/skill_shelf.py
