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
.PHONY: test test-docs test-extended test-all help version install init lint format typecheck \
 test-no-x64 test-cov precommit build clean docs docs-check \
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

test: ## 🧪 Run the unit tier: unmarked tests, no coverage
	@printf "$(YELLOW)>>> Running the unit tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run unit
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-docs: ## 📚 Run the tests that read a README, a page or a notebook
	@printf "$(YELLOW)>>> Running the docs tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run docs
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-extended: ## 🐢 Run the slow and integration tests (CI runs them after the merge)
	@printf "$(YELLOW)>>> Running the extended tests...$(RESET)\n"
	uv run --script .github/scripts/ci.py run extended
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-all: ## 🧪 Run every tier, validation included
	@printf "$(YELLOW)>>> Running every test...$(RESET)\n"
	uv run --script .github/scripts/ci.py run all
	@printf "$(GREEN)>>> ✅ Passed!$(RESET)\n"

test-no-x64: ## 🔢 Run the float32 lane: unit tests with x64 off (matches PR CI)
	@printf "$(YELLOW)>>> Running the unit tests with x64 off...$(RESET)\n"
	uv run --script .github/scripts/ci.py run unit --lane float32
	@printf "$(GREEN)>>> ✅ No-x64 tests passed!$(RESET)\n"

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
