---
type: "Developer Tools & Commands"
title: "Development Commands and CI/CD Workflows"
description: "Comprehensive reference for uv, make, and pytest commands for local development, plus CI/CD workflows for testing, linting, and releasing LangChain packages."
tags: [development, build, testing, linting, typing, uv, make, pre-commit, CI/CD, GitHub Actions]
verified:
  - by: openwiki/0.5.0
    at: 2026-12-07T08:19:44.984Z
sources:
  - id: openwiki-source-f35e7c44cc1805709393a581
    resource: repo://.github/workflows/_lint.yml
  - id: openwiki-source-c92cc62695c6def991956428
    resource: repo://.github/workflows/_release.yml
  - id: openwiki-source-4d9cccca7700db7220ec055e
    resource: repo://.github/workflows/_test.yml
  - id: openwiki-source-9069a5dd5fbb579fbd5470ce
    resource: repo://.github/workflows/integration_tests.yml
  - id: openwiki-source-4d1645cb6317345817452838
    resource: repo://.pre-commit-config.yaml
  - id: openwiki-source-8f1875229ad4a704c8e20a06
    resource: repo://libs/core/Makefile
  - id: openwiki-source-3486a94e6eb23a78271a5bfb
    resource: repo://libs/core/pyproject.toml
  - id: openwiki-source-f708a9db48bfcf1b154e4708
    resource: repo://libs/langchain/Makefile
  - id: openwiki-source-f4436232e0451a04247e92e5
    resource: repo://libs/langchain/pyproject.toml
  - id: openwiki-source-49fbcc45434b619b68220bf9
    resource: repo://libs/Makefile
  - id: openwiki-source-a6e669bb11f217c6fbd06670
    resource: repo://libs/partners/anthropic/Makefile
generated: { by: "openwiki/0.5.0", at: "2026-12-07T08:19:44.984Z" }
---

## Overview

The LangChain Python monorepo uses `uv` for dependency management, `make` for task automation, and `ruff`/`mypy` for code quality. This page documents:

- **Local development**: uv dependency setup, make commands for testing/linting/typing, pre-commit hooks
- **CI/CD workflows**: GitHub Actions for unit testing (current and minimum versions), linting, integration testing, and release processes
- **Environment configuration**: Dependency groups, environment variables, lock file management

## Initial Setup

### Install Dependencies Per Package

Each package in `libs/` has its own `pyproject.toml` and `uv.lock`. Before running tests or making changes, set up dependencies:

```bash
# Navigate to package directory
cd libs/core

# Install all dependency groups (lint, typing, test, dev)
uv sync --all-groups

# Or install only specific groups
uv sync --group test
uv sync --group lint
uv sync --group typing
```

The `--all-groups` flag ensures you have tools for linting, type checking, and testing. Common dependency groups defined in `pyproject.toml`:

- **lint**: Ruff linter and formatter
- **typing**: Mypy type checker and stubs
- **test**: Pytest and testing utilities
- **test_integration**: Integration test dependencies (API clients, mock servers)
- **dev**: Development tools (Jupyter, setuptools)

### uv Essentials

`uv` is a fast Python package installer and dependency resolver that replaces `pip`, `poetry`, and `conda`. Key principles:

- **Automatic environment management**: `uv sync` and `uv run` manage virtual environments automatically—do not manually source `.venv/bin/activate`
- **Per-package isolation**: Each package in `libs/` maintains its own environment via `uv.lock`; do not create ad-hoc virtual environments
- **Explicit dependency groups**: Use group selectors for faster setup
- **Frozen lock files**: `UV_FROZEN=true` in Makefiles prevents unintended changes

Common uv commands:

```bash
# Sync dependencies (respects groups and lock file)
uv sync --all-groups

# Run commands in package environment
uv run --group test pytest tests/unit_tests/

# Add a dependency temporarily for testing
uv run --with 'anthropic>=1.0.0' --group test pytest tests/integration_tests/

# Update lock file (when dependencies change)
uv lock

# Check lock file is up-to-date
uv lock --check
```

### Pre-Commit Setup

The repository uses pre-commit hooks to enforce code quality automatically on commit. Install once per repository:

```bash
pre-commit install
```

Pre-commit then runs automatically on staged files before each commit. To manually trigger:

```bash
# Run all hooks on all files
pre-commit run --all-files

# Run a specific hook by ID
pre-commit run core --all-files
pre-commit run lint --all-files
```

#### Bypassing Pre-Commit Hooks

To skip hooks temporarily (use with caution):

```bash
# Skip all hooks for this commit
git commit --no-verify

# Skip specific hooks via SKIP environment variable
SKIP=core,langchain pre-commit run --all-files
```

## Pre-Commit Hooks Details

The `.pre-commit-config.yaml` defines comprehensive hooks that enforce:

### Standard Validation
- **YAML/TOML syntax**: `check-yaml`, `check-toml`
- **File formatting**: Ensures files end with newline, removes trailing whitespace
- **Text normalization**: Fixes curly quotes and non-standard spaces

### Per-Package Format and Lint
Each package in `libs/` has a local hook running:
```
make -C libs/<package> format lint
```

This applies ruff formatting, linting, and mypy type checking. Hook IDs in pre-commit:
- `core`: libs/core
- `langchain-classic`: libs/langchain
- `langchain`: libs/langchain_v1
- `standard-tests`: libs/standard-tests
- `text-splitters`: libs/text-splitters
- Partner packages: `anthropic`, `chroma`, `deepseek`, `exa`, `fireworks`, `groq`, `huggingface`, `mistralai`, `nomic`, `ollama`, `openai`, `openrouter`, `perplexity`, `qdrant`, `typesafe`, `xai`

### Version Consistency Checks
Each package with a version file has a hook ensuring `pyproject.toml` version matches source code:
```
make -C libs/<package> check_version
```

Examples: `core-version`, `langchain-v1-version`, `anthropic-version`, etc.

### Branch Protection
Prevents direct commits to `master` branch.

## Linting and Formatting

### Complete Lint Suite

```bash
# From package directory
make lint
```

This runs four checks in sequence:
1. **Import organization**: `./scripts/lint_imports.sh` (validates imports are properly structured)
2. **Ruff check**: Logical errors, naming conventions, code smells (via `ruff check`)
3. **Ruff format (diff mode)**: Format checking without modifications (`ruff format --diff`)
4. **Mypy**: Static type checking with strict mode enabled

### Format Code

```bash
make format
```

Applies auto-fixes:
- `ruff format`: Formats code (imports, spacing, etc.)
- `ruff check --fix`: Auto-fixes linting issues (unsorted imports, unused variables)

**Note**: Always run `make format` before `make lint` since formatting can resolve some lint issues.

### Ruff-Only Commands

For faster iteration during development, run ruff separately:

```bash
# Check without fixing
uv run --group lint ruff check .
uv run --group lint ruff format . --diff

# Apply fixes
uv run --group lint ruff check . --fix
uv run --group lint ruff format .
```

Ruff processes Python files and Jupyter notebooks. Run from within a package directory.

### Lint Changes Only

For faster iteration, lint only files changed in your branch:

```bash
make lint_diff
make format_diff
```

These targets apply `git diff` against `master` branch and only check changed files.

### Ruff Configuration

Ruff is configured per-package in `pyproject.toml` under `[tool.ruff]`:

```toml
[tool.ruff]
select = ["ALL"]  # Check all rules
ignore = [...]    # Package-specific ignores (e.g., D101 for docstrings)
line-length = 88  # Black-compatible line length
```

Common rule categories:
- **E/W**: PEP 8 errors and warnings
- **F**: Pyflakes (undefined names, unused imports)
- **I**: isort (import sorting)
- **D**: Docstrings (pydocstyle)
- **UP**: pyupgrade (modernize Python syntax)

To see which rules are ignored:

```bash
grep -A 20 "\[tool.ruff\]" pyproject.toml
```

### Type Checking

Full type checking with mypy:

```bash
make type
```

Type checking verifies correct argument types, required type hints, and type consistency across code. Mypy runs in **strict mode** and can be slow for large packages. Configuration is defined in `pyproject.toml` under `[tool.mypy]` with settings like `strict = true`.

To type-check specific paths:

```bash
# Single file
uv run --group typing mypy libs/core/langchain_core/runnables.py

# Only tests (faster, uses separate cache)
cd libs/langchain && make lint_tests
```

Mypy caches results in `.mypy_cache` by default. Use `.mypy_cache_test` for test-only type checking to avoid cache conflicts.

## Testing Commands

### Run All Unit Tests

```bash
cd libs/core
make test
```

Unit tests live in `tests/unit_tests/` with no network calls allowed. Tests run with:
- `pytest` for test execution
- `xdist` (-n auto) for parallelization across CPU cores
- `--disable-socket --allow-unix-socket` to prevent accidental network calls
- Snapshot updates via `--snapshot-update` (when using syrupy)

**Special case: langchain_v1**

The `langchain_v1` package requires Docker services (PostgreSQL and Redis) for certain tests:

```bash
cd libs/langchain_v1
make test  # Automatically starts/stops services
```

The `make test` target in `langchain_v1` uses `docker compose` to manage these services and sets `LANGGRAPH_TEST_FAST=0` to run the full test suite.

### Run Specific Test File or Directory

```bash
# Using make with TEST_FILE parameter
make test TEST_FILE=tests/unit_tests/agents/test_agent.py

# Or use uv directly
uv run --group test pytest tests/unit_tests/agents/test_agent.py -v

# Specify test class or method
uv run --group test pytest tests/unit_tests/agents/test_agent.py::TestAgent::test_invoke -v
```

The `TEST_FILE` parameter accepts:
- Single file: `tests/unit_tests/agents/test_agent.py`
- Directory: `tests/unit_tests/agents/`
- Test identifier: `tests/unit_tests/agents/test_agent.py::TestClass::test_method`

### Test in Watch Mode

Auto-re-run tests as code changes:

```bash
make test_watch
```

Uses `pytest-watcher` (via `ptw` command) and automatically updates snapshots. Ideal for test-driven development.

### Extended Tests

Some packages mark slower tests with `@pytest.mark.extended`:

```bash
make extended_tests
```

### Coverage Reports

Generate code coverage reports:

```bash
make coverage
```

Produces both XML and term-missing reports showing which lines of code are not covered by tests. The configuration comes from `.coveragerc` in each package. Results are useful for identifying untested code paths and improving test coverage.

**Note**: `langchain_v1` includes special coverage targets:
- `make coverage_agents`: Focuses coverage on agent middleware code (`tests/unit_tests/agents/` and `langchain.agents` module)

### Integration Tests

Integration tests live in `tests/integration_tests/` and require network access, API keys, and the `test_integration` dependency group:

```bash
make integration_tests
```

This command ensures both `test` and `test_integration` groups are installed, which include SDK clients and mock utilities.

**Multi-version SDK testing** (partner packages):

Some partner packages test compatibility with multiple major versions of their SDK. For example, `libs/partners/anthropic`:

```bash
cd libs/partners/anthropic
# Test with anthropic 0.x (uses httpx)
uv run --with 'anthropic>=0.120.0,<1.0.0' --group test --group test_integration pytest -v tests/integration_tests/test_chat_models.py::test_stream

# Test with anthropic 1.x (uses httpx2)
uv run --with 'anthropic>=1.0.0,<2.0.0' --group test --group test_integration pytest -v tests/integration_tests/test_chat_models.py::test_stream
```

The `--with` flag temporarily adds the specified version to the environment without modifying `uv.lock`.

## Debugging Tests

### Verbose Output

```bash
# With single verbosity (-v)
uv run --group test pytest tests/unit_tests/agents/test_agent.py -v

# With double verbosity (-vv) shows assertion details and progress
uv run --group test pytest tests/unit_tests/ -vv

# Use make with PYTEST_EXTRA parameter
make test PYTEST_EXTRA="-vv"
```

### Drop Into Debugger

Use pytest's built-in debugger integration:

```bash
# Stop at first failure and drop into pdb
uv run --group test pytest tests/unit_tests/agents/test_agent.py --pdb

# Trace execution (sets breakpoint in debugger immediately, runs slower)
uv run --group test pytest tests/unit_tests/agents/test_agent.py --trace

# Drop into pdb on failures with short traceback
uv run --group test pytest tests/unit_tests/agents/test_agent.py --pdb --tb=short
```

**Interactive debugging in tests:**

Add a breakpoint in your test code:

```python
def test_my_function():
    result = my_function()
    breakpoint()  # Debugger stops here when pytest runs
    assert result == expected
```

Then run:

```bash
uv run --group test pytest tests/unit_tests/my_test.py -s  # -s prevents output capture
```

**Debugging with IDE:**

Most IDEs (VS Code, PyCharm) can attach directly to `uv run` processes:

1. Set breakpoints in your IDE
2. Configure launch configuration to run `uv run --group test pytest <path>`
3. Run with debugger attached

### List Tests Without Running

```bash
# Collect and display all tests
uv run --group test pytest tests/unit_tests/ --collect-only

# Collect tests matching a pattern
uv run --group test pytest --collect-only -q tests/unit_tests/ -k "agent"
```

### Run Tests Matching a Pattern

```bash
# Run all tests with "agent" in name
uv run --group test pytest -k "test_agent" tests/unit_tests/

# Exclude tests
uv run --group test pytest -k "not slow" tests/unit_tests/

# Use make with PYTEST_EXTRA
make test PYTEST_EXTRA="-k test_agent -vv"
```

### Stop on First Failure

```bash
# Exit on first failure
uv run --group test pytest tests/unit_tests/agents/ -x

# Use in make
make test PYTEST_EXTRA="-x"
```

## CI/CD Workflows

The repository uses GitHub Actions workflows to automate testing, linting, and release processes. Understanding these workflows helps predict test results locally before pushing.

### Unit Testing Workflow (`_test.yml`)

Triggered on pull requests and scheduled runs:

- **Purpose**: Run unit tests with both current and minimum supported dependency versions to ensure compatibility
- **Working Directory**: Specified per package (e.g., `libs/core`, `libs/partners/anthropic`)
- **Python Versions**: Each package specifies supported versions (e.g., 3.10–3.14)
- **Job Steps**:
  1. Checkout code
  2. Set up Python + uv with caching (cache-suffix: `test-<package>`)
  3. Install test dependencies: `uv sync --group test --dev`
  4. Run unit tests: `make test PYTEST_EXTRA=-q`
  5. Calculate minimum dependency versions from `pyproject.toml`
  6. Re-run tests with minimum versions to verify backward compatibility
  7. Verify working directory is clean (no unintended files modified)

**Key Details**:
- Tests run with `UV_FROZEN=true` and `UV_NO_SYNC=true` to use pre-computed lock files
- Each job has 20-minute timeout
- Minimum version testing only runs if minimum versions can be calculated

### Linting Workflow (`_lint.yml`)

Runs linting and type checks on code changes:

- **Purpose**: Enforce code quality and style consistency across packages
- **Job Steps**:
  1. Set up Python + uv
  2. Install lint and typing dependencies: `uv sync --group lint --group typing`
  3. Lint package code: `make lint_package`
  4. Install test dependencies (depends on package type)
  5. Lint test code: `make lint_tests`

**Output**: Uses `RUFF_OUTPUT_FORMAT: github` to show violations as inline GitHub annotations

### Integration Testing Workflow (`integration_tests.yml`)

Scheduled daily (1 PM UTC) or manual dispatch:

- **Purpose**: Test compatibility with live APIs and external services
- **Matrix Configuration**:
  - Python versions: defaults to 3.11 and 3.14, overridable per input
  - Working directories: defaults to partner packages (openai, anthropic, fireworks, groq, etc.)
  - Supports manual override via `working-directory-override` parameter
  - Supports exclusion via comma-separated `exclude` parameter
- **Dynamic Matrix**: The `compute-matrix` job generates test matrix based on inputs
- **Job Steps**:
  1. Checkout main repo and external repos (google, aws)
  2. Authenticate to Google Cloud (via OIDC) and AWS
  3. Organize external library structure into monorepo layout
  4. Set up Python + uv
  5. Install dependencies: `uv sync --group test --group test_integration`
  6. For external packages, overlay local editable installs to test current branch
  7. Build LangSmith metadata (GitHub context, run info)
  8. Run integration tests with full credentials and tracing enabled
- **Environment**: "Scheduled testing" with access to secrets and API keys
- **Concurrency**: Serialized per (working-directory, python-version) to prevent race conditions with shared live APIs

**Key Details**:
- Sets `LANGSMITH_TRACING: true` and routes traces to LangSmith for observability
- Tags traces with package name, Python version, and git SHA
- 30-minute timeout per job
- Fail-fast disabled so all packages are tested even if one fails

### Release Workflow (`_release.yml`)

Manually triggered to publish packages to PyPI:

- **Purpose**: Build and publish distribution packages with version validation and security checks
- **Working Directory**: Specified as short name (e.g., `core`, `anthropic`) or full path override
- **Configuration Inputs**:
  - `release-version`: Expected version (must match `pyproject.toml`)
  - `dangerous-nonmaster-release`: Allow releases from non-master branches (hotfix only)
  - `allow-prereleases`: Enable prerelease dependency resolution
  - `skip-prior-published-package-checks`: Skip testing prior packages against new core
- **Build Job** (`build`):
  - Only runs from `master` branch (or with override)
  - Environment: "Release" (for trusted publishing credentials)
  - Timeout: 20 minutes
  - Steps:
    1. Checkout code (without credentials)
    2. Set up Python + uv
    3. Validate release bypasses if any are enabled
    4. Check version: Extract from `pyproject.toml`, verify not already published on PyPI
    5. Build distribution: `uv build` creates wheels and sdist
    6. Compute SHA256 checksums of dist files
  - Outputs: package name, version, checksums (passed to publish job)
- **Security Pattern**: Build job separated from publish job to prevent credential exposure to untrusted build code

**Key Details**:
- Uses `UV_FROZEN=true` and `UV_NO_SYNC=true` for reproducible builds
- PyPI version lookup prevents accidental republishing
- Supports prerelease versions (e.g., `0.1.0rc1`)
- Release notes can be prepended to auto-generated notes
- Publish job uses PyPA's trusted publishing (OpenID Connect) instead of PyPI tokens

## Per-Package Development Workflow

To develop a single package in the monorepo:

```bash
# Example: work on langchain_v1
cd libs/langchain_v1

# 1. Install all dependencies
uv sync --all-groups

# 2. Run tests on changes
make test_watch  # Terminal 1

# 3. Edit code in Terminal 2
# Changes auto-trigger re-run in Terminal 1

# 4. Before committing
make format
make lint
make test

# 5. Commit (pre-commit hooks run automatically)
git commit -m "feat(langchain_v1): description"
```

Each package follows the same Makefile structure with consistent targets.

## Make Targets Reference

All packages support these standard make targets:

| Target | Purpose |
|--------|---------|
| `make test` | Run all unit tests (parallel with xdist) |
| `make test TEST_FILE=<path>` | Run tests in specific file/directory |
| `make test_watch` | Run tests in watch mode (auto-rerun) |
| `make extended_tests` | Run only `@pytest.mark.extended` tests |
| `make integration_tests` | Run integration tests (requires API keys) |
| `make coverage` | Run tests and generate coverage report |
| `make lint` | Run ruff check + ruff format --diff + mypy |
| `make lint_diff` | Lint only changed files (git diff vs master) |
| `make lint_package` | Lint package code only (skip tests) |
| `make lint_tests` | Lint test code only (faster) |
| `make format` | Apply ruff format + ruff check --fix |
| `make format_diff` | Format only changed files |
| `make type` | Run mypy type checking |
| `make check_version` | Validate version consistency (package-specific) |
| `make help` | Display available targets |

Package-specific targets vary; run `make help` in a package directory to see all available options.

## Environment Variables

The Makefiles use environment variables to control behavior. These are set via `.EXPORT_ALL_VARIABLES` in each Makefile:

| Variable | Purpose | Default |
|----------|---------|---------|
| `UV_FROZEN` | Prevent lock file changes during `uv sync` | `true` (set in all Makefiles) |
| `TEST_FILE` | Path to test file or directory | `tests/unit_tests/` |
| `PYTEST_EXTRA` | Extra pytest options (e.g., `-vv`, `-x`, `-k "pattern"`) | (empty) |
| `PYTHON_FILES` | Files to lint/format (used by `make lint_diff`, `make format_diff`) | `.` (all files) |
| `MYPY_CACHE` | Mypy cache directory for type checking | `.mypy_cache` |
| `LANGCHAIN_TRACING_V2` | LangSmith tracing flag (unset during tests) | (unset) |
| `LANGGRAPH_TEST_FAST` | Use in-memory services (langchain_v1 only) | `0` (use real Docker services) |

**Example: Run fast tests with verbosity:**

```bash
make test PYTEST_EXTRA="-vv" TEST_FILE=tests/unit_tests/agents
```

**Example: Run lint_tests with custom cache:**

```bash
make lint_tests MYPY_CACHE=.mypy_cache_test
```

**Example: Run only extended tests (langchain_v1):**

```bash
cd libs/langchain_v1
make extended_tests
```

## Lock File Management

The `uv.lock` file in each package pins exact dependency versions for reproducible builds and consistency across developers. All Makefiles set `UV_FROZEN=true` via `.EXPORT_ALL_VARIABLES` to prevent unintended lock changes during regular `uv sync` operations.

### Updating Locks

When you modify `pyproject.toml` (adding/removing/updating dependencies or groups), regenerate the lock file:

```bash
# From a package directory
uv lock

# Regenerate all core package locks
cd libs && make lock

# Verify all locks are up-to-date (CI check)
cd libs && make check-lock
```

The `check-lock` target verifies locks match the current `pyproject.toml` without modifying them—useful for CI/CD to ensure lock files aren't stale.

**Important**: Do not commit changes to `uv.lock` from `uv sync` with `UV_FROZEN=false`. Instead, intentionally run `uv lock` to regenerate locks when dependencies change, then commit the result.

## Common Workflows

### Before Committing

```bash
# 1. Format code
make format

# 2. Run linting and type checks
make lint

# 3. Run tests
make test

# 4. Commit (pre-commit hooks run automatically)
git commit -m "feat(core): description"
```

Alternatively, let pre-commit hooks handle formatting/linting:

```bash
make test
git add .
git commit  # or pre-commit run --all-files first
```

### Iterative Development

For fast feedback during development:

```bash
# Terminal 1: Watch tests
make test_watch

# Terminal 2: Edit code and format on save
make format
```

Tests in Terminal 1 auto-rerun when files change.

### Fixing Lint Errors

When `make lint` fails:

```bash
# 1. Auto-fix formatting and simple lint issues
make format

# 2. Re-check
make lint

# 3. Fix remaining issues manually (e.g., mypy type errors)
# Edit source files, then:
make type
```

For faster iteration on specific files:

```bash
# Format and lint single file
uv run --group lint ruff check --fix langchain/agents/agent.py
uv run --group lint ruff format langchain/agents/agent.py
uv run --group typing mypy langchain/agents/agent.py
```

## Troubleshooting

### Lock file out of sync

```bash
# Regenerate lock for current package
uv lock

# Or check if lock is up-to-date
uv lock --check

# If conflicts, reset and regenerate
rm uv.lock
uv lock
```

### Dependencies not installed

```bash
# Ensure all groups are installed
uv sync --all-groups

# Or just the test group
uv sync --group test

# Reinstall from scratch
rm uv.lock
uv sync --all-groups
```

### Tests fail with "no network" error

This is intentional—unit tests have socket restrictions to prevent accidental network calls. For integration tests:

```bash
make integration_tests
```

To bypass socket restrictions temporarily (for debugging):

```bash
uv run --group test pytest --disable-socket=false tests/unit_tests/
```

### Ruff or mypy not found

```bash
# Install lint and typing groups
uv sync --group lint --group typing

# Or just all groups
uv sync --all-groups

# Verify ruff and mypy are available
uv run --group lint ruff --version
uv run --group typing mypy --version
```

### Pre-commit hook fails locally but passes in CI

This usually indicates a Python version mismatch or missing dependency groups:

```bash
# Check Python version matches CI
python --version  # Should match pyproject.toml requires-python

# Ensure all groups are installed
uv sync --all-groups

# Run pre-commit hooks manually to debug
pre-commit run --all-files

# If still failing, try with verbose output
pre-commit run --all-files --verbose
```

If a specific hook fails, you can run it in isolation:

```bash
# Run just the core package hooks
pre-commit run core --all-files

# Run version check hooks
pre-commit run core-version --all-files
```

### Cache clearing

If you encounter stale cache issues:

```bash
# Clear mypy cache
rm -rf .mypy_cache .mypy_cache_test

# Clear pytest cache
rm -rf .pytest_cache

# Clear ruff cache
rm -rf .ruff_cache

# Full clean: reinstall environment
rm uv.lock
uv sync --all-groups
```

### Dependency conflicts

When dependency resolution fails:

```bash
# From package directory
rm uv.lock
uv lock

# Or check for specific conflicts
uv sync --all-groups
```

### Python version mismatch

If you get errors about unsupported Python versions:

```bash
# Check your current Python version
python --version

# Check the package's required version
grep "requires-python" pyproject.toml

# Switch to correct version (if using pyenv)
pyenv local 3.12  # or your required version

# Reinstall with correct version
rm -rf .venv uv.lock
uv sync --all-groups
```

Each package specifies `requires-python` in its `pyproject.toml`. The full LangChain monorepo supports Python 3.10–3.14.

## Related Documentation

- [Quickstart](/openwiki/quickstart.md): Getting started with LangChain development
- [CI Workflows](/openwiki/operations/ci-workflows.md): GitHub Actions, release processes, and automation
- [Unit Tests](/openwiki/testing/unit-tests.md): Unit test structure, fixtures, and best practices
- [Integration Tests](/openwiki/testing/integration-tests.md): Integration test setup, Docker services, and API mocking
