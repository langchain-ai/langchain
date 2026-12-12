---
type: "Reference"
title: "GitHub Actions CI Workflows Reference"
description: "Complete technical reference for LangChain's GitHub Actions workflows, job configurations, triggers, matrix testing, and environment variables."
tags: [ci, workflows, github-actions, reference, automation]
verified:
  - by: openwiki/0.5.0
    at: 2026-12-12T08:18:11.243Z
sources:
  - id: openwiki-source-34e57b5a3a0c875639ab72a7
    resource: repo://.github/scripts/check_diff.py
  - id: openwiki-source-a12f520c2572fe032a111e3b
    resource: repo://.github/workflows/_compile_integration_test.yml
  - id: openwiki-source-f35e7c44cc1805709393a581
    resource: repo://.github/workflows/_lint.yml
  - id: openwiki-source-c92cc62695c6def991956428
    resource: repo://.github/workflows/_release.yml
  - id: openwiki-source-c9c292f4ecabe180cdae27ce
    resource: repo://.github/workflows/_test_pydantic.yml
  - id: openwiki-source-d8a8900818f4abab719bd1b7
    resource: repo://.github/workflows/_test_vcr.yml
  - id: openwiki-source-4d9cccca7700db7220ec055e
    resource: repo://.github/workflows/_test.yml
  - id: openwiki-source-6e3a52c89729b5704dbd7eec
    resource: repo://.github/workflows/check_diffs.yml
  - id: openwiki-source-9069a5dd5fbb579fbd5470ce
    resource: repo://.github/workflows/integration_tests.yml
generated: { by: "openwiki/0.5.0", at: "2026-12-12T08:18:11.243Z" }
---

## Overview

LangChain's CI/CD infrastructure consists of interconnected GitHub Actions workflows that enforce code quality, dependency compatibility, and release safety. The system is built on **monorepo-aware change detection** that intelligently determines which packages require testing based on file modifications, while maintaining **full test coverage** for core infrastructure changes.

**Primary workflows:**
- **`check_diffs.yml`** — PR CI with intelligent change detection and dynamic test matrix
- **`integration_tests.yml`** — Scheduled daily integration tests against live APIs
- **`_release.yml`** — Multi-stage release workflow with PyPI publication gates
- **Reusable workflows** — `_lint.yml`, `_test.yml`, `_test_pydantic.yml`, `_compile_integration_test.yml`, `_test_vcr.yml`

---

## PR CI Workflow: `check_diffs.yml`

The primary PR workflow that runs on every pull request and push to master. It performs intelligent change detection, generates a dynamic test matrix, and runs only the jobs required for the affected packages.

### Trigger Configuration

```yaml
on:
  push:
    branches: [master]
  pull_request:
  merge_group:
```

Runs on:
- Every pull request (opened, synchronized, reopened)
- Pushes to `master` branch
- GitHub merge queue participation

### Concurrency & Optimization

```yaml
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true
```

Cancels redundant runs within the same branch/PR to save CI resources. If another push arrives while the workflow is running, the earlier run is cancelled. This prevents wasting runner capacity on outdated code versions.

### Environment Variables

```yaml
env:
  UV_FROZEN: "true"      # Use frozen uv.lock (no updates)
  UV_NO_SYNC: "true"     # Skip sync for faster setup in build job
```

**UV_FROZEN** ensures reproducible dependency resolution by preventing `uv` from updating the lockfile. **UV_NO_SYNC** skips the venv sync in the build job since it only needs to run a Python script, not execute package code.

### Permissions

```yaml
permissions:
  contents: read
```

Minimal read-only access; the workflow cannot write to the repository. This is intentional for security—test jobs should not modify code.

---

## Job: `build` — Detect Changes & Set Matrix

**Purpose:** Analyze changed files and output dynamic test matrices for all downstream jobs.

**Condition:** Skips if PR has `ci-ignore` label (bypass mechanism for documentation-only changes)

**Environment:** `ubuntu-latest`

### Execution Steps

1. **Checkout Code** — `actions/checkout@v6`
2. **Setup Python 3.11** — `actions/setup-python@v7.1.0`
3. **Get Changed Files** — `Ana06/get-changed-files@v2.3.0` with JSON format output
4. **Run Tests on Change Detection Script** — `python -m unittest discover -s .github/scripts -p test_check_diff.py`
   - Validates that the change detection logic itself works correctly before using it
5. **Install Dependencies** — `python -m pip install packaging requests`
6. **Generate Test Matrices** — `python .github/scripts/check_diff.py "$ALL_CHANGED_FILES" >> $GITHUB_OUTPUT`

### Outputs (JSON Matrices)

Each output is a JSON array of job configurations passed to downstream jobs:

- **`lint`** — Linting job configurations: `[{working-directory, python-version}, ...]`
- **`test`** — Unit test configurations
- **`test-pydantic`** — Pydantic version matrix: `[{working-directory, pydantic-version, python-version}, ...]`
- **`compile-integration-tests`** — Integration test compile checks
- **`vcr-tests`** — VCR cassette-backed integration tests
- **`extended-tests`** — Extended test suites requiring additional dependencies
- **`dependencies`** — Dependency compatibility checks (future/reserved)

If a matrix is empty (`[]`), downstream jobs with `if: ${{ needs.build.outputs.X != '[]' }}` skip execution, reducing total CI time for unaffected packages.

### Change Detection Logic (`check_diff.py`)

The change detection script maps file modifications to affected packages and their dependents, ensuring that changes to core libraries trigger testing on all downstream packages.

**Core packages identified:**
- `libs/core` — Foundational types and interfaces
- `libs/langchain` — Classic LangChain API (deprecated)
- `libs/langchain_v1` — Current LangChain API (should be preferred)
- `libs/text-splitters` — Text splitting utilities
- `libs/model-profiles` — Model configuration profiles
- `libs/standard-tests` — Shared test utilities for all packages

**Partner packages:** `libs/partners/{name}/` — Provider-specific integrations (OpenAI, Anthropic, AWS, etc.)

**Detection flow:**

1. **Maps file changes → affected directories** — Determines which package directory each changed file belongs to
2. **Builds dependency graph** — Reads `pyproject.toml` for direct dependencies and `extended_testing_deps.txt` for extended test dependencies
3. **Cascades changes through dependents** — When a core package changes, all packages depending on it are added to the matrix
4. **Special handling for ignored partners** — HuggingFace is excluded from dependents (CI instability) but still runs if directly modified
5. **Infrastructure changes trigger full core tests** — Changes to `.github/workflows/`, `.github/actions/`, or `.github/scripts/check_diff.py` itself trigger `extended-tests` on all core packages
6. **Large diffs → fallback to all tests** — Diffs ≥300 files are treated as incomplete (truncated by GitHub) and trigger all package tests
7. **Skips root-level files** — Changes to `libs/README.md` don't trigger tests

**Matrix cascading:**
- Lint matrix includes all changed packages + their dependents
- Test matrix includes changed packages + their dependents  
- Extended-tests matrix is more conservative (only core packages that have changes in their hierarchy)

### Python Version Matrices

Generated per-package-type based on `pyproject.toml` and actual codebase dependencies:

| Package Type | Python Versions | Rationale |
|---|---|---|
| `libs/core` | 3.11, 3.12, 3.13, 3.14 | Broadest compatibility |
| `libs/langchain_v1` | 3.11, 3.12, 3.13, 3.14 | Broadest compatibility |
| Most packages | 3.11, 3.14 | Drop 3.12/3.13 for faster CI |
| `openai`, `perplexity` partners | 3.11, 3.14 | Drop 3.12/3.13 for faster CI |

Python versions are determined by `_get_configs_for_single_dir()` based on the package directory, allowing different packages to test against different Python versions as needed.

### Pydantic Compatibility Testing

For packages that declare Pydantic as a dependency:

1. **Read current max version** — Extract Pydantic version from `uv.lock` for the package
2. **Read minimum version** — Extract from `pyproject.toml` via `get_min_versions.py`
3. **Read core's Pydantic range** — Determine compatibility with `libs/core`
4. **Generate test matrix** — Create test for each compatible minor version
   - Example: If core supports `2.0.0-2.10.0` and package supports `2.3.0-2.10.0`, test `2.3.0, 2.4.0, ..., 2.10.0`
   - Each test uses Python 3.12 (selected for stability)
5. **Filter to compatible intersection** — Only generate configs for Pydantic versions compatible with **both** package and core

This ensures Pydantic upgrades don't break compatibility across the dependency chain.

---

## Reusable Test Workflows

The `check_diffs.yml` workflow invokes several reusable workflows via matrix-based job parallelization. Each reusable workflow handles a specific testing concern.

### Reusable Workflow: `_lint.yml`

**Invoked by:** `check_diffs.yml` → `lint` job

**Matrix:** `matrix.job-configs: ${{ fromJson(needs.build.outputs.lint) }}`

**Skips if:** `needs.build.outputs.lint == '[]'`

**Parameters:**
```yaml
with:
  working-directory: ${{ matrix.job-configs.working-directory }}
  python-version: ${{ matrix.job-configs.python-version }}
```

**Execution:**

1. Checkout code
2. Setup Python + uv (with cache for performance)
3. Install lint dependencies: `uv sync --group lint --group typing`
4. Run package linters: `make lint_package`
5. Install test dependencies (inexact mode for broader compatibility)
6. Run test linters: `make lint_tests`
7. Verify working directory is clean (no uncommitted changes)

**Ruff output format** is set to `github` to report inline annotations in PR reviews.

---

### Reusable Workflow: `_test.yml`

**Invoked by:** `check_diffs.yml` → `test` job

**Matrix:** `matrix.job-configs: ${{ fromJson(needs.build.outputs.test) }}`

**Skips if:** `needs.build.outputs.test == '[]'`

**Parameters:**
```yaml
with:
  working-directory: ${{ matrix.job-configs.working-directory }}
  python-version: ${{ matrix.job-configs.python-version }}
```

**Execution:**

1. Checkout code
2. Setup Python + uv (cache-suffix includes working directory)
3. Install test dependencies: `uv sync --group test --dev`
4. Run unit tests: `make test PYTEST_EXTRA=-q`
5. **Calculate minimum dependency versions** — Parse `pyproject.toml`, run `get_min_versions.py`
6. **Re-run tests with minimum versions** — Force-install dependencies at their declared minimums
   - Ensures compatibility across the full supported range
   - Only runs if minimum versions were found
7. Verify working directory is clean (no uncommitted changes)

This two-pass testing strategy (current + minimum versions) catches version pinning issues early.

---

### Reusable Workflow: `_test_pydantic.yml`

**Invoked by:** `check_diffs.yml` → `test-pydantic` job

**Matrix:** `matrix.job-configs: ${{ fromJson(needs.build.outputs.test-pydantic) }}`

**Skips if:** `needs.build.outputs.test-pydantic == '[]'`

**Parameters:**
```yaml
with:
  working-directory: ${{ matrix.job-configs.working-directory }}
  pydantic-version: ${{ matrix.job-configs.pydantic-version }}
  python-version: ${{ matrix.job-configs.python-version | default: '3.12' }}
```

**Execution:**

1. Checkout code
2. Setup Python + uv
3. Install test dependencies: `uv sync --group test`
4. Install specific Pydantic version: `uv pip install "pydantic~=$PYDANTIC_VERSION"`
5. Run unit tests: `make test`
6. Verify working directory is clean

Each Pydantic minor version gets its own job, allowing CI to catch regressions across the entire supported Pydantic range (e.g., 2.0, 2.1, 2.2, ..., 2.10).

---

### Reusable Workflow: `_compile_integration_test.yml`

**Invoked by:** `check_diffs.yml` → `compile-integration-tests` job

**Matrix:** `matrix.job-configs: ${{ fromJson(needs.build.outputs.compile-integration-tests) }}`

**Skips if:** `needs.build.outputs.compile-integration-tests == '[]'`

**Parameters:**
```yaml
with:
  working-directory: ${{ matrix.job-configs.working-directory }}
  python-version: ${{ matrix.job-configs.python-version }}
```

**Purpose:** Catch syntax errors, import errors, and dependency issues in integration tests **without running them** (no API credentials required).

**Execution:**

1. Checkout code
2. Setup Python + uv
3. Install integration test dependencies: `uv sync --group test --group test_integration`
4. Compile only: `uv run pytest -m compile tests/integration_tests`
5. Verify working directory is clean

This provides fast feedback on integration test code quality before slower scheduled runs execute the full test suite.

---

### Reusable Workflow: `_test_vcr.yml`

**Invoked by:** `check_diffs.yml` → `vcr-tests` job

**Matrix:** `matrix.job-configs: ${{ fromJson(needs.build.outputs.vcr-tests) }}`

**Skips if:** `needs.build.outputs.vcr-tests == '[]'`

**Parameters:**
```yaml
with:
  working-directory: ${{ matrix.job-configs.working-directory }}
  python-version: ${{ matrix.job-configs.python-version }}
```

**Packages with VCR cassettes:** `libs/partners/openai` (and others as added)

**Purpose:** Run integration tests in **playback-only mode** using pre-recorded HTTP cassettes. Detects stale cassettes caused by test input changes without requiring API credentials or making live HTTP requests.

**Execution:**

1. Checkout code
2. Setup Python + uv
3. Install test dependencies: `uv sync --group test`
4. Set fake API key (cassettes don't validate credentials): `OPENAI_API_KEY=sk-fake`
5. Run VCR tests: `make test_vcr`
6. Verify working directory is clean

---

## Job: `extended-tests`

**Environment:** `ubuntu-latest`, timeout 20 minutes

**Matrix:** `matrix.job-configs: ${{ fromJson(needs.build.outputs.extended-tests) }}`

**Skips if:** `needs.build.outputs.extended-tests == '[]'`

**Purpose:** Run extended test suites that require additional dependencies (beyond `test` group). These tests are only run when files in core packages or infrastructure change to avoid unnecessary CI burden.

**Execution:**

```bash
uv venv
uv sync --group test
VIRTUAL_ENV=.venv uv pip install -r extended_testing_deps.txt
VIRTUAL_ENV=.venv make extended_tests
```

Creates a fresh venv, installs base dependencies, then overlays additional extended test dependencies from `extended_testing_deps.txt` (which may contain editable installs of partner packages).

**Verification:** Ensures working directory remains clean after extended tests (no uncommitted changes).

---

## Job: `check-release-options`

**Environment:** `ubuntu-latest`

**Condition:** `github.repository_owner == 'langchain-ai'` (main repo only, blocks forks)

**Purpose:** Validates that the release workflow dropdown options in `_release.yml` match actual package directories on disk. This prevents manual release attempts on non-existent packages.

**Execution:**

```bash
python -m pip install pyyaml pytest
python -m pytest .github/scripts/test_release_options.py -v
```

Runs pytest against a validation script that compares the hardcoded dropdown options with the actual directory structure.

---

## Job: `ci_success` — Final Status Aggregator

**Environment:** `ubuntu-latest`

**Depends on:** All upstream jobs (lint, test, compile-integration-tests, vcr-tests, extended-tests, test-pydantic, check-release-options)

**Purpose:** Aggregate check status for GitHub branch protection. This job always runs (`if: always()`) and reports a single pass/fail result to the merge queue.

**Condition:**
```yaml
if: always()  # Run regardless of upstream failures
```

**Logic:**
- Passes only if **all** upstream jobs passed or were skipped
- Fails if **any** upstream job failed or was cancelled
- Exit code: `0` (all pass) or `1` (any failure/cancellation)

**Outputs:**
```yaml
env:
  JOBS_JSON: ${{ toJSON(needs) }}
  RESULTS_JSON: ${{ toJSON(needs.*.result) }}
  EXIT_CODE: ${{!contains(needs.*.result, 'failure') && !contains(needs.*.result, 'cancelled') && '0' || '1'}}
```

GitHub branch protection rules can require this job to pass before allowing merges, ensuring a consistent gate for PR quality.

---

## Scheduled Integration Tests Workflow: `integration_tests.yml`

Runs integration tests against live APIs on a daily schedule and supports manual dispatch for testing specific packages or Python versions.

### Trigger Configuration

```yaml
on:
  workflow_dispatch:
    inputs:
      working-directory:
        type: choice
        default: "all"
        options: [all, core, langchain, langchain_v1, text-splitters, standard-tests, 
                  model-profiles, anthropic, aws, chroma, deepseek, exa, fireworks, 
                  google-genai, google-vertexai, groq, huggingface, mistralai, nomic, 
                  ollama, openai, openrouter, perplexity, qdrant, typesafe, xai]
      working-directory-override:
        type: string
        description: "Manual override — takes precedence (e.g. libs/partners/partner-xyz)"
      exclude:
        type: string
        description: "Comma-separated short names to exclude from 'all' run (e.g. openai,anthropic)"
      python-version-override:
        type: string
        description: "Python version override — single version (e.g. 3.12) or uses default 3.11, 3.14"
  schedule:
    - cron: "0 13 * * *"  # Daily at 1:00 PM UTC (9 AM EDT, 6 AM PDT)
```

Runs:
- Manually via `workflow_dispatch` on demand (from any branch)
- Daily at 1 PM UTC via scheduled cron (main repo only)

### Environment Variables

```yaml
env:
  UV_FROZEN: "true"
  DEFAULT_LIBS: >-
    ["libs/partners/openai",
    "libs/partners/anthropic",
    "libs/partners/fireworks",
    "libs/partners/groq",
    "libs/partners/mistralai",
    "libs/partners/xai",
    "libs/partners/google-vertexai",
    "libs/partners/google-genai",
    "libs/partners/aws"]
```

**DEFAULT_LIBS** specifies which partner packages get integration tested on each scheduled run. These are the most critical integrations for stability.

### Job: `compute-matrix`

**Condition:** `github.repository_owner == 'langchain-ai' || github.event_name != 'schedule'`

Prevents forks from running scheduled jobs (which consume secrets), but allows manual dispatch from forks.

**Purpose:** Generate test matrix based on inputs or defaults.

**Outputs:**
```yaml
outputs:
  matrix: ${{ steps.set-matrix.outputs.matrix }}
  python-versions: ${{ steps.set-matrix.outputs.python-versions }}
```

**Matrix computation:**

Priority order: **override string > dropdown choice > DEFAULT_LIBS**

1. If `working-directory-override` is set → use it as a single-entry list
2. Else if dropdown choice is not "all" → map short name to full path
3. Else if `exclude` list provided → remove those packages from DEFAULT_LIBS
4. Else → use DEFAULT_LIBS

Maps short names to full paths:
- Core: `core` → `libs/core`, `langchain` → `libs/langchain`, etc.
- Partners: `openai` → `libs/partners/openai`, etc.

**Python version handling:**
- Default: `["3.11", "3.14"]` (broadest testing)
- If `python-version-override` specified: `["3.12"]` (single version)
- Output: `python-versions=${{ python-versions }}` for use by `test-dependents` job

Final matrix includes all combinations:
```json
{
  "include": [
    {"working-directory": "libs/partners/openai", "python-version": "3.11"},
    {"working-directory": "libs/partners/openai", "python-version": "3.14"},
    {"working-directory": "libs/partners/anthropic", "python-version": "3.11"},
    ...
  ]
}
```

### Job: `integration-tests`

**Environment:** `ubuntu-latest`, 30 minute timeout

**Environment approval:** "Scheduled testing" (restricts secret access to this job)

**Concurrency:** Per `(working-directory, python-version)` pair with **no cancellation**

```yaml
concurrency:
  group: integration-tests-${{ matrix.working-directory }}-${{ matrix.python-version }}
  cancel-in-progress: false
```

No cancellation prevents live API credential conflicts when both manual and scheduled runs target the same package (manual runs block scheduled until complete).

**Matrix:** `include: ${{ fromJSON(needs.compute-matrix.outputs.matrix).include }}`

**Repository checkouts:**

The job checks out the monorepo plus external repositories with separate packages:

```yaml
- uses: actions/checkout@v6
  with:
    path: langchain              # Main monorepo

- uses: actions/checkout@v6
  with:
    repository: langchain-ai/langchain-google
    path: langchain-google       # Google packages (external)

- uses: actions/checkout@v6
  with:
    repository: langchain-ai/langchain-aws
    path: langchain-aws          # AWS packages (external)
```

**External package reorganization:**

Since Google and AWS maintain separate repositories with separate versioning, the job reorganizes their structure to fit into the monorepo:

```bash
rm -rf langchain/libs/partners/google-genai langchain/libs/partners/google-vertexai
mv langchain-google/libs/genai langchain/libs/partners/google-genai
mv langchain-google/libs/vertexai langchain/libs/partners/google-vertexai
mv langchain-aws/libs/aws langchain/libs/partners/aws
```

**Dependency installation strategy:**

- **Partner packages** (in-monorepo) use `[tool.uv.sources]` in `pyproject.toml` to automatically resolve `langchain-core`, `langchain-v1` to local editable installs
- **External packages** (Google, AWS) don't declare `[tool.uv.sources]`, so `uv sync` pulls from PyPI by default
- **Solution:** Overlay local editable installs after sync for external packages:

```bash
cd langchain/${{ matrix.working-directory }}
uv sync --group test --group test_integration

case "${{ matrix.working-directory }}" in
  libs/partners/google-genai)
    uv pip install -e $GITHUB_WORKSPACE/langchain/libs/core \
                   -e $GITHUB_WORKSPACE/langchain/libs/standard-tests
    ;;
  libs/partners/google-vertexai)
    uv pip install -e $GITHUB_WORKSPACE/langchain/libs/core \
                   -e $GITHUB_WORKSPACE/langchain/libs/langchain_v1 \
                   -e $GITHUB_WORKSPACE/langchain/libs/standard-tests
    ;;
  libs/partners/aws)
    uv pip install -e $GITHUB_WORKSPACE/langchain/libs/core \
                   -e $GITHUB_WORKSPACE/langchain/libs/langchain_v1 \
                   -e $GITHUB_WORKSPACE/langchain/libs/langchain \
                   -e $GITHUB_WORKSPACE/langchain/libs/standard-tests \
                   -e $GITHUB_WORKSPACE/langchain/libs/partners/anthropic
    ;;
esac
```

This pattern ensures external packages test against the current branch's core code, not released PyPI versions.

**Execution:**
```bash
cd langchain/${{ matrix.working-directory }}
make integration_tests
```

**LangSmith metadata injection:**

Each test run injects GitHub metadata for observability in LangSmith:

```bash
metadata=$(jq -nc \
  --arg github_sha "$GITHUB_SHA" \
  --arg github_run_id "$GITHUB_RUN_ID" \
  --arg github_run_attempt "$GITHUB_RUN_ATTEMPT" \
  --arg github_run_url "$GITHUB_RUN_URL" \
  '{github_sha: $github_sha, github_run_id: $github_run_id, github_run_attempt: $github_run_attempt, github_run_url: $github_run_url, ...}')
echo "LANGSMITH_METADATA=$metadata" >> "$GITHUB_ENV"
```

**Live API credentials injected:**

The job runs in the "Scheduled testing" environment, which provides access to secrets for 20+ external services:

- LangSmith (Tracing, Gateway)
- OpenAI (+ Azure endpoints)
- Anthropic (Files API)
- Google (Vertex AI, GenAI, Search)
- Mistral, Groq, Huggingface, EXA, Nomic, WatsonX
- Astra DB, Elasticsearch, MongoDB Atlas
- Upstage, Fireworks, XAI, DeepSeek, Ollama, OpenRouter, and others

Environment variables are passed explicitly to each job, limiting credential exposure scope.

---

### Job: `test-dependents` — External Dependent Testing

**Purpose:** Verify that external packages depending on LangChain continue to function with current code.

**Condition:** Runs on main repo or manual dispatch (no scheduled runs on forks)

**Matrix:**
- Python versions: `${{ fromJSON(needs.compute-matrix.outputs.python-versions) }}` (default: 3.11, 3.14)
- Packages:
  - `deepagents` from `langchain-ai/deepagents` repository

**Repository checkouts:**
```yaml
- uses: actions/checkout@v6
  with:
    path: langchain              # Main LangChain monorepo

- uses: actions/checkout@v6
  with:
    repository: langchain-ai/deepagents
    path: deepagents             # External dependent package
```

**Dependency resolution pattern:**

Unlike partner packages (which use `[tool.uv.sources]`), external dependents live in separate repos and must explicitly override local versions:

```bash
cd deepagents
uv sync --group test
uv pip install \
  -e $GITHUB_WORKSPACE/langchain/libs/core \
  -e $GITHUB_WORKSPACE/langchain/libs/langchain_v1
```

The `-e` flag installs in editable mode, so the external package imports the current branch's LangChain code rather than PyPI releases.

**Execution:** `make test` in external package directory

**Purpose:** Catches breaking changes in core APIs that would affect downstream users before they hit public releases.

---

## Release Workflow: `_release.yml`

Multi-stage release workflow that builds, validates, publishes to PyPI, and creates GitHub releases. Can be triggered manually or called as a reusable workflow from external orchestration tools.

### Trigger & Input Configuration

```yaml
on:
  workflow_call:
    inputs:
      working-directory:
        required: true
        type: string
        description: "Package directory (e.g. libs/core or libs/partners/openai)"
      release-version:
        type: string
        default: ""
        description: "Expected version; if provided, must match pyproject.toml"
      allow-prereleases:
        type: boolean
        default: false
        description: "Allow transitive prerelease dependencies"
      skip-prior-published-package-checks:
        type: string
        default: "none"
        description: "Skip checks for specific partners (none, anthropic, openai, all)"
      release-notes:
        type: string
        default: ""
        description: "Text prepended to auto-generated release notes"
  workflow_dispatch:
    inputs:
      working-directory:
        type: choice
        options: [core, langchain, langchain_v1, text-splitters, standard-tests, 
                  model-profiles, anthropic, chroma, deepseek, exa, fireworks, 
                  groq, huggingface, mistralai, nomic, ollama, openai, openrouter, 
                  perplexity, qdrant, typesafe, xai]
      release-version:
        type: string
        required: true
        default: "0.1.0"
      dangerous-nonmaster-release:
        type: boolean
        default: false
        description: "Release from non-master branch (hotfix only)"
      allow-prereleases:
        type: boolean
        default: false
      skip-prior-published-package-checks:
        type: choice
        options: [none, anthropic, openai, all]
        default: "none"
      release-notes:
        type: string
        default: ""
```

### Environment Variables & Path Resolution

```yaml
env:
  PYTHON_VERSION: "3.11"
  UV_FROZEN: "true"
  UV_NO_SYNC: "true"
  EFFECTIVE_WORKING_DIR: >-
    ${{ inputs.working-directory-override
      || (startsWith(inputs.working-directory, 'libs/') && inputs.working-directory)
      || (contains(...core packages...) && format('libs/{0}', inputs.working-directory))
      || format('libs/partners/{0}', inputs.working-directory)
    }}
```

Resolves short dropdown names to full paths:
- `core` → `libs/core`
- `openai` → `libs/partners/openai`
- Full paths like `libs/partners/partner-xyz` pass through unchanged

### Job: `build` — Build Distribution

**Environment:** Release (approval required)

**Condition:** `github.repository_owner == 'langchain-ai' && (master || dangerous-nonmaster-release)`

Prevents unauthorized builds on forks and non-master branches (unless explicitly overridden).

**Outputs:**
```yaml
outputs:
  pkg-name: ${{ steps.check-version.outputs.pkg-name }}
  version: ${{ steps.check-version.outputs.version }}
  dist-sha256sums: ${{ steps.dist-checksums.outputs.sha256sums }}
```

**Execution steps:**

1. **Checkout** (no credentials persisted)
2. **Setup Python + uv** (cache disabled for security—prevent compromised dependencies)
3. **Log release bypasses** (if any safety overrides were selected)
4. **Check version**:
   - Read `pyproject.toml` for declared version
   - Validate against input `release-version` (if provided)
   - Query PyPI: version must not exist
   - Fail closed if PyPI unreachable (never assume version is free if we can't verify)
5. **Build distribution**: `uv build` → `.whl` + `.tar.gz`
6. **Compute SHA256 checksums** (for verification in subsequent jobs)
7. **Upload artifact** (passed to downstream jobs)

**Security note:** Build job is **separate from release job** to avoid sharing permissions (build is read-only, release has PyPI credentials).

---

### Job: `release-notes` — Generate Changelog

**Depends on:** build

**Outputs:**
```yaml
outputs:
  release-body: ${{ steps.generate-release-body.outputs.release-body }}
```

**Steps:**

1. Checkout with full history (`fetch-depth: 0`)
2. **Check tags**:
   - For pre-releases: find latest base version tag or any latest tag
   - For releases: compute expected previous tag
   - Validate tag exists in git
3. **Generate release body**:
   - Use git log between tags: `git log --format="%s" PREV_TAG..HEAD -- WORKING_DIR`
   - For first release: `git rev-list --max-parents=0 HEAD`
   - Format commits into human-readable changelog

---

### Job: `pre-release-checks` — Validate Package

**Environment:** Release (approval required)

**Timeout:** 20 minutes

**Depends on:** build, release-notes

**Cache:** Disabled (catch missing dependencies early)

Comprehensive validation that the package is releasable.

**Steps:**

1. Checkout, setup Python + uv
2. **Download wheel artifact**
3. **Import package**:
   - Create venv, install wheel
   - Run: `import <pkg>; print(dir(<pkg>))`
   - Verifies no import errors or missing dependencies
4. **Sync test dependencies**: `uv sync --group test`
5. **Re-install wheel** (overwrite editable/development version)
6. **Check prerelease dependencies**:
   - Run: `check_prerelease_dependencies.py pyproject.toml`
   - Blocks if stable package depends on prerelease versions (would cause PyPI conflicts)
7. **Run unit tests**: `make tests`
8. **Get minimum versions**: Parse `pyproject.toml`, run `get_min_versions.py`
9. **Test minimum versions** (if available):
   - Force-reinstall dependencies at minimums
   - Run: `make tests PYTEST_EXTRA="-q -k 'not test_serdes'"`
10. **Import integration test dependencies** (if partner): `uv sync --group test --group test_integration`
11. **Run integration tests** (if partner only): `make integration_tests`

**API credentials** (partner packages only):
- LangSmith (Tracing, Gateway)
- OpenAI (+ Azure endpoints)
- Anthropic (Files API)
- Google (Vertex AI, GenAI, Search)
- Mistral, Groq, Huggingface, EXA, Nomic, WatsonX, Astra DB, Elasticsearch, MongoDB Atlas, Upstage, Fireworks, XAI, DeepSeek, Ollama, OpenRouter

---

### Job: `test-pypi-publish` — Publish to Test PyPI

**Environment:** Release (approval required)

**Depends on:** build, release-notes, pre-release-checks

**Permissions:** `id-token: write` (trusted publishing via OIDC)

Publishes to test.pypi.org to catch PyPI-specific issues before production.

**Steps:**

1. Checkout, download wheel artifact
2. **Verify checksums** (fail if mismatch with build job)
3. **Publish to test.pypi.org**:
   - Repository: `https://test.pypi.org/legacy/`
   - `skip-existing: true` (idempotent, allows re-runs)
   - `attestations: false` (workaround for action v1.11.0+)

---

### Job: `test-prior-published-packages-against-new-core`

**Condition:** Only for `libs/core` releases

**Depends on:** build, release-notes, test-pypi-publish, pre-release-checks

**Matrix:** Partners: `anthropic`, `openai`

Verifies that existing published versions of key partner packages still work with the new core version (backward compatibility check).

**Per-partner steps:**

1. Checkout LangChain
2. **Check if libs/core** (exit early if not)
3. Setup Python + uv
4. Download build artifact
5. **Check skip condition** (exit if skip requested for this partner)
6. **Query PyPI for latest published partner**:
   - Find latest non-yanked final release (PEP 440)
   - Fail closed if PyPI unreachable
7. **Verify git tag exists**: `git ls-remote --exit-code --tags origin <tag>`
8. **Fetch and checkout published code**:
   - Shallow fetch tag: `git fetch --depth=1 origin tag <tag>`
   - Remove current partner code, restore from tag
9. **Install and test against new core**:
   - `uv sync --group test --group test_integration`
   - `uv pip install ../../core/dist/*.whl` (override with new core)
   - `make test`
   - `make integration_tests` (with live API keys)

This ensures core changes don't break existing partner versions.

---

### Job: `test-dependents` — External Project Testing

**Condition:** Only for `libs/core` and `libs/langchain_v1` releases

**Depends on:** build, release-notes, test-pypi-publish, pre-release-checks

**Matrix:**
- Python: `[3.11, 3.13]`
- Packages: `deepagents` (from `langchain-ai/deepagents`)

Verifies external packages depending on LangChain still work with the new release.

**Steps:**

1. Checkout LangChain and external project
2. Setup Python + uv
3. Download artifact
4. **Install with overrides**:
   - `uv sync --group test`
   - `uv pip install dist/*.whl` (override external's pinned versions)
5. **Run tests**: `make test`

---

### Job: `publish` — Publish to PyPI

**Condition:** `!cancelled() && !failure()`

All upstream jobs must pass or skip (not fail or cancel).

**Environment:** Release (approval required)

**Depends on:** build, release-notes, test-pypi-publish, pre-release-checks, test-dependents, test-prior-published-packages-against-new-core

**Permissions:** `id-token: write` (trusted publishing)

**Steps:**

1. Checkout, setup Python + uv
2. Download artifact
3. **Verify checksums** (fail if mismatch)
4. **Publish to pypi.org**:
   - Uses `pypa/gh-action-pypi-publish@v1`
   - Verbose output and hash logging

---

### Job: `mark-release` — Create Git Tag & GitHub Release

**Condition:** `!cancelled() && !failure()`

**Environment:** Release (approval required)

**Permissions:** `contents: write` (git tag creation)

**Depends on:** build, release-notes, test-pypi-publish, pre-release-checks, publish

Creates the permanent Git tag and GitHub release after successful PyPI publication.

**Steps:**

1. Checkout, setup Python + uv
2. Download artifact
3. **Create release** (via `ncipollo/release-action@v1`):
   - Tag format: `<pkg-name>==<version>` (e.g., `langchain-core==0.1.5`)
   - Body: Release notes from `release-notes` job
   - Artifacts: Attach `.whl` and `.tar.gz`
   - `makeLatest: true` only for `langchain-core` (primary package)

---

## Monorepo-Aware Change Detection

LangChain uses a sophisticated change detection system to avoid unnecessary CI runs in a monorepo environment:

### File Classification

The system classifies changes into categories:

| Category | Trigger | Effect |
|----------|---------|--------|
| **Core package files** | `libs/core/**`, `libs/langchain/**`, etc. | Adds package + all dependents to test matrix |
| **Partner files** | `libs/partners/openai/**` | Adds specific partner to test matrix |
| **Standard tests** | `libs/standard-tests/**` | Triggers test on all packages that depend on it |
| **Infrastructure** | `.github/workflows/`, `.github/actions/`, `.github/scripts/check_diff.py` | Triggers extended tests on all core packages |
| **Root config** | `pyproject.toml`, `uv.lock` (at repo root) | No tests (documentation-only) |
| **Large diffs** | ≥300 files | Triggers all tests (incomplete diff, fallback) |

### Dependency Cascading

When `libs/core` changes:
1. `libs/core` itself is added to test matrix
2. All packages depending on `libs/core` are added to test matrix
3. All packages depending on those packages are added
4. Process continues until no new dependents found

This ensures that breaking changes in core APIs are caught before they affect downstream packages.

### Ignored Partners

HuggingFace (`libs/partners/huggingface`) is excluded from automatic dependents because of CI instability. It still runs if directly modified, but changes to core packages don't trigger HuggingFace tests.

---

## Configuration & Operations

### Environment Secrets

The "Scheduled testing" environment provides API credentials for:
- LangSmith (observability)
- OpenAI (GPT models)
- Anthropic (Claude)
- Google (Vertex AI, GenAI, Search)
- Cloud providers (AWS, Azure, Google Cloud)
- LLM providers (Mistral, Groq, DeepSeek, Fireworks, XAI, etc.)
- Vector databases (Chroma, Qdrant, Astra DB, MongoDB Atlas)

These are injected only into the "Scheduled testing" environment to restrict secret access scope.

### UV Configuration

All workflows use `uv` for Python dependency management:
- **UV_FROZEN=true** — Prevents lockfile updates (reproducible)
- **UV_NO_SYNC=true** — Skip venv sync where package execution isn't needed
- Cache is typically enabled (suffixed per job type) to speed up dependency installation

### Concurrency Control

- **PR CI** (`check_diffs.yml`) — Cancels in-progress runs (redundant PRs)
- **Scheduled integration tests** — No cancellation (prevents live API credential conflicts)
- **Release workflow** — Sequential gates (approval required at each stage)

### Fail-fast Behavior

Most jobs use `fail-fast: false` to allow all matrix combinations to run even if some fail. This provides comprehensive failure reporting and doesn't block unrelated tests.

---

## Important Invariants

1. **Build jobs never write** — All build/test jobs have `permissions: contents: read` only
2. **Release gates are sequential** — Each approval stage depends on upstream, preventing unauthorized bypasses
3. **Minimum version testing** — All test jobs verify compatibility with declared minimum dependency versions
4. **Cache safety** — Release workflow disables cache to catch missing dependencies
5. **Credential isolation** — Secrets are only available in specific environments (Release, Scheduled testing)
6. **Monorepo awareness** — Change detection prevents unnecessary CI for unaffected packages
