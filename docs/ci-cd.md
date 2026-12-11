# CI/CD validation strategy

Validation only. There is **no** cloud deploy stage and **no** deployment
secrets in GitHub Actions.

## Workflows

| Workflow | Runner | Trigger | Role |
|----------|--------|---------|------|
| [`ci.yml`](../.github/workflows/ci.yml) | `ubuntu-latest` | PRs + pushes to `main` | Required portable validation |
| [`release-validation.yml`](../.github/workflows/release-validation.yml) | `ubuntu-latest` | `v*` tags or `workflow_dispatch` | Release artifacts, CLI install, manifest; optional gated deploy |
| [`macos-integration.yml`](../.github/workflows/macos-integration.yml) | `macos-14` | Label `macos-integration` or dispatch | Optional macOS **unit** smoke (no live Metal) |
| [`apple-silicon-integration.yml`](../.github/workflows/apple-silicon-integration.yml) | Self-hosted `apple-silicon-metal` | `workflow_dispatch` or Release published | Optional live vLLM-Metal (fail closed) |

Common policy:

- Pinned Actions (`actions/checkout@v4.2.2`, `astral-sh/setup-uv@v5.4.1`,
  `actions/upload-artifact@v4.6.0`)
- `permissions: contents: read`
- uv + Python 3.12 with lockfile caching
- Linux jobs **never** depend on Apple Metal, MLX, or a local vLLM server

## Linux CI stages (`ci.yml`)

1. Checkout + uv setup (cache on `uv.lock` / `pyproject.toml`)
2. `uv sync --locked --all-groups`
3. `ruff check .`
4. `ruff format --check .`
5. Unit tests with `LOCAL_INFERENCE_PROFILE=test` → `reports/pytest.xml`
6. `uv build` → `dist/`
7. `scripts/validate_config_and_cli.py` → profile load, invalid config rejected,
   CLI `--help` for all commands (no inference server)
8. `scripts/validate_benchmark_results.py` → platform schema v1 fixture +
   historical `results/*.json`
9. Upload `reports/` and `dist/` artifacts

## Release validation (`release-validation.yml`)

### Offline (required)

1. Unit tests
2. `uv build`
3. `scripts/validate_release.py`:
   - wheel + sdist present
   - install wheel into a fresh venv; invoke CLI + `__version__`
   - config/CLI + benchmark schema checks
   - write `reports/release-manifest.json`
4. Upload artifacts

Offline validation explicitly records deployment validation as `not_run` and
**does not** claim deployment success.

### Deployment validation (gated)

Runs only if `ENABLE_RELEASE_DEPLOYMENT_VALIDATION=true`, and still fails closed
unless the runner sets `LOCAL_INFERENCE_RUNTIME_READY=1` or
`LOCAL_INFERENCE_METAL_READY=1`. Then:

```bash
uv run python -m local_inference_platform --json release validate-deployment \
  --output reports/deployment-validation-report.json
```

`success` requires readiness **and** passing smoke; failures exit non-zero and
attempt cleanup.

### Version / manifest strategy

Canonical version: `[project].version` in `pyproject.toml`. Manifest fields:
`package_version`, `git_commit`, `python_version`, `platform`,
`build_timestamp`. See also the short release notes retained in
[RELEASE.md](RELEASE.md).

## Optional macOS / Apple Silicon

| Job / workflow | Gate | Behavior |
|----------------|------|----------|
| macOS unit smoke | dispatch or `macos-integration` label | pytest only; **no** live Metal |
| GitHub-hosted Metal redirect | `ENABLE_METAL_INTEGRATION=true` | Emits `metal_validation: not_run` artifact; not Metal success |
| Apple Silicon live Metal | `ENABLE_APPLE_SILICON_INTEGRATION=true` + dispatch/release | Self-hosted labels `self-hosted,macOS,ARM64,apple-silicon-metal`; preflight → deploy → smoke → short benchmark → **always stop** (stop failure fails the job); `metal-conclusion` emits `not_run` / `failed` / `passed` and exits 0 **only** for `passed` |

Runner setup, caching, resources, cleanup, and failure semantics:
[apple-silicon-runner.md](apple-silicon-runner.md).

Linux CI has **no** `needs:` relationship to Apple Silicon jobs. A green
`apple-silicon-integration` workflow means live Metal passed on a self-hosted
runner—not that Metal was skipped.

## Local equivalents

```bash
uv sync --locked --all-groups
uv run ruff check .
uv run ruff format --check .
LOCAL_INFERENCE_PROFILE=test uv run pytest --junitxml=reports/pytest.xml
uv build
uv run python scripts/validate_config_and_cli.py
uv run python scripts/validate_benchmark_results.py
uv run python scripts/validate_release.py   # after uv build
```

## Supply-chain hygiene

- Third-party Actions are pinned to full commit SHAs (tag in a trailing comment).
- [Dependabot](../.github/dependabot.yml) opens weekly PRs for `github-actions`
  and `pip` ecosystems.

## What CI proves vs what it does not

| Proved on Linux | Not proved on Linux |
|-----------------|---------------------|
| Lint/format, unit tests, package build | Metal performance |
| Config validation, CLI help | Live `/health` or smoke against vLLM |
| Benchmark JSON schema acceptance | End-to-end tokens/sec |
| Wheel installs and imports | Model download / weight integrity |
| Release tag ↔ package version (on tags) | Authenticated multi-tenant serving |
