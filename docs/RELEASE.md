# Release process

Canonical CI/CD overview: **[ci-cd.md](ci-cd.md)**. Operational deploy steps:
**[deployment.md](deployment.md)** and **[operations-runbook.md](operations-runbook.md)**.

This project versions and validates releases offline first. Claiming a
**successful deployment** requires readiness and inference smoke both pass on a
real runtime; Linux CI never starts Metal/MLX/vLLM.

## Version and metadata strategy

| Field | Source |
|-------|--------|
| Package version | `[project].version` in `pyproject.toml` (canonical) |
| Runtime `__version__` | `importlib.metadata` after install; falls back to reading `pyproject.toml` |
| Git commit | `GITHUB_SHA` / `GIT_COMMIT`, else `git rev-parse HEAD` |
| Python / platform / timestamp | Generated at manifest write time (UTC `...Z`) |

Bump the version in `pyproject.toml` before cutting a release tag (`vX.Y.Z`).
Do not invent a second version constant. Offline release validation **fails**
when `GITHUB_REF` / `RELEASE_TAG` is present and the tag (with optional `v`
prefix) does not match `[project].version`.

Release manifest fields:

- `package_version`
- `git_commit`
- `python_version`
- `platform`
- `build_timestamp`

## Workflows

| Workflow | When | What |
|----------|------|------|
| [`ci.yml`](../.github/workflows/ci.yml) | PRs / `main` | Portable day-to-day validation |
| [`release-validation.yml`](../.github/workflows/release-validation.yml) | `v*` tags or manual dispatch | Release candidate checks + optional gated deploy |

### Offline release validation (required)

Runs on `ubuntu-latest` with least-privilege `contents: read`:

1. Install Python 3.12 + deps via uv (cached).
2. Unit tests (`LOCAL_INFERENCE_PROFILE=test`).
3. `uv build` (wheel + sdist).
4. `scripts/validate_release.py`:
   - Require release tag == package version when a tag ref is present.
   - Validate build artifacts exist.
   - Install the wheel into a fresh venv and invoke the CLI.
   - Configuration profile + CLI help checks.
   - Benchmark result JSON schema validation.
   - Write `reports/release-manifest.json`.
5. Upload `reports/` and `dist/` artifacts.

This stage **does not** mark deployment as successful.

### Deployment validation (gated)

Runs only when repository variable `ENABLE_RELEASE_DEPLOYMENT_VALIDATION=true`.

The job still refuses to proceed unless the runner sets
`LOCAL_INFERENCE_RUNTIME_READY=1` or `LOCAL_INFERENCE_METAL_READY=1`.

Then:

```bash
uv run python -m local_inference_platform --json release validate-deployment \
  --output reports/deployment-validation-report.json
```

Behavior:

- Starts the configured runtime, waits for readiness, runs smoke inference.
- `success` is `true` **only** when health is healthy **and** smoke status is `passed`.
- Always attempts cleanup (stop) unless `--keep-running` is set.
- Exits non-zero on any failure path.

Report fields: `runtime_identity`, `model_identity`, `startup_duration_seconds`,
`health_status`, `smoke_test_result`, `success`, `failure_reason`, `cleaned_up`,
`runtime_version` (installed vLLM CLI when discoverable; never secrets).

## Local release checklist

```bash
# 1. Bump version in pyproject.toml, commit
# 2. Offline validation
uv sync --locked --all-groups
LOCAL_INFERENCE_PROFILE=test uv run pytest
uv build
uv run python scripts/validate_release.py

# 3. On a machine with the target runtime
uv run python -m local_inference_platform release validate-deployment

# 4. Tag only after offline + (when applicable) deployment validation pass
git tag v0.1.0
git push origin v0.1.0
```

## CLI helpers

```bash
uv run python -m local_inference_platform release manifest --output reports/release-manifest.json
uv run python -m local_inference_platform release validate-deployment \
  --output reports/deployment-validation-report.json
```
