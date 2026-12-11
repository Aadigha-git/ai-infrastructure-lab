# ADR 0004: Portable Linux CI separate from gated Metal integration

## Status

Accepted

## Context

Metal/MLX/vLLM cannot be assumed on GitHub-hosted Linux runners. Requiring them
would make PRs unblockable for contributors without Apple Silicon hardware.

## Decision

- **Required** Linux CI: lint, tests, build, config/CLI help, schema validation.
- **Optional** GitHub-hosted macOS workflow: unit smoke only (no live Metal).
- **Optional** self-hosted Apple Silicon workflow (`apple-silicon-integration.yml`):
  gated by `ENABLE_APPLE_SILICON_INTEGRATION`, `workflow_dispatch` / Release
  published, runner labels `self-hosted,macOS,ARM64,apple-silicon-metal`, and
  `LOCAL_INFERENCE_METAL_READY=1`. Fail closed on missing runner/runtime/model
  config; always attempt `stop` and fail the live job if stop fails;
  `metal-conclusion` distinguishes `not_run` / `failed` / `passed` and exits
  non-zero for anything other than `passed` (disabled runs are not green Metal).
- Release offline validation similarly never claims deployment success without a
  gated live runtime.

## Consequences

- Green Linux CI proves package correctness, not inference performance.
- A green Apple Silicon workflow means live Metal passed on a self-hosted
  runner; `not_run` and live failures both fail the conclusion job.
- Live Metal verification is an explicit self-hosted operator step with its own
  workflow and conclusion job.
