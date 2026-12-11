# ADR 0002: RuntimeAdapter protocol and factory

## Status

Accepted

## Context

Deployment, CLI, release validation, and tests must orchestrate a runtime
without embedding engine-specific process details in every caller.

## Decision

Define a `RuntimeAdapter` protocol (`validate`, `start`, `stop`, health, smoke,
models) and construct implementations via `create_runtime_adapter`. Share
PID/flock/killpg mechanics in `ManagedProcessAdapter`. Supported runtimes:
`vllm-metal` and `llama.cpp`. Tests inject fakes and stub executables.

## Consequences

- `DeploymentController` stays engine-agnostic.
- New engines require a new adapter + factory branch, not CLI rewrites.
- Unsupported runtime names fail fast with an explicit error.
- Runtime-specific knobs (e.g. llama.cpp `ctx_size`) map in the adapter
  `from_platform` path, not in the deployment controller.
