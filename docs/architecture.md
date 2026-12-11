# Architecture

This document describes the implemented structure of `local-inference-platform`
as of package version `0.1.0`. It reflects code under `src/local_inference_platform/`,
not a proposed future design.

## Purpose

The platform automates **local** LLM inference lifecycle on Apple Silicon:

- configure and validate a shared runtime profile
- start/stop a native inference server process
- probe health and run smoke inference
- collect host + optional runtime metrics
- run reproducible benchmarks and regression comparisons
- validate release artifacts without cloud deployment

It is an orchestration and measurement layer around an OpenAI-compatible HTTP
runtime. Supported adapters: **vLLM-Metal** (default) and **llama.cpp**
(`llama-server`). See [runtimes-llama-cpp.md](runtimes-llama-cpp.md).

## Why native process management (not Linux containers)

Apple Metal / MLX acceleration for vLLM on Apple Silicon is a **host-native**
capability. Forcing the inference engine into a Linux container would:

- lose direct Metal GPU access that the Metal/MLX stack expects on macOS
- couple day-to-day development to container GPU passthrough that is unavailable
  or incomplete for Apple Silicon in typical Linux CI runners
- hide PID, log, and port ownership that this platform already manages on the host

The platform therefore launches `vllm serve …` as a **native subprocess**,
records a PID file, tails logs to a host path, and talks to the server over
`http://HOST:PORT`. Portable validation (lint, unit tests, packaging) runs on
Linux CI **without** requiring Metal, MLX, or a live vLLM process.

See [ADR 0001](decisions/0001-native-runtime-over-linux-containers.md).

## Component map

```text
CLI / scripts
    │
    ▼
PlatformConfig (frozen) ──► create_runtime_adapter()
    │                              │
    │                              ▼
    │                       RuntimeAdapter (protocol)
    │                              │
    │              ┌───────────────┴────────────────┐
    │              ▼                                ▼
    │       VllmMetalAdapter                 LlamaCppAdapter
    │              └──────────┬─────────────────────┘
    │                         │ ManagedProcessAdapter
    │                         │ (PID / flock / killpg)
    ├──────────────► DeploymentController
    ├──────────────► MetricsCollector
    ├──────────────► BenchmarkRunner / compare
    └──────────────► release manifest + deployment validation
```

| Component | Location | Responsibility |
|-----------|----------|----------------|
| `PlatformConfig` | `config.py` | Single immutable config; profiles + env overrides |
| `RuntimeAdapter` | `adapters/base.py` | Protocol: validate/start/stop/health/smoke/models |
| `ManagedProcessAdapter` | `adapters/managed_process.py` | Shared PID identity, flock, killpg lifecycle |
| `VllmMetalAdapter` | `adapters/vllm_metal.py` | Native `vllm serve` + HTTP health/smoke |
| `LlamaCppAdapter` | `adapters/llama_cpp.py` | Native `llama-server` + HTTP health/smoke |
| `create_runtime_adapter` | `adapters/factory.py` | Runtime name → adapter instance |
| `DeploymentController` | `deployment.py` | Deploy wait-loop, stop, structured `DeploymentResult` |
| HTTP helpers | `runtime.py` | `/health`, `/v1/models`, smoke completion request |
| `MetricsCollector` | `observability/` | Structured logs, history, snapshots |
| `benchmarking/` | `benchmarking/` | Reproducible runs, export, threshold compare |
| `release/` | `release/` | Manifest, artifact checks, deployment validation report |
| CLI | `cli.py`, `__main__.py` | Unified argparse surface + exit codes |

## Interfaces

### `RuntimeAdapter`

Implemented by `VllmMetalAdapter` (`vllm-metal`) and `LlamaCppAdapter`
(`llama.cpp`). Required methods:

- `validate()` → raises `ValueError` on bad config
- `start() -> int` → process ID
- `stop()` → terminate/kill; clears PID file
- `is_running()` / `assert_running()`
- `health_check() -> HealthReport`
- `list_models() -> list[str]`
- `smoke_test() -> SmokeTestReport`

Unsupported `LOCAL_INFERENCE_RUNTIME` values raise `ValueError` listing
`SUPPORTED_RUNTIMES = ("vllm-metal", "llama.cpp")`.

### `DeploymentController`

- `deploy()` → `DeploymentResult` with status
  `ready | failed | already_running`
- `stop()` → `stopped | failed`
- On deploy failure after start, stops the adapter when still running
- Readiness: poll `health_check()` until `healthy` or timeout, then stop +
  `TimeoutError`

### HTTP contract (OpenAI-compatible)

| Probe | Endpoint | Used by |
|-------|----------|---------|
| Health | `GET {base_url}/health` | status, deploy readiness |
| Models | `GET {base_url}/v1/models` | health model identity, smoke |
| Completion | `POST {base_url}/v1/chat/completions` | smoke + benchmarks |
| Metrics (optional) | `GET {base_url}{runtime_metrics_path}` default `/metrics` | observability scrape |

## Configuration architecture

`load_config(profile=…, env=…)` merges:

1. profile defaults (`development` | `test` | `benchmark`)
2. process environment / optional `.env` loading path used by operators
3. validation (types, ranges, non-empty required strings)

Result is a **frozen** `PlatformConfig`. Callers build narrower configs via
`from_platform` helpers (`VllmMetalConfig`, `DeploymentConfig`,
`ObservabilityConfig`, `BenchmarkConfig`, `RegressionThresholds`).

## Observability boundary

Application metrics (psutil, lifecycle/health/inference history) are owned by
the platform process. Inference-server Prometheus-style metrics are scraped only
when reachable and recognized. GPU/Metal fields are copied only when the server
exposes names that look GPU-related — never invented.

## Benchmarking boundary

- Platform runner writes **new** timestamped JSON under `results/benchmarks/`
  (default) and never overwrites existing files.
- Historical scripts in `benchmarks/` and files in `results/*.json` are
  research artifacts; CI schema validation accepts both platform schema v1 and
  historical shapes without rewriting them.

## Apple Silicon / Metal constraints (implemented)

- Default model id is an MLX-community checkpoint string; the adapter assumes a
  local `vllm` CLI that can serve it on Metal-capable macOS.
- Linux CI and offline release validation **must not** depend on Metal, MLX, or
  a running vLLM server.
- Optional live Metal validation uses a **self-hosted** Apple Silicon workflow
  (`ENABLE_APPLE_SILICON_INTEGRATION` + runner label `apple-silicon-metal` +
  `LOCAL_INFERENCE_METAL_READY=1`). The workflow is green only for
  `metal_validation: passed`; `not_run` and failures fail closed. See
  [apple-silicon-runner.md](apple-silicon-runner.md).
- Optional GitHub-hosted macOS jobs are unit-smoke only (`macos-integration` label /
  dispatch); they never claim live Metal success.

## Related docs

- [Deployment](deployment.md)
- [Observability](observability.md)
- [Benchmarking](benchmarking.md)
- [CI/CD](ci-cd.md)
- [Operations runbook](operations-runbook.md)
- [Architecture decisions](decisions/)
