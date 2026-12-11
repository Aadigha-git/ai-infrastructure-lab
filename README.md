# Local Inference Platform

**A production-style control plane for running, measuring, and releasing local
LLM inference on Apple Silicon.**

The project turns a native OpenAI-compatible inference server into an operable
system: one CLI validates configuration, owns the server process, checks
readiness, records metrics, runs reproducible benchmarks, detects regressions,
and gates releases.

> **Scope:** this is the orchestration and measurement layer around an inference
> engine—not a model server or training framework. It supports **vLLM-Metal**
> (default) and **llama.cpp** (`llama-server`).

## Project in one minute

| Problem | Implementation |
|---|---|
| Metal acceleration is native to macOS | Runs the inference engine as a managed host process instead of hiding it in a Linux container |
| Runtime operations differ by engine | Uses a shared `RuntimeAdapter` protocol with vLLM-Metal and llama.cpp adapters |
| Local processes fail in messy ways | Tracks PID identity, serializes startup, owns the process group, polls readiness, and cleans up failed deploys |
| Performance claims need evidence | Captures seeded, versioned benchmark results with metric provenance and same-config regression checks |
| GPU hardware is unavailable in normal CI | Separates portable Linux validation from opt-in, self-hosted Apple Silicon Metal validation |
| A local API can be exposed accidentally | Binds to loopback by default and requires an explicit opt-in for non-local addresses |

### Engineering highlights

- **Reliable lifecycle:** PID + process creation time prevent signaling a reused
  PID; file locking prevents concurrent starts; graceful shutdown escalates to
  process-group termination.
- **Comparable benchmarks:** fixed seeds, warmups, concurrent trials, p50/p95
  latency, TTFT, throughput, model/runtime identity, and immutable timestamped
  exports.
- **Honest observability:** host metrics and runtime metrics are labeled by
  source; unavailable GPU metrics remain unavailable rather than being inferred.
- **Release evidence:** deployment validation succeeds only after readiness and a
  real completion smoke test; reports include build and runtime identity.
- **Portable test design:** engine behavior sits behind a protocol, allowing the
  lifecycle, HTTP, fault, benchmark, and release paths to run without model
  weights or Metal hardware.

Package version: **0.1.0**.

## Architecture

### Component architecture

```mermaid
flowchart LR
    Operator[Operator or CI] --> CLI[Unified CLI]
    CLI --> Config[Validated, immutable<br/>PlatformConfig]
    Config --> Factory[Adapter factory]

    subgraph Control["Control plane"]
        Deploy[Deployment controller]
        Observe[Metrics collector]
        Bench[Benchmark and<br/>regression engine]
        Release[Release validation]
    end

    CLI --> Deploy
    CLI --> Observe
    CLI --> Bench
    CLI --> Release

    Factory --> Adapter{RuntimeAdapter}
    Adapter --> VLLM[vLLM-Metal adapter]
    Adapter --> Llama[llama.cpp adapter]
    VLLM --> Process[Managed native process<br/>PID · lock · logs · kill group]
    Llama --> Process

    Process --> Server[OpenAI-compatible<br/>inference server]
    Deploy --> Adapter
    Deploy --> Server
    Observe --> Server
    Bench --> Server
    Release --> Deploy
    Release --> Server

    Observe --> Artifacts[(JSONL history)]
    Bench --> Results[(Versioned benchmark JSON)]
    Release --> Reports[(Release reports)]
```

The CLI is the composition root. `PlatformConfig` provides one validated source
of truth, the adapter boundary isolates engine-specific commands, and the control
plane depends only on the common runtime contract.

### Deployment lifecycle

```mermaid
sequenceDiagram
    actor User
    participant CLI
    participant Controller as DeploymentController
    participant Adapter as RuntimeAdapter
    participant Server as Native inference server
    participant Metrics as MetricsCollector

    User->>CLI: deploy
    CLI->>CLI: load and validate profile
    CLI->>Controller: deploy(adapter, config)
    Controller->>Adapter: validate and start
    Adapter->>Adapter: lock, check port, write PID identity
    Adapter->>Server: spawn process group
    loop Until healthy or timeout
        Controller->>Adapter: health_check()
        Adapter->>Server: GET /health and /v1/models
    end
    alt Ready
        Controller->>Metrics: record readiness and startup time
        Controller-->>CLI: ready + PID + runtime version
    else Exited or timed out
        Controller->>Adapter: stop and clean up
        Controller->>Metrics: record failure
        Controller-->>CLI: structured failure
    end
```

### Validation boundary

```mermaid
flowchart LR
    Change[Push or pull request] --> Linux[Linux CI<br/>lint · tests · build · schemas]
    Change --> Mac[Optional GitHub-hosted macOS<br/>unit smoke only]
    Dispatch[Authorized dispatch] --> Metal[Self-hosted Apple Silicon<br/>live Metal validation]
    Tag[Version tag] --> Release[Offline release checks]
    Metal --> Gate{Ready and<br/>smoke passed?}
    Release --> Gate
    Gate -->|Yes| Evidence[Deployment evidence]
    Gate -->|No or not run| Fail[Fail closed]
```

Linux CI proves the portable control plane; it does **not** claim Metal
performance. Live acceleration is validated only on an explicitly configured
Apple Silicon runner.

For component contracts and design rationale, see
[the architecture guide](docs/architecture.md) and
[architecture decision records](docs/decisions/).

## Quick start

### Develop and run the portable test suite

Requirements: Python **3.12+** and
[`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Aadigha-git/ai-infrastructure-lab.git
cd ai-infrastructure-lab
cp .env.example .env
uv sync
uv run pytest
uv run python -m local_inference_platform --help
```

### Run live inference on Apple Silicon

Live operation additionally requires macOS on Apple Silicon and either a
Metal-capable `vllm` executable or `llama-server` with local GGUF weights.

```bash
# Defaults to the development profile and 127.0.0.1:8000.
export LOCAL_INFERENCE_PROFILE=development

uv run python -m local_inference_platform deploy
uv run python -m local_inference_platform status
uv run python -m local_inference_platform smoke-test
uv run python -m local_inference_platform metrics
uv run python -m local_inference_platform stop
```

Configuration is supplied through environment variables documented in
[`.env.example`](.env.example). Local `.env`, model, log, report, and build
files are excluded from Git.

## Core workflows

### Benchmark and compare

```bash
# Seeded concurrent run; writes a new timestamped JSON result.
uv run python -m local_inference_platform benchmark run \
  --concurrency 4 --trials 3

# Returns 0 for pass, 1 for regression, and 2 for invalid/incomparable input.
uv run python -m local_inference_platform benchmark compare \
  --baseline results/benchmarks/baseline.json \
  --candidate results/benchmarks/candidate.json
```

Comparisons reject mismatched configurations instead of presenting them as
equivalent. Comparative runtime experiments can also be driven from a versioned
JSON manifest:

```bash
uv run python -m local_inference_platform benchmark experiment \
  --manifest tests/fixtures/experiment_manifest.v1.json
```

### Produce release evidence

```bash
uv run python -m local_inference_platform --json release manifest
uv run python -m local_inference_platform --json \
  release validate-deployment
```

Every command supports human-readable output; global `--json` provides
machine-readable output for automation.

## Repository map

```text
src/local_inference_platform/
├── adapters/          # Runtime protocol, process manager, vLLM and llama.cpp
├── benchmarking/      # Workloads, statistics, exports, comparisons, experiments
├── observability/     # Host/runtime metrics and structured history
├── release/           # Manifests, artifact checks, deployment validation
├── cli.py             # Operator and automation interface
├── config.py          # Profiles, environment loading, trust-boundary validation
├── deployment.py      # Readiness and lifecycle orchestration
└── runtime.py         # OpenAI-compatible health and smoke-test client

tests/                 # Unit, contract, integration, and fault-injection tests
scripts/               # CI and preflight validators
docs/                  # Design, operations, benchmarking, CI, and ADRs
.github/workflows/     # Portable, macOS, Metal, and release pipelines
```

## Design decisions

1. **Native processes over Linux containers.** Metal/MLX acceleration expects
   macOS host access. Native process ownership is both more accurate and easier
   to diagnose. [ADR 0001](docs/decisions/0001-native-runtime-over-linux-containers.md)
2. **Protocol over engine conditionals.** Runtime-specific launch details stay
   in adapters while deployment, observability, and release logic remain
   reusable. [ADR 0002](docs/decisions/0002-runtime-adapter-protocol.md)
3. **Immutable configuration profiles.** Development, test, and benchmark
   defaults are explicit and validated once.
   [ADR 0003](docs/decisions/0003-immutable-platform-config-profiles.md)
4. **No fabricated metrics.** A missing GPU or token metric is reported as
   unavailable, preserving the meaning of benchmark evidence.
   [ADR 0005](docs/decisions/0005-no-fabricated-gpu-metrics.md)
5. **Loopback by default.** Network exposure requires an explicit environment
   opt-in because the served API has no built-in authentication.
   [ADR 0008](docs/decisions/0008-loopback-bind-by-default.md)

## Documentation

- [Deployment and configuration](docs/deployment.md)
- [Observability model](docs/observability.md)
- [Benchmark methodology](docs/benchmarking.md)
- [Comparative experiments](docs/benchmarking-experiments.md)
- [Reliability and fault-injection matrix](docs/reliability-failure-modes.md)
- [CI/CD strategy](docs/ci-cd.md)
- [Apple Silicon runner setup](docs/apple-silicon-runner.md)
- [Operations runbook](docs/operations-runbook.md)
- [Release checklist](docs/RELEASE.md)

## Current limitations

- Live Metal validation requires a separately provisioned self-hosted Apple
  Silicon runner; GitHub-hosted macOS jobs only validate portable behavior.
- The platform manages one local runtime endpoint per configuration.
- Non-loopback serving is unauthenticated and intentionally requires explicit
  opt-in; production network exposure needs an authenticated proxy.
