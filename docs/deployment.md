# Deployment

How the platform starts, ready-checks, and stops the native inference runtime.
All behavior below is implemented in `DeploymentController` and `VllmMetalAdapter`.

## Prerequisites (Apple Silicon)

Measured/required on the operator machine (not provided by Linux CI):

- macOS on Apple Silicon with Metal available to the host
- `vllm` on `PATH` and able to serve the configured MLX/Metal model
- Python 3.12+ and project deps via `uv sync`
- Free TCP port (default `127.0.0.1:8000`)

The platform does **not** install vLLM, download weights, or configure Metal
drivers. It manages the process lifecycle around an already-working local
runtime.

## Configuration

Shared config: `PlatformConfig` via `LOCAL_INFERENCE_PROFILE` and env overrides.
See [`.env.example`](../.env.example).

| Variable | Role |
|----------|------|
| `LOCAL_INFERENCE_RUNTIME` | `vllm-metal` (default) or `llama.cpp` |
| `LOCAL_INFERENCE_MODEL` | HF/model id for vLLM, or GGUF path for llama.cpp |
| `LOCAL_INFERENCE_MODEL_ALIAS` | Optional OpenAI model id for llama.cpp (`-a`) |
| `LOCAL_INFERENCE_CTX_SIZE` | llama.cpp context size (`-c`); ignored by vLLM-Metal |
| `LOCAL_INFERENCE_LLAMA_SERVER` | `llama-server` binary (default `llama-server`) |
| `LOCAL_INFERENCE_HOST` / `PORT` | Bind address (default loopback `127.0.0.1`) |
| `LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND` | Opt-in (`1`) for non-loopback binds; alias `ALLOW_NONLOCAL_BIND` |
| `LOCAL_INFERENCE_MAX_NUM_SEQS` | Mapped to `--max-num-seqs` / concurrency |
| `LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS` | Deploy wait budget |
| `LOCAL_INFERENCE_POLL_INTERVAL_SECONDS` | Health poll interval |
| `LOCAL_INFERENCE_LOG_PATH` | Server stdout/stderr append log |
| `LOCAL_INFERENCE_LOG_MAX_BYTES` / `LOG_BACKUP_COUNT` | Bounded rotation before a new start |
| `LOCAL_INFERENCE_PID_PATH` | PID file (+ `.lock` flock) for stop after CLI exit |
| `LOCAL_INFERENCE_SHUTDOWN_TIMEOUT_SECONDS` | `terminate` wait before kill |
| `LOCAL_INFERENCE_FORCE_KILL_TIMEOUT_SECONDS` | `kill` wait |

**Bind policy:** non-loopback hosts are refused unless
`LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND=1` (or `ALLOW_NONLOCAL_BIND=1`). Opt-in
prints a stderr warning — the OpenAI-compatible API has no built-in auth.

Profile intent:

| Profile | Typical use |
|---------|-------------|
| `development` | Interactive local work (readiness 120s default) |
| `test` | Automated tests (very short timeouts) |
| `benchmark` | Longer readiness/request budgets |

Invalid values raise `ValueError` before start.

## Lifecycle

```text
validate config → port free? → Popen(vllm serve …)
       → poll GET /health until healthy or timeout
       → ready (or stop + failed)
stop → SIGTERM (terminate) → wait → SIGKILL if needed → clear PID/log handle
```

### Start command (default adapter)

**vLLM-Metal** (`VllmMetalConfig.from_platform`):

```text
vllm serve <model> --host <host> --port <port> --max-num-seqs <concurrency>
```

**llama.cpp** (`LlamaCppConfig.from_platform`):

```text
llama-server -m <model> --host <host> --port <port> -c <ctx> -np <concurrency> -a <alias>
```

Behavioral differences: [runtimes-llama-cpp.md](runtimes-llama-cpp.md).

Stdout/stderr are appended to `LOCAL_INFERENCE_LOG_PATH` (rotated before a new
start when oversized; an already-open FD keeps writing the previous inode).
PID identity `{pid, create_time}` is written to `LOCAL_INFERENCE_PID_PATH`.
Start and stop share an exclusive flock on `PID_PATH.lock`. Deploy metadata
records the installed vLLM CLI version when discoverable (`runtime_version`).

### Deploy statuses

| `DeploymentResult.status` | Meaning |
|---------------------------|---------|
| `ready` | Process started and `/health` reported healthy |
| `already_running` | A managed process is already live (same CLI process, or PID file identity match) |
| `failed` | Validation, port in use, crash, or readiness timeout |
| `stopped` | Stop signalled a managed process |
| `not_running` | Stop found no owned process (idempotent; exit 0) |

On readiness timeout the controller **stops** the process before returning
failure. Startup duration is recorded when measured.

### Stop behavior

1. If this process owns the `Popen` handle → terminate → kill on timeout.
2. Else if PID file exists → `psutil` terminate/kill that PID.
3. Clear PID file and close log handle.

## CLI

```bash
cp .env.example .env   # edit model/paths as needed
uv sync
export LOCAL_INFERENCE_PROFILE=development

uv run python -m local_inference_platform deploy
uv run python -m local_inference_platform status
uv run python -m local_inference_platform smoke-test
uv run python -m local_inference_platform stop
```

JSON mode:

```bash
uv run python -m local_inference_platform --json deploy
uv run python -m local_inference_platform --json status
```

### Representative output (runtime not running)

Captured with `LOCAL_INFERENCE_PROFILE=test` and nothing listening on port 8000:

```text
Status: unreachable
Model: -
Message: Could not connect to inference runtime: ... Connection refused ...
```

```bash
uv run python -m local_inference_platform --json status
```

```json
{
  "command": "status",
  "status": "unreachable",
  "message": "Could not connect to inference runtime: ... Connection refused ...",
  "model_id": null
}
```

Exit code: `1` when status is not `healthy`.

### Expected output when healthy (not measured here)

When a live server returns HTTP 200 from `/health` and the expected model is
listed under `/v1/models`, status is `healthy` with a non-null `model_id`.
Exact latency and model strings depend on the local install — this repository
does not publish a guaranteed healthy sample from CI because Linux CI does not
start vLLM-Metal.

### Release deployment validation

```bash
uv run python -m local_inference_platform --json release validate-deployment \
  --output reports/deployment-validation-report.json
```

Success is `true` **only** if deploy reaches `ready`, post-deploy health is
`healthy`, and smoke status is `passed`. The command stops the runtime afterward
unless `--keep-running` is set, and exits non-zero on failure.

## Troubleshooting

| Symptom | Checks |
|---------|--------|
| `Port … is already in use` | Another process holds the port; stop it or change `LOCAL_INFERENCE_PORT` |
| Readiness timeout | Inspect `LOCAL_INFERENCE_LOG_PATH`; confirm `vllm` works manually; increase readiness timeout on Metal first load |
| `already_running` | Prior deploy still live; use `status` / `stop` |
| `unreachable` after deploy | Process died; read log + PID file; confirm Metal/model path |
| Stop leaves process | Confirm PID file path; check permissions; `ps` for leftover `vllm` |

More operational procedures: [operations-runbook.md](operations-runbook.md).
