# Operations runbook

Procedures for running and recovering the local inference platform on an
operator machine. Linux CI does not exercise these live-runtime paths.

## Steady-state commands

```bash
export LOCAL_INFERENCE_PROFILE=development
uv run python -m local_inference_platform status
uv run python -m local_inference_platform metrics --json
uv run python -m local_inference_platform smoke-test
```

Deploy / stop:

```bash
uv run python -m local_inference_platform deploy
uv run python -m local_inference_platform stop
```

## Diagnostics checklist

1. **Config** — load without starting a server:

   ```bash
   uv run python -c "from local_inference_platform.config import load_config; c=load_config(); print(c.profile, c.model, c.base_url)"
   ```

2. **Port** — confirm nothing unexpected owns the bind port
   (`LOCAL_INFERENCE_HOST`:`LOCAL_INFERENCE_PORT`).

3. **Process** — check PID file (`LOCAL_INFERENCE_PID_PATH`) and `ps` for
   `vllm`.

4. **Logs** — read `LOCAL_INFERENCE_LOG_PATH` (server stdout/stderr).

5. **Observability** — `logs/observability/history.jsonl` and
   `platform.jsonl` for lifecycle/health samples.

6. **HTTP** — manually `curl` `/health`, `/v1/models`, and optionally `/metrics`
   on `base_url`.

## Common failures

### Status `unreachable` / connection refused

**Meaning (observed):** nothing accepted TCP on the configured host/port.

**Recovery:**

- `deploy` if the server should be managed by the platform
- or start `vllm serve` manually with the same model/host/port
- confirm firewall/localhost binding

### Deploy `failed` — port in use

**Recovery:** stop the occupant (`stop` if it is this platform’s PID file, else
manual), or change `LOCAL_INFERENCE_PORT`.

### Deploy `failed` — readiness timeout

**Typical causes on Apple Silicon:** cold model load, wrong model id, Metal/MLX
runtime error, OOM.

**Recovery:**

1. Read the inference log end-to-end.
2. Run the same `vllm serve …` command outside the platform.
3. Increase `LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS` only after confirming
   progress in logs.
4. Ensure profile is not accidentally `test` (2s readiness).

### Deploy `already_running`

**Recovery:** `status`; if healthy, reuse; else `stop` then `deploy`.

### Smoke test `failed` / `unreachable`

**Meaning:** health may pass while completion fails, or the server dropped.

**Recovery:** verify `/v1/chat/completions` manually; check model id vs
`LOCAL_INFERENCE_MODEL`; inspect logs; re-run `release validate-deployment` for
a full ready+smoke+cleanup cycle.

### Stale PID file after crash

**Recovery:** `stop` (uses PID file via psutil); if the process is gone, delete
the PID file path safely after confirming no process with that PID exists.

### Metrics show `inference_server.available: false`

**Expected** when the server is down or `/metrics` is missing/unrecognized.
Application `system.*` fields can still be measured from the host. Absence of
`gpu_metrics` does **not** imply zero GPU use — it means the platform did not
observe exportable GPU series.

### Benchmark `infrastructure_error`

**Meaning:** client could not complete the run (connectivity/timeouts), not a
latency regression.

**Recovery:** fix runtime health first; then re-run `benchmark run`. Use
`benchmark compare` only on two successful schema v1 results.

## Release / validation procedures

Offline (any OS with Python 3.12):

```bash
uv sync --locked --all-groups
LOCAL_INFERENCE_PROFILE=test uv run pytest
uv build
uv run python scripts/validate_release.py
```

On a Metal-ready host before tagging a release that claims deployability:

```bash
uv run python -m local_inference_platform release validate-deployment
```

Do not treat offline CI green as proof of Metal inference. For automated live
Metal CI, see [apple-silicon-runner.md](apple-silicon-runner.md).

## Safe operational defaults

- Keep secrets and machine paths in `.env` (gitignored); start from `.env.example`.
- Prefer `development` or `benchmark` profiles for live Metal work; reserve
  `test` for automated tests.
- Prefer `stop` over killing processes blindly so logs/PID files stay consistent.
- Prefer `--json` when piping into diagnostics scripts.
- Keep `LOCAL_INFERENCE_HOST=127.0.0.1` unless you intentionally opt into
  `LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND=1` and understand the API is unauthenticated.

## Remaining platform-specific limitations

This platform is a **single-operator local** control plane, not a hardened
multi-tenant service:

| Limitation | Impact |
|------------|--------|
| No authn/authz on the OpenAI-compatible HTTP API | Anyone who can reach the bind address can call the model |
| Loopback default; nonlocal bind is opt-in only | Safe default; opt-in exposes the LAN/WAN interface you choose |
| PID flock uses `fcntl` (POSIX) | Windows has no exclusive flock path; identity still uses `{pid,create_time}` |
| Log rotation applies on **start**, not mid-write | An already-open server FD keeps the previous inode until restart |
| vLLM / Metal / model weights are external | Linux CI cannot prove Apple Silicon inference |
| Corrupt observability history is ignored | Stop/deploy still work; history may be incomplete until rewritten |
| Process identity refuses `AccessDenied` | Sandboxed hosts may report “not owned” rather than signal |
| Not production-ready for unattended / multi-tenant use | Operator must supervise bind policy, model trust, and host access |
