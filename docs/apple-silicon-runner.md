# Self-hosted Apple Silicon runner (vLLM-Metal)

Live Metal validation runs only via
[`.github/workflows/apple-silicon-integration.yml`](../.github/workflows/apple-silicon-integration.yml).
Linux CI (`ci.yml`) never depends on this workflow.

A green Linux PR check is **not** Metal validation. A workflow run with
`metal_validation: not_run` is also **not** Metal success.

## Triggers and gates

| Gate | Requirement |
|------|-------------|
| Trigger | `workflow_dispatch` **or** GitHub Release `published` |
| Repository variable | `ENABLE_APPLE_SILICON_INTEGRATION=true` |
| Runner labels | `self-hosted`, `macOS`, `ARM64`, `apple-silicon-metal` |
| Runner env | `LOCAL_INFERENCE_METAL_READY=1` |
| Runtime | `vllm` on `PATH` (vLLM-Metal); preflight records `--version` |
| Config | Valid `PlatformConfig` with `LOCAL_INFERENCE_RUNTIME=vllm-metal` |
| Bind | Workflow forces `LOCAL_INFERENCE_HOST=127.0.0.1` (no public endpoint) |

If the variable is not `true`, the workflow records `metal_validation: not_run`
and **`metal-conclusion` fails**. A disabled run is never a green Metal pass.

If the variable is `true` but the self-hosted job fails, is cancelled, times out
waiting for a runner, or succeeds deploy/smoke/bench but **cleanup `stop`
fails**, `metal-conclusion` **fails**.

The workflow is green **only** when `metal_validation: passed` (live job fully
succeeded, including a successful stop).

## Runner setup

1. Provision an Apple Silicon Mac (arm64) with macOS and network access to
   GitHub Actions (outbound HTTPS). No inbound public inference port is required.
2. Install the GitHub Actions runner and register it to this repository (or an
   org runner scoped to this repo) with labels exactly:
   - `self-hosted`
   - `macOS`
   - `ARM64`
   - `apple-silicon-metal`
3. Install Python 3.12-compatible toolchain and ensure the runner user can run
   `uv` (the workflow also installs uv via the pinned Action when possible).
4. Install **vLLM-Metal** for the operator’s supported macOS/Metal build so
   `vllm --version` works under the runner user.
5. Place or cache model weights where the configured
   `LOCAL_INFERENCE_MODEL` can load them **without** downloading during CI when
   possible (see Model caching).
6. Export runner machine environment (launchd/plist or `.env` loaded by the
   runner service), for example:

```bash
export LOCAL_INFERENCE_METAL_READY=1
export LOCAL_INFERENCE_RUNTIME=vllm-metal
export LOCAL_INFERENCE_MODEL=mlx-community/Qwen2.5-3B-Instruct-4bit
export LOCAL_INFERENCE_HOST=127.0.0.1
export LOCAL_INFERENCE_PORT=8000
# Optional: Hugging Face / MLX cache roots on a large local volume
export HF_HOME=/var/lib/lip-runner/hf
export HUGGINGFACE_HUB_CACHE=/var/lib/lip-runner/hf/hub
```

7. Set repository variable `ENABLE_APPLE_SILICON_INTEGRATION=true` only when this
   runner is intentionally online for Metal jobs.
8. Smoke locally as the runner user:

```bash
uv sync --locked --all-groups
uv run python scripts/apple_silicon_preflight.py
uv run python -m local_inference_platform deploy
uv run python -m local_inference_platform smoke-test
uv run python -m local_inference_platform stop
```

## Permissions

| Area | Guidance |
|------|----------|
| GitHub token | Workflow uses `permissions: contents: read` only |
| Secrets | Do not put cloud deploy keys in this workflow; none are required |
| Model tokens | If the model hub requires auth, store credentials in the **runner** environment / keychain, not in Actions secrets used by Linux CI |
| Filesystem | Runner user needs write access to the workspace, `logs/`, `reports/`, `results/benchmarks/`, and the model cache directory |
| Network | Outbound to GitHub; inference remains on `127.0.0.1` |

## Model caching and resources

- Prefer a warm local cache (`HF_HOME` / hub cache) so jobs fail closed on missing
  weights instead of starting a long download under a short timeout.
- Expect multi‑GB disk for weights plus log/artifact headroom.
- Memory: size for the chosen MLX/Metal model (often 16 GB+ unified memory for
  small 3B‑class 4‑bit models; larger models need more).
- Keep `LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS` high enough for cold load
  (development profile default is 120s; raise on the runner if needed).
- Workflow benchmark step is bounded (`timeout-minutes: 10`, 1 trial,
  small prompt/output).

## What the workflow runs

1. Preflight (`scripts/apple_silicon_preflight.py`) — Darwin/arm64, config,
   `LOCAL_INFERENCE_METAL_READY`, installed vLLM version. Failure skips deploy.
2. `deploy` — start server; require `ready` / `already_running`. Failure skips
   smoke and benchmark.
3. `smoke-test` — OpenAI-compatible inference must `passed`.
4. Short `benchmark run` — bounded duration/workload; must report `passed`.
5. **Always** `stop` (`if: always()`). A failed stop **fails the live job** (not
   swallowed); that is not a clean deployment.
6. Summary JSON (includes stop outcome) then upload `reports/`, `logs/`,
   `results/benchmarks/` (`if: always()` so diagnostics survive failures).
7. `metal-conclusion` always runs and emits `metal_validation` ∈
   `{not_run, failed, passed}`. Only `passed` exits 0.

## Cleanup

- The workflow `stop` step uses `if: always()` and fails the job on non-zero
  exit or unexpected stop status (anything other than `stopped` /
  `not_running`).
- Operators should still monitor for leaked `vllm` processes if a runner is hard
  killed before cleanup; `uv run python -m local_inference_platform stop` is
  safe/idempotent when the metadata session is intact.
- Rotate or truncate `logs/` on the runner periodically; artifacts are retained
  in GitHub for 14 days.

## Guarantees and limits

| Guarantee | Reality |
|-----------|---------|
| Disabled ≠ Metal pass | `not_run` fails `metal-conclusion` |
| No runner ≠ Metal pass | Live job fails/times out; conclusion fails |
| Failed preflight | Deploy/smoke/bench do not run as success |
| Failed deploy | Smoke/bench do not run |
| Cleanup attempted | `stop` with `if: always()` after the live steps |
| Cleanup failure visible | Live job fails; not reported as clean pass |
| Artifacts after failure | Upload uses `if: always()` |
| Linux CI independence | `ci.yml` has no `needs:` on this workflow |

Limits: GitHub may **queue** the self-hosted job until the job timeout (90m) when
no matching runner is online—fail-closed, but not instant. This repo’s Linux CI
does **not** prove live Metal; only a real self-hosted execution can.

## Related docs

- [ci-cd.md](ci-cd.md) — workflow map
- [deployment.md](deployment.md) — deploy/stop behavior
- [ADR 0004](decisions/0004-portable-ci-gated-metal.md) — Linux vs Metal split
