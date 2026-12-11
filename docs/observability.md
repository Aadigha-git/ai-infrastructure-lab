# Observability

Metrics and logs emitted by `local_inference_platform`. Values shown as
**measured** come from a live collector call on a specific host; they are not
published performance targets.

## Storage

| Path | Purpose |
|------|---------|
| `{observability_dir}/platform.jsonl` | Structured application log lines |
| `{observability_dir}/history.jsonl` | Append-only lifecycle / health / inference history |

Default directory: `logs/observability` (profile `test` uses
`logs/test/observability`). Override with `LOCAL_INFERENCE_OBSERVABILITY_DIR`.

History is also kept in an in-memory ring buffer sized by
`LOCAL_INFERENCE_METRICS_HISTORY_LIMIT` (default `100`, `20` in `test` profile).
This is **not** a time-series database.

## Application metrics (platform-owned)

Collected by `MetricsCollector` in the platform process:

| Field | Definition |
|-------|------------|
| `system.cpu_percent` | `psutil.cpu_percent` |
| `system.memory_percent` | Host memory utilization percent |
| `system.memory_used_bytes` / `memory_total_bytes` | Host memory counters |
| `last_health.*` | Most recent health probe |
| `last_lifecycle.*` | Most recent deploy/stop lifecycle event |
| `last_inference.*` | Most recent recorded inference sample |
| `history.lifecycle` / `health` / `inference` | Recent history rows |

### Inference sample fields

| Field | Definition |
|-------|------------|
| `latency_seconds` | End-to-end duration measured by the platform client |
| `time_to_first_token_seconds` | Set only when observed (e.g. streaming); else `null` |
| `output_token_count` | From OpenAI-compatible `usage.completion_tokens` when present |
| `throughput_tokens_per_second` | `output_token_count / latency_seconds` when both exist |

## Inference-server metrics (scraped, optional)

`GET {base_url}{runtime_metrics_path}` (default `/metrics`).

| Field | Definition |
|-------|------------|
| `inference_server.available` | `true` only if the endpoint responded **and** recognized metrics were parsed |
| `inference_server.metrics` | Parsed numeric samples the scraper understands |
| `inference_server.gpu_metrics` | Subset whose names look GPU/Metal related |
| `inference_server.error` | Why scrape failed or was empty |

### GPU / Metal policy

GPU/Metal values appear **only** when the runtime exposes them (name hints such
as `gpu`, `metal`, `vram`, `device_memory`, `accelerator`). The platform
**never fabricates** GPU utilization or memory figures.

## CLI

```bash
uv run python -m local_inference_platform metrics
uv run python -m local_inference_platform --json metrics --history 10
```

### Representative snapshot (runtime down)

Captured locally with nothing on port 8000. Host CPU/memory numbers below are
**measured on that machine at that moment**, not project baselines:

```json
{
  "command": "metrics",
  "health": {
    "status": "unreachable",
    "model_id": null
  },
  "snapshot": {
    "application": {
      "system": {
        "cpu_percent": 11.1,
        "memory_percent": 72.9,
        "error": null
      },
      "last_lifecycle": null,
      "last_inference": null
    },
    "inference_server": {
      "available": false,
      "source_url": "http://127.0.0.1:8000/metrics",
      "metrics": {},
      "gpu_metrics": {},
      "error": "Could not reach runtime metrics endpoint: ... Connection refused ..."
    }
  }
}
```

When the server is up, expect `health.status` of `healthy` or `unhealthy`, and
`inference_server.available` true only if `/metrics` parses successfully.

## Lifecycle events recorded

`deploy_started`, `deploy_ready`, `deploy_failed`, `deploy_already_running`,
`stop_succeeded`, `stop_failed` — including `startup_duration_seconds` and
`failure_reason` when known.

## Known limitations

- Non-streaming smoke tests do not observe TTFT; field stays `null` (code
  comment: streaming capture is the upgrade path).
- `output_token_count` depends on the runtime returning OpenAI-style `usage`.
- Unrecognized `/metrics` payloads are treated as unavailable, not guessed.
- Host CPU samples use `psutil.cpu_percent(interval=0.1)` (adds ~100ms). Treat
  single samples as indicative, not load averages.
- Historical research scripts under `benchmarks/` are independent and are not
  rewritten by this subsystem.
