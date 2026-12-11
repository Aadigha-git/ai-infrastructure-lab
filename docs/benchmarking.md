# Benchmarking

Reusable benchmarking lives in `local_inference_platform.benchmarking`.
Historical scripts under `benchmarks/` and files under `results/*.json` are
**preserved research artifacts** and are never overwritten by the platform
runner.

Comparative multi-runtime experiments (cold/warm, compatibility gates, Markdown
reports): [benchmarking-experiments.md](benchmarking-experiments.md).

## Schema versions

| Version | Source |
|---------|--------|
| `1.0` | Earlier platform runner exports / fixtures |
| `1.1` | Current runner: cache policy, metric provenance, model revision, early-EOS |

CI accepts both. Historical `results/*.json` keep their research shapes unchanged.

## Methodology (platform runner)

`BenchmarkRunner`:

1. Discovers runtime version and model revision when exposed (best-effort).
2. Runs warmup requests with distinct prompts (**excluded** from summary).
3. For each trial: `concurrency` parallel requests with deterministic **diverse**
   prompts (`seed` + trial + request index).
4. Requests `ignore_eos` / `min_tokens` when configured (defaults target
   `output_tokens`). If the server still stops early, requests are marked
   `early_eos` instead of silently counting as full-length.
5. Aggregates measured latencies; incomplete trials are flagged.
6. Exports timestamped JSON (`schema_version: "1.1"`) under `results/benchmarks/`.

### Reproducibility knobs

| Knob | Default | Notes |
|------|---------|-------|
| Seed / temperature | `42` / `0.0` | Deterministic when the runtime honors seed |
| Prompt diversity | on | Different body per trial/request; still deterministic |
| Warmup | profile default | Excluded from summary |
| `ignore_eos` / `min_tokens` | on / `= output_tokens` | Requested; not verified if honored |
| Prefix cache policy | `unverified` | Never claimed disabled unless verified |

### Hardware / runtime metadata (`platform`)

Measured when available: Python version, OS, machine, Apple chip, unified
memory bytes, macOS version, `runtime_args`. Missing fields stay `null` with
`field_provenance: unavailable`.

### Metrics and provenance

Summary numbers are **measured** for that run, or `null` with
`metric_provenance: unavailable`. Fixtures may label values `synthetic`.

### Fixture example (synthetic — schema 1.1)

From `tests/fixtures/benchmark_result.v1_1.json` (test data only):

```json
{
  "schema_version": "1.1",
  "metric_provenance": {
    "latency_p50_seconds": "synthetic",
    "ttft_p50_seconds": "unavailable"
  },
  "cache_policy": { "prefix_cache": "unverified" },
  "summary": {
    "request_count": 1,
    "latency_p50_seconds": 0.25,
    "throughput_aggregate_median_tps": 32.0,
    "ttft_p50_seconds": null,
    "output_tokens_total": 8
  }
}
```

### Historical research results (measured, archived)

`results/vllm_prefill_decode.json` (prior experiment, **not** schema 1.1):

- runtime `vLLM-Metal`, model `mlx-community/Qwen2.5-3B-Instruct-4bit`
- example trial: TTFT ≈ 0.59 s, total latency ≈ 2.48 s, ~67.7 tok/s client decode

## CLI

```bash
uv run python -m local_inference_platform benchmark run \
  --concurrency 4 --trials 3 --warmup 1 --prompt-chars 512 --output-tokens 64

uv run python -m local_inference_platform benchmark compare \
  --baseline results/benchmarks/benchmark_BASE.json \
  --candidate results/benchmarks/benchmark_NEW.json \
  --max-p50-ratio 1.20 --max-p95-ratio 1.25 --min-throughput-ratio 0.80
```

Compare rejects mismatched model/config/seed/EOS/diversity settings when both
results expose them. Historical files without `config` remain comparable on
summary metrics only.

## Regression thresholds

Defaults: max p50 ratio `1.20`, max p95 `1.25`, min throughput ratio `0.80`.

## Limitations

- TTFT only for streaming runs.
- Prefix cache state is unverified unless an operator records otherwise.
- `ignore_eos` / `min_tokens` depend on runtime support.
- Linux CI does not start a live inference server.
