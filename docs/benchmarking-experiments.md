# Comparative experiments (vLLM-Metal vs llama.cpp)

Builds on the existing schema **1.1** `BenchmarkRunner`. Historical files under
`results/*.json` are never rewritten.

## Manifest

Define a shared workload plus one arm per runtime:

```json
{
  "name": "qwen-3b-local",
  "prompt_dataset": "synthetic-default",
  "concurrency": 1,
  "warmup_count": 1,
  "trial_count": 3,
  "prompt_chars": 512,
  "output_tokens": 64,
  "temperature": 0.0,
  "seed": 42,
  "stream": true,
  "ignore_eos": true,
  "arms": [
    {
      "arm_id": "vllm-metal",
      "runtime_name": "vllm-metal",
      "base_url": "http://127.0.0.1:8000",
      "model": "mlx-community/Qwen2.5-3B-Instruct-4bit",
      "model_revision": null,
      "quantization": "4bit-mlx"
    },
    {
      "arm_id": "llama.cpp",
      "runtime_name": "llama.cpp",
      "base_url": "http://127.0.0.1:8080",
      "model": "qwen2.5-3b",
      "model_revision": null,
      "quantization": "Q4_K_M"
    }
  ]
}
```

Fields covered: runtime, model identity, revision, quantization, prompt dataset,
concurrency, warm-up, trials, generation parameters. Hardware fingerprint is
captured at run time from the host (`collect_platform_info`).

**Fairness:** if quantization, model id/revision, or warm workload knobs differ,
the report sets `comparable=false` and the interpretation **forbids** claiming
one runtime is faster.

## Phases

| Phase | Behavior |
|-------|----------|
| Cold | `warmup_requests=0`, `trials=1` |
| Warm | configured `warmup_count` + `trial_count` |

Each phase records request latency, TTFT when streaming, output tokens,
throughput, early-EOS, and incomplete trials via the existing runner.

## CLI

Deploy both servers first (different ports), then:

```bash
uv run python -m local_inference_platform --json benchmark experiment \
  --manifest path/to/manifest.json \
  --results-dir results/benchmarks \
  --report-dir reports/experiments
```

Outputs:

- Raw schema-1.1 JSON per arm/phase under `results/benchmarks/` (measured only)
- Machine-readable experiment JSON + Markdown under `reports/experiments/`

Fixture / pipeline check (not evidence):

```bash
uv run python -m local_inference_platform benchmark experiment \
  --manifest tests/fixtures/experiment_manifest.v1.json \
  --synthetic \
  --report-dir reports/experiments
```

## Synthetic vs measured

| Kind | Meaning |
|------|---------|
| `measured` | Live HTTP against running servers |
| `synthetic` | Deterministic stub responses; provenance forced to `synthetic`; Markdown states it is **not** performance evidence |

Unit tests use synthetic fixtures only.
