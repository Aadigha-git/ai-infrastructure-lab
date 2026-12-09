import csv
import json
import math
import statistics
import time
from pathlib import Path

import requests

# -------------------------------
# Configuration
# -------------------------------

URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"

NUM_RUNS = 10
NUM_OUTPUT_TOKENS = 200
CONTEXT_LENGTH = 4096

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# A longer fixed prompt makes prefill
# measurements more useful than a 10-token prompt.

PROMPT = """
Transformer inference typically consists of
two major stages: prefill and autoregressive
decoding.

During prefill, the inference runtime processes
the entire input sequence and computes attention
and feed-forward operations across the transformer
layers. It constructs key and value tensors that
are retained for subsequent generation.

During decoding, the model generates one token
at a time. Each new token depends on the previous
context, while the previously computed key and
value representations are reused through the KV
cache.

Inference performance depends on model size,
weight precision, memory bandwidth, attention
implementation, kernel efficiency, context length,
and request scheduling.

A useful benchmark should measure prompt
processing throughput, generation throughput,
request latency, memory consumption, and
performance under concurrent workloads.

It should also distinguish model loading time
from inference time and use repeated measurements
rather than relying on a single execution.
"""


def percentile(values, p):
    ordered = sorted(values)
    index = (len(ordered) - 1) * p

    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return ordered[lower]

    weight = index - lower

    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def run_request(run_number, output_tokens):
    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "raw": True,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": output_tokens,
            "num_ctx": CONTEXT_LENGTH,
        },
    }

    start = time.perf_counter()

    response = requests.post(
        URL,
        json=payload,
        timeout=600,
    )

    response.raise_for_status()

    client_latency = time.perf_counter() - start

    result = response.json()

    prompt_tokens = result["prompt_eval_count"]
    generated_tokens = result["eval_count"]

    prompt_seconds = result["prompt_eval_duration"] / 1e9

    generation_seconds = result["eval_duration"] / 1e9

    return {
        "run": run_number,
        "client_latency_seconds": client_latency,
        "server_total_seconds": (result["total_duration"] / 1e9),
        "model_load_seconds": (result["load_duration"] / 1e9),
        "prompt_tokens": prompt_tokens,
        "prompt_seconds": prompt_seconds,
        "prompt_tps": (prompt_tokens / prompt_seconds if prompt_seconds else 0),
        "generated_tokens": generated_tokens,
        "generation_seconds": generation_seconds,
        "generation_tps": (generated_tokens / generation_seconds if generation_seconds else 0),
    }


def main():
    print("Ollama Inference Benchmark")
    print(f"Model: {MODEL}")
    print(f"Runs: {NUM_RUNS}")

    print("\nWarming up model...")

    # Warmup is excluded from the results.
    run_request(0, 32)

    results = []

    for i in range(1, NUM_RUNS + 1):
        print(f"\nRunning benchmark {i}/{NUM_RUNS}")

        result = run_request(
            i,
            NUM_OUTPUT_TOKENS,
        )

        results.append(result)

        print(f"Latency: {result['client_latency_seconds']:.3f}s")

        print(f"Generation: {result['generation_tps']:.2f} tokens/sec")

    # Save individual measurements.
    csv_path = OUTPUT_DIR / "ollama_baseline.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    # Calculate summary statistics.
    latencies = [r["client_latency_seconds"] for r in results]

    generation_rates = [r["generation_tps"] for r in results]

    summary = {
        "model": MODEL,
        "runs": NUM_RUNS,
        "latency_p50": statistics.median(latencies),
        "latency_p95": percentile(latencies, 0.95),
        "generation_tps_median": statistics.median(generation_rates),
        "generation_tps_p95": percentile(generation_rates, 0.95),
        "prompt_tps_median": statistics.median([r["prompt_tps"] for r in results]),
    }

    summary_path = OUTPUT_DIR / "ollama_summary.json"

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=2)

    print("\n========== BENCHMARK SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nSaved measurements to {csv_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
