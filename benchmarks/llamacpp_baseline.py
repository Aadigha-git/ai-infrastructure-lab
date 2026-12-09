import json
import math
import statistics
import time
from pathlib import Path

import requests

URL = "http://127.0.0.1:9931/completion"

NUM_RUNS = 10
OUTPUT_TOKENS = 200

PROMPT = """
Transformer inference typically consists of two
major stages: prefill and autoregressive decoding.

During prefill, the inference runtime processes
the entire input sequence and computes attention
and feed-forward operations across the transformer
layers. It constructs key and value tensors that
are retained for subsequent generation.

During decoding, the model generates one token at
a time. Each new token depends on the previous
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
"""


def percentile(values, p):

    values = sorted(values)
    index = (len(values) - 1) * p

    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return values[lower]

    return values[lower] * (upper - index) + values[upper] * (index - lower)


def run_request(run_number):

    payload = {
        "prompt": PROMPT,
        "n_predict": OUTPUT_TOKENS,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "timings_per_token": True,
    }

    start = time.perf_counter()

    response = requests.post(
        URL,
        json=payload,
        timeout=600,
    )

    response.raise_for_status()

    latency = time.perf_counter() - start
    result = response.json()
    timings = result["timings"]

    if timings["cache_n"] != 0:
        raise RuntimeError("Cached tokens detected; benchmark is not clean")

    return {
        "run": run_number,
        "request_latency": latency,
        "prompt_tokens": timings["prompt_n"],
        "prompt_tps": timings["prompt_per_second"],
        "prompt_seconds": timings["prompt_ms"] / 1000,
        "generated_tokens": timings["predicted_n"],
        "generation_tps": timings["predicted_per_second"],
        "generation_seconds": timings["predicted_ms"] / 1000,
        "cache_tokens": timings["cache_n"],
    }


def main():

    print("Warming up llama.cpp...")

    # Separate warm-up from measured requests.
    payload = {
        "prompt": "Explain GPU memory bandwidth.",
        "n_predict": 32,
        "temperature": 0,
        "cache_prompt": False,
    }

    requests.post(
        URL,
        json=payload,
        timeout=600,
    ).raise_for_status()

    results = []

    for i in range(1, NUM_RUNS + 1):
        print(f"\nRun {i}/{NUM_RUNS}")

        result = run_request(i)
        results.append(result)

        print(f"Latency: {result['request_latency']:.3f}s")

        print(f"Generation: {result['generation_tps']:.2f} TPS")

    latencies = [r["request_latency"] for r in results]

    generation = [r["generation_tps"] for r in results]

    prompt = [r["prompt_tps"] for r in results]

    summary = {
        "runtime": "llama.cpp",
        "runs": NUM_RUNS,
        "latency_p50": statistics.median(latencies),
        "latency_p95": percentile(latencies, 0.95),
        "generation_tps_median": statistics.median(generation),
        "generation_tps_p5": percentile(generation, 0.05),
        "prompt_tps_median": statistics.median(prompt),
        "average_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in results),
        "average_generated_tokens": statistics.mean(r["generated_tokens"] for r in results),
    }

    output = Path("results")
    output.mkdir(exist_ok=True)

    with open(output / "llamacpp_baseline.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(output / "llamacpp_runs.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n========== SUMMARY ==========")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
