import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

URL = "http://127.0.0.1:9931/completion"

CONCURRENCY = 4
TRIALS = 3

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
context, while previously computed key and value
representations are reused through the KV cache.

Inference performance depends on model size,
weight precision, memory bandwidth, attention
implementation, kernel efficiency, context length,
and request scheduling.
"""


def percentile(values, p):

    values = sorted(values)
    position = (len(values) - 1) * p

    lower = int(position)
    upper = min(lower + 1, len(values) - 1)

    if lower == upper:
        return values[lower]

    weight = position - lower

    return values[lower] * (1 - weight) + values[upper] * weight


def send_request(request_id, start_event):

    payload = {
        "prompt": PROMPT,
        "n_predict": OUTPUT_TOKENS,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "timings_per_token": True,
    }

    start_event.wait()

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
        raise RuntimeError("Unexpected prompt-cache reuse")

    return {
        "request_id": request_id,
        "latency": latency,
        "prompt_tokens": timings["prompt_n"],
        "generated_tokens": timings["predicted_n"],
        "prompt_tps": timings["prompt_per_second"],
        "generation_tps": timings["predicted_per_second"],
        "cache_tokens": timings["cache_n"],
    }


def run_trial(trial):

    event = threading.Event()

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = [
            executor.submit(
                send_request,
                f"{trial}-{i}",
                event,
            )
            for i in range(CONCURRENCY)
        ]

        start = time.perf_counter()

        event.set()

        results = [future.result() for future in futures]

        wall_time = time.perf_counter() - start

    total_tokens = sum(r["generated_tokens"] for r in results)

    aggregate_tps = total_tokens / wall_time

    print(f"\nTrial {trial}")
    print(f"Wall time: {wall_time:.3f}s")
    print(f"Aggregate TPS: {aggregate_tps:.2f}")

    for r in results:
        print(
            f"Request {r['request_id']}: {r['generation_tps']:.2f} TPS, {r['latency']:.2f}s latency"
        )

    return {
        "trial": trial,
        "wall_time": wall_time,
        "aggregate_tps": aggregate_tps,
        "requests": results,
    }


def main():

    print("Warming up llama.cpp...")

    response = requests.post(
        URL,
        json={
            "prompt": "Explain GPU inference.",
            "n_predict": 32,
            "cache_prompt": False,
        },
        timeout=600,
    )

    response.raise_for_status()

    all_trials = []

    for trial in range(1, TRIALS + 1):
        result = run_trial(trial)

        all_trials.append(result)

    requests_flat = [request for trial in all_trials for request in trial["requests"]]

    summary = {
        "runtime": "llama.cpp",
        "concurrency": CONCURRENCY,
        "trials": TRIALS,
        "requests": len(requests_flat),
        "latency_p50": statistics.median(r["latency"] for r in requests_flat),
        "latency_p95": percentile(
            [r["latency"] for r in requests_flat],
            0.95,
        ),
        "individual_generation_tps_median": (
            statistics.median(r["generation_tps"] for r in requests_flat)
        ),
        "aggregate_tps_median": statistics.median(t["aggregate_tps"] for t in all_trials),
    }

    output = Path("results")
    output.mkdir(exist_ok=True)

    with open(
        output / "llamacpp_concurrency.json",
        "w",
    ) as f:
        json.dump(
            {
                "summary": summary,
                "trials": all_trials,
            },
            f,
            indent=2,
        )

    print("\n========== SUMMARY ==========")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
