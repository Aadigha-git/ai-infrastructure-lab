import csv
import json
import math
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from ollama_baseline import MODEL, PROMPT

URL = "http://localhost:11434/api/generate"

CONCURRENCY_LEVELS = [1, 2, 4]
TRIALS = 3

OUTPUT_TOKENS = 200
CONTEXT_LENGTH = 4096

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)


def percentile(values, p):
    values = sorted(values)

    if len(values) == 1:
        return values[0]

    position = (len(values) - 1) * p

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    weight = position - lower

    return values[lower] * (1 - weight) + values[upper] * weight


def make_request(request_id, barrier):
    # Synchronize workers so requests start together.
    barrier.wait(timeout=30)

    start = time.perf_counter()

    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "raw": True,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": OUTPUT_TOKENS,
            "num_ctx": CONTEXT_LENGTH,
        },
    }

    response = requests.post(
        URL,
        json=payload,
        timeout=600,
    )

    response.raise_for_status()

    latency = time.perf_counter() - start

    result = response.json()

    generated = result["eval_count"]
    generation_seconds = result["eval_duration"] / 1e9

    return {
        "request_id": request_id,
        "latency_seconds": latency,
        "generated_tokens": generated,
        "generation_seconds": generation_seconds,
        "generation_tps": (generated / generation_seconds if generation_seconds else 0),
        "model_load_seconds": (result["load_duration"] / 1e9),
    }


def run_trial(concurrency, trial):
    start_marker = []

    barrier = threading.Barrier(
        concurrency,
        action=lambda: start_marker.append(time.perf_counter()),
    )

    print(f"\nConcurrency: {concurrency} | Trial: {trial}")

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                make_request,
                f"{trial}-{i}",
                barrier,
            )
            for i in range(concurrency)
        ]

        results = [f.result() for f in futures]

    wall_time = time.perf_counter() - start_marker[0]

    total_tokens = sum(r["generated_tokens"] for r in results)

    aggregate_tps = total_tokens / wall_time

    print(f"Wall time: {wall_time:.3f}s")
    print(f"Total tokens: {total_tokens}")
    print(f"Aggregate TPS: {aggregate_tps:.2f}")

    for result in results:
        result["concurrency"] = concurrency
        result["trial"] = trial
        result["round_wall_seconds"] = wall_time
        result["aggregate_tps"] = aggregate_tps

    return results


def main():

    print("Warming up Qwen 2.5 3B...")

    requests.post(
        URL,
        json={
            "model": MODEL,
            "prompt": "Explain GPU memory.",
            "stream": False,
            "options": {
                "num_predict": 32,
                "num_ctx": CONTEXT_LENGTH,
            },
        },
        timeout=600,
    ).raise_for_status()

    all_results = []

    for concurrency in CONCURRENCY_LEVELS:
        for trial in range(1, TRIALS + 1):
            results = run_trial(
                concurrency,
                trial,
            )

            all_results.extend(results)

    csv_path = OUTPUT_DIR / "concurrency_results.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(all_results)

    summary = {}

    for concurrency in CONCURRENCY_LEVELS:
        group = [r for r in all_results if r["concurrency"] == concurrency]

        latencies = [r["latency_seconds"] for r in group]

        aggregate_rates = [r["aggregate_tps"] for r in group]

        individual_rates = [r["generation_tps"] for r in group]

        summary[str(concurrency)] = {
            "requests": len(group),
            "latency_p50": statistics.median(latencies),
            "latency_p95": percentile(latencies, 0.95),
            "individual_generation_tps_median": (statistics.median(individual_rates)),
            "aggregate_tps_median": (statistics.median(aggregate_rates)),
        }

    json_path = OUTPUT_DIR / "concurrency_summary.json"

    with open(json_path, "w") as file:
        json.dump(summary, file, indent=2)

    print("\n========== CONCURRENCY SUMMARY ==========")

    print(json.dumps(summary, indent=2))

    print(f"\nCSV saved: {csv_path}")
    print(f"Summary saved: {json_path}")


if __name__ == "__main__":
    main()
