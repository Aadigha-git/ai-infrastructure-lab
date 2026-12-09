import json
import math
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE_URL = "http://127.0.0.1:8000"
MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"

CONCURRENCY = 4
TRIALS = 3

OUTPUT_TOKENS = 200
POLL_INTERVAL = 0.05

METRICS_URL = f"{BASE_URL}/metrics"
COMPLETIONS_URL = f"{BASE_URL}/v1/chat/completions"

PROMPT = """
Transformer inference consists of prefill and
autoregressive decoding.

During prefill, the model processes input tokens
through its transformer layers and constructs
key and value representations.

During decoding, the model generates new tokens
sequentially while reusing the previously
computed key-value cache.

Inference performance depends on GPU utilization,
memory bandwidth, model size, quantization,
attention implementation, cache allocation,
and request scheduling.

Efficient inference infrastructure must balance
throughput, latency, memory consumption and
concurrency.
"""


def scrape_metrics():

    response = requests.get(
        METRICS_URL,
        timeout=5,
    )

    response.raise_for_status()

    return response.text


def metric_value(text, name):

    for line in text.splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            try:
                return float(line.rsplit(" ", 1)[1])
            except (ValueError, IndexError):
                pass

    return 0.0


def metric_snapshot():

    text = scrape_metrics()

    names = [
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        "vllm:time_to_first_token_seconds_sum",
        "vllm:time_to_first_token_seconds_count",
        "vllm:inter_token_latency_seconds_sum",
        "vllm:inter_token_latency_seconds_count",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:generation_tokens_total",
    ]

    return {name: metric_value(text, name) for name in names}


def send_request(request_id, barrier):

    unique_marker = uuid.uuid4().hex

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": (f"Request marker: {unique_marker}\n\n" + PROMPT),
            }
        ],
        "max_tokens": OUTPUT_TOKENS,
        "temperature": 0,
        "seed": 42,
        "stream": False,
    }

    barrier.wait(timeout=30)

    start = time.perf_counter()

    response = requests.post(
        COMPLETIONS_URL,
        json=payload,
        timeout=600,
    )

    response.raise_for_status()

    latency = time.perf_counter() - start

    data = response.json()
    usage = data["usage"]

    return {
        "request_id": request_id,
        "latency_seconds": latency,
        "prompt_tokens": usage["prompt_tokens"],
        "generated_tokens": usage["completion_tokens"],
        "finish_reason": data["choices"][0]["finish_reason"],
    }


def monitor(stop_event, samples):

    while not stop_event.is_set():
        try:
            samples.append(metric_snapshot())
        except requests.RequestException:
            pass

        stop_event.wait(POLL_INTERVAL)


def run_trial(trial):

    print(f"\n========== TRIAL {trial} ==========")

    baseline = metric_snapshot()

    samples = []

    stop_event = threading.Event()

    sampler = threading.Thread(
        target=monitor,
        args=(stop_event, samples),
        daemon=True,
    )

    barrier = threading.Barrier(CONCURRENCY + 1)

    sampler.start()

    try:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
            futures = [
                executor.submit(
                    send_request,
                    f"{trial}-{i}",
                    barrier,
                )
                for i in range(CONCURRENCY)
            ]

            start = time.perf_counter()

            barrier.wait(timeout=30)

            results = [future.result() for future in futures]

            wall_time = time.perf_counter() - start

    finally:
        stop_event.set()
        sampler.join()

    after = metric_snapshot()

    total_tokens = sum(r["generated_tokens"] for r in results)

    aggregate_tps = total_tokens / wall_time

    ttft_count = (
        after["vllm:time_to_first_token_seconds_count"]
        - baseline["vllm:time_to_first_token_seconds_count"]
    )

    ttft_sum = (
        after["vllm:time_to_first_token_seconds_sum"]
        - baseline["vllm:time_to_first_token_seconds_sum"]
    )

    itl_count = (
        after["vllm:inter_token_latency_seconds_count"]
        - baseline["vllm:inter_token_latency_seconds_count"]
    )

    itl_sum = (
        after["vllm:inter_token_latency_seconds_sum"]
        - baseline["vllm:inter_token_latency_seconds_sum"]
    )

    max_running = max(
        (s["vllm:num_requests_running"] for s in samples),
        default=0,
    )

    max_waiting = max(
        (s["vllm:num_requests_waiting"] for s in samples),
        default=0,
    )

    peak_kv_usage = max(
        (s["vllm:kv_cache_usage_perc"] for s in samples),
        default=0,
    )

    summary = {
        "trial": trial,
        "requests": len(results),
        "wall_seconds": wall_time,
        "aggregate_tps": aggregate_tps,
        "max_requests_running": max_running,
        "max_requests_waiting": max_waiting,
        "peak_kv_cache_usage_percent": peak_kv_usage * 100,
        "mean_ttft_seconds": (ttft_sum / ttft_count if ttft_count else None),
        "mean_inter_token_latency_ms": (itl_sum / itl_count * 1000 if itl_count else None),
        "prefix_cache_query_delta": (
            after["vllm:prefix_cache_queries_total"] - baseline["vllm:prefix_cache_queries_total"]
        ),
        "prefix_cache_hit_delta": (
            after["vllm:prefix_cache_hits_total"] - baseline["vllm:prefix_cache_hits_total"]
        ),
        "generated_tokens": total_tokens,
        "samples_collected": len(samples),
        "request_results": results,
    }

    print(json.dumps(summary, indent=2))

    return summary


def percentile(values, p):

    ordered = sorted(values)

    position = (len(ordered) - 1) * p

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def main():

    # Verify connectivity before starting.
    metric_snapshot()

    print("vLLM metrics endpoint connected.")
    print("Model:", MODEL)

    trials = []

    for trial in range(1, TRIALS + 1):
        trials.append(run_trial(trial))

    latencies = [r["latency_seconds"] for t in trials for r in t["request_results"]]

    summary = {
        "runtime": "vLLM-Metal",
        "concurrency": CONCURRENCY,
        "trials": TRIALS,
        "total_requests": len(latencies),
        "latency_p50": statistics.median(latencies),
        "latency_p95": percentile(latencies, 0.95),
        "aggregate_tps_median": statistics.median(t["aggregate_tps"] for t in trials),
        "peak_running": max(t["max_requests_running"] for t in trials),
        "peak_waiting": max(t["max_requests_waiting"] for t in trials),
        "peak_kv_cache_usage_percent": max(t["peak_kv_cache_usage_percent"] for t in trials),
    }

    output = Path("results")
    output.mkdir(exist_ok=True)

    with open(
        output / "vllm_concurrency.json",
        "w",
    ) as f:
        json.dump(
            {
                "summary": summary,
                "trials": trials,
            },
            f,
            indent=2,
        )

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
