import statistics
import time
from dataclasses import dataclass, field
from typing import Literal

import requests

from local_inference_platform.runtime import RuntimeConfig


@dataclass
class BenchmarkReport:
    status: Literal["passed", "failed", "unreachable"]
    message: str
    model_id: str
    runs: int
    latencies_seconds: list[float] = field(default_factory=list)
    mean_latency_seconds: float | None = None
    p95_latency_seconds: float | None = None


def benchmark_runs_from_env() -> int:
    from local_inference_platform.config import load_config

    return load_config().quick_benchmark_runs


def run_benchmark(config: RuntimeConfig, runs: int | None = None) -> BenchmarkReport:
    total_runs = runs if runs is not None else benchmark_runs_from_env()
    if total_runs < 1:
        raise ValueError("Benchmark runs must be >= 1")

    payload = {
        "model": config.expected_model,
        "messages": [
            {
                "role": "user",
                "content": "Reply with exactly: inference-ok",
            }
        ],
        "temperature": 0,
        "max_tokens": 16,
        "stream": False,
    }

    latencies: list[float] = []

    for _ in range(total_runs):
        started = time.monotonic()
        try:
            response = requests.post(
                f"{config.base_url}/v1/chat/completions",
                json=payload,
                timeout=config.timeout_seconds,
            )
        except requests.RequestException as exc:
            return BenchmarkReport(
                status="unreachable",
                message=f"Could not reach inference endpoint: {exc}",
                model_id=config.expected_model,
                runs=total_runs,
                latencies_seconds=latencies,
            )

        latency = time.monotonic() - started

        if response.status_code != 200:
            return BenchmarkReport(
                status="failed",
                message=f"Inference endpoint returned HTTP {response.status_code}",
                model_id=config.expected_model,
                runs=total_runs,
                latencies_seconds=latencies,
            )

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError):
            return BenchmarkReport(
                status="failed",
                message="Inference endpoint returned an invalid response",
                model_id=config.expected_model,
                runs=total_runs,
                latencies_seconds=latencies,
            )

        if not isinstance(content, str) or not content.strip():
            return BenchmarkReport(
                status="failed",
                message="Inference returned an empty response",
                model_id=config.expected_model,
                runs=total_runs,
                latencies_seconds=latencies,
            )

        latencies.append(latency)

    from local_inference_platform.benchmarking.stats import percentile

    mean = statistics.fmean(latencies)
    p95 = percentile(latencies, 0.95)

    return BenchmarkReport(
        status="passed",
        message=f"Completed {total_runs} benchmark run(s)",
        model_id=config.expected_model,
        runs=total_runs,
        latencies_seconds=latencies,
        mean_latency_seconds=mean,
        p95_latency_seconds=p95,
    )
