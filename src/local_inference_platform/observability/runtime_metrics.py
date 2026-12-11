from __future__ import annotations

from datetime import UTC, datetime

import requests

from local_inference_platform.observability.models import RuntimeServerMetrics

# Well-known vLLM Prometheus names we surface when present. Never invent values.
KNOWN_RUNTIME_METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:time_to_first_token_seconds_count",
    "vllm:generation_tokens_total",
    "vllm:prompt_tokens_total",
)

# Avoid bare "gpu" — it matches KV-cache series like vllm:gpu_cache_*.
GPU_NAME_HINTS = ("metal", "device_memory", "vram", "accelerator", "gpu_util", "gpu_memory")


def parse_prometheus_text(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if " " not in stripped:
            continue
        name_part, value_part = stripped.rsplit(" ", 1)
        name = name_part.split("{", 1)[0]
        try:
            values[name] = float(value_part)
        except ValueError:
            continue
    return values


def extract_known_metrics(parsed: dict[str, float]) -> dict[str, float]:
    return {name: parsed[name] for name in KNOWN_RUNTIME_METRICS if name in parsed}


def extract_gpu_metrics(parsed: dict[str, float]) -> dict[str, float]:
    gpu: dict[str, float] = {}
    for name, value in parsed.items():
        lowered = name.lower()
        if "cache" in lowered:
            continue
        if any(hint in lowered for hint in GPU_NAME_HINTS):
            gpu[name] = value
    return gpu


def collect_runtime_server_metrics(
    base_url: str,
    *,
    timeout_seconds: float = 2.0,
    metrics_path: str = "/metrics",
) -> RuntimeServerMetrics:
    timestamp = datetime.now(UTC).isoformat()
    source_url = f"{base_url.rstrip('/')}{metrics_path}"
    try:
        response = requests.get(source_url, timeout=timeout_seconds)
    except requests.RequestException as exc:
        return RuntimeServerMetrics(
            timestamp=timestamp,
            available=False,
            source_url=source_url,
            error=f"Could not reach runtime metrics endpoint: {exc}",
        )

    if response.status_code != 200:
        return RuntimeServerMetrics(
            timestamp=timestamp,
            available=False,
            source_url=source_url,
            error=f"Runtime metrics endpoint returned HTTP {response.status_code}",
        )

    parsed = parse_prometheus_text(response.text)
    known = extract_known_metrics(parsed)
    gpu = extract_gpu_metrics(parsed)
    if not known and not gpu:
        return RuntimeServerMetrics(
            timestamp=timestamp,
            available=False,
            source_url=source_url,
            error="Runtime metrics endpoint returned no recognized metric names",
        )

    return RuntimeServerMetrics(
        timestamp=timestamp,
        available=True,
        source_url=source_url,
        metrics=known,
        gpu_metrics=gpu,
    )
