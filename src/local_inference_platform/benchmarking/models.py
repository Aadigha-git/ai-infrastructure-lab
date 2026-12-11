from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from local_inference_platform.benchmarking.config import SCHEMA_VERSION


def to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: to_dict(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {key: to_dict(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_dict(item) for item in value]
    return value


MetricProvenance = Literal["measured", "unavailable", "synthetic"]


@dataclass
class RequestResult:
    request_id: str
    trial: int
    latency_seconds: float | None
    ttft_seconds: float | None = None
    output_token_count: int | None = None
    prompt_token_count: int | None = None
    status: str = "ok"
    error: str | None = None
    finish_reason: str | None = None
    early_eos: bool = False


@dataclass
class TrialResult:
    trial: int
    wall_seconds: float
    aggregate_throughput_tps: float | None
    requests: list[RequestResult] = field(default_factory=list)
    incomplete: bool = False


@dataclass
class BenchmarkSummary:
    request_count: int
    latency_p50_seconds: float | None
    latency_p95_seconds: float | None
    latency_mean_seconds: float | None
    throughput_aggregate_median_tps: float | None
    ttft_p50_seconds: float | None
    ttft_p95_seconds: float | None
    output_tokens_total: int | None
    early_eos_count: int = 0
    incomplete_trial_count: int = 0


@dataclass
class BenchmarkResult:
    status: Literal["passed", "failed", "infrastructure_error", "incomplete"]
    timestamp: str
    config: dict[str, Any]
    platform: dict[str, Any]
    model_id: str
    runtime_name: str
    runtime_version: str | None
    summary: BenchmarkSummary
    trials: list[TrialResult] = field(default_factory=list)
    failure_reason: str | None = None
    schema_version: str = SCHEMA_VERSION
    model_revision: str | None = None
    cache_policy: dict[str, Any] = field(default_factory=dict)
    metric_provenance: dict[str, MetricProvenance] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)
