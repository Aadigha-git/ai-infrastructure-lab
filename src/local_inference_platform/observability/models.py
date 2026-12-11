from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    return value


@dataclass
class LifecycleEvent:
    timestamp: str
    event: str
    status: str
    pid: int | None = None
    startup_duration_seconds: float | None = None
    failure_reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthSample:
    timestamp: str
    status: str
    message: str
    model_id: str | None = None
    startup_duration_seconds: float | None = None


@dataclass
class InferenceSample:
    timestamp: str
    source: str
    latency_seconds: float | None = None
    time_to_first_token_seconds: float | None = None
    output_token_count: int | None = None
    throughput_tokens_per_second: float | None = None
    status: str | None = None
    model_id: str | None = None


@dataclass
class SystemMetrics:
    timestamp: str
    cpu_percent: float | None = None
    memory_percent: float | None = None
    memory_used_bytes: int | None = None
    memory_total_bytes: int | None = None
    error: str | None = None


@dataclass
class RuntimeServerMetrics:
    timestamp: str
    available: bool
    source_url: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    gpu_metrics: dict[str, float] = field(default_factory=dict)
    error: str | None = None


@dataclass
class MetricsSnapshot:
    timestamp: str
    application: dict[str, Any]
    inference_server: dict[str, Any]
    history: dict[str, list[dict[str, Any]]]

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


LifecycleEventName = Literal[
    "deploy_started",
    "deploy_ready",
    "deploy_failed",
    "deploy_already_running",
    "stop_succeeded",
    "stop_failed",
]
