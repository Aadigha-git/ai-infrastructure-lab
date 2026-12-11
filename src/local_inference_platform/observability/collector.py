from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from local_inference_platform.observability.logging_util import configure_platform_logging
from local_inference_platform.observability.models import (
    HealthSample,
    InferenceSample,
    LifecycleEvent,
    MetricsSnapshot,
    to_jsonable,
)
from local_inference_platform.observability.runtime_metrics import collect_runtime_server_metrics
from local_inference_platform.observability.system import collect_system_metrics
from local_inference_platform.runtime import HealthReport, SmokeTestReport

if TYPE_CHECKING:
    from local_inference_platform.config import PlatformConfig


@dataclass
class ObservabilityConfig:
    log_dir: Path = field(default_factory=lambda: Path("logs") / "observability")
    history_limit: int = 100
    metrics_path: str = "/metrics"
    request_timeout_seconds: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.log_dir, str):
            self.log_dir = Path(self.log_dir)

    @property
    def app_log_path(self) -> Path:
        return self.log_dir / "platform.jsonl"

    @property
    def history_path(self) -> Path:
        return self.log_dir / "history.jsonl"

    def validate(self) -> None:
        if self.history_limit < 1:
            raise ValueError("history_limit must be >= 1")
        if self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be > 0")

    @classmethod
    def from_platform(cls, config: PlatformConfig) -> ObservabilityConfig:
        return cls(
            log_dir=config.observability_dir,
            history_limit=config.metrics_history_limit,
            metrics_path=config.runtime_metrics_path,
            request_timeout_seconds=config.timeout_seconds,
        )

    @classmethod
    def from_env(cls) -> ObservabilityConfig:
        from local_inference_platform.config import load_config

        return cls.from_platform(load_config())


class MetricsCollector:
    def __init__(self, config: ObservabilityConfig | None = None):
        self.config = config or ObservabilityConfig()
        self.config.validate()
        self.config.log_dir.mkdir(parents=True, exist_ok=True)
        self.logger = configure_platform_logging(self.config.app_log_path)
        self._lifecycle: deque[LifecycleEvent] = deque(maxlen=self.config.history_limit)
        self._health: deque[HealthSample] = deque(maxlen=self.config.history_limit)
        self._inference: deque[InferenceSample] = deque(maxlen=self.config.history_limit)
        try:
            self._load_history()
        except Exception as exc:  # noqa: BLE001 - corrupt history must not block ops
            self.logger.warning(
                "Ignoring unreadable metrics history",
                extra={"event": "history_load_failed", "status": "failed"},
            )
            self.logger.debug("history load error: %s", exc)

    @classmethod
    def from_env(cls) -> MetricsCollector:
        return cls(ObservabilityConfig.from_env())

    def _now(self) -> str:
        return datetime.now(UTC).isoformat()

    def _append_history(self, kind: str, payload: dict[str, Any]) -> None:
        record = {"kind": kind, **payload}
        try:
            with self.config.history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            self.logger.warning(
                "Failed to persist metrics history",
                extra={"event": "history_write_failed", "status": "failed"},
            )
            self.logger.debug("history write error: %s", exc)

    def _load_history(self) -> None:
        if not self.config.history_path.exists():
            return
        try:
            lines = self.config.history_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return

        for line in lines[-self.config.history_limit * 3 :]:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = record.pop("kind", None)
            try:
                if kind == "lifecycle":
                    self._lifecycle.append(LifecycleEvent(**_pick(record, LifecycleEvent)))
                elif kind == "health":
                    self._health.append(HealthSample(**_pick(record, HealthSample)))
                elif kind == "inference":
                    self._inference.append(InferenceSample(**_pick(record, InferenceSample)))
            except (TypeError, ValueError, KeyError, AttributeError):
                continue

    def record_lifecycle(
        self,
        event: str,
        *,
        status: str,
        pid: int | None = None,
        startup_duration_seconds: float | None = None,
        failure_reason: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> LifecycleEvent:
        sample = LifecycleEvent(
            timestamp=self._now(),
            event=event,
            status=status,
            pid=pid,
            startup_duration_seconds=startup_duration_seconds,
            failure_reason=failure_reason,
            details=details or {},
        )
        self._lifecycle.append(sample)
        self._append_history("lifecycle", to_jsonable(sample))
        self.logger.info(
            "Lifecycle event: %s",
            event,
            extra={
                "event": event,
                "status": status,
                "pid": pid,
                "duration_seconds": startup_duration_seconds,
                "component": "deployment",
            },
        )
        return sample

    def record_health(
        self,
        report: HealthReport,
        *,
        startup_duration_seconds: float | None = None,
    ) -> HealthSample:
        sample = HealthSample(
            timestamp=self._now(),
            status=report.status,
            message=report.message,
            model_id=report.model_id,
            startup_duration_seconds=startup_duration_seconds,
        )
        self._health.append(sample)
        self._append_history("health", to_jsonable(sample))
        self.logger.info(
            "Health check: %s",
            report.status,
            extra={
                "event": "health_check",
                "status": report.status,
                "component": "runtime",
                "duration_seconds": startup_duration_seconds,
            },
        )
        return sample

    def record_inference(
        self,
        *,
        source: str,
        latency_seconds: float | None = None,
        time_to_first_token_seconds: float | None = None,
        output_token_count: int | None = None,
        status: str | None = None,
        model_id: str | None = None,
    ) -> InferenceSample:
        throughput = None
        if (
            latency_seconds is not None
            and latency_seconds > 0
            and output_token_count is not None
            and output_token_count > 0
        ):
            throughput = output_token_count / latency_seconds

        sample = InferenceSample(
            timestamp=self._now(),
            source=source,
            latency_seconds=latency_seconds,
            time_to_first_token_seconds=time_to_first_token_seconds,
            output_token_count=output_token_count,
            throughput_tokens_per_second=throughput,
            status=status,
            model_id=model_id,
        )
        self._inference.append(sample)
        self._append_history("inference", to_jsonable(sample))
        self.logger.info(
            "Inference sample from %s",
            source,
            extra={
                "event": "inference_sample",
                "status": status,
                "component": "inference",
                "duration_seconds": latency_seconds,
            },
        )
        return sample

    def record_smoke_test(self, report: SmokeTestReport) -> InferenceSample:
        return self.record_inference(
            source="smoke-test",
            latency_seconds=report.latency_seconds,
            time_to_first_token_seconds=report.time_to_first_token_seconds,
            output_token_count=report.output_token_count,
            status=report.status,
            model_id=report.model_id,
        )

    def snapshot(
        self,
        *,
        base_url: str | None = None,
        include_runtime: bool = True,
    ) -> MetricsSnapshot:
        system = collect_system_metrics()
        if include_runtime and base_url:
            runtime = collect_runtime_server_metrics(
                base_url,
                timeout_seconds=self.config.request_timeout_seconds,
                metrics_path=self.config.metrics_path,
            )
            inference_server = to_jsonable(runtime)
        else:
            inference_server = {
                "available": False,
                "metrics": {},
                "gpu_metrics": {},
                "error": "Runtime metrics collection skipped (no base_url)",
            }

        last_health = to_jsonable(self._health[-1]) if self._health else None
        last_lifecycle = to_jsonable(self._lifecycle[-1]) if self._lifecycle else None
        last_inference = to_jsonable(self._inference[-1]) if self._inference else None

        application = {
            "system": to_jsonable(system),
            "last_health": last_health,
            "last_lifecycle": last_lifecycle,
            "last_inference": last_inference,
            "counts": {
                "lifecycle_events": len(self._lifecycle),
                "health_samples": len(self._health),
                "inference_samples": len(self._inference),
            },
        }

        return MetricsSnapshot(
            timestamp=self._now(),
            application=application,
            inference_server=inference_server,
            history={
                "lifecycle": [to_jsonable(item) for item in self._lifecycle],
                "health": [to_jsonable(item) for item in self._health],
                "inference": [to_jsonable(item) for item in self._inference],
            },
        )


def _pick(record: dict[str, Any], cls: type) -> dict[str, Any]:
    fields = getattr(cls, "__dataclass_fields__", {})
    return {key: record[key] for key in fields if key in record}
