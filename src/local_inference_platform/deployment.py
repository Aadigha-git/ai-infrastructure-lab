from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from local_inference_platform.adapters.base import RuntimeAdapter
from local_inference_platform.observability.collector import MetricsCollector
from local_inference_platform.runtime import HealthReport

if TYPE_CHECKING:
    from local_inference_platform.config import PlatformConfig


@dataclass
class DeploymentConfig:
    readiness_timeout_seconds: float = 120.0
    poll_interval_seconds: float = 2.0

    def validate(self) -> None:
        if self.readiness_timeout_seconds <= 0:
            raise ValueError("readiness_timeout_seconds must be > 0")
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be > 0")

    @classmethod
    def from_platform(cls, config: PlatformConfig) -> DeploymentConfig:
        return cls(
            readiness_timeout_seconds=config.readiness_timeout_seconds,
            poll_interval_seconds=config.poll_interval_seconds,
        )

    @classmethod
    def from_env(cls) -> DeploymentConfig:
        from local_inference_platform.config import load_config

        return cls.from_platform(load_config())


@dataclass
class DeploymentResult:
    status: Literal["ready", "failed", "stopped", "already_running", "not_running"]
    pid: int | None = None
    startup_duration_seconds: float | None = None
    failure_reason: str | None = None
    log_path: str | None = None
    runtime_version: str | None = None


class DeploymentController:
    """Orchestrates adapter lifecycle without knowing engine specifics."""

    def __init__(
        self,
        adapter: RuntimeAdapter,
        config: DeploymentConfig | None = None,
        observer: MetricsCollector | None = None,
    ):
        self.adapter = adapter
        self.config = config or DeploymentConfig()
        self.observer = observer

    def is_running(self) -> bool:
        return self.adapter.is_running()

    def start(self) -> int:
        self.config.validate()
        self.adapter.validate()
        return self.adapter.start()

    def wait_until_ready(self) -> float:
        start_time = time.monotonic()
        deadline = start_time + self.config.readiness_timeout_seconds

        while True:
            self.adapter.assert_running()

            report: HealthReport = self.adapter.health_check()
            if report.status == "healthy":
                duration = time.monotonic() - start_time
                if self.observer is not None:
                    try:
                        self.observer.record_health(
                            report,
                            startup_duration_seconds=duration,
                        )
                    except Exception:  # noqa: BLE001 - observability must not block ready
                        pass
                return duration

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.adapter.stop()
                raise TimeoutError(
                    "Inference server did not become ready within "
                    f"{self.config.readiness_timeout_seconds} seconds"
                )

            time.sleep(min(self.config.poll_interval_seconds, remaining))

    def deploy(self) -> DeploymentResult:
        log_path = str(self.adapter.log_path)

        if self.observer is not None:
            self.observer.record_lifecycle(
                "deploy_started",
                status="starting",
                details={"log_path": log_path},
            )

        try:
            self.config.validate()
            self.adapter.validate()
        except ValueError as exc:
            result = DeploymentResult(
                status="failed",
                failure_reason=str(exc),
                log_path=log_path,
            )
            self._observe_result("deploy_failed", result)
            return result

        runtime_version = self._runtime_version()

        if self.adapter.is_running():
            result = DeploymentResult(
                status="already_running",
                pid=self.adapter.pid,
                failure_reason="Inference server is already running",
                log_path=log_path,
                runtime_version=runtime_version,
            )
            self._observe_result("deploy_already_running", result)
            return result

        started_at = time.monotonic()
        pid: int | None = None

        try:
            pid = self.adapter.start()
            duration = self.wait_until_ready()
            result = DeploymentResult(
                status="ready",
                pid=pid,
                startup_duration_seconds=duration,
                log_path=log_path,
                runtime_version=runtime_version,
            )
            self._observe_result("deploy_ready", result)
            return result
        except Exception as exc:
            if self.adapter.is_running():
                self.adapter.stop()
            result = DeploymentResult(
                status="failed",
                pid=pid if pid is not None else self.adapter.pid,
                startup_duration_seconds=time.monotonic() - started_at,
                failure_reason=str(exc),
                log_path=log_path,
                runtime_version=runtime_version,
            )
            self._observe_result("deploy_failed", result)
            return result

    def stop(self) -> DeploymentResult:
        log_path = str(self.adapter.log_path)
        pid = self.adapter.pid

        try:
            outcome = self.adapter.stop()
        except Exception as exc:
            result = DeploymentResult(
                status="failed",
                pid=pid,
                failure_reason=f"Failed to stop runtime: {exc}",
                log_path=log_path,
            )
            self._observe_result("stop_failed", result)
            return result

        if outcome == "not_running":
            result = DeploymentResult(
                status="not_running",
                pid=pid,
                failure_reason="No managed inference process was running",
                log_path=log_path,
            )
            self._observe_result("stop_not_running", result)
            return result

        result = DeploymentResult(status="stopped", pid=pid, log_path=log_path)
        self._observe_result("stop_succeeded", result)
        return result

    def _runtime_version(self) -> str | None:
        probe = getattr(self.adapter, "installed_runtime_version", None)
        if callable(probe):
            try:
                value = probe()
            except Exception:  # noqa: BLE001 - metadata must not fail deploy
                return None
            return value if isinstance(value, str) and value.strip() else None
        return None

    def _observe_result(self, event: str, result: DeploymentResult) -> None:
        if self.observer is None:
            return
        details = {"log_path": result.log_path}
        if result.runtime_version:
            details["runtime_version"] = result.runtime_version
        try:
            self.observer.record_lifecycle(
                event,
                status=result.status,
                pid=result.pid,
                startup_duration_seconds=result.startup_duration_seconds,
                failure_reason=result.failure_reason,
                details=details,
            )
        except Exception:  # noqa: BLE001 - corrupt/observer failures must not block stop
            pass
