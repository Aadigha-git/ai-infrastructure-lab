from pathlib import Path

from local_inference_platform.runtime import HealthReport, SmokeTestReport


class FakeRuntimeAdapter:
    """Test double used to exercise deployment orchestration in isolation."""

    name = "fake"

    def __init__(
        self,
        *,
        log_path: Path | None = None,
        pid: int = 12345,
        health_results: list[HealthReport] | None = None,
        smoke_result: SmokeTestReport | None = None,
        validate_error: Exception | None = None,
        start_error: Exception | None = None,
        stop_error: Exception | None = None,
        crash_after_start: bool = False,
        exit_message: str = "Inference server exited during startup",
    ):
        self.log_path = log_path or Path("logs/fake.log")
        self._pid = pid
        self._running = False
        self._health_results = list(
            health_results or [HealthReport("healthy", "Ready", "test-model")]
        )
        self._smoke_result = smoke_result
        self._validate_error = validate_error
        self._start_error = start_error
        self._stop_error = stop_error
        self._crash_after_start = crash_after_start
        self._exit_message = exit_message
        self.start_calls = 0
        self.stop_calls = 0
        self._runtime_version = "fake-runtime-0.0.0"

    @property
    def pid(self) -> int | None:
        return self._pid if self._running or self.start_calls else None

    def installed_runtime_version(self) -> str | None:
        return self._runtime_version

    def validate(self) -> None:
        if self._validate_error is not None:
            raise self._validate_error

    def start(self) -> int:
        self.start_calls += 1
        if self._start_error is not None:
            raise self._start_error
        if self._running:
            raise RuntimeError("Inference server is already running")
        self._running = not self._crash_after_start
        return self._pid

    def stop(self) -> str:
        self.stop_calls += 1
        if self._stop_error is not None:
            raise self._stop_error
        if not self._running:
            return "not_running"
        self._running = False
        return "stopped"

    def is_running(self) -> bool:
        return self._running

    def assert_running(self) -> None:
        if not self._running:
            raise RuntimeError(self._exit_message)

    def health_check(self) -> HealthReport:
        if not self._health_results:
            return HealthReport("unreachable", "No health result configured")
        if len(self._health_results) == 1:
            return self._health_results[0]
        return self._health_results.pop(0)

    def list_models(self) -> list[str]:
        report = self.health_check()
        return [report.model_id] if report.model_id else []

    def smoke_test(self) -> SmokeTestReport:
        if self._smoke_result is not None:
            return self._smoke_result
        return SmokeTestReport(
            status="passed",
            message="ok",
            model_id="test-model",
            latency_seconds=0.01,
        )
