from unittest.mock import patch

import pytest

from local_inference_platform.deployment import (
    DeploymentConfig,
    DeploymentController,
    DeploymentResult,
)
from local_inference_platform.runtime import HealthReport
from tests.fakes import FakeRuntimeAdapter


def test_deploy_success():
    adapter = FakeRuntimeAdapter(
        health_results=[
            HealthReport("unreachable", "starting"),
            HealthReport("healthy", "Ready", "test-model"),
        ]
    )
    controller = DeploymentController(
        adapter,
        DeploymentConfig(poll_interval_seconds=0.01),
    )

    result = controller.deploy()

    assert result.status == "ready"
    assert result.pid == 12345
    assert result.startup_duration_seconds is not None
    assert result.startup_duration_seconds >= 0
    assert adapter.start_calls == 1


def test_deploy_duplicate_returns_already_running():
    adapter = FakeRuntimeAdapter()
    controller = DeploymentController(adapter)
    controller.start()

    result = controller.deploy()

    assert result.status == "already_running"
    assert result.pid == 12345
    assert adapter.start_calls == 1


def test_deploy_rejects_invalid_adapter_config():
    adapter = FakeRuntimeAdapter(validate_error=ValueError("model must be a non-empty string"))
    result = DeploymentController(adapter).deploy()

    assert result.status == "failed"
    assert "model must be a non-empty string" in (result.failure_reason or "")
    assert adapter.start_calls == 0


def test_deploy_rejects_invalid_orchestration_config():
    adapter = FakeRuntimeAdapter()
    result = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=0),
    ).deploy()

    assert result.status == "failed"
    assert "readiness_timeout_seconds" in (result.failure_reason or "")
    assert adapter.start_calls == 0


def test_deploy_timeout_stops_adapter():
    adapter = FakeRuntimeAdapter(
        health_results=[HealthReport("unreachable", "Still starting")],
    )

    # deploy start, wait start, timeout check, deploy failure duration
    with patch(
        "local_inference_platform.deployment.time.monotonic",
        side_effect=[100.0, 0.0, 2.0, 102.0],
    ):
        result = DeploymentController(
            adapter,
            DeploymentConfig(readiness_timeout_seconds=1.0),
        ).deploy()

    assert result.status == "failed"
    assert "did not become ready" in (result.failure_reason or "")
    assert adapter.stop_calls == 1


def test_deploy_process_crash_returns_failed():
    adapter = FakeRuntimeAdapter(
        crash_after_start=True,
        exit_message="Inference server exited with code 1",
    )

    result = DeploymentController(adapter).deploy()

    assert result.status == "failed"
    assert result.failure_reason == "Inference server exited with code 1"


def test_wait_until_ready():
    adapter = FakeRuntimeAdapter(
        health_results=[
            HealthReport("unreachable", "Still starting"),
            HealthReport("healthy", "Ready", "test-model"),
        ]
    )
    controller = DeploymentController(
        adapter,
        DeploymentConfig(poll_interval_seconds=0.01),
    )
    controller.start()

    duration = controller.wait_until_ready()

    assert duration >= 0


def test_wait_until_ready_detects_process_exit():
    adapter = FakeRuntimeAdapter(
        crash_after_start=True,
        exit_message="Inference server exited with code 1",
    )
    controller = DeploymentController(adapter)
    controller.start()

    with pytest.raises(RuntimeError, match="exited with code 1"):
        controller.wait_until_ready()


def test_stop_success():
    adapter = FakeRuntimeAdapter()
    controller = DeploymentController(adapter)
    controller.start()

    result = controller.stop()

    assert result == DeploymentResult(
        status="stopped",
        pid=12345,
        log_path=str(adapter.log_path),
    )
    assert adapter.stop_calls == 1


def test_stop_not_running_is_distinct():
    adapter = FakeRuntimeAdapter()
    controller = DeploymentController(adapter)

    result = controller.stop()

    assert result.status == "not_running"
    assert adapter.stop_calls == 1


def test_stop_failure():
    adapter = FakeRuntimeAdapter(stop_error=RuntimeError("access denied"))
    controller = DeploymentController(adapter)
    controller.start()

    result = controller.stop()

    assert result.status == "failed"
    assert "access denied" in (result.failure_reason or "")


def test_deployment_config_from_env(monkeypatch):
    monkeypatch.setenv("LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("LOCAL_INFERENCE_POLL_INTERVAL_SECONDS", "0.5")

    config = DeploymentConfig.from_env()

    assert config.readiness_timeout_seconds == 30.0
    assert config.poll_interval_seconds == 0.5


def test_deployment_config_validate():
    with pytest.raises(ValueError, match="poll_interval_seconds"):
        DeploymentConfig(poll_interval_seconds=0).validate()
