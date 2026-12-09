import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from local_inference_platform.deployment import (
    DeploymentConfig,
    DeploymentController,
    DeploymentResult,
)
from local_inference_platform.runtime import HealthReport, RuntimeConfig


def _running_process(pid: int = 12345) -> MagicMock:
    process = MagicMock()
    process.pid = pid
    process.poll.return_value = None
    process.returncode = None
    return process


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
def test_start_launches_process(mock_popen, _mock_port):
    process = _running_process()
    mock_popen.return_value = process

    controller = DeploymentController(DeploymentConfig())

    pid = controller.start()

    assert pid == 12345
    assert controller.is_running()
    mock_popen.assert_called_once()
    kwargs = mock_popen.call_args.kwargs
    assert kwargs["stderr"] is subprocess.STDOUT
    assert kwargs["stdout"].name.endswith("inference-server.log")


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
def test_start_rejects_duplicate_process(mock_popen, _mock_port):
    process = _running_process()
    mock_popen.return_value = process

    controller = DeploymentController(DeploymentConfig())
    controller.start()

    with pytest.raises(RuntimeError, match="already running"):
        controller.start()

    assert mock_popen.call_count == 1


@patch.object(DeploymentController, "_port_in_use", return_value=True)
@patch("local_inference_platform.deployment.subprocess.Popen")
def test_start_rejects_port_conflict(mock_popen, _mock_port):
    controller = DeploymentController(DeploymentConfig(host="127.0.0.1", port=8000))

    with pytest.raises(RuntimeError, match="Port 8000 on 127.0.0.1 is already in use"):
        controller.start()

    mock_popen.assert_not_called()


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
def test_stop_terminates_process(mock_popen, _mock_port):
    process = _running_process()
    mock_popen.return_value = process

    controller = DeploymentController(DeploymentConfig())
    controller.start()
    result = controller.stop()

    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=10)
    assert result.status == "stopped"
    assert result.pid == 12345
    assert controller._log_file is None


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
def test_stop_force_kills_unresponsive_process(mock_popen, _mock_port):
    process = _running_process()
    process.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="vllm", timeout=10),
        None,
    ]
    mock_popen.return_value = process

    controller = DeploymentController(DeploymentConfig())
    controller.start()
    controller.stop()

    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert process.wait.call_count == 2
    assert controller._log_file is None


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
@patch("local_inference_platform.deployment.check_runtime")
def test_wait_until_ready(mock_check, mock_popen, _mock_port):
    process = _running_process()
    mock_popen.return_value = process

    mock_check.side_effect = [
        HealthReport("unreachable", "Still starting"),
        HealthReport("healthy", "Ready", "test-model"),
    ]

    controller = DeploymentController(DeploymentConfig(poll_interval_seconds=0.01))
    controller.start()

    startup_time = controller.wait_until_ready(RuntimeConfig(expected_model="test-model"))

    assert startup_time >= 0
    assert mock_check.call_count == 2


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
@patch("local_inference_platform.deployment.check_runtime")
def test_wait_until_ready_detects_process_exit(mock_check, mock_popen, _mock_port):
    process = _running_process()
    process.poll.return_value = 1
    process.returncode = 1
    mock_popen.return_value = process

    controller = DeploymentController(DeploymentConfig())
    controller.start()

    with pytest.raises(RuntimeError, match="exited with code 1"):
        controller.wait_until_ready(RuntimeConfig())

    mock_check.assert_not_called()
    assert controller._log_file is None


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
@patch("local_inference_platform.deployment.check_runtime")
@patch("local_inference_platform.deployment.time.monotonic")
def test_wait_until_ready_timeout_cleans_up(mock_clock, mock_check, mock_popen, _mock_port):
    process = _running_process()
    mock_popen.return_value = process

    mock_clock.side_effect = [0.0, 2.0]
    mock_check.return_value = HealthReport("unreachable", "Still starting")

    controller = DeploymentController(DeploymentConfig(readiness_timeout_seconds=1.0))
    controller.start()

    with pytest.raises(TimeoutError, match="did not become ready"):
        controller.wait_until_ready(RuntimeConfig())

    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=10)
    assert controller._log_file is None


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
@patch("local_inference_platform.deployment.check_runtime")
def test_deploy_success(mock_check, mock_popen, _mock_port):
    process = _running_process()
    mock_popen.return_value = process
    mock_check.return_value = HealthReport("healthy", "Ready", "test-model")

    controller = DeploymentController(DeploymentConfig(poll_interval_seconds=0.01))
    result = controller.deploy(RuntimeConfig(expected_model="test-model"))

    assert result == DeploymentResult(
        status="ready",
        pid=12345,
        startup_duration_seconds=result.startup_duration_seconds,
        failure_reason=None,
        log_path=str(controller.config.log_path),
    )
    assert result.startup_duration_seconds is not None
    assert result.startup_duration_seconds >= 0


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
def test_deploy_duplicate_returns_already_running(mock_popen, _mock_port):
    process = _running_process()
    mock_popen.return_value = process

    controller = DeploymentController(DeploymentConfig())
    controller.start()

    result = controller.deploy(RuntimeConfig())

    assert result.status == "already_running"
    assert result.pid == 12345
    assert result.failure_reason == "Inference server is already running"
    assert mock_popen.call_count == 1


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
@patch("local_inference_platform.deployment.check_runtime")
@patch("local_inference_platform.deployment.time.monotonic")
def test_deploy_timeout_returns_failed(mock_clock, mock_check, mock_popen, _mock_port):
    process = _running_process()
    process.terminate.side_effect = lambda: process.poll.configure_mock(return_value=0)
    mock_popen.return_value = process
    mock_clock.side_effect = [100.0, 0.0, 2.0, 102.0]
    mock_check.return_value = HealthReport("unreachable", "Still starting")

    controller = DeploymentController(DeploymentConfig(readiness_timeout_seconds=1.0))
    result = controller.deploy(RuntimeConfig())

    assert result.status == "failed"
    assert result.pid == 12345
    assert "did not become ready" in (result.failure_reason or "")
    process.terminate.assert_called_once()


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
@patch("local_inference_platform.deployment.check_runtime")
def test_deploy_process_crash_returns_failed(mock_check, mock_popen, _mock_port):
    process = _running_process()
    process.poll.return_value = 1
    process.returncode = 1
    mock_popen.return_value = process

    controller = DeploymentController(DeploymentConfig())
    result = controller.deploy(RuntimeConfig())

    assert result.status == "failed"
    assert result.pid == 12345
    assert result.failure_reason == "Inference server exited with code 1"
    mock_check.assert_not_called()


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
def test_start_captures_logs(mock_popen, _mock_port, tmp_path: Path):
    process = _running_process()
    mock_popen.return_value = process
    log_path = tmp_path / "logs" / "server.log"

    controller = DeploymentController(DeploymentConfig(log_path=log_path))
    controller.start()

    assert log_path.exists()
    assert controller._log_file is not None
    assert Path(controller._log_file.name) == log_path

    controller.stop()
    assert controller._log_file is None


def test_deployment_config_from_env(monkeypatch, tmp_path: Path):
    log_path = tmp_path / "custom.log"
    pid_path = tmp_path / "custom.pid"
    monkeypatch.setenv("LOCAL_INFERENCE_HOST", "0.0.0.0")
    monkeypatch.setenv("LOCAL_INFERENCE_PORT", "9001")
    monkeypatch.setenv("LOCAL_INFERENCE_MODEL", "test-model")
    monkeypatch.setenv("LOCAL_INFERENCE_MAX_NUM_SEQS", "8")
    monkeypatch.setenv("LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("LOCAL_INFERENCE_POLL_INTERVAL_SECONDS", "0.5")
    monkeypatch.setenv("LOCAL_INFERENCE_SHUTDOWN_TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("LOCAL_INFERENCE_FORCE_KILL_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("LOCAL_INFERENCE_LOG_PATH", str(log_path))
    monkeypatch.setenv("LOCAL_INFERENCE_PID_PATH", str(pid_path))

    config = DeploymentConfig.from_env()

    assert config.host == "0.0.0.0"
    assert config.port == 9001
    assert config.command == [
        "vllm",
        "serve",
        "test-model",
        "--host",
        "0.0.0.0",
        "--port",
        "9001",
        "--max-num-seqs",
        "8",
    ]
    assert config.readiness_timeout_seconds == 30.0
    assert config.poll_interval_seconds == 0.5
    assert config.shutdown_timeout_seconds == 3.0
    assert config.force_kill_timeout_seconds == 1.0
    assert config.log_path == log_path
    assert config.pid_path == pid_path


@patch.object(DeploymentController, "_port_in_use", return_value=False)
@patch("local_inference_platform.deployment.subprocess.Popen")
def test_start_writes_pid_file(mock_popen, _mock_port, tmp_path: Path):
    process = _running_process(pid=777)
    mock_popen.return_value = process
    pid_path = tmp_path / "server.pid"
    log_path = tmp_path / "server.log"

    controller = DeploymentController(DeploymentConfig(log_path=log_path, pid_path=pid_path))
    controller.start()

    assert pid_path.read_text(encoding="utf-8") == "777"
    controller.stop()
    assert not pid_path.exists()


@patch("local_inference_platform.deployment.psutil.Process")
def test_stop_uses_pid_file_when_no_local_process(mock_process_cls, tmp_path: Path):
    pid_path = tmp_path / "server.pid"
    pid_path.write_text("555", encoding="utf-8")
    mock_proc = MagicMock()
    mock_process_cls.return_value = mock_proc

    controller = DeploymentController(
        DeploymentConfig(log_path=tmp_path / "server.log", pid_path=pid_path)
    )
    result = controller.stop()

    assert result.status == "stopped"
    assert result.pid == 555
    mock_proc.terminate.assert_called_once()
    assert not pid_path.exists()
