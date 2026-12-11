import json
import signal
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from local_inference_platform.adapters.vllm_metal import VllmMetalAdapter, VllmMetalConfig
from local_inference_platform.runtime import RuntimeConfig


def _running_process(pid: int = 12345) -> MagicMock:
    process = MagicMock()
    process.pid = pid
    process.poll.return_value = None
    process.returncode = None
    return process


def _pid_record(pid: int = 12345, create_time: float = 100.0) -> str:
    return json.dumps({"pid": pid, "create_time": create_time}) + "\n"


def test_vllm_config_builds_command_and_base_url():
    config = VllmMetalConfig(model="demo-model", host="127.0.0.1", port=9000, max_num_seqs=2)

    assert config.base_url == "http://127.0.0.1:9000"
    assert config.command == [
        "vllm",
        "serve",
        "demo-model",
        "--host",
        "127.0.0.1",
        "--port",
        "9000",
        "--max-num-seqs",
        "2",
    ]
    assert config.to_runtime_config() == RuntimeConfig(
        base_url="http://127.0.0.1:9000",
        expected_model="demo-model",
        timeout_seconds=2.0,
    )


def test_vllm_config_validate_rejects_bad_port():
    with pytest.raises(ValueError, match="port must be between"):
        VllmMetalConfig(port=0).validate()


def test_vllm_config_validate_rejects_empty_model():
    with pytest.raises(ValueError, match="model must be a non-empty string"):
        VllmMetalConfig(model=" ").validate()


def test_vllm_config_from_env(monkeypatch, tmp_path: Path):
    log_path = tmp_path / "custom.log"
    pid_path = tmp_path / "custom.pid"
    monkeypatch.setenv("LOCAL_INFERENCE_HOST", "0.0.0.0")
    monkeypatch.setenv("LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND", "1")
    monkeypatch.setenv("LOCAL_INFERENCE_PORT", "9001")
    monkeypatch.setenv("LOCAL_INFERENCE_MODEL", "test-model")
    monkeypatch.setenv("LOCAL_INFERENCE_MAX_NUM_SEQS", "8")
    monkeypatch.setenv("LOCAL_INFERENCE_TIMEOUT_SECONDS", "3.5")
    monkeypatch.setenv("LOCAL_INFERENCE_SHUTDOWN_TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("LOCAL_INFERENCE_FORCE_KILL_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("LOCAL_INFERENCE_LOG_PATH", str(log_path))
    monkeypatch.setenv("LOCAL_INFERENCE_PID_PATH", str(pid_path))

    config = VllmMetalConfig.from_env()

    assert config.host == "0.0.0.0"
    assert config.port == 9001
    assert config.model == "test-model"
    assert config.max_num_seqs == 8
    assert config.timeout_seconds == 3.5
    assert config.log_path == log_path
    assert config.pid_path == pid_path
    assert config.command[-1] == "8"


@patch("local_inference_platform.adapters.managed_process.psutil.Process")
@patch.object(VllmMetalAdapter, "_port_in_use", return_value=False)
@patch("local_inference_platform.adapters.managed_process.subprocess.Popen")
def test_start_launches_process_and_logs(mock_popen, _mock_port, mock_process_cls, tmp_path: Path):
    process = _running_process()
    mock_popen.return_value = process
    mock_process_cls.return_value.create_time.return_value = 100.0
    log_path = tmp_path / "logs" / "server.log"
    pid_path = tmp_path / "server.pid"
    adapter = VllmMetalAdapter(VllmMetalConfig(log_path=log_path, pid_path=pid_path))

    pid = adapter.start()

    assert pid == 12345
    assert adapter.is_running()
    assert log_path.exists()
    assert json.loads(pid_path.read_text(encoding="utf-8")) == {
        "pid": 12345,
        "create_time": 100.0,
    }
    kwargs = mock_popen.call_args.kwargs
    assert kwargs["stderr"] is subprocess.STDOUT
    assert kwargs["start_new_session"] is True
    assert Path(kwargs["stdout"].name) == log_path


@patch("local_inference_platform.adapters.managed_process.psutil.Process")
@patch.object(VllmMetalAdapter, "_port_in_use", return_value=False)
@patch("local_inference_platform.adapters.managed_process.subprocess.Popen")
def test_start_rotates_oversized_log(mock_popen, _mock_port, mock_process_cls, tmp_path: Path):
    process = _running_process()
    mock_popen.return_value = process
    mock_process_cls.return_value.create_time.return_value = 50.0
    log_path = tmp_path / "server.log"
    log_path.write_bytes(b"old-log" * 100)
    adapter = VllmMetalAdapter(
        VllmMetalConfig(
            log_path=log_path,
            pid_path=tmp_path / "server.pid",
            log_max_bytes=32,
            log_backup_count=1,
        )
    )

    adapter.start()

    assert (tmp_path / "server.log.1").exists()
    assert log_path.exists()
    assert log_path.stat().st_size == 0  # fresh append target for the new process


@patch("local_inference_platform.adapters.managed_process.psutil.Process")
@patch.object(VllmMetalAdapter, "_port_in_use", return_value=False)
@patch("local_inference_platform.adapters.managed_process.subprocess.Popen")
def test_start_rejects_duplicate(mock_popen, _mock_port, mock_process_cls, tmp_path: Path):
    mock_popen.return_value = _running_process()
    mock_process_cls.return_value.create_time.return_value = 100.0
    adapter = VllmMetalAdapter(
        VllmMetalConfig(log_path=tmp_path / "a.log", pid_path=tmp_path / "a.pid")
    )
    adapter.start()

    with pytest.raises(RuntimeError, match="already running"):
        adapter.start()


@patch.object(VllmMetalAdapter, "_port_in_use", return_value=True)
@patch("local_inference_platform.adapters.managed_process.subprocess.Popen")
def test_start_rejects_port_conflict(mock_popen, _mock_port, tmp_path: Path):
    adapter = VllmMetalAdapter(
        VllmMetalConfig(
            host="127.0.0.1",
            port=8000,
            log_path=tmp_path / "a.log",
            pid_path=tmp_path / "a.pid",
        )
    )

    with pytest.raises(RuntimeError, match="Port 8000 on 127.0.0.1 is already in use"):
        adapter.start()

    mock_popen.assert_not_called()


@patch("local_inference_platform.adapters.managed_process.psutil.Process")
@patch.object(VllmMetalAdapter, "_port_in_use", return_value=False)
@patch("local_inference_platform.adapters.managed_process.subprocess.Popen")
@patch("local_inference_platform.adapters.managed_process.os.killpg")
def test_stop_signals_process_group(
    mock_killpg, mock_popen, _mock_port, mock_process_cls, tmp_path: Path
):
    process = _running_process()
    mock_popen.return_value = process
    mock_process_cls.return_value.create_time.return_value = 100.0
    mock_process_cls.return_value.is_running.return_value = False
    pid_path = tmp_path / "a.pid"
    adapter = VllmMetalAdapter(VllmMetalConfig(log_path=tmp_path / "a.log", pid_path=pid_path))
    adapter.start()
    outcome = adapter.stop()

    assert outcome == "stopped"
    mock_killpg.assert_any_call(12345, signal.SIGTERM)
    assert adapter._log_file is None
    assert not pid_path.exists()


@patch("local_inference_platform.adapters.managed_process.os.killpg")
@patch("local_inference_platform.adapters.managed_process.psutil.Process")
def test_stop_uses_pid_file_when_identity_matches(mock_process_cls, mock_killpg, tmp_path: Path):
    import psutil

    pid_path = tmp_path / "server.pid"
    pid_path.write_text(_pid_record(555, 100.0), encoding="utf-8")

    owned = MagicMock()
    owned.pid = 555
    owned.create_time.return_value = 100.0
    owned.is_running.return_value = True
    owned.cmdline.return_value = ["vllm", "serve", "model"]

    def process_factory(pid):
        if process_factory.calls == 0:
            process_factory.calls += 1
            return owned
        raise psutil.NoSuchProcess(pid)

    process_factory.calls = 0
    mock_process_cls.side_effect = process_factory

    adapter = VllmMetalAdapter(VllmMetalConfig(log_path=tmp_path / "server.log", pid_path=pid_path))
    outcome = adapter.stop()

    assert outcome == "stopped"
    mock_killpg.assert_any_call(555, signal.SIGTERM)
    assert not pid_path.exists()


@patch("local_inference_platform.adapters.managed_process.os.killpg")
@patch("local_inference_platform.adapters.managed_process.psutil.Process")
def test_stop_refuses_reused_pid(mock_process_cls, mock_killpg, tmp_path: Path):
    pid_path = tmp_path / "server.pid"
    pid_path.write_text(_pid_record(555, 100.0), encoding="utf-8")
    mock_proc = MagicMock()
    mock_proc.create_time.return_value = 999.0  # different process reused the PID
    mock_proc.is_running.return_value = True
    mock_proc.cmdline.return_value = ["sleep", "100"]
    mock_process_cls.return_value = mock_proc
    adapter = VllmMetalAdapter(VllmMetalConfig(log_path=tmp_path / "server.log", pid_path=pid_path))

    outcome = adapter.stop()

    assert outcome == "not_running"
    mock_killpg.assert_not_called()
    assert not pid_path.exists()


@patch("local_inference_platform.adapters.managed_process.psutil.Process")
@patch.object(VllmMetalAdapter, "_port_in_use", return_value=False)
@patch("local_inference_platform.adapters.managed_process.subprocess.Popen")
def test_start_rejects_existing_owned_pid_file(
    mock_popen, _mock_port, mock_process_cls, tmp_path: Path
):
    pid_path = tmp_path / "a.pid"
    pid_path.write_text(_pid_record(777, 50.0), encoding="utf-8")
    mock_proc = MagicMock()
    mock_proc.pid = 777
    mock_proc.create_time.return_value = 50.0
    mock_proc.is_running.return_value = True
    mock_process_cls.return_value = mock_proc
    adapter = VllmMetalAdapter(VllmMetalConfig(log_path=tmp_path / "a.log", pid_path=pid_path))

    with pytest.raises(RuntimeError, match="already running"):
        adapter.start()
    mock_popen.assert_not_called()


@patch("local_inference_platform.adapters.managed_process.psutil.Process")
@patch.object(VllmMetalAdapter, "_port_in_use", return_value=False)
@patch("local_inference_platform.adapters.managed_process.subprocess.Popen")
def test_assert_running_detects_crash(mock_popen, _mock_port, mock_process_cls, tmp_path: Path):
    process = _running_process()
    process.poll.return_value = 1
    process.returncode = 1
    mock_popen.return_value = process
    mock_process_cls.return_value.create_time.return_value = 100.0
    adapter = VllmMetalAdapter(
        VllmMetalConfig(log_path=tmp_path / "a.log", pid_path=tmp_path / "a.pid")
    )
    adapter.start()

    with pytest.raises(RuntimeError, match="exited with code 1"):
        adapter.assert_running()


@patch("local_inference_platform.runtime.requests.get")
def test_health_check_and_list_models(mock_get, tmp_path: Path):
    health = MagicMock(status_code=200)
    models = MagicMock(status_code=200)
    models.json.return_value = {"data": [{"id": "test-model"}]}
    mock_get.side_effect = [health, models]

    adapter = VllmMetalAdapter(
        VllmMetalConfig(
            model="test-model",
            log_path=tmp_path / "a.log",
            pid_path=tmp_path / "a.pid",
        )
    )

    report = adapter.health_check()
    assert report.status == "healthy"
    assert report.model_id == "test-model"

    mock_get.side_effect = [models]
    assert adapter.list_models() == ["test-model"]


@patch("local_inference_platform.runtime.requests.post")
def test_smoke_test_passed(mock_post, tmp_path: Path):
    response = MagicMock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": "inference-ok"}}]}
    mock_post.return_value = response

    adapter = VllmMetalAdapter(
        VllmMetalConfig(
            model="test-model",
            log_path=tmp_path / "a.log",
            pid_path=tmp_path / "a.pid",
        )
    )
    report = adapter.smoke_test()

    assert report.status == "passed"


@patch("local_inference_platform.runtime.requests.post")
def test_smoke_test_unreachable(mock_post, tmp_path: Path):
    mock_post.side_effect = requests.ConnectionError("boom")
    adapter = VllmMetalAdapter(
        VllmMetalConfig(log_path=tmp_path / "a.log", pid_path=tmp_path / "a.pid")
    )

    assert adapter.smoke_test().status == "unreachable"
