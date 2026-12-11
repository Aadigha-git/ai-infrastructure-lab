"""Shared RuntimeAdapter contract tests against both real adapters (stub binaries)."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_inference_platform.adapters.base import RuntimeAdapter
from local_inference_platform.deployment import DeploymentConfig, DeploymentController
from local_inference_platform.runtime import HealthReport
from tests.support.process_helpers import (
    make_adapter,
    make_llama_adapter,
    process_alive,
    wait_dead,
    wait_until,
)


def _builders(tmp_path: Path):
    return {
        "vllm-metal": lambda: make_adapter(
            tmp_path / "vllm",
            mode="hold",
            serve_http=True,
            model="stub-model",
        ),
        "llama.cpp": lambda: make_llama_adapter(
            tmp_path / "llama",
            mode="hold",
            serve_http=True,
            model="models/stub-model.gguf",
            alias="stub-model.gguf",
        ),
    }


@pytest.mark.parametrize("runtime_name", ["vllm-metal", "llama.cpp"])
def test_adapter_protocol_surface(runtime_name: str, tmp_path: Path):
    adapter, _log, _pid = _builders(tmp_path)[runtime_name]()
    assert isinstance(adapter, RuntimeAdapter)
    assert adapter.name == runtime_name
    adapter.validate()
    assert adapter.is_running() is False
    assert adapter.stop() == "not_running"


@pytest.mark.parametrize("runtime_name", ["vllm-metal", "llama.cpp"])
def test_start_stop_and_pid_identity(runtime_name: str, tmp_path: Path):
    adapter, _log, pid_path = _builders(tmp_path)[runtime_name]()
    pid = adapter.start()
    wait_until(lambda: process_alive(pid), message="stub did not start")
    assert adapter.is_running()
    assert adapter.pid == pid
    assert pid_path.exists()

    assert adapter.stop() == "stopped"
    wait_dead(pid)
    assert not adapter.is_running()
    assert not pid_path.exists()


@pytest.mark.parametrize("runtime_name", ["vllm-metal", "llama.cpp"])
def test_health_and_deploy_ready(runtime_name: str, tmp_path: Path):
    adapter, _log, _pid = _builders(tmp_path)[runtime_name]()
    controller = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=3.0, poll_interval_seconds=0.05),
    )
    result = controller.deploy()
    assert result.status == "ready"
    assert result.pid is not None

    health = adapter.health_check()
    assert health.status == "healthy"
    assert isinstance(health, HealthReport)
    assert health.model_id

    smoke = adapter.smoke_test()
    assert smoke.status == "passed"
    assert smoke.model_id

    assert controller.stop().status == "stopped"
