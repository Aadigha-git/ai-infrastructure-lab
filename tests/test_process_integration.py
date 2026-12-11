"""Real-subprocess integration tests for PID identity and process-group safety.

These tests launch only temporary stub processes under ``tmp_path``. They never
signal arbitrary system PIDs.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from local_inference_platform.adapters.vllm_metal import VllmMetalAdapter, VllmMetalConfig
from local_inference_platform.deployment import DeploymentConfig, DeploymentController
from local_inference_platform.runtime import HealthReport
from tests.support.process_helpers import (
    PID_LOCK_SUPPORTED,
    PROCESS_GROUP_SUPPORTED,
    child_pids,
    free_port,
    make_adapter,
    process_alive,
    stub_command,
    wait_dead,
    wait_until,
)


def test_successful_startup_and_shutdown(tmp_path: Path):
    adapter, _log_path, pid_path = make_adapter(tmp_path, mode="hold")
    pid = adapter.start()

    wait_until(lambda: process_alive(pid), message="stub did not start")
    assert adapter.is_running()
    record = json.loads(pid_path.read_text(encoding="utf-8"))
    assert record["pid"] == pid
    assert "create_time" in record

    outcome = adapter.stop()
    assert outcome == "stopped"
    wait_dead(pid)
    assert not adapter.is_running()
    assert not pid_path.exists()


def test_deploy_detects_already_running_owned_process(tmp_path: Path):
    first, _, pid_path = make_adapter(tmp_path, mode="hold", serve_http=True)
    pid = first.start()
    wait_until(lambda: process_alive(pid), message="first stub did not start")

    # Fresh adapter object (simulates a new CLI process) sharing the PID path.
    second = VllmMetalAdapter(
        VllmMetalConfig(
            model=first.config.model,
            host=first.config.host,
            port=first.config.port,
            log_path=first.config.log_path,
            pid_path=pid_path,
            command=list(first.config.command),
            shutdown_timeout_seconds=2.0,
            force_kill_timeout_seconds=1.0,
        )
    )
    controller = DeploymentController(
        second,
        DeploymentConfig(readiness_timeout_seconds=1.0, poll_interval_seconds=0.05),
    )
    result = controller.deploy()

    assert result.status == "already_running"
    assert result.pid == pid
    assert process_alive(pid)

    assert first.stop() == "stopped"
    wait_dead(pid)


def test_pid_reuse_does_not_terminate_unrelated_process(tmp_path: Path):
    victim, _, _ = make_adapter(tmp_path / "victim", mode="hold")
    victim_pid = victim.start()
    wait_until(lambda: process_alive(victim_pid), message="victim did not start")
    victim_ctime = psutil.Process(victim_pid).create_time()

    # Stale record: same PID number as the live victim, but wrong create_time.
    stale_pid_path = tmp_path / "stale.pid"
    stale_pid_path.write_text(
        json.dumps({"pid": victim_pid, "create_time": victim_ctime - 100.0}) + "\n",
        encoding="utf-8",
    )
    adapter = VllmMetalAdapter(
        VllmMetalConfig(
            log_path=tmp_path / "stale.log",
            pid_path=stale_pid_path,
            command=stub_command(port=free_port(), mode="hold"),
            shutdown_timeout_seconds=1.0,
            force_kill_timeout_seconds=0.5,
        )
    )

    outcome = adapter.stop()
    assert outcome == "not_running"
    assert process_alive(victim_pid)
    assert not stale_pid_path.exists()

    assert victim.stop() == "stopped"
    wait_dead(victim_pid)


@pytest.mark.skipif(not PROCESS_GROUP_SUPPORTED, reason="killpg/process groups unsupported")
def test_process_group_termination_cleans_up_children(tmp_path: Path):
    child_pid_file = tmp_path / "child.pid"
    adapter, _, _ = make_adapter(tmp_path, mode="spawn-child", child_pid_file=child_pid_file)
    pid = adapter.start()
    wait_until(lambda: process_alive(pid), message="parent stub did not start")
    wait_until(child_pid_file.exists, message="child pid file not written")
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    wait_until(lambda: process_alive(child_pid), message="child stub did not start")
    # Prefer file-reported child; psutil.children may be restricted on some hosts.
    discovered = child_pids(pid)
    if discovered:
        assert child_pid in discovered

    assert adapter.stop() == "stopped"
    wait_dead(pid)
    wait_dead(child_pid, timeout_seconds=3.0)


def test_process_exits_during_startup_is_reported(tmp_path: Path):
    adapter, _, pid_path = make_adapter(tmp_path, mode="exit-early", exit_code=7, serve_http=True)

    def _health() -> HealthReport:
        return HealthReport("unreachable", "still starting")

    adapter.health_check = _health  # type: ignore[method-assign]
    controller = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=0.8, poll_interval_seconds=0.05),
    )
    result = controller.deploy()

    assert result.status == "failed"
    assert result.failure_reason is not None
    assert "exited" in result.failure_reason.lower() or "exit" in result.failure_reason.lower()
    wait_until(lambda: not adapter.is_running(), message="exited stub still marked running")
    # PID file should not keep pointing at a live managed process.
    if pid_path.exists():
        record = json.loads(pid_path.read_text(encoding="utf-8"))
        assert not process_alive(int(record["pid"]))


def test_stale_and_corrupt_pid_files_do_not_signal_unrelated_processes(tmp_path: Path):
    victim, _, _ = make_adapter(tmp_path / "victim", mode="hold")
    victim_pid = victim.start()
    wait_until(lambda: process_alive(victim_pid), message="victim did not start")

    cases = [
        "not-json-and-not-int",
        "{bad json",
        json.dumps({"pid": "nope", "create_time": 1.0}),
        json.dumps({"create_time": 1.0}),  # missing pid
        json.dumps({"pid": victim_pid, "create_time": 1.0}),  # wrong create_time
    ]

    for index, payload in enumerate(cases):
        pid_path = tmp_path / f"corrupt-{index}.pid"
        pid_path.write_text(payload + "\n", encoding="utf-8")
        adapter = VllmMetalAdapter(
            VllmMetalConfig(
                log_path=tmp_path / f"corrupt-{index}.log",
                pid_path=pid_path,
                command=stub_command(port=free_port(), mode="hold"),
                shutdown_timeout_seconds=1.0,
                force_kill_timeout_seconds=0.5,
            )
        )
        outcome = adapter.stop()
        assert outcome == "not_running"
        assert process_alive(victim_pid)

    # Legacy bare PID only signals when cmdline contains "vllm".
    plain = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        bare = tmp_path / "bare.pid"
        bare.write_text(f"{plain.pid}\n", encoding="utf-8")
        adapter = VllmMetalAdapter(
            VllmMetalConfig(
                log_path=tmp_path / "bare.log",
                pid_path=bare,
                command=stub_command(port=free_port(), mode="hold"),
                shutdown_timeout_seconds=1.0,
                force_kill_timeout_seconds=0.5,
            )
        )
        assert adapter.stop() == "not_running"
        assert process_alive(plain.pid)
    finally:
        plain.terminate()
        plain.wait(timeout=3)

    assert victim.stop() == "stopped"
    wait_dead(victim_pid)


@pytest.mark.skipif(not PID_LOCK_SUPPORTED, reason="fcntl PID start lock unsupported")
def test_concurrent_deploy_attempts_do_not_orphan_processes(tmp_path: Path):
    port = free_port()
    shared_log = tmp_path / "shared.log"
    shared_pid = tmp_path / "shared.pid"
    ready = tmp_path / "ready.marker"
    command = stub_command(
        port=port,
        mode="hold",
        serve_http=True,
        ready_file=ready,
        model="stub-model",
    )

    def build() -> VllmMetalAdapter:
        return VllmMetalAdapter(
            VllmMetalConfig(
                model="stub-model",
                host="127.0.0.1",
                port=port,
                log_path=shared_log,
                pid_path=shared_pid,
                command=command,
                shutdown_timeout_seconds=2.0,
                force_kill_timeout_seconds=1.0,
            )
        )

    results: list[object] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(2, timeout=5)

    def worker() -> None:
        adapter = build()
        try:
            barrier.wait()
            results.append(adapter.start())
        except BaseException as exc:  # noqa: BLE001 - collect for assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    started = [pid for pid in results if isinstance(pid, int)]
    assert len(started) == 1, f"expected one successful start, got {results!r} errors={errors!r}"
    assert len(errors) == 1
    assert any("already running" in str(exc).lower() for exc in errors)

    winner_pid = started[0]
    assert process_alive(winner_pid)

    # Only one managed process should own the port/PID file.
    record = json.loads(shared_pid.read_text(encoding="utf-8"))
    assert record["pid"] == winner_pid

    cleaner = build()
    assert cleaner.is_running()
    assert cleaner.stop() == "stopped"
    wait_dead(winner_pid)

    # No orphan left listening on the shared port.
    time.sleep(0.1)
    assert not any(process_alive(pid) and pid != winner_pid for pid in started)
