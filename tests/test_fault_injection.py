"""Fault-injection reliability tests for deploy lifecycle and adapters.

Uses stub executables and in-process HTTP only — never a real model or vLLM.
Each case asserts recovery (cleanup / accurate status), not merely that an
exception was raised. Bounds waits with short timeouts.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest

from local_inference_platform.cli import cmd_stop
from local_inference_platform.config import load_config
from local_inference_platform.deployment import DeploymentConfig, DeploymentController
from local_inference_platform.observability.collector import MetricsCollector, ObservabilityConfig
from local_inference_platform.runtime import RuntimeConfig, run_smoke_test
from tests.fakes import FakeRuntimeAdapter
from tests.support.process_helpers import (
    PID_LOCK_SUPPORTED,
    PROCESS_GROUP_SUPPORTED,
    free_port,
    make_adapter,
    process_alive,
    stub_command,
    wait_dead,
    wait_until,
)

# Hard ceiling for any single fault scenario (seconds).
CASE_TIMEOUT = 12.0


def _deadline(seconds: float = CASE_TIMEOUT) -> float:
    return time.monotonic() + seconds


def test_server_crash_during_model_initialization_cleans_up(tmp_path: Path):
    """Fault 1: process exits while 'loading' — deploy fails, no orphan, PID cleared."""
    adapter, _log, pid_path = make_adapter(
        tmp_path,
        mode="init-crash",
        exit_code=42,
        init_delay_seconds=0.05,
        serve_http=False,
    )
    controller = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=2.0, poll_interval_seconds=0.05),
    )
    started = time.monotonic()
    result = controller.deploy()
    assert time.monotonic() - started < CASE_TIMEOUT

    assert result.status == "failed"
    assert result.failure_reason
    wait_until(
        lambda: not pid_path.exists() or not adapter.is_running(),
        timeout_seconds=3.0,
        message="crashed init left managed running state",
    )
    assert not adapter.is_running()
    # No live process holding the configured port.
    assert not adapter._port_in_use()  # noqa: SLF001 - fault suite inspects cleanup


def test_intermittent_readiness_eventually_succeeds(tmp_path: Path):
    """Fault 2: /health fails a few times then succeeds — deploy recovers to ready."""
    adapter, _log, pid_path = make_adapter(
        tmp_path,
        mode="flaky-health",
        fail_health_times=3,
        model="stub-model",
    )
    controller = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=5.0, poll_interval_seconds=0.05),
    )
    result = controller.deploy()
    assert result.status == "ready"
    assert result.pid is not None
    assert process_alive(result.pid)
    assert pid_path.exists()

    stop = controller.stop()
    assert stop.status == "stopped"
    wait_dead(result.pid)
    assert not pid_path.exists()


def test_inference_http_500_after_readiness_reports_failed_smoke(tmp_path: Path):
    """Fault 3: ready OK, chat completions return 500 — smoke fails; process still owned."""
    adapter, _log, pid_path = make_adapter(
        tmp_path,
        mode="ready-then-500",
        model="stub-model",
    )
    controller = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=3.0, poll_interval_seconds=0.05),
    )
    result = controller.deploy()
    assert result.status == "ready"
    pid = result.pid
    assert pid is not None

    smoke = run_smoke_test(
        RuntimeConfig(
            base_url=adapter.config.base_url,
            expected_model="stub-model",
            timeout_seconds=1.0,
        )
    )
    assert smoke.status == "failed"
    assert "500" in smoke.message or "HTTP" in smoke.message
    # Runtime remains managed; operator can stop cleanly.
    assert adapter.is_running()
    assert controller.stop().status == "stopped"
    wait_dead(pid)
    assert not pid_path.exists()


def test_runtime_killed_after_deploy_stop_recovers_metadata(tmp_path: Path):
    """Fault 4: external SIGKILL after ready — stop clears identity; no false ownership."""
    adapter, _log, pid_path = make_adapter(
        tmp_path,
        mode="hold",
        serve_http=True,
        model="stub-model",
    )
    controller = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=3.0, poll_interval_seconds=0.05),
    )
    result = controller.deploy()
    assert result.status == "ready"
    pid = result.pid
    assert pid is not None

    os.kill(pid, signal.SIGKILL)
    wait_dead(pid, timeout_seconds=3.0)

    # Fresh controller path (CLI-like): stop must not claim a live owned process.
    recovered = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=1.0, poll_interval_seconds=0.05),
    ).stop()
    assert recovered.status == "not_running"
    assert not adapter.is_running()
    assert not pid_path.exists()


def test_log_directory_permission_failure_leaves_no_orphan(tmp_path: Path):
    """Fault 5: unwritable log dir — start fails before Popen; nothing to reap."""
    log_dir = tmp_path / "locked-logs"
    log_dir.mkdir()
    log_dir.chmod(0o555)
    try:
        adapter, _, pid_path = make_adapter(tmp_path / "ok", mode="hold")
        # Point logs into the locked directory.
        adapter.config.log_path = log_dir / "server.log"
        adapter.config.pid_path = log_dir / "server.pid"
        with pytest.raises(OSError):
            adapter.start()
        assert adapter.process is None
        assert not adapter.is_running()
        assert not pid_path.exists()
    finally:
        log_dir.chmod(0o755)


def test_corrupted_observability_history_allows_stop_and_redeploy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fault 6: corrupt history.jsonl — collector soft-fails; stop/deploy still work."""
    obs = tmp_path / "obs"
    obs.mkdir()
    (obs / "history.jsonl").write_bytes(b"\x00\xff{{{not-json\n")

    collector = MetricsCollector(ObservabilityConfig(log_dir=obs, history_limit=5))
    adapter = FakeRuntimeAdapter(log_path=tmp_path / "fake.log")
    controller = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=1.0, poll_interval_seconds=0.01),
        observer=collector,
    )
    ready = controller.deploy()
    assert ready.status == "ready"
    stopped = controller.stop()
    assert stopped.status == "stopped"
    assert not adapter.is_running()

    platform = load_config(
        profile="test",
        env={
            "LOCAL_INFERENCE_OBSERVABILITY_DIR": str(obs),
            "LOCAL_INFERENCE_PID_PATH": str(tmp_path / "missing.pid"),
            "LOCAL_INFERENCE_LOG_PATH": str(tmp_path / "missing.log"),
        },
    )

    def _boom(_platform):
        raise OSError("history unreadable")

    monkey_adapter = FakeRuntimeAdapter(log_path=tmp_path / "cli.log")
    monkeypatch.setattr("local_inference_platform.cli._create_observer", _boom)
    monkeypatch.setattr(
        "local_inference_platform.cli._create_adapter",
        lambda _p: monkey_adapter,
    )
    monkeypatch.setattr(
        "local_inference_platform.cli._load_platform_config",
        lambda: platform,
    )
    monkeypatch.setattr("local_inference_platform.cli._emit", lambda *a, **k: None)
    assert cmd_stop(as_json=True) == 0


@pytest.mark.skipif(not PID_LOCK_SUPPORTED, reason="fcntl lock unsupported")
def test_concurrent_deploy_and_shutdown_leave_no_orphan(tmp_path: Path):
    """Fault 7: deploy and stop race — at most one live process; lock released."""
    port = free_port()
    shared_log = tmp_path / "shared.log"
    shared_pid = tmp_path / "shared.pid"
    command = stub_command(
        port=port,
        mode="hold",
        serve_http=True,
        model="stub-model",
        ready_file=tmp_path / "ready.marker",
    )

    def build() -> object:
        from local_inference_platform.adapters.vllm_metal import (
            VllmMetalAdapter,
            VllmMetalConfig,
        )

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

    outcomes: list[str] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(2, timeout=5)

    def deployer() -> None:
        adapter = build()  # type: ignore[assignment]
        ctl = DeploymentController(
            adapter,
            DeploymentConfig(readiness_timeout_seconds=4.0, poll_interval_seconds=0.05),
        )
        try:
            barrier.wait()
            result = ctl.deploy()
            outcomes.append(f"deploy:{result.status}")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def stopper() -> None:
        adapter = build()  # type: ignore[assignment]
        ctl = DeploymentController(
            adapter,
            DeploymentConfig(readiness_timeout_seconds=1.0, poll_interval_seconds=0.05),
        )
        try:
            barrier.wait()
            time.sleep(0.05)
            result = ctl.stop()
            outcomes.append(f"stop:{result.status}")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=deployer),
        threading.Thread(target=stopper),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=CASE_TIMEOUT)
        assert not thread.is_alive()
    assert not errors, errors

    # Whatever raced, a final stop must leave no managed process / clear PID.
    final = build()
    DeploymentController(
        final,  # type: ignore[arg-type]
        DeploymentConfig(readiness_timeout_seconds=1.0, poll_interval_seconds=0.05),
    ).stop()
    assert not final.is_running()  # type: ignore[attr-defined]
    # Lock must be acquirable again (no leaked exclusive flock).
    lock = final._acquire_start_lock()  # type: ignore[attr-defined]
    final._release_start_lock(lock)  # type: ignore[attr-defined]


@pytest.mark.skipif(not PROCESS_GROUP_SUPPORTED, reason="killpg unsupported")
def test_child_survives_parent_kill_then_stop_reaps_session(tmp_path: Path):
    """Fault 8: SIGKILL parent leaves child; stop/reap clears the former session."""
    child_file = tmp_path / "child.pid"
    adapter, _log, pid_path = make_adapter(
        tmp_path,
        mode="spawn-child",
        child_pid_file=child_file,
    )
    pid = adapter.start()
    wait_until(lambda: process_alive(pid), message="parent missing")
    wait_until(child_file.exists, message="child pid missing")
    child_pid = int(child_file.read_text(encoding="utf-8").strip())
    wait_until(lambda: process_alive(child_pid), message="child missing")

    # Unexpected parent death (not via adapter.stop / killpg).
    os.kill(pid, signal.SIGKILL)
    wait_dead(pid, timeout_seconds=3.0)
    assert process_alive(child_pid), "fault injection requires child orphan briefly"

    # Recovery: stop with stale PID identity should reap former session.
    outcome = adapter.stop()
    assert outcome in {"stopped", "not_running"}
    wait_dead(child_pid, timeout_seconds=3.0)
    assert not pid_path.exists()


def test_stale_metadata_after_unexpected_exit_allows_redeploy(tmp_path: Path):
    """Fault 9: process dies leaving PID file — next deploy clears stale state and starts."""
    first, _log, pid_path = make_adapter(
        tmp_path,
        mode="hold",
        serve_http=True,
        model="stub-model",
    )
    pid = first.start()
    wait_until(lambda: process_alive(pid), message="first stub missing")
    record = json.loads(pid_path.read_text(encoding="utf-8"))
    assert record["pid"] == pid

    os.kill(pid, signal.SIGKILL)
    wait_dead(pid, timeout_seconds=3.0)
    wait_until(
        lambda: first._owned_process() is None,  # noqa: SLF001
        timeout_seconds=3.0,
        message="zombie/stale ownership still visible",
    )
    assert pid_path.exists(), "PID file must remain to simulate stale metadata"

    # New adapter object, same paths — deploy must succeed (stale identity cleared).
    second, _, _ = make_adapter(
        tmp_path / "unused",
        mode="hold",
        serve_http=True,
        model="stub-model",
        port=first.config.port,
    )
    second.config.log_path = first.config.log_path
    second.config.pid_path = first.config.pid_path
    second.config.host = first.config.host
    second.config.port = first.config.port
    second.config.command = stub_command(
        model="stub-model",
        host=first.config.host,
        port=first.config.port,
        mode="hold",
        serve_http=True,
        ready_file=tmp_path / "ready2.marker",
    )

    controller = DeploymentController(
        second,
        DeploymentConfig(readiness_timeout_seconds=4.0, poll_interval_seconds=0.05),
    )
    result = controller.deploy()
    assert result.status == "ready"
    assert result.pid is not None
    assert result.pid != pid
    assert process_alive(result.pid)
    fresh = json.loads(first.config.pid_path.read_text(encoding="utf-8"))
    assert fresh["pid"] == result.pid
    assert fresh["create_time"] != record.get("create_time")

    assert controller.stop().status == "stopped"
    wait_dead(result.pid)
