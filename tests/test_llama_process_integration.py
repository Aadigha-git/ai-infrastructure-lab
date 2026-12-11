"""Stub-executable integration tests for LlamaCppAdapter process lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_inference_platform.adapters.llama_cpp import LlamaCppAdapter, LlamaCppConfig
from tests.support.process_helpers import (
    PID_LOCK_SUPPORTED,
    PROCESS_GROUP_SUPPORTED,
    child_pids,
    free_port,
    llama_stub_command,
    make_llama_adapter,
    process_alive,
    wait_dead,
    wait_until,
)


def test_llama_startup_shutdown_clears_pid(tmp_path: Path):
    adapter, _log, pid_path = make_llama_adapter(tmp_path, mode="hold")
    pid = adapter.start()
    wait_until(lambda: process_alive(pid), message="llama stub did not start")
    record = json.loads(pid_path.read_text(encoding="utf-8"))
    assert record["pid"] == pid
    assert "create_time" in record

    assert adapter.stop() == "stopped"
    wait_dead(pid)
    assert not pid_path.exists()


def test_llama_pid_reuse_does_not_signal_unrelated(tmp_path: Path):
    victim, _, _ = make_llama_adapter(tmp_path / "victim", mode="hold")
    victim_pid = victim.start()
    wait_until(lambda: process_alive(victim_pid), message="victim missing")

    stale = tmp_path / "stale.pid"
    stale.write_text(
        json.dumps({"pid": victim_pid, "create_time": 1.0}) + "\n",
        encoding="utf-8",
    )
    adapter = LlamaCppAdapter(
        LlamaCppConfig(
            model="models/x.gguf",
            log_path=tmp_path / "stale.log",
            pid_path=stale,
            command=llama_stub_command(port=free_port(), mode="hold"),
            shutdown_timeout_seconds=1.0,
            force_kill_timeout_seconds=0.5,
        )
    )
    assert adapter.stop() == "not_running"
    assert process_alive(victim_pid)
    assert victim.stop() == "stopped"
    wait_dead(victim_pid)


@pytest.mark.skipif(not PROCESS_GROUP_SUPPORTED, reason="killpg unsupported")
def test_llama_process_group_reaps_children(tmp_path: Path):
    child_file = tmp_path / "child.pid"
    adapter, _, _ = make_llama_adapter(
        tmp_path,
        mode="spawn-child",
        child_pid_file=child_file,
    )
    pid = adapter.start()
    wait_until(lambda: process_alive(pid), message="parent missing")
    wait_until(child_file.exists, message="child pid missing")
    child_pid = int(child_file.read_text(encoding="utf-8").strip())
    wait_until(lambda: process_alive(child_pid), message="child missing")
    discovered = child_pids(pid)
    if discovered:
        assert child_pid in discovered

    assert adapter.stop() == "stopped"
    wait_dead(pid)
    wait_dead(child_pid, timeout_seconds=3.0)


@pytest.mark.skipif(not PID_LOCK_SUPPORTED, reason="fcntl lock unsupported")
def test_llama_concurrent_start_serialized(tmp_path: Path):
    import threading

    port = free_port()
    shared_log = tmp_path / "shared.log"
    shared_pid = tmp_path / "shared.pid"
    command = llama_stub_command(port=port, mode="hold", serve_http=True)

    def build() -> LlamaCppAdapter:
        return LlamaCppAdapter(
            LlamaCppConfig(
                model="models/stub-model.gguf",
                model_alias="stub-model.gguf",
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
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    started = [pid for pid in results if isinstance(pid, int)]
    assert len(started) == 1
    assert len(errors) == 1
    winner = started[0]
    assert process_alive(winner)
    assert build().stop() == "stopped"
    wait_dead(winner)
