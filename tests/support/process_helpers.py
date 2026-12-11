"""Helpers for real-subprocess process-lifecycle integration tests."""

from __future__ import annotations

import os
import socket
import sys
import time
from collections.abc import Callable
from pathlib import Path

import psutil

from local_inference_platform.adapters.llama_cpp import LlamaCppAdapter, LlamaCppConfig
from local_inference_platform.adapters.vllm_metal import VllmMetalAdapter, VllmMetalConfig

STUB_PATH = Path(__file__).resolve().parent / "vllm_stub.py"
LLAMA_STUB_PATH = Path(__file__).resolve().parent / "llama_stub.py"
PROCESS_GROUP_SUPPORTED = sys.platform != "win32"
PID_LOCK_SUPPORTED = sys.platform != "win32"


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def stub_command(
    *,
    model: str = "stub-model",
    host: str = "127.0.0.1",
    port: int,
    mode: str = "hold",
    exit_code: int = 1,
    serve_http: bool = False,
    ready_file: Path | None = None,
    child_pid_file: Path | None = None,
    fail_health_times: int = 2,
    init_delay_seconds: float = 0.15,
) -> list[str]:
    cmd = [
        sys.executable,
        str(STUB_PATH),
        "serve",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--max-num-seqs",
        "1",
        "--mode",
        mode,
        "--exit-code",
        str(exit_code),
        "--fail-health-times",
        str(fail_health_times),
        "--init-delay-seconds",
        str(init_delay_seconds),
    ]
    if serve_http:
        cmd.append("--serve-http")
    if ready_file is not None:
        cmd.extend(["--ready-file", str(ready_file)])
    if child_pid_file is not None:
        cmd.extend(["--child-pid-file", str(child_pid_file)])
    return cmd


def make_adapter(
    tmp_path: Path,
    *,
    port: int | None = None,
    mode: str = "hold",
    serve_http: bool = False,
    exit_code: int = 1,
    shutdown_timeout_seconds: float = 2.0,
    force_kill_timeout_seconds: float = 1.0,
    host: str = "127.0.0.1",
    model: str = "stub-model",
    child_pid_file: Path | None = None,
    fail_health_times: int = 2,
    init_delay_seconds: float = 0.15,
    timeout_seconds: float = 1.0,
) -> tuple[VllmMetalAdapter, Path, Path]:
    chosen_port = free_port(host) if port is None else port
    log_path = tmp_path / "inference.log"
    pid_path = tmp_path / "inference.pid"
    ready_file = tmp_path / "ready.marker"
    config = VllmMetalConfig(
        model=model,
        host=host,
        port=chosen_port,
        timeout_seconds=timeout_seconds,
        shutdown_timeout_seconds=shutdown_timeout_seconds,
        force_kill_timeout_seconds=force_kill_timeout_seconds,
        log_path=log_path,
        pid_path=pid_path,
        command=stub_command(
            model=model,
            host=host,
            port=chosen_port,
            mode=mode,
            exit_code=exit_code,
            serve_http=serve_http,
            ready_file=ready_file,
            child_pid_file=child_pid_file,
            fail_health_times=fail_health_times,
            init_delay_seconds=init_delay_seconds,
        ),
    )
    return VllmMetalAdapter(config), log_path, pid_path


def llama_stub_command(
    *,
    model: str = "models/stub-model.gguf",
    alias: str = "stub-model.gguf",
    host: str = "127.0.0.1",
    port: int,
    ctx_size: int = 512,
    parallel: int = 1,
    mode: str = "hold",
    exit_code: int = 1,
    serve_http: bool = False,
    ready_file: Path | None = None,
    child_pid_file: Path | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(LLAMA_STUB_PATH),
        "-m",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-np",
        str(parallel),
        "-a",
        alias,
        "--mode",
        mode,
        "--exit-code",
        str(exit_code),
    ]
    if serve_http:
        cmd.append("--serve-http")
    if ready_file is not None:
        cmd.extend(["--ready-file", str(ready_file)])
    if child_pid_file is not None:
        cmd.extend(["--child-pid-file", str(child_pid_file)])
    return cmd


def make_llama_adapter(
    tmp_path: Path,
    *,
    port: int | None = None,
    mode: str = "hold",
    serve_http: bool = False,
    exit_code: int = 1,
    shutdown_timeout_seconds: float = 2.0,
    force_kill_timeout_seconds: float = 1.0,
    host: str = "127.0.0.1",
    model: str = "models/stub-model.gguf",
    alias: str = "stub-model.gguf",
    ctx_size: int = 512,
    parallel: int = 1,
    child_pid_file: Path | None = None,
) -> tuple[LlamaCppAdapter, Path, Path]:
    chosen_port = free_port(host) if port is None else port
    log_path = tmp_path / "llama.log"
    pid_path = tmp_path / "llama.pid"
    ready_file = tmp_path / "llama-ready.marker"
    config = LlamaCppConfig(
        model=model,
        model_alias=alias,
        host=host,
        port=chosen_port,
        ctx_size=ctx_size,
        parallel_slots=parallel,
        timeout_seconds=1.0,
        shutdown_timeout_seconds=shutdown_timeout_seconds,
        force_kill_timeout_seconds=force_kill_timeout_seconds,
        log_path=log_path,
        pid_path=pid_path,
        command=llama_stub_command(
            model=model,
            alias=alias,
            host=host,
            port=chosen_port,
            ctx_size=ctx_size,
            parallel=parallel,
            mode=mode,
            exit_code=exit_code,
            serve_http=serve_http,
            ready_file=ready_file,
            child_pid_file=child_pid_file,
        ),
    )
    return LlamaCppAdapter(config), log_path, pid_path


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout_seconds: float = 3.0,
    poll_seconds: float = 0.05,
    message: str = "condition not met",
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(poll_seconds)
    raise TimeoutError(message)


def process_alive(pid: int) -> bool:
    if hasattr(os, "waitpid"):
        try:
            reaped_pid, _ = os.waitpid(pid, os.WNOHANG)
            if reaped_pid == pid:
                return False
        except (ChildProcessError, PermissionError, OSError):
            pass
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return False
    try:
        if not proc.is_running():
            return False
        status = proc.status()
        return status != psutil.STATUS_ZOMBIE
    except (psutil.Error, OSError):
        # Fall back to signal 0 when psutil status is restricted.
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def wait_dead(pid: int, *, timeout_seconds: float = 3.0) -> None:
    wait_until(
        lambda: not process_alive(pid),
        timeout_seconds=timeout_seconds,
        message=f"process {pid} did not exit",
    )


def child_pids(pid: int) -> list[int]:
    try:
        parent = psutil.Process(pid)
        return [child.pid for child in parent.children(recursive=True)]
    except (psutil.Error, OSError):
        return []
