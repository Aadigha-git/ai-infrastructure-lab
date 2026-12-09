import os
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal

import psutil

from local_inference_platform.runtime import RuntimeConfig, check_runtime

DEFAULT_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


@dataclass
class DeploymentConfig:
    command: list[str] = field(default_factory=list)
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    readiness_timeout_seconds: float = 120.0
    poll_interval_seconds: float = 2.0
    shutdown_timeout_seconds: float = 10.0
    force_kill_timeout_seconds: float = 5.0
    log_path: Path = field(default_factory=lambda: Path("logs") / "inference-server.log")
    pid_path: Path = field(default_factory=lambda: Path("logs") / "inference-server.pid")

    def __post_init__(self) -> None:
        if isinstance(self.log_path, str):
            self.log_path = Path(self.log_path)
        if isinstance(self.pid_path, str):
            self.pid_path = Path(self.pid_path)
        if not self.command:
            self.command = [
                "vllm",
                "serve",
                DEFAULT_MODEL,
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--max-num-seqs",
                "4",
            ]

    @classmethod
    def from_env(cls) -> "DeploymentConfig":
        host = os.getenv("LOCAL_INFERENCE_HOST", DEFAULT_HOST)
        port = int(os.getenv("LOCAL_INFERENCE_PORT", str(DEFAULT_PORT)))
        model = os.getenv("LOCAL_INFERENCE_MODEL", DEFAULT_MODEL)
        max_num_seqs = os.getenv("LOCAL_INFERENCE_MAX_NUM_SEQS", "4")
        return cls(
            command=[
                "vllm",
                "serve",
                model,
                "--host",
                host,
                "--port",
                str(port),
                "--max-num-seqs",
                max_num_seqs,
            ],
            host=host,
            port=port,
            readiness_timeout_seconds=float(
                os.getenv("LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS", "120.0")
            ),
            poll_interval_seconds=float(os.getenv("LOCAL_INFERENCE_POLL_INTERVAL_SECONDS", "2.0")),
            shutdown_timeout_seconds=float(
                os.getenv("LOCAL_INFERENCE_SHUTDOWN_TIMEOUT_SECONDS", "10.0")
            ),
            force_kill_timeout_seconds=float(
                os.getenv("LOCAL_INFERENCE_FORCE_KILL_TIMEOUT_SECONDS", "5.0")
            ),
            log_path=Path(os.getenv("LOCAL_INFERENCE_LOG_PATH", "logs/inference-server.log")),
            pid_path=Path(os.getenv("LOCAL_INFERENCE_PID_PATH", "logs/inference-server.pid")),
        )


@dataclass
class DeploymentResult:
    status: Literal["ready", "failed", "stopped", "already_running"]
    pid: int | None = None
    startup_duration_seconds: float | None = None
    failure_reason: str | None = None
    log_path: str | None = None


class DeploymentController:
    def __init__(self, config: DeploymentConfig):
        self.config = config
        self.process: subprocess.Popen[bytes] | None = None
        self._log_file: BinaryIO | None = None

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _port_in_use(self) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            return sock.connect_ex((self.config.host, self.config.port)) == 0

    def _close_log(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def _write_pid(self, pid: int) -> None:
        self.config.pid_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.pid_path.write_text(str(pid), encoding="utf-8")

    def _read_pid(self) -> int | None:
        try:
            return int(self.config.pid_path.read_text(encoding="utf-8").strip())
        except (FileNotFoundError, ValueError, OSError):
            return None

    def _clear_pid(self) -> None:
        try:
            self.config.pid_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _cleanup(self) -> None:
        try:
            self.stop()
        finally:
            self._close_log()
            self._clear_pid()

    def start(self) -> int:
        if self.is_running():
            raise RuntimeError("Inference server is already running")

        if self._port_in_use():
            raise RuntimeError(f"Port {self.config.port} on {self.config.host} is already in use")

        self._close_log()
        log_file: BinaryIO | None = None

        try:
            self.config.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(self.config.log_path, "ab")
            self.process = subprocess.Popen(
                self.config.command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            self._log_file = log_file
            self._write_pid(self.process.pid)
        except Exception:
            if log_file is not None:
                log_file.close()
            self._log_file = None
            self.process = None
            self._clear_pid()
            raise

        return self.process.pid

    def wait_until_ready(self, runtime_config: RuntimeConfig) -> float:
        if self.process is None:
            raise RuntimeError("Inference server has not been started")

        start_time = time.monotonic()
        deadline = start_time + self.config.readiness_timeout_seconds

        while True:
            if self.process.poll() is not None:
                exit_code = self.process.returncode
                self._close_log()
                self._clear_pid()
                raise RuntimeError(f"Inference server exited with code {exit_code}")

            report = check_runtime(runtime_config)

            if report.status == "healthy":
                return time.monotonic() - start_time

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._cleanup()
                raise TimeoutError(
                    "Inference server did not become ready within "
                    f"{self.config.readiness_timeout_seconds} seconds"
                )

            time.sleep(min(self.config.poll_interval_seconds, remaining))

    def deploy(self, runtime_config: RuntimeConfig | None = None) -> DeploymentResult:
        runtime_config = runtime_config or RuntimeConfig()
        log_path = str(self.config.log_path)

        if self.is_running():
            return DeploymentResult(
                status="already_running",
                pid=self.process.pid if self.process else None,
                failure_reason="Inference server is already running",
                log_path=log_path,
            )

        started_at = time.monotonic()
        pid: int | None = None

        try:
            pid = self.start()
            duration = self.wait_until_ready(runtime_config)
            return DeploymentResult(
                status="ready",
                pid=pid,
                startup_duration_seconds=duration,
                log_path=log_path,
            )
        except Exception as exc:
            if self.is_running():
                self._cleanup()
            else:
                self._close_log()
            return DeploymentResult(
                status="failed",
                pid=pid,
                startup_duration_seconds=time.monotonic() - started_at,
                failure_reason=str(exc),
                log_path=log_path,
            )

    def _stop_local_process(self) -> int | None:
        if self.process is None or self.process.poll() is not None:
            return self.process.pid if self.process is not None else None

        pid = self.process.pid
        self.process.terminate()
        try:
            self.process.wait(timeout=self.config.shutdown_timeout_seconds)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=self.config.force_kill_timeout_seconds)
        return pid

    def _stop_pid(self, pid: int) -> None:
        try:
            proc = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return

        proc.terminate()
        try:
            proc.wait(timeout=self.config.shutdown_timeout_seconds)
        except psutil.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=self.config.force_kill_timeout_seconds)

    def stop(self) -> DeploymentResult:
        log_path = str(self.config.log_path)

        if self.is_running():
            pid = self._stop_local_process()
            self._close_log()
            self._clear_pid()
            return DeploymentResult(status="stopped", pid=pid, log_path=log_path)

        pid = self._read_pid()
        if pid is None:
            self._close_log()
            return DeploymentResult(status="stopped", pid=None, log_path=log_path)

        try:
            self._stop_pid(pid)
        except (psutil.Error, OSError) as exc:
            self._close_log()
            self._clear_pid()
            return DeploymentResult(
                status="failed",
                pid=pid,
                failure_reason=f"Failed to stop process {pid}: {exc}",
                log_path=log_path,
            )

        self._close_log()
        self._clear_pid()
        return DeploymentResult(status="stopped", pid=pid, log_path=log_path)
