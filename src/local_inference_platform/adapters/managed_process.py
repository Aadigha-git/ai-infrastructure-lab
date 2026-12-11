"""Shared subprocess lifecycle: PID identity, flock, process-group stop."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, BinaryIO, Literal, Protocol

import psutil

from local_inference_platform.security import rotate_log_file

StopOutcome = Literal["stopped", "not_running"]


class ProcessManagedConfig(Protocol):
    host: str
    port: int
    command: list[str]
    log_path: Path
    pid_path: Path
    shutdown_timeout_seconds: float
    force_kill_timeout_seconds: float
    log_max_bytes: int
    log_backup_count: int


class ManagedProcessAdapter:
    """PID-file + flock + killpg lifecycle shared by native server adapters."""

    name: str = "managed-process"
    # Used only for legacy bare-integer PID files (no create_time).
    legacy_cmdline_token: str = ""

    def __init__(self, config: ProcessManagedConfig):
        self.config = config
        self.process: subprocess.Popen[bytes] | None = None
        self._log_file: BinaryIO | None = None

    @property
    def log_path(self) -> Path:
        return self.config.log_path

    @property
    def pid(self) -> int | None:
        if self.process is not None and self.process.poll() is None:
            return self.process.pid
        owned = self._owned_process()
        return owned.pid if owned is not None else None

    def is_running(self) -> bool:
        if self.process is not None and self.process.poll() is None:
            return True
        owned = self._owned_process()
        return owned is not None and owned.is_running()

    def assert_running(self) -> None:
        if self.process is not None:
            if self.process.poll() is not None:
                exit_code = self.process.returncode
                self._close_log()
                self._clear_pid()
                raise RuntimeError(f"Inference server exited with code {exit_code}")
            return
        if self._owned_process() is None:
            raise RuntimeError("Inference server has not been started")

    def _port_in_use(self) -> bool:
        try:
            infos = socket.getaddrinfo(
                self.config.host,
                self.config.port,
                type=socket.SOCK_STREAM,
            )
        except socket.gaierror as exc:
            raise RuntimeError(f"Cannot resolve bind host {self.config.host!r}: {exc}") from exc
        for family, socktype, proto, _canon, sockaddr in infos:
            try:
                with socket.socket(family, socktype, proto) as sock:
                    sock.settimeout(0.5)
                    if sock.connect_ex(sockaddr) == 0:
                        return True
            except OSError:
                continue
        return False

    def _close_log(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def _write_pid(self, pid: int) -> None:
        create_time = psutil.Process(pid).create_time()
        payload = {"pid": pid, "create_time": create_time}
        self.config.pid_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.pid_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def _read_pid_record(self) -> tuple[int, float | None] | None:
        try:
            raw = self.config.pid_path.read_text(encoding="utf-8").strip()
        except (FileNotFoundError, OSError):
            return None
        if not raw:
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            try:
                return int(raw), None
            except ValueError:
                return None
        if not isinstance(payload, dict) or "pid" not in payload:
            return None
        try:
            pid = int(payload["pid"])
        except (TypeError, ValueError):
            return None
        create_time = payload.get("create_time")
        if create_time is None:
            return pid, None
        try:
            return pid, float(create_time)
        except (TypeError, ValueError):
            return pid, None

    def _clear_pid(self) -> None:
        try:
            self.config.pid_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _reap_stale_session(self, pid: int) -> None:
        """Best-effort reap of a former process group after the leader is gone.

        Only runs when ``pid`` no longer exists as a process, so we do not signal
        a live reused PID. Orphaned children often keep the dead leader's PGID.
        """
        try:
            psutil.Process(pid)
            return
        except psutil.NoSuchProcess:
            pass
        except (psutil.Error, OSError):
            return
        try:
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            return
        deadline = time.monotonic() + min(1.0, self.config.shutdown_timeout_seconds)
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except (ProcessLookupError, PermissionError, OSError):
                return
            time.sleep(0.05)
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            return

    def _clear_stale_identity(self) -> None:
        record = self._read_pid_record()
        if record is None or self._owned_process() is not None:
            return
        pid, _create_time = record
        self._reap_stale_session(pid)
        self._clear_pid()

    def _owned_process(self) -> psutil.Process | None:
        record = self._read_pid_record()
        if record is None:
            return None
        pid, create_time = record
        try:
            proc = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return None
        try:
            if create_time is not None:
                if abs(proc.create_time() - create_time) > 0.05:
                    return None
            else:
                token = self.legacy_cmdline_token.lower()
                cmdline = " ".join(proc.cmdline()).lower()
                if not token or token not in cmdline:
                    return None
            if not proc.is_running():
                return None
            try:
                if proc.status() == psutil.STATUS_ZOMBIE:
                    return None
            except (psutil.Error, OSError):
                return None
        except (psutil.Error, OSError):
            return None
        return proc

    def _pid_lock_path(self) -> Path:
        return Path(str(self.config.pid_path) + ".lock")

    def _acquire_start_lock(self) -> IO[str]:
        lock_path = self._pid_lock_path()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = open(lock_path, "a+", encoding="utf-8")
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        return lock_file

    def _release_start_lock(self, lock_file: IO[str] | None) -> None:
        if lock_file is None:
            return
        try:
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            lock_file.close()
        except OSError:
            pass

    def start(self) -> int:
        self.validate()
        lock_file = self._acquire_start_lock()
        try:
            if self.is_running():
                raise RuntimeError("Inference server is already running")

            self._clear_stale_identity()

            if self._port_in_use():
                raise RuntimeError(
                    f"Port {self.config.port} on {self.config.host} is already in use"
                )

            self._close_log()
            log_file: BinaryIO | None = None

            try:
                self.config.log_path.parent.mkdir(parents=True, exist_ok=True)
                rotate_log_file(
                    self.config.log_path,
                    max_bytes=self.config.log_max_bytes,
                    backup_count=self.config.log_backup_count,
                )
                log_file = open(self.config.log_path, "ab")
                self.process = subprocess.Popen(
                    self.config.command,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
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
        finally:
            self._release_start_lock(lock_file)

    def _signal_process_tree(self, pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                return

        deadline = self.config.shutdown_timeout_seconds
        try:
            psutil.Process(pid).wait(timeout=deadline)
            return
        except (psutil.NoSuchProcess, psutil.TimeoutExpired):
            pass

        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                return
        try:
            psutil.Process(pid).wait(timeout=self.config.force_kill_timeout_seconds)
        except (psutil.NoSuchProcess, psutil.TimeoutExpired):
            pass

    def _stop_local_process(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self._signal_process_tree(self.process.pid)
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=self.config.force_kill_timeout_seconds)
            except subprocess.TimeoutExpired:
                pass

    def stop(self) -> StopOutcome:
        lock_file = self._acquire_start_lock()
        try:
            if self.process is not None and self.process.poll() is None:
                self._stop_local_process()
                self.process = None
                self._close_log()
                if self._owned_process() is None:
                    self._clear_pid()
                    return "stopped"
                return "stopped"

            owned = self._owned_process()
            if owned is None:
                self._close_log()
                # Stale PID / dead leader: reap former session members, then clear.
                self._clear_stale_identity()
                return "not_running"

            self._signal_process_tree(owned.pid)
            self._close_log()
            if self._owned_process() is None:
                self._clear_pid()
                return "stopped"
            return "stopped"
        finally:
            self._release_start_lock(lock_file)

    def validate(self) -> None:
        raise NotImplementedError
