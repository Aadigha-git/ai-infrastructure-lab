"""llama.cpp server adapter (OpenAI-compatible HTTP where the server supports it)."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from local_inference_platform.adapters.managed_process import ManagedProcessAdapter
from local_inference_platform.config import DEFAULT_HOST, DEFAULT_PORT
from local_inference_platform.runtime import (
    HealthReport,
    RuntimeConfig,
    SmokeTestReport,
    check_runtime,
    list_models,
    run_smoke_test,
)
from local_inference_platform.security import (
    validate_bind_host,
    validate_managed_path,
    validate_model_file_path,
    validate_model_id,
)

if TYPE_CHECKING:
    from local_inference_platform.config import PlatformConfig

DEFAULT_LLAMA_MODEL = "models/model.gguf"
DEFAULT_LLAMA_SERVER = "llama-server"
DEFAULT_CTX_SIZE = 4096


@dataclass
class LlamaCppConfig:
    """Runtime-specific settings for ``llama-server``.

    ``model`` is a filesystem path to weights (typically ``.gguf``).
    ``model_alias`` is the OpenAI model id advertised via ``-a`` / expected by
    health and smoke checks (defaults to the model file name).
    """

    model: str = DEFAULT_LLAMA_MODEL
    model_alias: str | None = None
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    ctx_size: int = DEFAULT_CTX_SIZE
    parallel_slots: int = 4
    server_bin: str = DEFAULT_LLAMA_SERVER
    timeout_seconds: float = 2.0
    shutdown_timeout_seconds: float = 10.0
    force_kill_timeout_seconds: float = 5.0
    log_path: Path = field(default_factory=lambda: Path("logs") / "inference-server.log")
    pid_path: Path = field(default_factory=lambda: Path("logs") / "inference-server.pid")
    command: list[str] = field(default_factory=list)
    allow_nonlocal_bind: bool = False
    log_max_bytes: int = 10_485_760
    log_backup_count: int = 3

    def __post_init__(self) -> None:
        if isinstance(self.log_path, str):
            self.log_path = Path(self.log_path)
        if isinstance(self.pid_path, str):
            self.pid_path = Path(self.pid_path)
        if self.model_alias is not None:
            self.model_alias = self.model_alias.strip() or None
        if not self.command:
            self.command = self.default_command()

    @property
    def expected_model_id(self) -> str:
        if self.model_alias:
            return self.model_alias
        return Path(self.model).name

    def default_command(self) -> list[str]:
        return [
            self.server_bin,
            "-m",
            self.model,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "-c",
            str(self.ctx_size),
            "-np",
            str(self.parallel_slots),
            "-a",
            self.expected_model_id,
        ]

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def to_runtime_config(self) -> RuntimeConfig:
        return RuntimeConfig(
            base_url=self.base_url.rstrip("/"),
            expected_model=self.expected_model_id,
            timeout_seconds=self.timeout_seconds,
        )

    def validate(self) -> None:
        validate_model_file_path(self.model)
        if self.model_alias is not None:
            validate_model_id(self.model_alias)
        validate_bind_host(self.host, allow_nonlocal=self.allow_nonlocal_bind)
        if not 1 <= self.port <= 65535:
            raise ValueError(f"port must be between 1 and 65535, got {self.port}")
        if self.ctx_size < 1:
            raise ValueError("ctx_size must be >= 1")
        if self.parallel_slots < 1:
            raise ValueError("parallel_slots must be >= 1")
        if not self.server_bin.strip():
            raise ValueError("server_bin must be a non-empty string")
        if self.server_bin.lstrip().startswith("-"):
            raise ValueError("server_bin must not start with '-'")
        for name in (
            "timeout_seconds",
            "shutdown_timeout_seconds",
            "force_kill_timeout_seconds",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite number > 0")
        if self.log_max_bytes < 0 or self.log_backup_count < 0:
            raise ValueError("log rotation sizes must be >= 0")
        validate_managed_path(self.log_path, field="log_path")
        validate_managed_path(self.pid_path, field="pid_path")
        if not self.command:
            raise ValueError("command must be a non-empty list")
        if self.command and self.command[0].lstrip().startswith("-"):
            raise ValueError("command executable must not start with '-'")

    @classmethod
    def from_platform(cls, config: PlatformConfig) -> LlamaCppConfig:
        alias = config.model_alias
        return cls(
            model=config.model,
            model_alias=alias,
            host=config.host,
            port=config.port,
            ctx_size=config.ctx_size,
            parallel_slots=config.concurrency,
            server_bin=config.llama_server_bin,
            timeout_seconds=config.timeout_seconds,
            shutdown_timeout_seconds=config.shutdown_timeout_seconds,
            force_kill_timeout_seconds=config.force_kill_timeout_seconds,
            log_path=config.log_path,
            pid_path=config.pid_path,
            allow_nonlocal_bind=config.allow_nonlocal_bind,
            log_max_bytes=config.log_max_bytes,
            log_backup_count=config.log_backup_count,
        )

    @classmethod
    def from_env(cls) -> LlamaCppConfig:
        from local_inference_platform.config import load_config

        return cls.from_platform(load_config())


def discover_installed_llama_server_version(
    server_bin: str = DEFAULT_LLAMA_SERVER,
    *,
    timeout_seconds: float = 3.0,
) -> str | None:
    candidates = (
        [server_bin, "--version"],
        [server_bin, "-h"],
    )
    for command in candidates:
        try:
            proc = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        text = (proc.stdout or proc.stderr or "").strip()
        if text:
            line = text.splitlines()[0].strip()
            if line:
                return line[:200]
    # Last resort: python -c won't help; report binary name only when missing.
    return None


class LlamaCppAdapter(ManagedProcessAdapter):
    name = "llama.cpp"
    legacy_cmdline_token = "llama"

    def __init__(self, config: LlamaCppConfig):
        super().__init__(config)
        self.config: LlamaCppConfig = config

    def validate(self) -> None:
        self.config.validate()

    def installed_runtime_version(self) -> str | None:
        return discover_installed_llama_server_version(self.config.server_bin)

    def health_check(self) -> HealthReport:
        return check_runtime(self.config.to_runtime_config())

    def list_models(self) -> list[str]:
        return list_models(self.config.to_runtime_config())

    def smoke_test(self) -> SmokeTestReport:
        return run_smoke_test(self.config.to_runtime_config())
