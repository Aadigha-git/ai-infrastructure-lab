from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from local_inference_platform.adapters.managed_process import ManagedProcessAdapter
from local_inference_platform.config import DEFAULT_HOST, DEFAULT_MODEL, DEFAULT_PORT
from local_inference_platform.runtime import (
    HealthReport,
    RuntimeConfig,
    SmokeTestReport,
    check_runtime,
    list_models,
    run_smoke_test,
)
from local_inference_platform.security import (
    discover_installed_vllm_version,
    validate_bind_host,
    validate_managed_path,
    validate_model_id,
)

if TYPE_CHECKING:
    from local_inference_platform.config import PlatformConfig


@dataclass
class VllmMetalConfig:
    model: str = DEFAULT_MODEL
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    max_num_seqs: int = 4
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
        if not self.command:
            self.command = self.default_command()

    def default_command(self) -> list[str]:
        return [
            "vllm",
            "serve",
            self.model,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--max-num-seqs",
            str(self.max_num_seqs),
        ]

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def to_runtime_config(self) -> RuntimeConfig:
        return RuntimeConfig(
            base_url=self.base_url.rstrip("/"),
            expected_model=self.model,
            timeout_seconds=self.timeout_seconds,
        )

    def validate(self) -> None:
        validate_model_id(self.model)
        validate_bind_host(self.host, allow_nonlocal=self.allow_nonlocal_bind)
        if not 1 <= self.port <= 65535:
            raise ValueError(f"port must be between 1 and 65535, got {self.port}")
        if self.max_num_seqs < 1:
            raise ValueError("max_num_seqs must be >= 1")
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
    def from_platform(cls, config: PlatformConfig) -> VllmMetalConfig:
        return cls(
            model=config.model,
            host=config.host,
            port=config.port,
            max_num_seqs=config.concurrency,
            timeout_seconds=config.timeout_seconds,
            shutdown_timeout_seconds=config.shutdown_timeout_seconds,
            force_kill_timeout_seconds=config.force_kill_timeout_seconds,
            log_path=config.log_path,
            pid_path=config.pid_path,
            allow_nonlocal_bind=config.allow_nonlocal_bind,
            log_max_bytes=config.log_max_bytes,
            log_backup_count=config.log_backup_count,
            command=[
                "vllm",
                "serve",
                config.model,
                "--host",
                config.host,
                "--port",
                str(config.port),
                "--max-num-seqs",
                str(config.concurrency),
            ],
        )

    @classmethod
    def from_env(cls) -> VllmMetalConfig:
        from local_inference_platform.config import load_config

        return cls.from_platform(load_config())


class VllmMetalAdapter(ManagedProcessAdapter):
    name = "vllm-metal"
    legacy_cmdline_token = "vllm"

    def __init__(self, config: VllmMetalConfig):
        super().__init__(config)
        self.config: VllmMetalConfig = config

    def validate(self) -> None:
        self.config.validate()

    def installed_runtime_version(self) -> str | None:
        return discover_installed_vllm_version()

    def health_check(self) -> HealthReport:
        return check_runtime(self.config.to_runtime_config())

    def list_models(self) -> list[str]:
        return list_models(self.config.to_runtime_config())

    def smoke_test(self) -> SmokeTestReport:
        return run_smoke_test(self.config.to_runtime_config())
