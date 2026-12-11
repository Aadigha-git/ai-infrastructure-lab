from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from local_inference_platform.runtime import HealthReport, SmokeTestReport


@runtime_checkable
class RuntimeAdapter(Protocol):
    """Common interface for inference engine adapters."""

    @property
    def name(self) -> str: ...

    @property
    def log_path(self) -> Path: ...

    @property
    def pid(self) -> int | None: ...

    def validate(self) -> None:
        """Raise ValueError when configuration is invalid."""

    def start(self) -> int:
        """Start the runtime and return its process ID."""

    def stop(self) -> str:
        """Stop the runtime if it is running.

        Returns ``\"stopped\"`` when a managed process was signalled, or
        ``\"not_running\"`` when no owned process was found.
        """

    def is_running(self) -> bool:
        """Return True when this adapter currently owns a live process."""

    def assert_running(self) -> None:
        """Raise RuntimeError when the runtime process is missing or has exited."""

    def health_check(self) -> HealthReport:
        """Probe runtime health."""

    def list_models(self) -> list[str]:
        """Discover models currently served by the runtime."""

    def smoke_test(self) -> SmokeTestReport:
        """Run a single inference request smoke test."""
