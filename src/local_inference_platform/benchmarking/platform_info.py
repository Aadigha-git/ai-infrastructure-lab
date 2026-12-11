"""Host/runtime fingerprint for benchmark result metadata."""

from __future__ import annotations

import platform
import subprocess
import sys
from typing import Any


def _sysctl(name: str) -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        proc = subprocess.run(
            ["sysctl", "-n", name],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    value = proc.stdout.strip()
    return value or None


def _sysctl_int(name: str) -> int | None:
    raw = _sysctl(name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def collect_platform_info(*, runtime_args: list[str] | None = None) -> dict[str, Any]:
    """Collect host fingerprint.

    Fields that cannot be observed are set to ``None`` with provenance noted by
    callers as ``unavailable`` — values are never invented.
    """
    system = platform.system()
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "system": system,
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "runtime_args": list(runtime_args or []),
        "apple_chip": None,
        "unified_memory_bytes": None,
        "macos_version": None,
        "field_provenance": {
            "python_version": "measured",
            "platform": "measured",
            "system": "measured",
            "machine": "measured",
            "processor": "measured" if platform.processor() else "unavailable",
            "runtime_args": "measured" if runtime_args else "unavailable",
            "apple_chip": "unavailable",
            "unified_memory_bytes": "unavailable",
            "macos_version": "unavailable",
        },
    }

    if system == "Darwin":
        chip = _sysctl("machdep.cpu.brand_string") or _sysctl("hw.model")
        mem = _sysctl_int("hw.memsize")
        macos = platform.mac_ver()[0] or None
        info["apple_chip"] = chip
        info["unified_memory_bytes"] = mem
        info["macos_version"] = macos
        info["field_provenance"]["apple_chip"] = "measured" if chip else "unavailable"
        info["field_provenance"]["unified_memory_bytes"] = (
            "measured" if mem is not None else "unavailable"
        )
        info["field_provenance"]["macos_version"] = "measured" if macos else "unavailable"

    return info
