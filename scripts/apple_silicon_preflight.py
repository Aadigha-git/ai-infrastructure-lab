#!/usr/bin/env python3
"""Fail-closed preflight for self-hosted Apple Silicon Metal integration.

Checks runner readiness flags, PlatformConfig load, and installed vLLM CLI
version. Never starts the inference server. Writes a small JSON report.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "apple-silicon-preflight.json"


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from local_inference_platform.config import load_config
    from local_inference_platform.security import discover_installed_vllm_version

    findings: list[dict[str, object]] = []
    failed = 0

    metal_ready = os.environ.get("LOCAL_INFERENCE_METAL_READY", "").strip()
    if metal_ready != "1":
        findings.append(
            {
                "check": "metal_ready_flag",
                "status": "failed",
                "detail": (
                    "LOCAL_INFERENCE_METAL_READY must be 1 on the self-hosted runner. "
                    "Refusing to claim Metal readiness."
                ),
            }
        )
        failed += 1
    else:
        findings.append({"check": "metal_ready_flag", "status": "passed"})

    system = platform.system()
    machine = platform.machine()
    if system != "Darwin" or machine not in {"arm64", "aarch64"}:
        findings.append(
            {
                "check": "apple_silicon_host",
                "status": "failed",
                "detail": f"Expected Darwin/arm64, got system={system!r} machine={machine!r}",
            }
        )
        failed += 1
    else:
        findings.append(
            {
                "check": "apple_silicon_host",
                "status": "passed",
                "detail": f"{system}/{machine}",
            }
        )

    config = None
    try:
        config = load_config()
        findings.append(
            {
                "check": "platform_config",
                "status": "passed",
                "detail": {
                    "profile": config.profile,
                    "runtime": config.runtime,
                    "model": config.model,
                    "host": config.host,
                    "port": config.port,
                    "base_url": config.base_url,
                },
            }
        )
    except Exception as exc:  # noqa: BLE001 - surface config errors as failed check
        findings.append(
            {
                "check": "platform_config",
                "status": "failed",
                "detail": str(exc),
            }
        )
        failed += 1

    if config is not None and config.runtime.strip().lower() != "vllm-metal":
        findings.append(
            {
                "check": "runtime_is_vllm_metal",
                "status": "failed",
                "detail": (
                    f"Apple Silicon Metal integration requires LOCAL_INFERENCE_RUNTIME=vllm-metal, "
                    f"got {config.runtime!r}"
                ),
            }
        )
        failed += 1
    elif config is not None:
        findings.append({"check": "runtime_is_vllm_metal", "status": "passed"})

    if config is not None and not config.host.strip():
        findings.append(
            {
                "check": "bind_host",
                "status": "failed",
                "detail": "host is empty",
            }
        )
        failed += 1

    version = discover_installed_vllm_version()
    if not version:
        findings.append(
            {
                "check": "vllm_metal_version",
                "status": "failed",
                "detail": (
                    "Could not obtain `vllm --version` (or python -m vllm --version). "
                    "Install vLLM-Metal on the runner and ensure it is on PATH."
                ),
            }
        )
        failed += 1
    else:
        findings.append(
            {
                "check": "vllm_metal_version",
                "status": "passed",
                "detail": version,
            }
        )

    report = {
        "status": "passed" if failed == 0 else "failed",
        "failed_checks": failed,
        "findings": findings,
        "metal_validation": "not_started" if failed else "preflight_ok",
        "note": (
            "Preflight does not start the server. A green preflight alone is not "
            "Metal integration success."
        ),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
