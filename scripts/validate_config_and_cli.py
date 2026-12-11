#!/usr/bin/env python3
"""Validate configuration profiles and CLI help surfaces without a live runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "config-cli-report.json"


def run(cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(
        cmd,
        cwd=ROOT,
        env=merged,
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> int:
    findings: list[dict[str, object]] = []
    failed = 0

    python = sys.executable
    for profile in ("development", "test", "benchmark"):
        proc = run(
            [
                python,
                "-c",
                (
                    "from local_inference_platform.config import load_config; "
                    f"cfg=load_config(profile={profile!r}); "
                    "print(cfg.profile, cfg.model, cfg.port)"
                ),
            ]
        )
        ok = proc.returncode == 0
        findings.append(
            {
                "check": f"config_profile_{profile}",
                "status": "passed" if ok else "failed",
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        )
        if not ok:
            failed += 1

    invalid = run(
        [
            python,
            "-c",
            (
                "from local_inference_platform.config import load_config; "
                "load_config(profile='development', "
                "env={'LOCAL_INFERENCE_PORT': 'not-an-int'})"
            ),
        ]
    )
    ok = invalid.returncode != 0
    findings.append(
        {
            "check": "config_rejects_invalid_port",
            "status": "passed" if ok else "failed",
            "stdout": invalid.stdout.strip(),
            "stderr": invalid.stderr.strip(),
        }
    )
    if not ok:
        failed += 1

    help_commands = [
        [python, "-m", "local_inference_platform", "--help"],
        [python, "-m", "local_inference_platform", "status", "--help"],
        [python, "-m", "local_inference_platform", "deploy", "--help"],
        [python, "-m", "local_inference_platform", "stop", "--help"],
        [python, "-m", "local_inference_platform", "smoke-test", "--help"],
        [python, "-m", "local_inference_platform", "metrics", "--help"],
        [python, "-m", "local_inference_platform", "benchmark", "--help"],
        [python, "-m", "local_inference_platform", "benchmark", "run", "--help"],
        [python, "-m", "local_inference_platform", "benchmark", "compare", "--help"],
        [python, "-m", "local_inference_platform", "benchmark", "quick", "--help"],
        [python, "-m", "local_inference_platform", "release", "--help"],
        [python, "-m", "local_inference_platform", "release", "manifest", "--help"],
        [
            python,
            "-m",
            "local_inference_platform",
            "release",
            "validate-deployment",
            "--help",
        ],
    ]
    for cmd in help_commands:
        proc = run(cmd)
        ok = proc.returncode == 0 and "usage:" in proc.stdout.lower()
        findings.append(
            {
                "check": " ".join(cmd[-4:]),
                "status": "passed" if ok else "failed",
                "stdout": proc.stdout.strip()[:500],
                "stderr": proc.stderr.strip()[:500],
            }
        )
        if not ok:
            failed += 1

    report = {
        "status": "passed" if failed == 0 else "failed",
        "failed_checks": failed,
        "findings": findings,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
