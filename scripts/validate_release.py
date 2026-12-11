#!/usr/bin/env python3
"""Offline release validation: artifacts, installed CLI, config, schemas, manifest.

Does not start Metal/vLLM. Deployment validation is a separate gated step.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "release-validation-report.json"
MANIFEST_PATH = ROOT / "reports" / "release-manifest.json"
DIST_DIR = ROOT / "dist"


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))

    from local_inference_platform.release import (
        build_release_manifest,
        validate_build_artifacts,
        validate_installed_cli,
        validate_release_tag_matches_version,
        write_release_manifest,
    )
    from local_inference_platform.release.artifacts import find_build_artifacts
    from local_inference_platform.version import get_package_version
    from scripts.validate_benchmark_results import main as schema_main
    from scripts.validate_config_and_cli import main as config_main

    findings: list[dict[str, object]] = []
    failed = 0

    tag_check = validate_release_tag_matches_version(get_package_version())
    findings.append(
        {
            "check": "release_tag_matches_package_version",
            "status": tag_check.status,
            "tag": tag_check.tag,
            "package_version": tag_check.package_version,
            "message": tag_check.message,
        }
    )
    if not tag_check.ok:
        failed += 1

    artifacts = validate_build_artifacts(DIST_DIR)
    findings.append(
        {
            "check": "build_artifacts",
            "status": artifacts.status,
            "details": [asdict(c) for c in artifacts.checks],
        }
    )
    if not artifacts.ok:
        failed += 1
        return _emit(findings, failed, manifest=None)

    wheel, _ = find_build_artifacts(DIST_DIR)
    assert wheel is not None
    cli = validate_installed_cli(wheel)
    findings.append(
        {
            "check": "installed_cli",
            "status": cli.status,
            "details": [asdict(c) for c in cli.checks],
        }
    )
    if not cli.ok:
        failed += 1

    config_rc = config_main()
    findings.append(
        {
            "check": "configuration_and_cli_help",
            "status": "passed" if config_rc == 0 else "failed",
        }
    )
    if config_rc != 0:
        failed += 1

    schema_rc = schema_main()
    findings.append(
        {
            "check": "benchmark_schemas",
            "status": "passed" if schema_rc == 0 else "failed",
        }
    )
    if schema_rc != 0:
        failed += 1

    manifest = write_release_manifest(MANIFEST_PATH, build_release_manifest(cwd=ROOT))
    findings.append(
        {
            "check": "release_manifest",
            "status": "passed",
            "output": str(MANIFEST_PATH),
            "manifest": manifest.to_dict(),
        }
    )
    return _emit(findings, failed, manifest=manifest.to_dict())


def _emit(
    findings: list[dict[str, object]],
    failed: int,
    *,
    manifest: dict[str, str] | None,
) -> int:
    report = {
        "status": "passed" if failed == 0 else "failed",
        "failed_checks": failed,
        "findings": findings,
        "manifest": manifest,
        "deployment_validation": {
            "status": "not_run",
            "note": (
                "Offline release validation does not claim deployment success. "
                "Run `local_inference_platform release validate-deployment` on a "
                "host with the target runtime, or enable the gated workflow job."
            ),
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
