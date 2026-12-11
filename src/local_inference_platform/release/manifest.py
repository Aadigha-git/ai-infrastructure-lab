"""Release manifest generation."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from local_inference_platform.version import get_package_version


@dataclass(frozen=True)
class ReleaseManifest:
    package_version: str
    git_commit: str
    python_version: str
    platform: str
    build_timestamp: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def resolve_git_commit(*, cwd: Path | None = None) -> str:
    env_commit = os.environ.get("GITHUB_SHA") or os.environ.get("GIT_COMMIT")
    if env_commit:
        return env_commit.strip()

    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"

    if proc.returncode != 0:
        return "unknown"
    commit = proc.stdout.strip()
    return commit or "unknown"


def build_release_manifest(
    *,
    package_version: str | None = None,
    git_commit: str | None = None,
    python_version: str | None = None,
    platform_name: str | None = None,
    build_timestamp: str | None = None,
    cwd: Path | None = None,
) -> ReleaseManifest:
    return ReleaseManifest(
        package_version=package_version or get_package_version(),
        git_commit=git_commit or resolve_git_commit(cwd=cwd),
        python_version=python_version or sys.version.split()[0],
        platform=platform_name or platform.platform(),
        build_timestamp=build_timestamp
        or datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    )


def write_release_manifest(path: Path, manifest: ReleaseManifest | None = None) -> ReleaseManifest:
    payload = manifest or build_release_manifest(cwd=path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload.to_dict(), indent=2) + "\n", encoding="utf-8")
    return payload
