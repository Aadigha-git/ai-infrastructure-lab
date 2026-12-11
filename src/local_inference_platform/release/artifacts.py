"""Validate built package artifacts and an installed CLI."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactCheck:
    name: str
    status: str
    detail: str


@dataclass(frozen=True)
class ArtifactValidationResult:
    status: str
    checks: list[ArtifactCheck]

    @property
    def ok(self) -> bool:
        return self.status == "passed"


def find_build_artifacts(dist_dir: Path) -> tuple[Path | None, Path | None]:
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    return (wheels[-1] if wheels else None, sdists[-1] if sdists else None)


def validate_build_artifacts(dist_dir: Path) -> ArtifactValidationResult:
    checks: list[ArtifactCheck] = []
    wheel, sdist = find_build_artifacts(dist_dir)

    if wheel is None:
        checks.append(ArtifactCheck("wheel", "failed", f"no *.whl in {dist_dir}"))
    else:
        checks.append(ArtifactCheck("wheel", "passed", str(wheel.name)))

    if sdist is None:
        checks.append(ArtifactCheck("sdist", "failed", f"no *.tar.gz in {dist_dir}"))
    else:
        checks.append(ArtifactCheck("sdist", "passed", str(sdist.name)))

    status = "passed" if all(c.status == "passed" for c in checks) else "failed"
    return ArtifactValidationResult(status=status, checks=checks)


def validate_installed_cli(wheel: Path, *, python: str | None = None) -> ArtifactValidationResult:
    """Install the wheel into a throwaway venv and invoke the CLI."""
    checks: list[ArtifactCheck] = []
    py = python or sys.executable

    with tempfile.TemporaryDirectory(prefix="lip-release-cli-") as tmp:
        venv = Path(tmp) / "venv"
        create = subprocess.run(
            [py, "-m", "venv", str(venv)],
            capture_output=True,
            text=True,
            check=False,
        )
        if create.returncode != 0:
            checks.append(
                ArtifactCheck("venv", "failed", create.stderr.strip() or "venv create failed")
            )
            return ArtifactValidationResult(status="failed", checks=checks)
        checks.append(ArtifactCheck("venv", "passed", str(venv)))

        venv_python = venv / ("Scripts" if os.name == "nt" else "bin") / "python"
        install = subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--quiet", str(wheel)],
            capture_output=True,
            text=True,
            check=False,
        )
        if install.returncode != 0:
            checks.append(
                ArtifactCheck(
                    "pip_install",
                    "failed",
                    (install.stderr or install.stdout).strip()[:500],
                )
            )
            return ArtifactValidationResult(status="failed", checks=checks)
        checks.append(ArtifactCheck("pip_install", "passed", wheel.name))

        version_snippet = "from local_inference_platform import __version__; print(__version__)"
        for label, args in (
            ("cli_help", ["-m", "local_inference_platform", "--help"]),
            ("cli_version_import", ["-c", version_snippet]),
            (
                "cli_release_help",
                ["-m", "local_inference_platform", "release", "--help"],
            ),
        ):
            proc = subprocess.run(
                [str(venv_python), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            ok = proc.returncode == 0 and bool(proc.stdout.strip())
            checks.append(
                ArtifactCheck(
                    label,
                    "passed" if ok else "failed",
                    (proc.stdout or proc.stderr).strip()[:300],
                )
            )

    status = "passed" if all(c.status == "passed" for c in checks) else "failed"
    return ArtifactValidationResult(status=status, checks=checks)
