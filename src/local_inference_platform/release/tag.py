"""Release tag ↔ package version checks."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass


def normalize_release_tag(tag: str) -> str:
    """Strip refs/tags/ and a leading ``v`` when the remainder looks like a version."""
    value = tag.strip()
    if value.startswith("refs/tags/"):
        value = value.removeprefix("refs/tags/")
    if len(value) >= 2 and value[0] in {"v", "V"} and value[1].isdigit():
        return value[1:]
    return value


def resolve_release_tag(env: Mapping[str, str] | None = None) -> str | None:
    """Return an explicit release tag when present; otherwise None (skip check).

    Prefer ``RELEASE_TAG`` / ``LOCAL_INFERENCE_RELEASE_TAG`` for local or dispatch
    overrides. On GitHub tag pushes, ``GITHUB_REF`` is ``refs/tags/...``.
    """
    source = env if env is not None else os.environ
    for key in ("RELEASE_TAG", "LOCAL_INFERENCE_RELEASE_TAG"):
        raw = source.get(key, "").strip()
        if raw:
            return raw
    ref = source.get("GITHUB_REF", "").strip()
    if ref.startswith("refs/tags/"):
        return ref.removeprefix("refs/tags/")
    return None


@dataclass(frozen=True)
class TagVersionCheck:
    status: str  # passed | failed | skipped
    tag: str | None
    package_version: str
    normalized_tag: str | None
    message: str

    @property
    def ok(self) -> bool:
        return self.status in {"passed", "skipped"}


def validate_release_tag_matches_version(
    package_version: str,
    *,
    tag: str | None = None,
    env: Mapping[str, str] | None = None,
) -> TagVersionCheck:
    resolved = tag if tag is not None else resolve_release_tag(env)
    if not resolved:
        return TagVersionCheck(
            status="skipped",
            tag=None,
            package_version=package_version,
            normalized_tag=None,
            message="No release tag in environment; tag↔version check skipped",
        )
    normalized = normalize_release_tag(resolved)
    expected = package_version.strip()
    if normalized == expected:
        return TagVersionCheck(
            status="passed",
            tag=resolved,
            package_version=expected,
            normalized_tag=normalized,
            message=f"Release tag {resolved!r} matches package version {expected!r}",
        )
    return TagVersionCheck(
        status="failed",
        tag=resolved,
        package_version=expected,
        normalized_tag=normalized,
        message=(
            f"Release tag {resolved!r} (normalized {normalized!r}) does not match "
            f"package version {expected!r}. Bump pyproject.toml or retag."
        ),
    )
