"""Release metadata and validation helpers."""

from local_inference_platform.release.artifacts import (
    ArtifactValidationResult,
    validate_build_artifacts,
    validate_installed_cli,
)
from local_inference_platform.release.deployment_validation import (
    DeploymentValidationReport,
    validate_deployment,
    write_deployment_validation_report,
)
from local_inference_platform.release.manifest import (
    ReleaseManifest,
    build_release_manifest,
    write_release_manifest,
)
from local_inference_platform.release.tag import (
    TagVersionCheck,
    normalize_release_tag,
    resolve_release_tag,
    validate_release_tag_matches_version,
)

__all__ = [
    "ArtifactValidationResult",
    "DeploymentValidationReport",
    "ReleaseManifest",
    "TagVersionCheck",
    "build_release_manifest",
    "normalize_release_tag",
    "resolve_release_tag",
    "validate_build_artifacts",
    "validate_deployment",
    "validate_installed_cli",
    "validate_release_tag_matches_version",
    "write_deployment_validation_report",
    "write_release_manifest",
]
