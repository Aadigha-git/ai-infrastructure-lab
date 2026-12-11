from __future__ import annotations

import json
from pathlib import Path

from local_inference_platform.deployment import DeploymentConfig, DeploymentController
from local_inference_platform.release import (
    build_release_manifest,
    validate_deployment,
    write_deployment_validation_report,
    write_release_manifest,
)
from local_inference_platform.runtime import HealthReport, SmokeTestReport
from tests.fakes import FakeRuntimeAdapter


def test_build_release_manifest_fields(tmp_path: Path):
    manifest = build_release_manifest(
        package_version="9.9.9",
        git_commit="abc123",
        python_version="3.12.0",
        platform_name="test-os",
        build_timestamp="2026-01-01T00:00:00Z",
        cwd=tmp_path,
    )
    assert manifest.package_version == "9.9.9"
    assert manifest.git_commit == "abc123"
    assert manifest.python_version == "3.12.0"
    assert manifest.platform == "test-os"
    assert manifest.build_timestamp == "2026-01-01T00:00:00Z"


def test_write_release_manifest(tmp_path: Path):
    path = tmp_path / "release-manifest.json"
    manifest = write_release_manifest(
        path,
        build_release_manifest(
            package_version="0.1.0",
            git_commit="deadbeef",
            python_version="3.12.1",
            platform_name="linux",
            build_timestamp="2026-03-01T12:00:00Z",
        ),
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == manifest.to_dict()
    assert set(payload) == {
        "package_version",
        "git_commit",
        "python_version",
        "platform",
        "build_timestamp",
    }


def test_deployment_validation_success_requires_ready_and_smoke(tmp_path: Path):
    adapter = FakeRuntimeAdapter()
    report = validate_deployment(
        adapter,
        DeploymentController(adapter, DeploymentConfig(readiness_timeout_seconds=1.0)),
    )
    assert report.success is True
    assert report.runtime_identity == "fake"
    assert report.model_identity == "test-model"
    assert report.health_status == "healthy"
    assert report.smoke_test_result == "passed"
    assert report.startup_duration_seconds is not None
    assert report.runtime_version == "fake-runtime-0.0.0"
    assert report.cleaned_up is True
    assert adapter.is_running() is False

    out = tmp_path / "deployment-validation-report.json"
    write_deployment_validation_report(out, report)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["success"] is True
    assert saved["smoke_test_result"] == "passed"


def test_deployment_validation_fails_when_smoke_fails_and_cleans_up():
    adapter = FakeRuntimeAdapter(
        smoke_result=SmokeTestReport(
            status="failed",
            message="inference failed",
            model_id="test-model",
        )
    )
    report = validate_deployment(
        adapter,
        DeploymentController(adapter, DeploymentConfig(readiness_timeout_seconds=1.0)),
    )
    assert report.success is False
    assert report.health_status == "healthy"
    assert report.smoke_test_result == "failed"
    assert report.failure_reason == "inference failed"
    assert report.cleaned_up is True
    assert adapter.is_running() is False


def test_deployment_validation_fails_when_not_ready_and_cleans_up():
    adapter = FakeRuntimeAdapter(
        health_results=[HealthReport("unhealthy", "warming up", "test-model")],
        crash_after_start=True,
    )
    # crash_after_start makes assert_running fail during wait — deploy fails
    report = validate_deployment(
        adapter,
        DeploymentController(
            adapter,
            DeploymentConfig(readiness_timeout_seconds=0.05, poll_interval_seconds=0.01),
        ),
    )
    assert report.success is False
    assert report.smoke_test_result == "not_run"
    assert adapter.is_running() is False
    assert report.cleaned_up is True


def test_deployment_validation_never_succeeds_on_unhealthy_after_ready():
    # Deploy becomes ready via first healthy check inside wait_until_ready, then
    # validate_deployment calls health_check again — feed unhealthy on later calls
    # by using a single unhealthy after the ready path is hard; instead simulate
    # ready deploy then unhealthy via a custom adapter sequence:
    adapter = FakeRuntimeAdapter(
        health_results=[
            HealthReport("healthy", "Ready", "test-model"),  # wait_until_ready
            HealthReport("unhealthy", "degraded", "test-model"),  # post-deploy check
        ]
    )
    report = validate_deployment(
        adapter,
        DeploymentController(adapter, DeploymentConfig(readiness_timeout_seconds=1.0)),
    )
    assert report.success is False
    assert report.health_status == "unhealthy"
    assert report.smoke_test_result == "not_run"
    assert report.cleaned_up is True
