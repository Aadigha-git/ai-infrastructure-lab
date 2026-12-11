"""Deployment validation reporting.

A deployment is successful only when readiness and inference smoke both pass.
Failures always attempt cleanup and never report success=True.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from local_inference_platform.adapters.base import RuntimeAdapter
from local_inference_platform.deployment import DeploymentConfig, DeploymentController


@dataclass(frozen=True)
class DeploymentValidationReport:
    runtime_identity: str
    model_identity: str | None
    startup_duration_seconds: float | None
    health_status: str
    smoke_test_result: str
    success: bool
    failure_reason: str | None = None
    cleaned_up: bool = False
    runtime_version: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_deployment(
    adapter: RuntimeAdapter,
    controller: DeploymentController | None = None,
    *,
    stop_after: bool = True,
) -> DeploymentValidationReport:
    ctl = controller or DeploymentController(adapter, DeploymentConfig())
    runtime_identity = adapter.name
    cleaned_up = False
    startup_duration: float | None = None
    model_identity: str | None = None
    health_status = "not_checked"
    smoke_result = "not_run"
    failure_reason: str | None = None
    success = False
    runtime_version: str | None = None

    try:
        deploy_result = ctl.deploy()
        startup_duration = deploy_result.startup_duration_seconds
        runtime_version = deploy_result.runtime_version

        if deploy_result.status != "ready":
            failure_reason = deploy_result.failure_reason or f"deploy status={deploy_result.status}"
            health_status = "not_ready"
        else:
            health = adapter.health_check()
            health_status = health.status
            model_identity = health.model_id

            if health.status != "healthy":
                failure_reason = health.message or f"health status={health.status}"
            else:
                smoke = adapter.smoke_test()
                smoke_result = smoke.status
                model_identity = smoke.model_id or model_identity
                if smoke.status != "passed":
                    failure_reason = smoke.message or f"smoke status={smoke.status}"
                else:
                    success = True
    except Exception as exc:  # noqa: BLE001 - surface any deploy/smoke failure in the report
        failure_reason = str(exc)
    finally:
        if stop_after:
            try:
                if adapter.is_running():
                    ctl.stop()
                cleaned_up = not adapter.is_running()
            except Exception:  # noqa: BLE001 - cleanup is best-effort
                cleaned_up = not adapter.is_running()

    return DeploymentValidationReport(
        runtime_identity=runtime_identity,
        model_identity=model_identity,
        startup_duration_seconds=startup_duration,
        health_status=health_status,
        smoke_test_result=smoke_result,
        success=success,
        failure_reason=failure_reason,
        cleaned_up=cleaned_up,
        runtime_version=runtime_version,
    )


def write_deployment_validation_report(
    path: Path,
    report: DeploymentValidationReport,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
