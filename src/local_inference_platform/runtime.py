import os
from dataclasses import dataclass
from typing import Literal

import requests


@dataclass
class RuntimeConfig:
    base_url: str = "http://127.0.0.1:8000"
    expected_model: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    timeout_seconds: float = 2.0

    @classmethod
    def from_env(cls):
        return cls(
            base_url=os.getenv(
                "LOCAL_INFERENCE_BASE_URL",
                "http://127.0.0.1:8000",
            ).rstrip("/"),
            expected_model=os.getenv(
                "LOCAL_INFERENCE_MODEL",
                "mlx-community/Qwen2.5-3B-Instruct-4bit",
            ),
            timeout_seconds=float(os.getenv("LOCAL_INFERENCE_TIMEOUT_SECONDS", "2.0")),
        )


@dataclass
class HealthReport:
    status: Literal["healthy", "unhealthy", "unreachable"]
    message: str
    model_id: str | None = None


def check_runtime(config: RuntimeConfig) -> HealthReport:
    try:
        health = requests.get(
            f"{config.base_url}/health",
            timeout=config.timeout_seconds,
        )

        if health.status_code != 200:
            return HealthReport(
                status="unhealthy",
                message=f"Health endpoint returned HTTP {health.status_code}",
            )

        models = requests.get(
            f"{config.base_url}/v1/models",
            timeout=config.timeout_seconds,
        )

        if models.status_code != 200:
            return HealthReport(
                status="unhealthy",
                message=f"Model endpoint returned HTTP {models.status_code}",
            )

        served_models = [model["id"] for model in models.json().get("data", [])]

        if config.expected_model not in served_models:
            return HealthReport(
                status="unhealthy",
                message=f"Expected model '{config.expected_model}' not found",
            )

        return HealthReport(
            status="healthy",
            message="Runtime is ready and serving the expected model",
            model_id=config.expected_model,
        )

    except requests.RequestException as exc:
        return HealthReport(
            status="unreachable",
            message=f"Could not connect to inference runtime: {exc}",
        )
