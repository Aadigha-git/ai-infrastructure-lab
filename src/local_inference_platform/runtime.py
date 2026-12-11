from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import requests

if TYPE_CHECKING:
    from local_inference_platform.config import PlatformConfig


@dataclass
class RuntimeConfig:
    base_url: str = "http://127.0.0.1:8000"
    expected_model: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    timeout_seconds: float = 2.0

    @classmethod
    def from_platform(cls, config: PlatformConfig) -> RuntimeConfig:
        return cls(
            base_url=config.base_url,
            expected_model=config.api_model_id,
            timeout_seconds=config.timeout_seconds,
        )

    @classmethod
    def from_env(cls) -> RuntimeConfig:
        from local_inference_platform.config import load_config

        return cls.from_platform(load_config())

    def validate(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if not self.expected_model.strip():
            raise ValueError("expected_model must be a non-empty string")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")


@dataclass
class HealthReport:
    status: Literal["healthy", "unhealthy", "unreachable"]
    message: str
    model_id: str | None = None


@dataclass
class SmokeTestReport:
    status: Literal["passed", "failed", "unreachable"]
    message: str
    model_id: str
    latency_seconds: float | None = None
    output_token_count: int | None = None
    time_to_first_token_seconds: float | None = None


def list_models(config: RuntimeConfig) -> list[str]:
    response = requests.get(
        f"{config.base_url}/v1/models",
        timeout=config.timeout_seconds,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Model endpoint returned HTTP {response.status_code}")
    return [model["id"] for model in response.json().get("data", [])]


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

        served_models = list_models(config)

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
    except RuntimeError as exc:
        return HealthReport(status="unhealthy", message=str(exc))


def run_smoke_test(config: RuntimeConfig) -> SmokeTestReport:
    payload = {
        "model": config.expected_model,
        "messages": [
            {
                "role": "user",
                "content": "Reply with exactly: inference-ok",
            }
        ],
        "temperature": 0,
        "max_tokens": 16,
        "stream": False,
    }

    start = time.monotonic()

    try:
        response = requests.post(
            f"{config.base_url}/v1/chat/completions",
            json=payload,
            timeout=config.timeout_seconds,
        )

        latency = time.monotonic() - start

        if response.status_code != 200:
            return SmokeTestReport(
                status="failed",
                message=f"Inference endpoint returned HTTP {response.status_code}",
                model_id=config.expected_model,
                latency_seconds=latency,
            )

        payload_json = response.json()
        content = payload_json["choices"][0]["message"]["content"]
        usage = payload_json.get("usage") if isinstance(payload_json, dict) else None
        output_tokens = None
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
            output_tokens = usage["completion_tokens"]

        if not isinstance(content, str) or not content.strip():
            return SmokeTestReport(
                status="failed",
                message="Inference returned an empty response",
                model_id=config.expected_model,
                latency_seconds=latency,
                output_token_count=output_tokens,
            )

        return SmokeTestReport(
            status="passed",
            message="Inference smoke test completed successfully",
            model_id=config.expected_model,
            latency_seconds=latency,
            output_token_count=output_tokens,
            # shortcut: non-streaming smoke tests cannot observe TTFT; capture via streaming later
            time_to_first_token_seconds=None,
        )

    except requests.RequestException as exc:
        return SmokeTestReport(
            status="unreachable",
            message=f"Could not reach inference endpoint: {exc}",
            model_id=config.expected_model,
        )

    except (KeyError, IndexError, TypeError, ValueError):
        return SmokeTestReport(
            status="failed",
            message="Inference endpoint returned an invalid response",
            model_id=config.expected_model,
        )
