from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from local_inference_platform.benchmarking.config import BenchmarkConfig
from local_inference_platform.benchmarking.models import RequestResult


@dataclass
class CompletionOutcome:
    latency_seconds: float
    ttft_seconds: float | None
    output_token_count: int | None
    prompt_token_count: int | None
    finish_reason: str | None = None
    early_eos: bool = False
    raw: dict[str, Any] | None = None


RequestFn = Callable[[BenchmarkConfig, str, str], CompletionOutcome]


class InfrastructureError(RuntimeError):
    """Raised when the runtime/endpoint is unavailable or misbehaving."""


def discover_runtime_version(base_url: str, timeout_seconds: float) -> str | None:
    candidates = [
        f"{base_url.rstrip('/')}/version",
        f"{base_url.rstrip('/')}/v1/version",
    ]
    for url in candidates:
        try:
            response = requests.get(url, timeout=timeout_seconds)
        except requests.RequestException:
            continue
        if response.status_code != 200:
            continue
        try:
            payload = response.json()
        except ValueError:
            text = response.text.strip()
            return text or None
        if isinstance(payload, dict):
            for key in ("version", "vllm_version", "server_version"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value
            return json.dumps(payload, sort_keys=True)
        if isinstance(payload, str) and payload.strip():
            return payload
    return None


def discover_model_revision(
    base_url: str,
    model: str,
    timeout_seconds: float,
) -> str | None:
    """Best-effort model revision from ``/v1/models`` when the runtime exposes it."""
    try:
        response = requests.get(
            f"{base_url.rstrip('/')}/v1/models",
            timeout=timeout_seconds,
        )
    except requests.RequestException:
        return None
    if response.status_code != 200:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return None
    for item in data:
        if not isinstance(item, dict):
            continue
        if item.get("id") != model:
            continue
        for key in ("root", "parent", "revision", "model_revision"):
            value = item.get(key)
            if isinstance(value, str) and value.strip() and value.strip() != model:
                return value.strip()
        return None
    return None


def _extract_usage(payload: dict[str, Any] | None) -> tuple[int | None, int | None]:
    if not isinstance(payload, dict):
        return None, None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None, None
    completion = usage.get("completion_tokens")
    prompt = usage.get("prompt_tokens")
    return (
        completion if isinstance(completion, int) else None,
        prompt if isinstance(prompt, int) else None,
    )


def _finish_reason_from_payload(payload: dict[str, Any] | None) -> str | None:
    if not isinstance(payload, dict):
        return None
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    reason = choices[0].get("finish_reason") if isinstance(choices[0], dict) else None
    return reason if isinstance(reason, str) else None


def _detect_early_eos(
    config: BenchmarkConfig,
    *,
    finish_reason: str | None,
    output_token_count: int | None,
) -> bool:
    if output_token_count is None:
        return finish_reason == "stop"
    target = config.min_tokens if config.min_tokens is not None else config.output_tokens
    if output_token_count < target and finish_reason in {"stop", "eos", None}:
        # finish_reason None: some servers omit it; short outputs still count as early stop
        return True
    return False


def openai_completion_request(
    config: BenchmarkConfig,
    prompt: str,
    request_id: str,
) -> CompletionOutcome:
    url = f"{config.base_url}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": config.output_tokens,
        "temperature": config.temperature,
        "seed": config.seed,
        "stream": config.stream,
    }
    if config.ignore_eos:
        # Supported by vLLM OpenAI-compatible server; ignored by others.
        payload["ignore_eos"] = True
    if config.min_tokens is not None:
        payload["min_tokens"] = config.min_tokens
    if config.stream:
        payload["stream_options"] = {"include_usage": True}

    start = time.perf_counter()
    try:
        response = requests.post(
            url,
            json=payload,
            stream=config.stream,
            timeout=config.timeout_seconds,
            headers={"X-Request-Id": request_id},
        )
    except requests.RequestException as exc:
        raise InfrastructureError(f"Could not reach inference endpoint: {exc}") from exc

    if response.status_code != 200:
        raise InfrastructureError(f"Inference endpoint returned HTTP {response.status_code}")

    if not config.stream:
        try:
            body = response.json()
        except ValueError as exc:
            raise InfrastructureError("Inference endpoint returned invalid JSON") from exc
        latency = time.perf_counter() - start
        output_tokens, prompt_tokens = _extract_usage(body)
        finish_reason = _finish_reason_from_payload(body)
        early = _detect_early_eos(
            config,
            finish_reason=finish_reason,
            output_token_count=output_tokens,
        )
        return CompletionOutcome(
            latency_seconds=latency,
            ttft_seconds=None,
            output_token_count=output_tokens,
            prompt_token_count=prompt_tokens,
            finish_reason=finish_reason,
            early_eos=early,
            raw=body,
        )

    first_token_time: float | None = None
    usage_payload: dict[str, Any] | None = None
    finish_reason: str | None = None
    saw_content = False

    try:
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            content = line[6:]
            if content == "[DONE]":
                break
            try:
                event = json.loads(content)
            except json.JSONDecodeError as exc:
                raise InfrastructureError("Invalid streaming JSON chunk") from exc
            if event.get("usage"):
                usage_payload = event
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0] if isinstance(choices[0], dict) else {}
            if isinstance(choice.get("finish_reason"), str):
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            token_text = delta.get("content")
            if token_text:
                saw_content = True
                if first_token_time is None:
                    first_token_time = time.perf_counter()
    finally:
        response.close()

    end = time.perf_counter()
    if not saw_content:
        raise InfrastructureError("Streaming response contained no generated content")

    output_tokens, prompt_tokens = _extract_usage(usage_payload)
    early = _detect_early_eos(
        config,
        finish_reason=finish_reason,
        output_token_count=output_tokens,
    )
    return CompletionOutcome(
        latency_seconds=end - start,
        ttft_seconds=(first_token_time - start) if first_token_time is not None else None,
        output_token_count=output_tokens,
        prompt_token_count=prompt_tokens,
        finish_reason=finish_reason,
        early_eos=early,
        raw=usage_payload,
    )


def outcome_to_request_result(
    outcome: CompletionOutcome,
    *,
    request_id: str,
    trial: int,
) -> RequestResult:
    status = "early_eos" if outcome.early_eos else "ok"
    return RequestResult(
        request_id=request_id,
        trial=trial,
        latency_seconds=outcome.latency_seconds,
        ttft_seconds=outcome.ttft_seconds,
        output_token_count=outcome.output_token_count,
        prompt_token_count=outcome.prompt_token_count,
        status=status,
        finish_reason=outcome.finish_reason,
        early_eos=outcome.early_eos,
    )
