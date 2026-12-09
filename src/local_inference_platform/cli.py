from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from local_inference_platform.benchmark import run_benchmark
from local_inference_platform.deployment import DeploymentConfig, DeploymentController
from local_inference_platform.runtime import RuntimeConfig, check_runtime, run_smoke_test


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local_inference_platform",
        description="Local inference platform: deploy, check, smoke-test, and benchmark.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of human-readable text.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="Check inference runtime health.")
    subparsers.add_parser("deploy", help="Start the inference server and wait until ready.")
    subparsers.add_parser("stop", help="Stop a previously deployed inference server.")
    subparsers.add_parser("smoke-test", help="Run a single inference smoke test.")

    benchmark = subparsers.add_parser(
        "benchmark",
        help="Run a short latency benchmark against the live runtime.",
    )
    benchmark.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Number of benchmark requests (default: LOCAL_INFERENCE_BENCHMARK_RUNS or 3).",
    )

    return parser


def _emit(payload: dict[str, Any], *, as_json: bool, human_lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print("\n".join(human_lines))


def _load_runtime_config() -> RuntimeConfig:
    try:
        return RuntimeConfig.from_env()
    except ValueError as exc:
        raise ValueError(f"Invalid runtime configuration: {exc}") from exc


def _load_deployment_config() -> DeploymentConfig:
    try:
        return DeploymentConfig.from_env()
    except ValueError as exc:
        raise ValueError(f"Invalid deployment configuration: {exc}") from exc


def cmd_status(as_json: bool) -> int:
    config = _load_runtime_config()
    health = check_runtime(config)
    payload = {"command": "status", **asdict(health)}
    _emit(
        payload,
        as_json=as_json,
        human_lines=[
            f"Status: {health.status}",
            f"Model: {health.model_id or '-'}",
            f"Message: {health.message}",
        ],
    )
    return 0 if health.status == "healthy" else 1


def cmd_deploy(as_json: bool) -> int:
    runtime_config = _load_runtime_config()
    deployment_config = _load_deployment_config()
    result = DeploymentController(deployment_config).deploy(runtime_config)
    payload = {"command": "deploy", **asdict(result)}
    lines = [
        f"Status: {result.status}",
        f"PID: {result.pid if result.pid is not None else '-'}",
        (
            f"Startup duration: {result.startup_duration_seconds:.2f}s"
            if result.startup_duration_seconds is not None
            else "Startup duration: -"
        ),
        f"Log: {result.log_path or '-'}",
    ]
    if result.failure_reason:
        lines.append(f"Reason: {result.failure_reason}")
    _emit(payload, as_json=as_json, human_lines=lines)
    return 0 if result.status in {"ready", "already_running"} else 1


def cmd_stop(as_json: bool) -> int:
    deployment_config = _load_deployment_config()
    result = DeploymentController(deployment_config).stop()
    payload = {"command": "stop", **asdict(result)}
    lines = [
        f"Status: {result.status}",
        f"PID: {result.pid if result.pid is not None else '-'}",
        f"Log: {result.log_path or '-'}",
    ]
    if result.failure_reason:
        lines.append(f"Reason: {result.failure_reason}")
    _emit(payload, as_json=as_json, human_lines=lines)
    return 0 if result.status == "stopped" else 1


def cmd_smoke_test(as_json: bool) -> int:
    config = _load_runtime_config()
    report = run_smoke_test(config)
    payload = {"command": "smoke-test", **asdict(report)}
    lines = [
        f"Status: {report.status}",
        f"Model: {report.model_id}",
        f"Message: {report.message}",
    ]
    if report.latency_seconds is not None:
        lines.append(f"Latency: {report.latency_seconds:.3f}s")
    _emit(payload, as_json=as_json, human_lines=lines)
    return 0 if report.status == "passed" else 1


def cmd_benchmark(as_json: bool, runs: int | None) -> int:
    config = _load_runtime_config()
    report = run_benchmark(config, runs=runs)
    payload = {"command": "benchmark", **asdict(report)}
    lines = [
        f"Status: {report.status}",
        f"Model: {report.model_id}",
        f"Runs: {report.runs}",
        f"Message: {report.message}",
    ]
    if report.mean_latency_seconds is not None:
        lines.append(f"Mean latency: {report.mean_latency_seconds:.3f}s")
    if report.p95_latency_seconds is not None:
        lines.append(f"p95 latency: {report.p95_latency_seconds:.3f}s")
    _emit(payload, as_json=as_json, human_lines=lines)
    return 0 if report.status == "passed" else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "status":
            return cmd_status(args.json)
        if args.command == "deploy":
            return cmd_deploy(args.json)
        if args.command == "stop":
            return cmd_stop(args.json)
        if args.command == "smoke-test":
            return cmd_smoke_test(args.json)
        if args.command == "benchmark":
            return cmd_benchmark(args.json, args.runs)
    except ValueError as exc:
        payload = {"status": "failed", "failure_reason": str(exc)}
        _emit(payload, as_json=args.json, human_lines=[f"Error: {exc}"])
        return 2

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
