from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from local_inference_platform.adapters.factory import create_runtime_adapter
from local_inference_platform.benchmark import run_benchmark
from local_inference_platform.benchmarking import (
    BenchmarkConfig,
    BenchmarkRunner,
    ExperimentManifest,
    RegressionThresholds,
    compare_benchmark_results,
    export_benchmark_result,
    export_experiment_report,
    run_experiment,
)
from local_inference_platform.benchmarking.export import load_benchmark_result
from local_inference_platform.config import PlatformConfig, load_config
from local_inference_platform.deployment import DeploymentConfig, DeploymentController
from local_inference_platform.observability import MetricsCollector
from local_inference_platform.observability.collector import ObservabilityConfig
from local_inference_platform.runtime import RuntimeConfig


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
        help="Benchmark and performance validation commands.",
    )
    bench_sub = benchmark.add_subparsers(dest="benchmark_command", required=True)

    quick = bench_sub.add_parser(
        "quick",
        help="Run a short sequential latency probe (legacy-compatible).",
    )
    quick.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Number of benchmark requests (default: LOCAL_INFERENCE_BENCHMARK_RUNS or 3).",
    )

    run = bench_sub.add_parser(
        "run",
        help="Run a reproducible concurrency/latency benchmark and export JSON.",
    )
    run.add_argument("--concurrency", type=int, default=None)
    run.add_argument("--trials", type=int, default=None)
    run.add_argument("--warmup", type=int, default=None)
    run.add_argument("--prompt-chars", type=int, default=None)
    run.add_argument("--output-tokens", type=int, default=None)
    run.add_argument("--timeout-seconds", type=float, default=None)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--stream", action=argparse.BooleanOptionalAction, default=None)
    run.add_argument("--results-dir", type=Path, default=None)

    compare = bench_sub.add_parser(
        "compare",
        help="Compare a candidate benchmark JSON against a baseline.",
    )
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--max-p50-ratio", type=float, default=None)
    compare.add_argument("--max-p95-ratio", type=float, default=None)
    compare.add_argument("--min-throughput-ratio", type=float, default=None)

    experiment = bench_sub.add_parser(
        "experiment",
        help="Run a comparative experiment across runtimes from a JSON manifest.",
    )
    experiment.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Experiment manifest JSON (shared workload + runtime arms).",
    )
    experiment.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory for raw schema-1.1 arm exports (default: results/benchmarks).",
    )
    experiment.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports") / "experiments",
        help="Directory for experiment JSON + Markdown reports.",
    )
    experiment.add_argument(
        "--synthetic",
        action="store_true",
        help="Mark outputs as synthetic (for fixtures/tests only; not live evidence).",
    )

    metrics = subparsers.add_parser(
        "metrics",
        help="Inspect platform health and recent observability metrics.",
    )
    metrics.add_argument(
        "--history",
        type=int,
        default=5,
        help="How many recent history rows to show in human output (default: 5).",
    )

    release = subparsers.add_parser(
        "release",
        help="Release metadata and deployment validation commands.",
    )
    release_sub = release.add_subparsers(dest="release_command", required=True)

    manifest = release_sub.add_parser(
        "manifest",
        help="Write a release manifest JSON (version, commit, platform, timestamp).",
    )
    manifest.add_argument(
        "--output",
        type=Path,
        default=Path("reports/release-manifest.json"),
        help="Output path for the release manifest.",
    )

    validate_deploy = release_sub.add_parser(
        "validate-deployment",
        help=(
            "Deploy, require healthy readiness + passing smoke test, then clean up. "
            "Exits non-zero unless both checks pass."
        ),
    )
    validate_deploy.add_argument(
        "--output",
        type=Path,
        default=Path("reports/deployment-validation-report.json"),
        help="Output path for the deployment validation report.",
    )
    validate_deploy.add_argument(
        "--keep-running",
        action="store_true",
        help="Do not stop the runtime after validation (default: always clean up).",
    )

    return parser


def _emit(payload: dict[str, Any], *, as_json: bool, human_lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print("\n".join(human_lines))


def _load_platform_config() -> PlatformConfig:
    try:
        return load_config()
    except ValueError as exc:
        raise ValueError(f"Invalid platform configuration: {exc}") from exc


def _create_adapter(platform: PlatformConfig):
    try:
        adapter = create_runtime_adapter(platform)
        adapter.validate()
        return adapter
    except ValueError as exc:
        raise ValueError(f"Invalid runtime configuration: {exc}") from exc


def _create_observer(platform: PlatformConfig) -> MetricsCollector:
    try:
        return MetricsCollector(ObservabilityConfig.from_platform(platform))
    except ValueError as exc:
        raise ValueError(f"Invalid observability configuration: {exc}") from exc


def _create_observer_optional(platform: PlatformConfig) -> MetricsCollector | None:
    """Best-effort observer so corrupt history cannot block stop/deploy cleanup."""
    try:
        return _create_observer(platform)
    except Exception:  # noqa: BLE001
        return None


def cmd_status(as_json: bool) -> int:
    platform = _load_platform_config()
    adapter = _create_adapter(platform)
    observer = _create_observer(platform)
    health = adapter.health_check()
    observer.record_health(health)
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
    platform = _load_platform_config()
    adapter = _create_adapter(platform)
    observer = _create_observer(platform)
    result = DeploymentController(
        adapter,
        DeploymentConfig.from_platform(platform),
        observer=observer,
    ).deploy()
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
    if result.runtime_version:
        lines.append(f"Runtime version: {result.runtime_version}")
    if result.failure_reason:
        lines.append(f"Reason: {result.failure_reason}")
    _emit(payload, as_json=as_json, human_lines=lines)
    return 0 if result.status in {"ready", "already_running"} else 1


def cmd_stop(as_json: bool) -> int:
    platform = _load_platform_config()
    adapter = _create_adapter(platform)
    observer = _create_observer_optional(platform)
    result = DeploymentController(
        adapter,
        DeploymentConfig.from_platform(platform),
        observer=observer,
    ).stop()
    payload = {"command": "stop", **asdict(result)}
    lines = [
        f"Status: {result.status}",
        f"PID: {result.pid if result.pid is not None else '-'}",
        f"Log: {result.log_path or '-'}",
    ]
    if result.failure_reason:
        lines.append(f"Reason: {result.failure_reason}")
    _emit(payload, as_json=as_json, human_lines=lines)
    return 0 if result.status in {"stopped", "not_running"} else 1


def cmd_smoke_test(as_json: bool) -> int:
    platform = _load_platform_config()
    adapter = _create_adapter(platform)
    observer = _create_observer(platform)
    report = adapter.smoke_test()
    observer.record_smoke_test(report)
    payload = {"command": "smoke-test", **asdict(report)}
    lines = [
        f"Status: {report.status}",
        f"Model: {report.model_id}",
        f"Message: {report.message}",
    ]
    if report.latency_seconds is not None:
        lines.append(f"Latency: {report.latency_seconds:.3f}s")
    if report.output_token_count is not None:
        lines.append(f"Output tokens: {report.output_token_count}")
    _emit(payload, as_json=as_json, human_lines=lines)
    return 0 if report.status == "passed" else 1


def cmd_benchmark_quick(as_json: bool, runs: int | None) -> int:
    platform = _load_platform_config()
    config = RuntimeConfig.from_platform(platform)
    config.validate()
    observer = _create_observer(platform)
    report = run_benchmark(
        config,
        runs=runs if runs is not None else platform.quick_benchmark_runs,
    )
    for latency in report.latencies_seconds:
        observer.record_inference(
            source="benchmark",
            latency_seconds=latency,
            status=report.status,
            model_id=report.model_id,
        )
    payload = {"command": "benchmark", "subcommand": "quick", **asdict(report)}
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


def cmd_benchmark_run(as_json: bool, args: argparse.Namespace) -> int:
    platform = _load_platform_config()
    try:
        config = BenchmarkConfig.from_platform(platform)
        if args.concurrency is not None:
            config.concurrency = args.concurrency
        if args.trials is not None:
            config.trials = args.trials
        if args.warmup is not None:
            config.warmup_requests = args.warmup
        if args.prompt_chars is not None:
            config.prompt_chars = args.prompt_chars
        if args.output_tokens is not None:
            config.output_tokens = args.output_tokens
        if args.timeout_seconds is not None:
            config.timeout_seconds = args.timeout_seconds
        if args.seed is not None:
            config.seed = args.seed
        if args.stream is not None:
            config.stream = args.stream
        if args.results_dir is not None:
            config.results_dir = args.results_dir
        config.validate()
    except ValueError as exc:
        raise ValueError(f"Invalid benchmark configuration: {exc}") from exc

    observer = _create_observer(platform)
    result = BenchmarkRunner(config).run()
    output_path = export_benchmark_result(result, config.results_dir)

    if result.status == "passed":
        for trial in result.trials:
            for request in trial.requests:
                observer.record_inference(
                    source="benchmark-run",
                    latency_seconds=request.latency_seconds,
                    time_to_first_token_seconds=request.ttft_seconds,
                    output_token_count=request.output_token_count,
                    status=request.status,
                    model_id=result.model_id,
                )

    payload = {
        "command": "benchmark",
        "subcommand": "run",
        "output_path": str(output_path),
        "result": result.to_dict(),
    }
    summary = result.summary
    lines = [
        f"Status: {result.status}",
        f"Model: {result.model_id}",
        f"Runtime: {result.runtime_name} ({result.runtime_version or 'version unknown'})",
        f"Output: {output_path}",
    ]
    if result.failure_reason:
        lines.append(f"Reason: {result.failure_reason}")
    if summary.latency_p50_seconds is not None:
        lines.append(f"Latency p50: {summary.latency_p50_seconds:.3f}s")
    if summary.latency_p95_seconds is not None:
        lines.append(f"Latency p95: {summary.latency_p95_seconds:.3f}s")
    if summary.throughput_aggregate_median_tps is not None:
        lines.append(f"Throughput median: {summary.throughput_aggregate_median_tps:.2f} tok/s")
    if summary.ttft_p50_seconds is not None:
        lines.append(f"TTFT p50: {summary.ttft_p50_seconds:.3f}s")
    _emit(payload, as_json=as_json, human_lines=lines)

    if result.status == "infrastructure_error":
        return 2
    return 0 if result.status == "passed" else 1


def cmd_benchmark_experiment(as_json: bool, args: argparse.Namespace) -> int:
    try:
        manifest = ExperimentManifest.load(args.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid experiment manifest: {exc}") from exc

    measurement_kind = "synthetic" if args.synthetic else "measured"
    report = run_experiment(
        manifest,
        results_dir=args.results_dir,
        report_dir=args.report_dir,
        measurement_kind=measurement_kind,
        export_raw=not args.synthetic,
    )
    json_path, md_path = export_experiment_report(report, Path(args.report_dir))
    payload = {
        "command": "benchmark",
        "subcommand": "experiment",
        "json_report": str(json_path),
        "markdown_report": str(md_path),
        "comparable": report.compatibility.get("comparable"),
        "measurement_kind": report.measurement_kind,
        "interpretation": report.interpretation,
        "report": report.to_dict(),
    }
    lines = [
        f"Experiment: {manifest.name}",
        f"Measurement kind: {report.measurement_kind}",
        f"Comparable: {report.compatibility.get('comparable')}",
        f"JSON report: {json_path}",
        f"Markdown report: {md_path}",
        report.interpretation,
    ]
    _emit(payload, as_json=as_json, human_lines=lines)
    if report.measurement_kind == "synthetic":
        return 0
    if not report.compatibility.get("comparable"):
        return 1
    return 0


def cmd_benchmark_compare(as_json: bool, args: argparse.Namespace) -> int:
    try:
        platform = _load_platform_config()
        thresholds = RegressionThresholds.from_platform(platform)
        if args.max_p50_ratio is not None:
            thresholds.max_p50_latency_ratio = args.max_p50_ratio
        if args.max_p95_ratio is not None:
            thresholds.max_p95_latency_ratio = args.max_p95_ratio
        if args.min_throughput_ratio is not None:
            thresholds.min_throughput_ratio = args.min_throughput_ratio
        thresholds.validate()
        baseline = load_benchmark_result(args.baseline)
        candidate = load_benchmark_result(args.candidate)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid benchmark comparison input: {exc}") from exc

    comparison = compare_benchmark_results(
        baseline,
        candidate,
        thresholds,
        baseline_path=str(args.baseline),
        candidate_path=str(args.candidate),
    )
    payload = {"command": "benchmark", "subcommand": "compare", **comparison.to_dict()}
    lines = [
        f"Status: {comparison.status}",
        f"Message: {comparison.message}",
    ]
    for delta in comparison.deltas:
        lines.append(
            f"{delta.metric}: baseline={delta.baseline} candidate={delta.candidate} "
            f"{delta.detail} passed={delta.passed}"
        )
    _emit(payload, as_json=as_json, human_lines=lines)

    if comparison.status == "passed":
        return 0
    if comparison.status == "regression":
        return 1
    return 2


def cmd_metrics(as_json: bool, history: int) -> int:
    platform = _load_platform_config()
    observer = _create_observer(platform)
    health = None
    health_error = None
    try:
        adapter = _create_adapter(platform)
        health = adapter.health_check()
        observer.record_health(health)
    except ValueError as exc:
        health_error = str(exc)

    snapshot = observer.snapshot(base_url=platform.base_url, include_runtime=True)
    payload = {
        "command": "metrics",
        "health": asdict(health)
        if health is not None
        else {"status": "unavailable", "message": health_error},
        "snapshot": snapshot.to_dict(),
    }

    recent_lifecycle = snapshot.history["lifecycle"][-history:]
    recent_health = snapshot.history["health"][-history:]
    recent_inference = snapshot.history["inference"][-history:]
    system = snapshot.application.get("system", {})
    server = snapshot.inference_server

    lines = [
        f"Health: {payload['health'].get('status', 'unavailable')}",
        f"CPU: {system.get('cpu_percent', '-')}%",
        f"Memory: {system.get('memory_percent', '-')}%",
        (
            "Inference server metrics: available"
            if server.get("available")
            else f"Inference server metrics: unavailable ({server.get('error', 'n/a')})"
        ),
        f"GPU/Metal metrics: {server.get('gpu_metrics') or '{}'}",
        f"Recent lifecycle ({len(recent_lifecycle)}):",
    ]
    for item in recent_lifecycle:
        lines.append(f"  - {item.get('timestamp')} {item.get('event')} ({item.get('status')})")
    lines.append(f"Recent health ({len(recent_health)}):")
    for item in recent_health:
        lines.append(f"  - {item.get('timestamp')} {item.get('status')}")
    lines.append(f"Recent inference ({len(recent_inference)}):")
    for item in recent_inference:
        latency = item.get("latency_seconds")
        latency_text = f"{latency:.3f}s" if isinstance(latency, (int, float)) else "-"
        lines.append(f"  - {item.get('timestamp')} {item.get('source')} latency={latency_text}")

    _emit(payload, as_json=as_json, human_lines=lines)
    if health is None:
        return 1
    return 0 if health.status == "healthy" else 1


def cmd_release_manifest(as_json: bool, output: Path) -> int:
    from local_inference_platform.release import write_release_manifest

    manifest = write_release_manifest(output)
    payload = {"command": "release manifest", **manifest.to_dict(), "output": str(output)}
    _emit(
        payload,
        as_json=as_json,
        human_lines=[
            f"Wrote release manifest: {output}",
            f"Package version: {manifest.package_version}",
            f"Git commit: {manifest.git_commit}",
            f"Python: {manifest.python_version}",
            f"Platform: {manifest.platform}",
            f"Build timestamp: {manifest.build_timestamp}",
        ],
    )
    return 0


def cmd_release_validate_deployment(as_json: bool, output: Path, keep_running: bool) -> int:
    from local_inference_platform.release import (
        validate_deployment,
        write_deployment_validation_report,
    )

    platform = _load_platform_config()
    adapter = _create_adapter(platform)
    controller = DeploymentController(
        adapter,
        DeploymentConfig.from_platform(platform),
        observer=_create_observer(platform),
    )
    report = validate_deployment(adapter, controller, stop_after=not keep_running)
    write_deployment_validation_report(output, report)
    payload = {
        "command": "release validate-deployment",
        "output": str(output),
        **report.to_dict(),
    }
    lines = [
        f"Success: {report.success}",
        f"Runtime: {report.runtime_identity}",
        f"Model: {report.model_identity or '-'}",
        (
            f"Startup duration: {report.startup_duration_seconds:.2f}s"
            if report.startup_duration_seconds is not None
            else "Startup duration: -"
        ),
        f"Health: {report.health_status}",
        f"Smoke test: {report.smoke_test_result}",
        f"Cleaned up: {report.cleaned_up}",
        f"Report: {output}",
    ]
    if report.failure_reason:
        lines.append(f"Reason: {report.failure_reason}")
    _emit(payload, as_json=as_json, human_lines=lines)
    return 0 if report.success else 1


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
            if args.benchmark_command == "quick":
                return cmd_benchmark_quick(args.json, args.runs)
            if args.benchmark_command == "run":
                return cmd_benchmark_run(args.json, args)
            if args.benchmark_command == "compare":
                return cmd_benchmark_compare(args.json, args)
            if args.benchmark_command == "experiment":
                return cmd_benchmark_experiment(args.json, args)
            parser.error(f"Unknown benchmark command: {args.benchmark_command}")
        if args.command == "metrics":
            return cmd_metrics(args.json, args.history)
        if args.command == "release":
            if args.release_command == "manifest":
                return cmd_release_manifest(args.json, args.output)
            if args.release_command == "validate-deployment":
                return cmd_release_validate_deployment(
                    args.json,
                    args.output,
                    args.keep_running,
                )
            parser.error(f"Unknown release command: {args.release_command}")
    except ValueError as exc:
        payload = {"status": "failed", "failure_reason": str(exc)}
        _emit(payload, as_json=args.json, human_lines=[f"Error: {exc}"])
        return 2

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
