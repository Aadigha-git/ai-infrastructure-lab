import json
from dataclasses import asdict
from unittest.mock import MagicMock, patch

import pytest

from local_inference_platform.benchmark import BenchmarkReport
from local_inference_platform.cli import build_parser, main
from local_inference_platform.deployment import DeploymentResult
from local_inference_platform.runtime import HealthReport, SmokeTestReport
from tests.fakes import FakeRuntimeAdapter


def test_help_lists_commands():
    parser = build_parser()
    help_text = parser.format_help()

    for command in (
        "status",
        "deploy",
        "stop",
        "smoke-test",
        "benchmark",
        "metrics",
        "release",
    ):
        assert command in help_text

    with pytest.raises(SystemExit) as exc:
        main(["benchmark", "--help"])
    assert exc.value.code == 0


def _patch_platform_cli(adapter=None, observer=None):
    from local_inference_platform.config import load_config

    platform = load_config(profile="test", env={})
    return (
        patch("local_inference_platform.cli._load_platform_config", return_value=platform),
        patch(
            "local_inference_platform.cli._create_adapter",
            return_value=adapter or FakeRuntimeAdapter(),
        ),
        patch(
            "local_inference_platform.cli._create_observer",
            return_value=observer or MagicMock(),
        ),
    )


def test_status_healthy_human(capsys):
    adapter = FakeRuntimeAdapter(
        health_results=[HealthReport("healthy", "Runtime ready", "test-model")]
    )
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli(adapter=adapter)

    with platform_patch, adapter_patch, observer_patch:
        code = main(["status"])

    assert code == 0
    out = capsys.readouterr().out
    assert "Status: healthy" in out
    assert "Model: test-model" in out


def test_status_unhealthy_json(capsys):
    adapter = FakeRuntimeAdapter(health_results=[HealthReport("unreachable", "Connection refused")])
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli(adapter=adapter)

    with platform_patch, adapter_patch, observer_patch:
        code = main(["--json", "status"])

    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "status"
    assert payload["status"] == "unreachable"


def test_deploy_success(capsys):
    result = DeploymentResult(
        status="ready",
        pid=4242,
        startup_duration_seconds=1.25,
        log_path="logs/inference-server.log",
    )
    adapter = FakeRuntimeAdapter()
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli(adapter=adapter)

    with (
        platform_patch,
        adapter_patch,
        observer_patch,
        patch("local_inference_platform.cli.DeploymentController") as controller_cls,
    ):
        controller_cls.return_value.deploy.return_value = result
        code = main(["--json", "deploy"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"command": "deploy", **asdict(result)}


def test_deploy_failure(capsys):
    result = DeploymentResult(
        status="failed",
        pid=None,
        failure_reason="Port 8000 on 127.0.0.1 is already in use",
        log_path="logs/inference-server.log",
    )
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli()

    with (
        platform_patch,
        adapter_patch,
        observer_patch,
        patch("local_inference_platform.cli.DeploymentController") as controller_cls,
    ):
        controller_cls.return_value.deploy.return_value = result
        code = main(["deploy"])

    assert code == 1
    assert "already in use" in capsys.readouterr().out


def test_deploy_already_running_exits_zero(capsys):
    result = DeploymentResult(
        status="already_running",
        pid=99,
        failure_reason="Inference server is already running",
    )
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli()

    with (
        platform_patch,
        adapter_patch,
        observer_patch,
        patch("local_inference_platform.cli.DeploymentController") as controller_cls,
    ):
        controller_cls.return_value.deploy.return_value = result
        code = main(["--json", "deploy"])

    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "already_running"


def test_stop_success(capsys):
    result = DeploymentResult(status="stopped", pid=4242, log_path="logs/inference-server.log")
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli()

    with (
        platform_patch,
        adapter_patch,
        observer_patch,
        patch("local_inference_platform.cli.DeploymentController") as controller_cls,
    ):
        controller_cls.return_value.stop.return_value = result
        code = main(["--json", "stop"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "stopped"
    assert payload["pid"] == 4242


def test_stop_failure(capsys):
    result = DeploymentResult(
        status="failed",
        pid=4242,
        failure_reason="Failed to stop runtime: access denied",
    )
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli()

    with (
        platform_patch,
        adapter_patch,
        observer_patch,
        patch("local_inference_platform.cli.DeploymentController") as controller_cls,
    ):
        controller_cls.return_value.stop.return_value = result
        code = main(["stop"])

    assert code == 1
    assert "access denied" in capsys.readouterr().out


def test_smoke_test_passed(capsys):
    adapter = MagicMock()
    adapter.smoke_test.return_value = SmokeTestReport(
        status="passed",
        message="ok",
        model_id="test-model",
        latency_seconds=0.12,
    )
    adapter.validate.return_value = None
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli(adapter=adapter)

    with platform_patch, adapter_patch, observer_patch:
        code = main(["--json", "smoke-test"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "passed"
    assert payload["latency_seconds"] == 0.12


def test_smoke_test_unreachable(capsys):
    adapter = MagicMock()
    adapter.smoke_test.return_value = SmokeTestReport(
        status="unreachable",
        message="down",
        model_id="test-model",
    )
    adapter.validate.return_value = None
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli(adapter=adapter)

    with platform_patch, adapter_patch, observer_patch:
        code = main(["smoke-test"])

    assert code == 1
    assert "Status: unreachable" in capsys.readouterr().out


def test_benchmark_quick_passed(capsys):
    report = BenchmarkReport(
        status="passed",
        message="Completed 2 benchmark run(s)",
        model_id="test-model",
        runs=2,
        latencies_seconds=[0.1, 0.2],
        mean_latency_seconds=0.15,
        p95_latency_seconds=0.2,
    )
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli()

    with (
        platform_patch,
        adapter_patch,
        observer_patch,
        patch("local_inference_platform.cli.run_benchmark", return_value=report) as mock_run,
    ):
        code = main(["--json", "benchmark", "quick", "--runs", "2"])

    assert code == 0
    mock_run.assert_called_once()
    assert mock_run.call_args.kwargs["runs"] == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["mean_latency_seconds"] == 0.15
    assert payload["subcommand"] == "quick"


def test_benchmark_quick_failed(capsys):
    report = BenchmarkReport(
        status="failed",
        message="Inference endpoint returned HTTP 500",
        model_id="test-model",
        runs=3,
    )
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli()

    with (
        platform_patch,
        adapter_patch,
        observer_patch,
        patch("local_inference_platform.cli.run_benchmark", return_value=report),
    ):
        code = main(["benchmark", "quick"])

    assert code == 1
    assert "HTTP 500" in capsys.readouterr().out


def test_benchmark_compare_regression_exits_one(tmp_path, capsys):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text(
        json.dumps(
            {
                "status": "passed",
                "summary": {
                    "latency_p50_seconds": 1.0,
                    "latency_p95_seconds": 1.2,
                    "throughput_aggregate_median_tps": 100.0,
                },
            }
        ),
        encoding="utf-8",
    )
    candidate.write_text(
        json.dumps(
            {
                "status": "passed",
                "summary": {
                    "latency_p50_seconds": 2.0,
                    "latency_p95_seconds": 2.5,
                    "throughput_aggregate_median_tps": 40.0,
                },
            }
        ),
        encoding="utf-8",
    )

    code = main(
        [
            "--json",
            "benchmark",
            "compare",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
        ]
    )

    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "regression"


def test_invalid_platform_config_exits_two(monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_INFERENCE_TIMEOUT_SECONDS", "not-a-float")

    code = main(["--json", "status"])

    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "failed"
    assert "Invalid platform configuration" in payload["failure_reason"]


def test_invalid_runtime_port_exits_two(monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_INFERENCE_PORT", "not-an-int")

    code = main(["deploy"])

    assert code == 2
    assert "Invalid platform configuration" in capsys.readouterr().out


def test_invalid_readiness_timeout_exits_two(monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS", "not-a-float")

    code = main(["deploy"])

    assert code == 2
    assert "Invalid platform configuration" in capsys.readouterr().out


def test_missing_command_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_metrics_command_json(capsys, tmp_path):
    adapter = FakeRuntimeAdapter(
        health_results=[HealthReport("healthy", "Runtime ready", "test-model")]
    )
    from local_inference_platform.observability.collector import (
        MetricsCollector,
        ObservabilityConfig,
    )
    from local_inference_platform.observability.models import RuntimeServerMetrics

    observer = MetricsCollector(ObservabilityConfig(log_dir=tmp_path / "obs"))
    platform_patch, adapter_patch, observer_patch = _patch_platform_cli(
        adapter=adapter,
        observer=observer,
    )

    with (
        platform_patch,
        adapter_patch,
        observer_patch,
        patch(
            "local_inference_platform.observability.collector.collect_runtime_server_metrics",
            return_value=RuntimeServerMetrics(
                timestamp="t",
                available=False,
                source_url="http://127.0.0.1:8000/metrics",
                error="down",
            ),
        ),
    ):
        code = main(["--json", "metrics", "--history", "2"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "metrics"
    assert payload["health"]["status"] == "healthy"
    assert "application" in payload["snapshot"]
    assert "inference_server" in payload["snapshot"]
