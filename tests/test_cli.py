import json
from dataclasses import asdict
from unittest.mock import patch

import pytest

from local_inference_platform.benchmark import BenchmarkReport
from local_inference_platform.cli import build_parser, main
from local_inference_platform.deployment import DeploymentResult
from local_inference_platform.runtime import HealthReport, SmokeTestReport


def test_help_lists_commands():
    parser = build_parser()
    help_text = parser.format_help()

    for command in ("status", "deploy", "stop", "smoke-test", "benchmark"):
        assert command in help_text


def test_status_healthy_human(capsys):
    health = HealthReport("healthy", "Runtime ready", "test-model")

    with patch("local_inference_platform.cli.check_runtime", return_value=health):
        code = main(["status"])

    assert code == 0
    out = capsys.readouterr().out
    assert "Status: healthy" in out
    assert "Model: test-model" in out


def test_status_unhealthy_json(capsys):
    health = HealthReport("unreachable", "Connection refused")

    with patch("local_inference_platform.cli.check_runtime", return_value=health):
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

    with patch("local_inference_platform.cli.DeploymentController") as controller_cls:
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

    with patch("local_inference_platform.cli.DeploymentController") as controller_cls:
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

    with patch("local_inference_platform.cli.DeploymentController") as controller_cls:
        controller_cls.return_value.deploy.return_value = result
        code = main(["--json", "deploy"])

    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "already_running"


def test_stop_success(capsys):
    result = DeploymentResult(status="stopped", pid=4242, log_path="logs/inference-server.log")

    with patch("local_inference_platform.cli.DeploymentController") as controller_cls:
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
        failure_reason="Failed to stop process 4242: access denied",
    )

    with patch("local_inference_platform.cli.DeploymentController") as controller_cls:
        controller_cls.return_value.stop.return_value = result
        code = main(["stop"])

    assert code == 1
    assert "access denied" in capsys.readouterr().out


def test_smoke_test_passed(capsys):
    report = SmokeTestReport(
        status="passed",
        message="ok",
        model_id="test-model",
        latency_seconds=0.12,
    )

    with patch("local_inference_platform.cli.run_smoke_test", return_value=report):
        code = main(["--json", "smoke-test"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "passed"
    assert payload["latency_seconds"] == 0.12


def test_smoke_test_unreachable(capsys):
    report = SmokeTestReport(
        status="unreachable",
        message="down",
        model_id="test-model",
    )

    with patch("local_inference_platform.cli.run_smoke_test", return_value=report):
        code = main(["smoke-test"])

    assert code == 1
    assert "Status: unreachable" in capsys.readouterr().out


def test_benchmark_passed(capsys):
    report = BenchmarkReport(
        status="passed",
        message="Completed 2 benchmark run(s)",
        model_id="test-model",
        runs=2,
        latencies_seconds=[0.1, 0.2],
        mean_latency_seconds=0.15,
        p95_latency_seconds=0.2,
    )

    with patch("local_inference_platform.cli.run_benchmark", return_value=report) as mock_run:
        code = main(["--json", "benchmark", "--runs", "2"])

    assert code == 0
    mock_run.assert_called_once()
    assert mock_run.call_args.kwargs["runs"] == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["mean_latency_seconds"] == 0.15


def test_benchmark_failed(capsys):
    report = BenchmarkReport(
        status="failed",
        message="Inference endpoint returned HTTP 500",
        model_id="test-model",
        runs=3,
    )

    with patch("local_inference_platform.cli.run_benchmark", return_value=report):
        code = main(["benchmark"])

    assert code == 1
    assert "HTTP 500" in capsys.readouterr().out


def test_invalid_runtime_config_exits_two(monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_INFERENCE_TIMEOUT_SECONDS", "not-a-float")

    code = main(["--json", "status"])

    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "failed"
    assert "Invalid runtime configuration" in payload["failure_reason"]


def test_invalid_deployment_config_exits_two(monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_INFERENCE_PORT", "not-an-int")

    code = main(["deploy"])

    assert code == 2
    assert "Invalid deployment configuration" in capsys.readouterr().out


def test_missing_command_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
