import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from local_inference_platform.observability.collector import MetricsCollector, ObservabilityConfig
from local_inference_platform.observability.models import to_jsonable
from local_inference_platform.observability.runtime_metrics import (
    collect_runtime_server_metrics,
    extract_gpu_metrics,
    parse_prometheus_text,
)
from local_inference_platform.observability.system import collect_system_metrics
from local_inference_platform.runtime import HealthReport, SmokeTestReport


def test_parse_prometheus_and_gpu_extraction():
    text = """
# HELP vllm:num_requests_running Running
vllm:num_requests_running 2.0
vllm:kv_cache_usage_perc 0.25
metal_memory_used_bytes 1024
unrelated_metric 9
"""
    parsed = parse_prometheus_text(text)
    assert parsed["vllm:num_requests_running"] == 2.0
    assert extract_gpu_metrics(parsed) == {"metal_memory_used_bytes": 1024.0}


def test_collect_runtime_metrics_missing_endpoint():
    with patch(
        "local_inference_platform.observability.runtime_metrics.requests.get",
        side_effect=requests.ConnectionError("down"),
    ):
        sample = collect_runtime_server_metrics("http://127.0.0.1:8000")

    assert sample.available is False
    assert sample.metrics == {}
    assert sample.gpu_metrics == {}
    assert "Could not reach" in (sample.error or "")


def test_collect_runtime_metrics_no_recognized_names():
    response = MagicMock(status_code=200, text="custom_metric 1\n")
    with patch(
        "local_inference_platform.observability.runtime_metrics.requests.get",
        return_value=response,
    ):
        sample = collect_runtime_server_metrics("http://127.0.0.1:8000")

    assert sample.available is False
    assert "no recognized metric names" in (sample.error or "")


def test_collect_runtime_metrics_success_without_fabricating_gpu():
    response = MagicMock(
        status_code=200,
        text="vllm:num_requests_running 1\nvllm:generation_tokens_total 10\n",
    )
    with patch(
        "local_inference_platform.observability.runtime_metrics.requests.get",
        return_value=response,
    ):
        sample = collect_runtime_server_metrics("http://127.0.0.1:8000")

    assert sample.available is True
    assert sample.metrics["vllm:num_requests_running"] == 1.0
    assert sample.gpu_metrics == {}


def test_system_metrics_failure_is_soft():
    with patch(
        "local_inference_platform.observability.system.psutil.cpu_percent",
        side_effect=RuntimeError("cpu unavailable"),
    ):
        sample = collect_system_metrics()

    assert sample.cpu_percent is None
    assert sample.error == "cpu unavailable"


def test_collector_records_and_serializes(tmp_path: Path):
    collector = MetricsCollector(ObservabilityConfig(log_dir=tmp_path / "obs", history_limit=10))
    collector.record_lifecycle("deploy_ready", status="ready", pid=7, startup_duration_seconds=1.5)
    collector.record_health(HealthReport("healthy", "ok", "model-a"), startup_duration_seconds=1.5)
    collector.record_smoke_test(
        SmokeTestReport(
            status="passed",
            message="ok",
            model_id="model-a",
            latency_seconds=0.2,
            output_token_count=4,
            time_to_first_token_seconds=None,
        )
    )

    from local_inference_platform.observability.models import RuntimeServerMetrics

    with patch(
        "local_inference_platform.observability.collector.collect_runtime_server_metrics",
        return_value=RuntimeServerMetrics(
            timestamp="t",
            available=False,
            source_url="http://127.0.0.1:8000/metrics",
            error="missing",
        ),
    ):
        snapshot = collector.snapshot(base_url="http://127.0.0.1:8000")

    payload = snapshot.to_dict()
    assert payload["application"]["last_health"]["status"] == "healthy"
    assert payload["application"]["last_inference"]["throughput_tokens_per_second"] == 20.0
    assert payload["application"]["last_inference"]["time_to_first_token_seconds"] is None
    assert payload["inference_server"]["available"] is False
    assert "lifecycle" in payload["history"]

    history_lines = (
        (tmp_path / "obs" / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
    )
    assert len(history_lines) == 3
    assert json.loads(history_lines[0])["kind"] == "lifecycle"
    assert (tmp_path / "obs" / "platform.jsonl").exists()


def test_collector_snapshot_skips_runtime_without_base_url(tmp_path: Path):
    collector = MetricsCollector(ObservabilityConfig(log_dir=tmp_path / "obs"))
    snapshot = collector.snapshot(include_runtime=True)
    assert snapshot.inference_server["available"] is False
    assert "no base_url" in snapshot.inference_server["error"]


def test_collector_history_write_failure_is_soft(tmp_path: Path):
    collector = MetricsCollector(ObservabilityConfig(log_dir=tmp_path / "obs"))
    with patch("builtins.open", side_effect=OSError("disk full")):
        sample = collector.record_lifecycle("deploy_failed", status="failed")
    assert sample.event == "deploy_failed"


def test_observability_config_validate():
    with pytest.raises(ValueError, match="history_limit"):
        ObservabilityConfig(history_limit=0).validate()


def test_to_jsonable_nested():
    report = HealthReport("healthy", "ok", "m")
    assert to_jsonable({"health": report}) == {
        "health": {"status": "healthy", "message": "ok", "model_id": "m"}
    }
