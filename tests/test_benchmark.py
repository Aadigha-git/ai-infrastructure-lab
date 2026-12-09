from unittest.mock import MagicMock, patch

from local_inference_platform.benchmark import run_benchmark
from local_inference_platform.runtime import RuntimeConfig


@patch("local_inference_platform.benchmark.requests.post")
def test_run_benchmark_passed(mock_post):
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "choices": [{"message": {"content": "inference-ok"}}],
    }
    mock_post.return_value = response

    report = run_benchmark(RuntimeConfig(expected_model="test-model"), runs=2)

    assert report.status == "passed"
    assert report.runs == 2
    assert len(report.latencies_seconds) == 2
    assert report.mean_latency_seconds is not None


@patch("local_inference_platform.benchmark.requests.post")
def test_run_benchmark_unreachable(mock_post):
    import requests

    mock_post.side_effect = requests.ConnectionError("boom")

    report = run_benchmark(RuntimeConfig(), runs=1)

    assert report.status == "unreachable"
    assert report.latencies_seconds == []
