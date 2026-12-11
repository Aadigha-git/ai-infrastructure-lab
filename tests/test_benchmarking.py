from datetime import UTC, datetime
from pathlib import Path

import pytest

from local_inference_platform.benchmarking.client import (
    CompletionOutcome,
    InfrastructureError,
    _detect_early_eos,
)
from local_inference_platform.benchmarking.compare import (
    RegressionThresholds,
    compare_benchmark_results,
)
from local_inference_platform.benchmarking.config import SCHEMA_VERSION, BenchmarkConfig
from local_inference_platform.benchmarking.export import (
    export_benchmark_result,
    load_benchmark_result,
)
from local_inference_platform.benchmarking.models import BenchmarkResult, BenchmarkSummary
from local_inference_platform.benchmarking.platform_info import collect_platform_info
from local_inference_platform.benchmarking.runner import BenchmarkRunner
from local_inference_platform.benchmarking.stats import percentile
from scripts.validate_benchmark_results import validate_file


def _outcome(
    latency: float,
    *,
    ttft: float | None = 0.05,
    output_tokens: int = 10,
    finish_reason: str | None = "length",
    early_eos: bool = False,
) -> CompletionOutcome:
    return CompletionOutcome(
        latency_seconds=latency,
        ttft_seconds=ttft,
        output_token_count=output_tokens,
        prompt_token_count=20,
        finish_reason=finish_reason,
        early_eos=early_eos,
    )


def test_percentile_deterministic():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([1.0], 0.95) == 1.0


def test_benchmark_config_validate_and_prompt_diversity():
    config = BenchmarkConfig(prompt_chars=64, seed=7, prompt_diversity=True)
    a = config.build_prompt(trial=1, request_index=0)
    b = config.build_prompt(trial=1, request_index=1)
    c = config.build_prompt(trial=1, request_index=0)
    assert len(a) == 64 and len(b) == 64
    assert a == c
    assert a != b
    assert "seed=7" in a and "div=" in a

    same = BenchmarkConfig(prompt_chars=40, seed=7, prompt_diversity=False).build_prompt()
    assert len(same) == 40
    assert "div=" not in same

    with pytest.raises(ValueError, match="concurrency"):
        BenchmarkConfig(concurrency=0).validate()


def test_runner_success_metadata_completeness(tmp_path: Path):
    latencies = iter([0.10, 0.20, 0.30, 0.40])
    clock_values = iter([10.0, 12.0, 20.0, 23.0, 30.0, 34.0])
    prompts: list[str] = []

    def request_fn(config, prompt, request_id):
        prompts.append(prompt)
        assert "seed=42" in prompt
        return _outcome(next(latencies), ttft=0.02, output_tokens=8)

    config = BenchmarkConfig(
        concurrency=2,
        trials=2,
        warmup_requests=0,
        prompt_chars=64,
        output_tokens=8,
        results_dir=tmp_path,
        stream=True,
        runtime_args=["vllm", "serve", "demo"],
        prompt_diversity=True,
    )
    result = BenchmarkRunner(
        config,
        request_fn=request_fn,
        version_fn=lambda base_url, timeout: "test-runtime-1.0",
        revision_fn=lambda *args: "rev-abc",
        clock=lambda: next(clock_values),
    ).run()

    assert result.status == "passed"
    assert result.schema_version == SCHEMA_VERSION
    assert result.runtime_version == "test-runtime-1.0"
    assert result.model_revision == "rev-abc"
    assert result.cache_policy["prefix_cache"] == "unverified"
    assert "do not assume it is disabled" in result.cache_policy["note"].lower()
    assert result.metric_provenance["latency_p50_seconds"] == "measured"
    assert result.metric_provenance["ttft_p50_seconds"] == "measured"
    assert result.platform["runtime_args"] == ["vllm", "serve", "demo"]
    assert "field_provenance" in result.platform
    assert result.summary.request_count == 4
    assert len({p for p in prompts}) == 4  # diverse prompts per request


def test_runner_warmup_excluded_from_summary():
    calls: list[str] = []
    clock_values = iter([1.0, 2.0])

    def request_fn(config, prompt, request_id):
        calls.append(request_id)
        return _outcome(0.1, output_tokens=5)

    config = BenchmarkConfig(concurrency=1, trials=1, warmup_requests=2, prompt_chars=32)
    result = BenchmarkRunner(
        config,
        request_fn=request_fn,
        version_fn=lambda *_: None,
        revision_fn=lambda *_: None,
        clock=lambda: next(clock_values),
    ).run()

    assert calls[:2] == ["warmup-0", "warmup-1"]
    assert result.summary.request_count == 1


def test_runner_infrastructure_error():
    def request_fn(config, prompt, request_id):
        raise InfrastructureError("connection refused")

    result = BenchmarkRunner(
        BenchmarkConfig(concurrency=1, trials=1, warmup_requests=0, prompt_chars=16),
        request_fn=request_fn,
        version_fn=lambda *_: None,
        revision_fn=lambda *_: None,
    ).run()

    assert result.status == "infrastructure_error"
    assert "connection refused" in (result.failure_reason or "")
    assert result.metric_provenance["latency_p50_seconds"] == "unavailable"


def test_runner_early_eos_is_tracked_not_fatal():
    clock_values = iter([1.0, 1.5])

    def request_fn(config, prompt, request_id):
        return _outcome(
            0.2,
            output_tokens=2,
            finish_reason="stop",
            early_eos=True,
            ttft=None,
        )

    result = BenchmarkRunner(
        BenchmarkConfig(
            concurrency=1,
            trials=1,
            warmup_requests=0,
            prompt_chars=16,
            output_tokens=8,
            ignore_eos=True,
            min_tokens=8,
            stream=False,
        ),
        request_fn=request_fn,
        version_fn=lambda *_: None,
        revision_fn=lambda *_: None,
        clock=lambda: next(clock_values),
    ).run()

    assert result.status == "passed"
    assert result.summary.early_eos_count == 1
    assert result.trials[0].requests[0].status == "early_eos"
    assert result.metric_provenance["ttft_p50_seconds"] == "unavailable"
    assert any("before the configured token target" in w for w in result.warnings)


def test_detect_early_eos_helper():
    config = BenchmarkConfig(output_tokens=16, min_tokens=16, ignore_eos=True)
    assert _detect_early_eos(config, finish_reason="stop", output_token_count=4) is True
    assert _detect_early_eos(config, finish_reason="length", output_token_count=16) is False


def test_runner_incomplete_trial_when_partial_failures():
    clock_values = iter([1.0, 2.0])
    calls = {"n": 0}

    def request_fn(config, prompt, request_id):
        calls["n"] += 1
        if request_id.endswith("-1"):
            raise RuntimeError("worker boom")
        return _outcome(0.1, output_tokens=8, ttft=None)

    result = BenchmarkRunner(
        BenchmarkConfig(
            concurrency=2,
            trials=1,
            warmup_requests=0,
            prompt_chars=16,
            output_tokens=8,
            stream=False,
        ),
        request_fn=request_fn,
        version_fn=lambda *_: None,
        revision_fn=lambda *_: None,
        clock=lambda: next(clock_values),
    ).run()

    assert result.status == "passed"
    assert result.summary.incomplete_trial_count == 1
    assert result.summary.request_count == 1
    assert result.trials[0].incomplete is True


def test_export_never_overwrites(tmp_path: Path):
    result = BenchmarkResult(
        status="passed",
        timestamp="t",
        config={},
        platform={},
        model_id="m",
        runtime_name="vllm-metal",
        runtime_version=None,
        summary=BenchmarkSummary(
            request_count=1,
            latency_p50_seconds=1.0,
            latency_p95_seconds=1.0,
            latency_mean_seconds=1.0,
            throughput_aggregate_median_tps=10.0,
            ttft_p50_seconds=None,
            ttft_p95_seconds=None,
            output_tokens_total=1,
        ),
        metric_provenance={"latency_p50_seconds": "synthetic"},
        cache_policy={"prefix_cache": "unverified"},
    )
    fixed = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    first = export_benchmark_result(result, tmp_path, timestamp=fixed)
    second = export_benchmark_result(result, tmp_path, timestamp=fixed)

    assert first.name == "benchmark_20260102T030405Z.json"
    assert second.name == "benchmark_20260102T030405Z_1.json"
    assert first.exists() and second.exists()
    assert load_benchmark_result(first)["model_id"] == "m"


def test_compare_detects_regression():
    baseline = {
        "status": "passed",
        "summary": {
            "latency_p50_seconds": 1.0,
            "latency_p95_seconds": 1.2,
            "throughput_aggregate_median_tps": 100.0,
        },
    }
    candidate = {
        "status": "passed",
        "summary": {
            "latency_p50_seconds": 1.5,
            "latency_p95_seconds": 1.3,
            "throughput_aggregate_median_tps": 70.0,
        },
    }

    comparison = compare_benchmark_results(
        baseline,
        candidate,
        RegressionThresholds(
            max_p50_latency_ratio=1.2,
            max_p95_latency_ratio=1.25,
            min_throughput_ratio=0.8,
        ),
    )

    assert comparison.status == "regression"
    assert any(not delta.passed for delta in comparison.deltas)


def test_compare_passes_within_thresholds():
    baseline = {
        "status": "passed",
        "summary": {
            "latency_p50_seconds": 1.0,
            "latency_p95_seconds": 1.2,
            "throughput_aggregate_median_tps": 100.0,
        },
    }
    candidate = {
        "status": "passed",
        "summary": {
            "latency_p50_seconds": 1.1,
            "latency_p95_seconds": 1.3,
            "throughput_aggregate_median_tps": 95.0,
        },
    }
    comparison = compare_benchmark_results(baseline, candidate)
    assert comparison.status == "passed"


def test_compare_rejects_incompatible_configurations():
    baseline = {
        "status": "passed",
        "schema_version": "1.1",
        "model_id": "a",
        "model_revision": "r1",
        "config": {
            "concurrency": 1,
            "prompt_chars": 32,
            "output_tokens": 8,
            "seed": 42,
            "ignore_eos": True,
            "prompt_diversity": True,
        },
        "summary": {"latency_p50_seconds": 1.0, "latency_p95_seconds": 1.0},
    }
    candidate = {
        "status": "passed",
        "schema_version": "1.1",
        "model_id": "a",
        "model_revision": "r1",
        "config": {
            "concurrency": 4,
            "prompt_chars": 32,
            "output_tokens": 8,
            "seed": 42,
            "ignore_eos": True,
            "prompt_diversity": True,
        },
        "summary": {"latency_p50_seconds": 1.0, "latency_p95_seconds": 1.0},
    }
    comparison = compare_benchmark_results(baseline, candidate)
    assert comparison.status == "invalid"
    assert "concurrency" in comparison.message

    candidate["config"]["concurrency"] = 1
    candidate["config"]["ignore_eos"] = False
    comparison = compare_benchmark_results(baseline, candidate)
    assert comparison.status == "invalid"
    assert "ignore_eos" in comparison.message


def test_compare_missing_metrics_is_invalid():
    baseline = {
        "status": "passed",
        "summary": {"latency_p50_seconds": 1.0, "latency_p95_seconds": 1.1},
    }
    candidate = {
        "status": "passed",
        "summary": {"latency_p50_seconds": 1.0},
    }
    comparison = compare_benchmark_results(baseline, candidate)
    assert comparison.status == "invalid"
    assert "missing" in comparison.message.lower()


def test_compare_infrastructure_error_distinct_from_regression():
    baseline = {"status": "passed", "summary": {"latency_p50_seconds": 1.0}}
    candidate = {
        "status": "infrastructure_error",
        "failure_reason": "down",
        "summary": {},
    }
    comparison = compare_benchmark_results(baseline, candidate)
    assert comparison.status == "infrastructure_error"


def test_compare_supports_historical_summary_shape():
    baseline = {
        "summary": {
            "latency_p50": 3.5,
            "latency_p95": 3.6,
            "generation_tps_median": 58.0,
        }
    }
    candidate = {
        "status": "passed",
        "summary": {
            "latency_p50_seconds": 3.4,
            "latency_p95_seconds": 3.5,
            "throughput_aggregate_median_tps": 60.0,
        },
    }
    comparison = compare_benchmark_results(baseline, candidate)
    assert comparison.status == "passed"


def test_platform_info_marks_unavailable_fields():
    info = collect_platform_info(runtime_args=[])
    assert info["field_provenance"]["python_version"] == "measured"
    assert info["field_provenance"]["runtime_args"] == "unavailable"
    assert "apple_chip" in info


def test_schema_fixtures_and_invalid_result_file(tmp_path: Path):
    assert validate_file(Path("tests/fixtures/benchmark_result.v1.json")) == []
    assert validate_file(Path("tests/fixtures/benchmark_result.v1_1.json")) == []

    bad = tmp_path / "bad.json"
    bad.write_text('{"schema_version":"1.1","status":"passed"}', encoding="utf-8")
    errors = validate_file(bad)
    assert errors
    assert any("missing required field" in err for err in errors)
