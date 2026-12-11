from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from local_inference_platform.benchmarking.client import (
    InfrastructureError,
    RequestFn,
    discover_model_revision,
    discover_runtime_version,
    openai_completion_request,
    outcome_to_request_result,
)
from local_inference_platform.benchmarking.config import SCHEMA_VERSION, BenchmarkConfig
from local_inference_platform.benchmarking.models import (
    BenchmarkResult,
    BenchmarkSummary,
    MetricProvenance,
    RequestResult,
    TrialResult,
)
from local_inference_platform.benchmarking.platform_info import collect_platform_info
from local_inference_platform.benchmarking.stats import median, percentile


class BenchmarkRunner:
    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        request_fn: RequestFn | None = None,
        version_fn=None,
        revision_fn=None,
        clock=time.perf_counter,
    ):
        self.config = config
        self.request_fn = request_fn or openai_completion_request
        self.version_fn = version_fn or discover_runtime_version
        self.revision_fn = revision_fn or discover_model_revision
        self.clock = clock

    def run(self) -> BenchmarkResult:
        self.config.validate()
        timestamp = datetime.now(UTC).isoformat()
        platform = collect_platform_info(runtime_args=self.config.runtime_args)
        cache_policy = self.config.cache_policy()
        warnings: list[str] = []

        try:
            runtime_version = self.version_fn(
                self.config.base_url,
                min(self.config.timeout_seconds, 5.0),
            )
        except Exception:  # noqa: BLE001
            runtime_version = None

        model_revision = self.config.model_revision
        if model_revision is None:
            try:
                model_revision = self.revision_fn(
                    self.config.base_url,
                    self.config.model,
                    min(self.config.timeout_seconds, 5.0),
                )
            except Exception:  # noqa: BLE001
                model_revision = None

        try:
            self._warmup()
            trials = [
                self._run_trial(trial_number) for trial_number in range(1, self.config.trials + 1)
            ]
        except InfrastructureError as exc:
            return self._empty_result(
                status="infrastructure_error",
                timestamp=timestamp,
                platform=platform,
                runtime_version=runtime_version,
                model_revision=model_revision,
                cache_policy=cache_policy,
                failure_reason=str(exc),
                warnings=warnings,
            )
        except Exception as exc:  # noqa: BLE001
            return self._empty_result(
                status="failed",
                timestamp=timestamp,
                platform=platform,
                runtime_version=runtime_version,
                model_revision=model_revision,
                cache_policy=cache_policy,
                failure_reason=str(exc),
                warnings=warnings,
            )

        summary, provenance = self._summarize(trials)
        if summary.early_eos_count:
            warnings.append(
                f"{summary.early_eos_count} request(s) ended before the configured token target"
            )
        if summary.incomplete_trial_count:
            warnings.append(f"{summary.incomplete_trial_count} incomplete trial(s)")

        if summary.request_count == 0:
            status = "incomplete"
            failure_reason = "No successful measured requests remained after trial filtering"
        else:
            # Partial trials still yield measured metrics; surface via warnings.
            status = "passed"
            failure_reason = None

        return BenchmarkResult(
            status=status,
            timestamp=timestamp,
            config=self.config.to_dict(),
            platform=platform,
            model_id=self.config.model,
            runtime_name=self.config.runtime_name,
            runtime_version=runtime_version,
            summary=summary,
            trials=trials,
            failure_reason=failure_reason,
            schema_version=SCHEMA_VERSION,
            model_revision=model_revision,
            cache_policy=cache_policy,
            metric_provenance=provenance,
            warnings=warnings,
        )

    def _empty_result(
        self,
        *,
        status: str,
        timestamp: str,
        platform: dict[str, Any],
        runtime_version: str | None,
        model_revision: str | None,
        cache_policy: dict[str, Any],
        failure_reason: str,
        warnings: list[str],
    ) -> BenchmarkResult:
        summary = BenchmarkSummary(
            request_count=0,
            latency_p50_seconds=None,
            latency_p95_seconds=None,
            latency_mean_seconds=None,
            throughput_aggregate_median_tps=None,
            ttft_p50_seconds=None,
            ttft_p95_seconds=None,
            output_tokens_total=None,
        )
        provenance = {
            key: "unavailable"
            for key in (
                "latency_p50_seconds",
                "latency_p95_seconds",
                "latency_mean_seconds",
                "throughput_aggregate_median_tps",
                "ttft_p50_seconds",
                "ttft_p95_seconds",
                "output_tokens_total",
            )
        }
        return BenchmarkResult(
            status=status,  # type: ignore[arg-type]
            timestamp=timestamp,
            config=self.config.to_dict(),
            platform=platform,
            model_id=self.config.model,
            runtime_name=self.config.runtime_name,
            runtime_version=runtime_version,
            summary=summary,
            trials=[],
            failure_reason=failure_reason,
            schema_version=SCHEMA_VERSION,
            model_revision=model_revision,
            cache_policy=cache_policy,
            metric_provenance=provenance,  # type: ignore[arg-type]
            warnings=warnings,
        )

    def _warmup(self) -> None:
        for index in range(self.config.warmup_requests):
            prompt = self.config.build_prompt(trial=0, request_index=-(index + 1))
            self.request_fn(self.config, prompt, f"warmup-{index}")

    def _run_trial(self, trial: int) -> TrialResult:
        start_marker: list[float] = []
        barrier = threading.Barrier(
            self.config.concurrency,
            action=lambda: start_marker.append(self.clock()),
        )

        def worker(request_index: int) -> RequestResult:
            barrier.wait(timeout=self.config.timeout_seconds)
            request_id = f"{trial}-{request_index}"
            prompt = self.config.build_prompt(trial=trial, request_index=request_index)
            try:
                outcome = self.request_fn(self.config, prompt, request_id)
                return outcome_to_request_result(outcome, request_id=request_id, trial=trial)
            except InfrastructureError as exc:
                return RequestResult(
                    request_id=request_id,
                    trial=trial,
                    latency_seconds=None,
                    status="infrastructure_error",
                    error=str(exc),
                )
            except Exception as exc:  # noqa: BLE001
                return RequestResult(
                    request_id=request_id,
                    trial=trial,
                    latency_seconds=None,
                    status="failed",
                    error=str(exc),
                )

        with ThreadPoolExecutor(max_workers=self.config.concurrency) as executor:
            futures = [
                executor.submit(worker, request_index)
                for request_index in range(self.config.concurrency)
            ]
            requests = [future.result() for future in futures]

        if any(item.status == "infrastructure_error" for item in requests):
            errors = [item.error for item in requests if item.error]
            raise InfrastructureError(errors[0] if errors else "Infrastructure error during trial")

        measured = [item for item in requests if item.status in {"ok", "early_eos"}]
        incomplete = len(measured) < self.config.concurrency
        if not measured:
            errors = [item.error for item in requests if item.error]
            raise RuntimeError(errors[0] if errors else "Benchmark request failed")

        wall_seconds = self.clock() - start_marker[0]
        total_tokens = sum(item.output_token_count or 0 for item in measured)
        aggregate = (total_tokens / wall_seconds) if wall_seconds > 0 and total_tokens > 0 else None
        return TrialResult(
            trial=trial,
            wall_seconds=wall_seconds,
            aggregate_throughput_tps=aggregate,
            requests=requests,
            incomplete=incomplete,
        )

    def _summarize(
        self, trials: list[TrialResult]
    ) -> tuple[BenchmarkSummary, dict[str, MetricProvenance]]:
        measured_requests = [
            request
            for trial in trials
            for request in trial.requests
            if request.status in {"ok", "early_eos"} and request.latency_seconds is not None
        ]
        latencies = [
            request.latency_seconds
            for request in measured_requests
            if request.latency_seconds is not None
        ]
        ttfts = [
            request.ttft_seconds
            for request in measured_requests
            if request.ttft_seconds is not None
        ]
        aggregates = [
            trial.aggregate_throughput_tps
            for trial in trials
            if trial.aggregate_throughput_tps is not None and not trial.incomplete
        ]
        # Include incomplete-trial aggregates only when no complete trials exist.
        if not aggregates:
            aggregates = [
                trial.aggregate_throughput_tps
                for trial in trials
                if trial.aggregate_throughput_tps is not None
            ]
        output_tokens = [
            request.output_token_count
            for request in measured_requests
            if request.output_token_count is not None
        ]
        early_eos_count = sum(1 for request in measured_requests if request.early_eos)
        incomplete_trial_count = sum(1 for trial in trials if trial.incomplete)

        summary = BenchmarkSummary(
            request_count=len(latencies),
            latency_p50_seconds=percentile(latencies, 0.50) if latencies else None,
            latency_p95_seconds=percentile(latencies, 0.95) if latencies else None,
            latency_mean_seconds=(sum(latencies) / len(latencies)) if latencies else None,
            throughput_aggregate_median_tps=median(aggregates) if aggregates else None,
            ttft_p50_seconds=percentile(ttfts, 0.50) if ttfts else None,
            ttft_p95_seconds=percentile(ttfts, 0.95) if ttfts else None,
            output_tokens_total=sum(output_tokens) if output_tokens else None,
            early_eos_count=early_eos_count,
            incomplete_trial_count=incomplete_trial_count,
        )

        def prov(value: Any) -> MetricProvenance:
            return "measured" if value is not None else "unavailable"

        provenance: dict[str, MetricProvenance] = {
            "latency_p50_seconds": prov(summary.latency_p50_seconds),
            "latency_p95_seconds": prov(summary.latency_p95_seconds),
            "latency_mean_seconds": prov(summary.latency_mean_seconds),
            "throughput_aggregate_median_tps": prov(summary.throughput_aggregate_median_tps),
            "ttft_p50_seconds": prov(summary.ttft_p50_seconds),
            "ttft_p95_seconds": prov(summary.ttft_p95_seconds),
            "output_tokens_total": prov(summary.output_tokens_total),
        }
        return summary, provenance
