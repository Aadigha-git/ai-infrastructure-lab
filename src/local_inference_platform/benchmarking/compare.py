from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from local_inference_platform.config import PlatformConfig


@dataclass
class RegressionThresholds:
    max_p50_latency_ratio: float = 1.20
    max_p95_latency_ratio: float = 1.25
    min_throughput_ratio: float = 0.80

    def validate(self) -> None:
        if self.max_p50_latency_ratio < 1.0:
            raise ValueError("max_p50_latency_ratio must be >= 1.0")
        if self.max_p95_latency_ratio < 1.0:
            raise ValueError("max_p95_latency_ratio must be >= 1.0")
        if self.min_throughput_ratio <= 0 or self.min_throughput_ratio > 1.0:
            raise ValueError("min_throughput_ratio must be in (0, 1]")

    @classmethod
    def from_platform(cls, config: PlatformConfig) -> RegressionThresholds:
        return cls(
            max_p50_latency_ratio=config.max_p50_latency_ratio,
            max_p95_latency_ratio=config.max_p95_latency_ratio,
            min_throughput_ratio=config.min_throughput_ratio,
        )

    @classmethod
    def from_env(cls) -> RegressionThresholds:
        from local_inference_platform.config import load_config

        return cls.from_platform(load_config())


@dataclass
class MetricDelta:
    metric: str
    baseline: float | None
    candidate: float | None
    ratio: float | None
    passed: bool
    detail: str


@dataclass
class ComparisonResult:
    status: Literal["passed", "regression", "infrastructure_error", "invalid"]
    message: str
    thresholds: dict[str, float]
    deltas: list[MetricDelta]
    baseline_path: str | None = None
    candidate_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "message": self.message,
            "thresholds": self.thresholds,
            "deltas": [asdict(item) for item in self.deltas],
            "baseline_path": self.baseline_path,
            "candidate_path": self.candidate_path,
        }


def _summary(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("Benchmark result is missing summary object")
    return summary


def _ratio(candidate: float, baseline: float) -> float:
    if baseline == 0:
        return float("inf") if candidate > 0 else 1.0
    return candidate / baseline


def compare_benchmark_results(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    thresholds: RegressionThresholds | None = None,
    *,
    baseline_path: str | None = None,
    candidate_path: str | None = None,
) -> ComparisonResult:
    thresholds = thresholds or RegressionThresholds()
    thresholds.validate()
    threshold_dict = asdict(thresholds)

    for label, payload in (("baseline", baseline), ("candidate", candidate)):
        status = payload.get("status")
        if status == "infrastructure_error":
            return ComparisonResult(
                status="infrastructure_error",
                message=(
                    f"{label} run failed with infrastructure_error: {payload.get('failure_reason')}"
                ),
                thresholds=threshold_dict,
                deltas=[],
                baseline_path=baseline_path,
                candidate_path=candidate_path,
            )
        if status not in {"passed", None}:
            # Historical research files may omit status; treat missing as comparable.
            if status is not None:
                return ComparisonResult(
                    status="invalid",
                    message=f"{label} run status is '{status}', cannot compare performance",
                    thresholds=threshold_dict,
                    deltas=[],
                    baseline_path=baseline_path,
                    candidate_path=candidate_path,
                )

    try:
        baseline_summary = _summary(baseline)
        candidate_summary = _summary(candidate)
    except ValueError as exc:
        return ComparisonResult(
            status="invalid",
            message=str(exc),
            thresholds=threshold_dict,
            deltas=[],
            baseline_path=baseline_path,
            candidate_path=candidate_path,
        )

    compatibility = _config_compatibility_errors(baseline, candidate)
    if compatibility:
        return ComparisonResult(
            status="invalid",
            message="Cannot compare runs with incompatible configuration: "
            + ", ".join(compatibility),
            thresholds=threshold_dict,
            deltas=[],
            baseline_path=baseline_path,
            candidate_path=candidate_path,
        )

    # Support both new schema and a few historical summary shapes.
    baseline_p50 = _metric(baseline_summary, "latency_p50_seconds", "latency_p50")
    candidate_p50 = _metric(candidate_summary, "latency_p50_seconds", "latency_p50")
    baseline_p95 = _metric(baseline_summary, "latency_p95_seconds", "latency_p95")
    candidate_p95 = _metric(candidate_summary, "latency_p95_seconds", "latency_p95")
    baseline_tps = _metric(
        baseline_summary,
        "throughput_aggregate_median_tps",
        "aggregate_tps_median",
        "generation_tps_median",
    )
    candidate_tps = _metric(
        candidate_summary,
        "throughput_aggregate_median_tps",
        "aggregate_tps_median",
        "generation_tps_median",
    )

    deltas: list[MetricDelta] = []
    regressions: list[str] = []

    deltas.append(
        _latency_delta(
            "latency_p50",
            baseline_p50,
            candidate_p50,
            thresholds.max_p50_latency_ratio,
            regressions,
        )
    )
    deltas.append(
        _latency_delta(
            "latency_p95",
            baseline_p95,
            candidate_p95,
            thresholds.max_p95_latency_ratio,
            regressions,
        )
    )
    deltas.append(
        _throughput_delta(
            "throughput",
            baseline_tps,
            candidate_tps,
            thresholds.min_throughput_ratio,
            regressions,
        )
    )

    if any(delta.baseline is None or delta.candidate is None for delta in deltas):
        return ComparisonResult(
            status="invalid",
            message="Baseline/candidate are missing one or more comparable metrics",
            thresholds=threshold_dict,
            deltas=deltas,
            baseline_path=baseline_path,
            candidate_path=candidate_path,
        )

    if regressions:
        return ComparisonResult(
            status="regression",
            message="; ".join(regressions),
            thresholds=threshold_dict,
            deltas=deltas,
            baseline_path=baseline_path,
            candidate_path=candidate_path,
        )

    return ComparisonResult(
        status="passed",
        message="Candidate is within configured regression thresholds",
        thresholds=threshold_dict,
        deltas=deltas,
        baseline_path=baseline_path,
        candidate_path=candidate_path,
    )


COMPAT_CONFIG_KEYS = (
    "concurrency",
    "prompt_chars",
    "output_tokens",
    "stream",
    "seed",
    "temperature",
    "prompt_diversity",
    "ignore_eos",
    "min_tokens",
)


def _config_compatibility_errors(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> list[str]:
    """Return human-readable mismatch reasons. Historical files without config skip checks."""
    errors: list[str] = []
    baseline_schema = baseline.get("schema_version")
    candidate_schema = candidate.get("schema_version")
    if (
        isinstance(baseline_schema, str)
        and isinstance(candidate_schema, str)
        and baseline_schema.split(".", 1)[0] != candidate_schema.split(".", 1)[0]
    ):
        errors.append(f"schema_version ({baseline_schema} vs {candidate_schema})")

    if (
        baseline.get("model_id")
        and candidate.get("model_id")
        and baseline.get("model_id") != candidate.get("model_id")
    ):
        errors.append("model_id")

    baseline_revision = baseline.get("model_revision")
    candidate_revision = candidate.get("model_revision")
    if (
        isinstance(baseline_revision, str)
        and isinstance(candidate_revision, str)
        and baseline_revision
        and candidate_revision
        and baseline_revision != candidate_revision
    ):
        errors.append("model_revision")

    baseline_config = baseline.get("config")
    candidate_config = candidate.get("config")
    if not isinstance(baseline_config, dict) or not isinstance(candidate_config, dict):
        return errors

    for key in COMPAT_CONFIG_KEYS:
        if key not in baseline_config or key not in candidate_config:
            continue
        if baseline_config.get(key) != candidate_config.get(key):
            errors.append(key)
    return errors


def _metric(summary: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = summary.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _latency_delta(
    name: str,
    baseline: float | None,
    candidate: float | None,
    max_ratio: float,
    regressions: list[str],
) -> MetricDelta:
    if baseline is None or candidate is None:
        return MetricDelta(
            metric=name,
            baseline=baseline,
            candidate=candidate,
            ratio=None,
            passed=False,
            detail="missing metric",
        )
    ratio = _ratio(candidate, baseline)
    passed = ratio <= max_ratio
    detail = f"ratio={ratio:.3f} (max {max_ratio:.3f})"
    if not passed:
        regressions.append(f"{name} regression ({detail})")
    return MetricDelta(
        metric=name,
        baseline=baseline,
        candidate=candidate,
        ratio=ratio,
        passed=passed,
        detail=detail,
    )


def _throughput_delta(
    name: str,
    baseline: float | None,
    candidate: float | None,
    min_ratio: float,
    regressions: list[str],
) -> MetricDelta:
    if baseline is None or candidate is None:
        return MetricDelta(
            metric=name,
            baseline=baseline,
            candidate=candidate,
            ratio=None,
            passed=False,
            detail="missing metric",
        )
    ratio = _ratio(candidate, baseline)
    passed = ratio >= min_ratio
    detail = f"ratio={ratio:.3f} (min {min_ratio:.3f})"
    if not passed:
        regressions.append(f"{name} regression ({detail})")
    return MetricDelta(
        metric=name,
        baseline=baseline,
        candidate=candidate,
        ratio=ratio,
        passed=passed,
        detail=detail,
    )
