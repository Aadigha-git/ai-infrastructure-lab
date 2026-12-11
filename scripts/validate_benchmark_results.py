#!/usr/bin/env python3
"""Validate benchmark result JSON files and write a CI report.

Supports:
- Platform schema ``1.0`` and ``1.1`` (``schema_version``)
- Historical research result shapes under results/*.json

Does not rewrite or reinterpret historical measurements.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "benchmark-schema-report.json"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def validate_platform_v1(payload: dict[str, Any], path: Path, errors: list[str]) -> None:
    for key in (
        "status",
        "timestamp",
        "config",
        "platform",
        "model_id",
        "runtime_name",
        "summary",
        "trials",
        "schema_version",
    ):
        _require(key in payload, f"{path}: missing required field '{key}'", errors)

    schema = payload.get("schema_version")
    _require(
        schema in {"1.0", "1.1"},
        f"{path}: schema_version must be '1.0' or '1.1'",
        errors,
    )
    _require(
        payload.get("status") in {"passed", "failed", "infrastructure_error", "incomplete"},
        f"{path}: invalid status {payload.get('status')!r}",
        errors,
    )
    _require(isinstance(payload.get("config"), dict), f"{path}: config must be an object", errors)
    _require(
        isinstance(payload.get("platform"), dict),
        f"{path}: platform must be an object",
        errors,
    )
    _require(isinstance(payload.get("model_id"), str), f"{path}: model_id must be a string", errors)
    _require(
        isinstance(payload.get("runtime_name"), str),
        f"{path}: runtime_name must be a string",
        errors,
    )
    _require(isinstance(payload.get("trials"), list), f"{path}: trials must be a list", errors)

    summary = payload.get("summary")
    if not isinstance(summary, dict):
        errors.append(f"{path}: summary must be an object")
        return

    _require(
        "request_count" in summary and isinstance(summary["request_count"], int),
        f"{path}: summary.request_count must be an int",
        errors,
    )
    for key in (
        "latency_p50_seconds",
        "latency_p95_seconds",
        "throughput_aggregate_median_tps",
    ):
        value = summary.get(key)
        _require(
            value is None or _is_number(value),
            f"{path}: summary.{key} must be a number or null",
            errors,
        )

    if schema == "1.1":
        _require(
            isinstance(payload.get("cache_policy"), dict),
            f"{path}: schema 1.1 requires cache_policy object",
            errors,
        )
        _require(
            isinstance(payload.get("metric_provenance"), dict),
            f"{path}: schema 1.1 requires metric_provenance object",
            errors,
        )
        provenance = payload.get("metric_provenance")
        if isinstance(provenance, dict):
            for key, value in provenance.items():
                _require(
                    value in {"measured", "unavailable", "synthetic"},
                    f"{path}: metric_provenance.{key} must be measured|unavailable|synthetic",
                    errors,
                )
        cache = payload.get("cache_policy")
        if isinstance(cache, dict) and "prefix_cache" in cache:
            _require(
                cache.get("prefix_cache") in {"unverified", "enabled", "disabled"},
                f"{path}: cache_policy.prefix_cache invalid",
                errors,
            )


def _looks_like_measurement(row: dict[str, Any]) -> bool:
    metric_keys = {
        "latency_p50",
        "latency_p95",
        "latency_seconds",
        "client_latency_seconds",
        "request_latency",
        "total_latency_seconds",
        "ttft_seconds",
        "generation_tps",
        "aggregate_tps",
        "prompt_tps",
        "generated_tokens",
        "memory_mb",
        "rss_mb",
        "available_memory_drop_gb",
        "system_available_drop_gb",
    }
    return any(key in row for key in metric_keys)


def validate_historical(payload: Any, path: Path, errors: list[str]) -> None:
    if isinstance(payload, list):
        _require(len(payload) > 0, f"{path}: measurement list is empty", errors)
        if payload and isinstance(payload[0], dict):
            _require(
                _looks_like_measurement(payload[0]),
                f"{path}: measurement objects missing known metric fields",
                errors,
            )
        else:
            errors.append(f"{path}: measurement list entries must be objects")
        return

    _require(isinstance(payload, dict), f"{path}: root value must be a JSON object or list", errors)
    if not isinstance(payload, dict):
        return

    # Accept several known historical shapes without inventing fields.
    if "summary" in payload and isinstance(payload["summary"], dict):
        summary = payload["summary"]
        has_latency = any(key in summary for key in ("latency_p50", "latency_p95"))
        has_throughput = any(
            key in summary
            for key in (
                "aggregate_tps_median",
                "generation_tps_median",
                "individual_generation_tps_median",
            )
        )
        _require(
            has_latency or has_throughput or _looks_like_measurement(summary),
            f"{path}: historical summary missing latency/throughput metrics",
            errors,
        )
        return

    if any(key in payload for key in ("latency_p50", "latency_p95")):
        return

    if "results" in payload and isinstance(payload["results"], list):
        _require(len(payload["results"]) > 0, f"{path}: results list is empty", errors)
        if payload["results"] and isinstance(payload["results"][0], dict):
            _require(
                _looks_like_measurement(payload["results"][0]),
                f"{path}: results entries missing known metric fields",
                errors,
            )
        return

    # concurrency_summary.json style: numeric concurrency keys
    numeric_keys = [key for key in payload if str(key).isdigit()]
    if numeric_keys:
        sample = payload[numeric_keys[0]]
        _require(
            isinstance(sample, dict)
            and ("latency_p50" in sample or "aggregate_tps_median" in sample),
            f"{path}: concurrency summary entries missing metrics",
            errors,
        )
        return

    errors.append(f"{path}: unrecognized historical benchmark result shape")


def validate_experiment(payload: dict[str, Any], path: Path, errors: list[str]) -> None:
    _require(
        payload.get("experiment_schema_version") == "1.0",
        f"{path}: experiment_schema_version must be '1.0'",
        errors,
    )
    _require(
        payload.get("measurement_kind") in {"measured", "synthetic"},
        f"{path}: measurement_kind must be measured|synthetic",
        errors,
    )
    _require(
        isinstance(payload.get("manifest"), dict),
        f"{path}: manifest must be an object",
        errors,
    )
    _require(
        isinstance(payload.get("arms"), list),
        f"{path}: arms must be a list",
        errors,
    )
    _require(
        isinstance(payload.get("compatibility"), dict),
        f"{path}: compatibility must be an object",
        errors,
    )
    _require(
        isinstance(payload.get("comparison"), dict),
        f"{path}: comparison must be an object",
        errors,
    )
    _require(
        isinstance(payload.get("interpretation"), str),
        f"{path}: interpretation must be a string",
        errors,
    )
    compatibility = payload.get("compatibility")
    if isinstance(compatibility, dict):
        _require(
            isinstance(compatibility.get("comparable"), bool),
            f"{path}: compatibility.comparable must be a bool",
            errors,
        )


def validate_file(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{path}: failed to parse JSON ({exc})"]

    if isinstance(payload, dict) and payload.get("experiment_schema_version"):
        validate_experiment(payload, path, errors)
    elif isinstance(payload, dict) and payload.get("schema_version") in {"1.0", "1.1"}:
        validate_platform_v1(payload, path, errors)
    else:
        validate_historical(payload, path, errors)
    return errors


def collect_targets() -> list[Path]:
    targets: list[Path] = []
    fixtures = ROOT / "tests" / "fixtures"
    if fixtures.exists():
        targets.extend(sorted(fixtures.glob("benchmark_result*.json")))
        # Experiment *reports* (not manifests): require experiment_schema_version.
        targets.extend(sorted(fixtures.glob("experiment_report*.json")))
    results_dir = ROOT / "results"
    if results_dir.exists():
        targets.extend(sorted(results_dir.glob("*.json")))
        benchmarks_dir = results_dir / "benchmarks"
        if benchmarks_dir.exists():
            # Raw arm exports only — experiment envelopes live under reports/.
            targets.extend(sorted(benchmarks_dir.glob("*.json")))
    return targets


def main() -> int:
    targets = collect_targets()
    findings: list[dict[str, Any]] = []
    failures = 0

    if not targets:
        findings.append(
            {
                "path": None,
                "status": "failed",
                "errors": ["No benchmark result JSON files found to validate"],
            }
        )
        failures = 1
    else:
        for path in targets:
            errors = validate_file(path)
            status = "passed" if not errors else "failed"
            if errors:
                failures += 1
            findings.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "status": status,
                    "errors": errors,
                }
            )

    report = {
        "status": "passed" if failures == 0 else "failed",
        "validated_files": len(targets),
        "failed_files": failures,
        "findings": findings,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
