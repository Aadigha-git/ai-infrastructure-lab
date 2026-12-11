from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from local_inference_platform.benchmarking.models import BenchmarkResult


def export_benchmark_result(
    result: BenchmarkResult,
    results_dir: Path,
    *,
    timestamp: datetime | None = None,
) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = (timestamp or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    path = results_dir / f"benchmark_{stamp}.json"

    # Never overwrite historical measurements.
    if path.exists():
        suffix = 1
        while True:
            candidate = results_dir / f"benchmark_{stamp}_{suffix}.json"
            if not candidate.exists():
                path = candidate
                break
            suffix += 1

    path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def load_benchmark_result(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Benchmark result must be a JSON object: {path}")
    return payload
