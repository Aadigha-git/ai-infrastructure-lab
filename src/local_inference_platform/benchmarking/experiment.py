"""Controlled comparative experiments across runtimes.

Reuses ``BenchmarkRunner`` / schema 1.1 results. Experiment envelopes are a
separate schema and must not rewrite historical ``results/*.json`` files.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from local_inference_platform.benchmarking.compare import COMPAT_CONFIG_KEYS
from local_inference_platform.benchmarking.config import BenchmarkConfig
from local_inference_platform.benchmarking.export import export_benchmark_result
from local_inference_platform.benchmarking.models import BenchmarkResult, to_dict
from local_inference_platform.benchmarking.platform_info import collect_platform_info
from local_inference_platform.benchmarking.runner import BenchmarkRunner

EXPERIMENT_SCHEMA_VERSION = "1.0"
MeasurementKind = Literal["measured", "synthetic"]


@dataclass
class ExperimentArm:
    """One runtime under test within a shared workload."""

    runtime_name: str
    base_url: str
    model: str
    model_revision: str | None = None
    quantization: str | None = None
    runtime_args: list[str] = field(default_factory=list)
    stream: bool | None = None
    arm_id: str | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if not self.arm_id:
            self.arm_id = self.runtime_name

    def validate(self) -> None:
        if not self.runtime_name.strip():
            raise ValueError("arm.runtime_name must be non-empty")
        if not self.base_url.strip():
            raise ValueError("arm.base_url must be non-empty")
        if not self.model.strip():
            raise ValueError("arm.model must be non-empty")


@dataclass
class ExperimentManifest:
    """Shared workload definition plus per-runtime arms."""

    name: str
    prompt_dataset: str
    concurrency: int
    warmup_count: int
    trial_count: int
    prompt_chars: int
    output_tokens: int
    temperature: float
    seed: int
    stream: bool
    arms: list[ExperimentArm]
    ignore_eos: bool = True
    min_tokens: int | None = None
    prompt_diversity: bool = True
    hardware_fingerprint: str | None = None
    notes: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("manifest.name must be non-empty")
        if not self.prompt_dataset.strip():
            raise ValueError("manifest.prompt_dataset must be non-empty")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.warmup_count < 0:
            raise ValueError("warmup_count must be >= 0")
        if self.trial_count < 1:
            raise ValueError("trial_count must be >= 1")
        if self.prompt_chars < 1 or self.output_tokens < 1:
            raise ValueError("prompt_chars and output_tokens must be >= 1")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if len(self.arms) < 2:
            raise ValueError("manifest requires at least two arms for a comparative experiment")
        ids = [arm.arm_id for arm in self.arms]
        if len(ids) != len(set(ids)):
            raise ValueError("arm_id values must be unique")
        for arm in self.arms:
            arm.validate()

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExperimentManifest:
        arms_raw = payload.get("arms")
        if not isinstance(arms_raw, list):
            raise ValueError("manifest.arms must be a list")
        arms = [
            ExperimentArm(
                runtime_name=str(item["runtime_name"]),
                base_url=str(item["base_url"]),
                model=str(item["model"]),
                model_revision=item.get("model_revision"),
                quantization=item.get("quantization"),
                runtime_args=list(item.get("runtime_args") or []),
                stream=item.get("stream"),
                arm_id=item.get("arm_id"),
                timeout_seconds=item.get("timeout_seconds"),
            )
            for item in arms_raw
            if isinstance(item, dict)
        ]
        manifest = cls(
            name=str(payload["name"]),
            prompt_dataset=str(payload.get("prompt_dataset", "synthetic-default")),
            concurrency=int(payload["concurrency"]),
            warmup_count=int(payload["warmup_count"]),
            trial_count=int(payload["trial_count"]),
            prompt_chars=int(payload["prompt_chars"]),
            output_tokens=int(payload["output_tokens"]),
            temperature=float(payload.get("temperature", 0.0)),
            seed=int(payload.get("seed", 42)),
            stream=bool(payload.get("stream", True)),
            arms=arms,
            ignore_eos=bool(payload.get("ignore_eos", True)),
            min_tokens=payload.get("min_tokens"),
            prompt_diversity=bool(payload.get("prompt_diversity", True)),
            hardware_fingerprint=payload.get("hardware_fingerprint"),
            notes=list(payload.get("notes") or []),
        )
        manifest.validate()
        return manifest

    @classmethod
    def load(cls, path: Path) -> ExperimentManifest:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("experiment manifest must be a JSON object")
        return cls.from_dict(payload)


def hardware_fingerprint(platform: dict[str, Any]) -> str:
    keys = (
        "system",
        "machine",
        "apple_chip",
        "unified_memory_bytes",
        "macos_version",
        "python_version",
    )
    blob = json.dumps({key: platform.get(key) for key in keys}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _benchmark_config_for_arm(
    manifest: ExperimentManifest,
    arm: ExperimentArm,
    *,
    phase: Literal["cold", "warm"],
    results_dir: Path,
) -> BenchmarkConfig:
    if phase == "cold":
        warmup = 0
        trials = 1
    else:
        warmup = manifest.warmup_count
        trials = manifest.trial_count
    stream = manifest.stream if arm.stream is None else bool(arm.stream)
    timeout = arm.timeout_seconds if arm.timeout_seconds is not None else 120.0
    return BenchmarkConfig(
        base_url=arm.base_url,
        model=arm.model,
        concurrency=manifest.concurrency,
        trials=trials,
        warmup_requests=warmup,
        prompt_chars=manifest.prompt_chars,
        output_tokens=manifest.output_tokens,
        timeout_seconds=timeout,
        seed=manifest.seed,
        temperature=manifest.temperature,
        stream=stream,
        results_dir=results_dir,
        runtime_name=arm.runtime_name,
        prompt_diversity=manifest.prompt_diversity,
        ignore_eos=manifest.ignore_eos,
        min_tokens=manifest.min_tokens,
        model_revision=arm.model_revision,
        runtime_args=list(arm.runtime_args),
    )


def _annotate_result(
    result: BenchmarkResult,
    *,
    manifest: ExperimentManifest,
    arm: ExperimentArm,
    phase: str,
) -> dict[str, Any]:
    payload = result.to_dict()
    config = payload.setdefault("config", {})
    if isinstance(config, dict):
        config["experiment_phase"] = phase
        config["prompt_dataset"] = manifest.prompt_dataset
        config["quantization"] = arm.quantization
        config["experiment_name"] = manifest.name
        config["arm_id"] = arm.arm_id
    payload["quantization"] = arm.quantization
    payload["prompt_dataset"] = manifest.prompt_dataset
    payload["experiment_phase"] = phase
    return payload


@dataclass
class ArmPhaseResult:
    arm_id: str
    runtime_name: str
    phase: Literal["cold", "warm"]
    result: dict[str, Any]
    export_path: str | None = None


@dataclass
class ExperimentReport:
    experiment_schema_version: str
    measurement_kind: MeasurementKind
    timestamp: str
    manifest: dict[str, Any]
    hardware_fingerprint: str
    platform: dict[str, Any]
    arms: list[dict[str, Any]]
    compatibility: dict[str, Any]
    comparison: dict[str, Any]
    interpretation: str
    raw_export_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_compatibility(
    manifest: ExperimentManifest,
    arm_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """List differences that block or caution a fair performance comparison."""
    blocking: list[str] = []
    caution: list[str] = []

    quantizations = {arm.quantization for arm in manifest.arms}
    if len(quantizations) > 1:
        blocking.append(
            "quantization differs across arms: "
            + ", ".join(sorted(repr(item) for item in quantizations))
        )

    models = {arm.model for arm in manifest.arms}
    if len(models) > 1:
        blocking.append("model identity differs across arms: " + ", ".join(sorted(models)))

    revisions = {(arm.model_revision or "") for arm in manifest.arms}
    if len(revisions) > 1 and any(revisions):
        blocking.append(
            "model_revision differs across arms: "
            + ", ".join(sorted(repr(item or None) for item in revisions))
        )

    streams = []
    for arm in manifest.arms:
        streams.append(manifest.stream if arm.stream is None else bool(arm.stream))
    if len(set(streams)) > 1:
        caution.append("stream setting differs across arms (TTFT may be unavailable on some)")

    fingerprints = {
        item.get("hardware_fingerprint") for item in arm_results if item.get("hardware_fingerprint")
    }
    if len(fingerprints) > 1:
        blocking.append("hardware_fingerprint differs across arm measurements")

    # Warm-phase config keys that must match for fair latency/throughput compare.
    warm_configs = []
    for item in arm_results:
        warm = item.get("warm")
        if isinstance(warm, dict) and isinstance(warm.get("config"), dict):
            warm_configs.append(warm["config"])
    if len(warm_configs) >= 2:
        reference = warm_configs[0]
        for index, config in enumerate(warm_configs[1:], start=1):
            for key in COMPAT_CONFIG_KEYS:
                if key in reference and key in config and reference.get(key) != config.get(key):
                    blocking.append(f"warm config.{key} differs (arm index {index})")

    provenance_ok = True
    for item in arm_results:
        for phase in ("cold", "warm"):
            payload = item.get(phase)
            if not isinstance(payload, dict):
                continue
            provenance = payload.get("metric_provenance") or {}
            if not isinstance(provenance, dict):
                continue
            if any(value == "synthetic" for value in provenance.values()):
                caution.append(
                    f"{item.get('arm_id')}.{phase} includes synthetic metrics "
                    "(fixture data; not a live measurement)"
                )
            if payload.get("status") != "passed":
                blocking.append(f"{item.get('arm_id')}.{phase} status is {payload.get('status')!r}")
            for key, value in provenance.items():
                if key.startswith("latency") and value not in {"measured", "synthetic"}:
                    provenance_ok = False
    if not provenance_ok:
        caution.append("some latency metrics lack measured/synthetic provenance")

    # ignore_eos is a vLLM-oriented knob; note when mixed with llama.cpp.
    runtimes = {arm.runtime_name for arm in manifest.arms}
    if "llama.cpp" in runtimes and "vllm-metal" in runtimes and manifest.ignore_eos:
        caution.append(
            "ignore_eos=true is honored by vLLM-compatible servers and may be ignored by "
            "llama-server; early-EOS rates may not be comparable"
        )

    comparable = len(blocking) == 0
    return {
        "comparable": comparable,
        "blocking_differences": blocking,
        "non_blocking_differences": caution,
        "prompt_dataset": manifest.prompt_dataset,
        "shared_workload": {
            "concurrency": manifest.concurrency,
            "warmup_count": manifest.warmup_count,
            "trial_count": manifest.trial_count,
            "prompt_chars": manifest.prompt_chars,
            "output_tokens": manifest.output_tokens,
            "temperature": manifest.temperature,
            "seed": manifest.seed,
            "stream": manifest.stream,
        },
    }


def _metric_rows(arm_results: list[dict[str, Any]], *, phase: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in arm_results:
        payload = item.get(phase)
        if not isinstance(payload, dict):
            continue
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        provenance = (
            payload.get("metric_provenance")
            if isinstance(payload.get("metric_provenance"), dict)
            else {}
        )
        rows.append(
            {
                "arm_id": item.get("arm_id"),
                "runtime_name": item.get("runtime_name"),
                "phase": phase,
                "status": payload.get("status"),
                "latency_p50_seconds": summary.get("latency_p50_seconds"),
                "latency_p95_seconds": summary.get("latency_p95_seconds"),
                "latency_mean_seconds": summary.get("latency_mean_seconds"),
                "throughput_aggregate_median_tps": summary.get("throughput_aggregate_median_tps"),
                "ttft_p50_seconds": summary.get("ttft_p50_seconds"),
                "ttft_p95_seconds": summary.get("ttft_p95_seconds"),
                "output_tokens_total": summary.get("output_tokens_total"),
                "early_eos_count": summary.get("early_eos_count"),
                "incomplete_trial_count": summary.get("incomplete_trial_count"),
                "metric_provenance": provenance,
            }
        )
    return rows


def build_comparison(
    compatibility: dict[str, Any],
    arm_results: list[dict[str, Any]],
    *,
    measurement_kind: MeasurementKind,
) -> tuple[dict[str, Any], str]:
    cold_rows = _metric_rows(arm_results, phase="cold")
    warm_rows = _metric_rows(arm_results, phase="warm")
    comparison: dict[str, Any] = {
        "status": "comparable" if compatibility.get("comparable") else "not_comparable",
        "measurement_kind": measurement_kind,
        "cold": cold_rows,
        "warm": warm_rows,
        "pairwise_warm": [],
    }

    if not compatibility.get("comparable"):
        interpretation = (
            "Runs are not comparable for a fair performance ranking. "
            "Blocking differences: "
            + ("; ".join(compatibility.get("blocking_differences") or ["unspecified"]))
            + ". Do not claim one runtime is faster from this experiment."
        )
        return comparison, interpretation

    # Pairwise warm latency/throughput ratios — descriptive only.
    for index, left in enumerate(warm_rows):
        for right in warm_rows[index + 1 :]:
            pair: dict[str, Any] = {
                "left_arm": left.get("arm_id"),
                "right_arm": right.get("arm_id"),
                "metrics": {},
            }
            for metric in (
                "latency_p50_seconds",
                "latency_p95_seconds",
                "latency_mean_seconds",
                "throughput_aggregate_median_tps",
                "ttft_p50_seconds",
            ):
                left_value = left.get(metric)
                right_value = right.get(metric)
                if not isinstance(left_value, (int, float)) or not isinstance(
                    right_value, (int, float)
                ):
                    pair["metrics"][metric] = {
                        "left": left_value,
                        "right": right_value,
                        "ratio_right_over_left": None,
                        "note": "missing metric",
                    }
                    continue
                ratio = None if left_value == 0 else float(right_value) / float(left_value)
                pair["metrics"][metric] = {
                    "left": left_value,
                    "right": right_value,
                    "ratio_right_over_left": ratio,
                }
            comparison["pairwise_warm"].append(pair)

    if measurement_kind == "synthetic":
        interpretation = (
            "Fixture/synthetic experiment only. Metrics are labeled synthetic and must not "
            "be cited as evidence that one runtime is faster."
        )
    else:
        interpretation = (
            "Warm-phase workloads are configuration-compatible. Ratios describe this "
            "measurement set only; do not generalize beyond the recorded model, "
            "quantization, hardware fingerprint, and prompt dataset."
        )
        if compatibility.get("non_blocking_differences"):
            interpretation += " Cautions: " + "; ".join(compatibility["non_blocking_differences"])
    return comparison, interpretation


def synthetic_request_fn(config: BenchmarkConfig, prompt: str, request_id: str):
    """Deterministic stand-in used only for fixture / --synthetic runs."""
    from local_inference_platform.benchmarking.client import CompletionOutcome

    _ = prompt, request_id
    # Distinct but fixed latencies per runtime name so reports have numbers —
    # never treat these as evidence of relative speed.
    latency = 0.11 if "vllm" in config.runtime_name else 0.17
    return CompletionOutcome(
        latency_seconds=latency,
        ttft_seconds=0.04 if config.stream else None,
        output_token_count=config.output_tokens,
        prompt_token_count=max(1, len(prompt) // 4) if prompt else 8,
        finish_reason="length",
        early_eos=False,
    )


def _mark_synthetic_provenance(payload: dict[str, Any]) -> dict[str, Any]:
    provenance = payload.get("metric_provenance")
    if isinstance(provenance, dict):
        payload["metric_provenance"] = {
            key: ("synthetic" if value == "measured" else value)
            for key, value in provenance.items()
        }
    payload["measurement_kind"] = "synthetic"
    warnings = list(payload.get("warnings") or [])
    note = "SYNTHETIC FIXTURE: not a live measurement"
    if note not in warnings:
        warnings.append(note)
    payload["warnings"] = warnings
    return payload


def run_experiment(
    manifest: ExperimentManifest,
    *,
    results_dir: Path | None = None,
    report_dir: Path | None = None,
    request_fn=None,
    measurement_kind: MeasurementKind = "measured",
    export_raw: bool = True,
) -> ExperimentReport:
    """Execute cold then warm phases for every arm using ``BenchmarkRunner``."""
    manifest.validate()
    results_dir = results_dir or Path("results") / "benchmarks"
    report_dir = report_dir or Path("reports") / "experiments"
    platform = collect_platform_info()
    fingerprint = manifest.hardware_fingerprint or hardware_fingerprint(platform)
    active_request_fn = request_fn
    if measurement_kind == "synthetic" and active_request_fn is None:
        active_request_fn = synthetic_request_fn

    arm_payloads: list[dict[str, Any]] = []
    raw_paths: list[str] = []

    for arm in manifest.arms:
        cold_config = _benchmark_config_for_arm(
            manifest, arm, phase="cold", results_dir=results_dir
        )
        warm_config = _benchmark_config_for_arm(
            manifest, arm, phase="warm", results_dir=results_dir
        )
        cold_runner = BenchmarkRunner(cold_config, request_fn=active_request_fn)
        warm_runner = BenchmarkRunner(warm_config, request_fn=active_request_fn)
        cold_result = cold_runner.run()
        warm_result = warm_runner.run()
        cold_payload = _annotate_result(cold_result, manifest=manifest, arm=arm, phase="cold")
        warm_payload = _annotate_result(warm_result, manifest=manifest, arm=arm, phase="warm")
        if measurement_kind == "synthetic":
            cold_payload = _mark_synthetic_provenance(cold_payload)
            warm_payload = _mark_synthetic_provenance(warm_payload)

        cold_path = warm_path = None
        if export_raw and measurement_kind == "measured":
            cold_path = export_benchmark_result(cold_result, results_dir)
            warm_path = export_benchmark_result(warm_result, results_dir)
            # Rewrite exports with annotations so phase/quantization are preserved.
            cold_path.write_text(json.dumps(cold_payload, indent=2) + "\n", encoding="utf-8")
            warm_path.write_text(json.dumps(warm_payload, indent=2) + "\n", encoding="utf-8")
            raw_paths.extend([str(cold_path), str(warm_path)])

        arm_payloads.append(
            {
                "arm_id": arm.arm_id,
                "runtime_name": arm.runtime_name,
                "model": arm.model,
                "model_revision": arm.model_revision,
                "quantization": arm.quantization,
                "base_url": arm.base_url,
                "runtime_args": list(arm.runtime_args),
                "hardware_fingerprint": fingerprint,
                "cold": cold_payload,
                "warm": warm_payload,
                "export_paths": {
                    "cold": str(cold_path) if cold_path else None,
                    "warm": str(warm_path) if warm_path else None,
                },
            }
        )

    compatibility = analyze_compatibility(manifest, arm_payloads)
    comparison, interpretation = build_comparison(
        compatibility,
        arm_payloads,
        measurement_kind=measurement_kind,
    )

    report = ExperimentReport(
        experiment_schema_version=EXPERIMENT_SCHEMA_VERSION,
        measurement_kind=measurement_kind,
        timestamp=datetime.now(UTC).isoformat(),
        manifest=manifest.to_dict(),
        hardware_fingerprint=fingerprint,
        platform=platform,
        arms=arm_payloads,
        compatibility=compatibility,
        comparison=comparison,
        interpretation=interpretation,
        raw_export_paths=raw_paths,
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    return report


def export_experiment_report(
    report: ExperimentReport,
    report_dir: Path,
    *,
    stem: str | None = None,
) -> tuple[Path, Path]:
    """Write machine-readable JSON and concise Markdown. Never touches historical results/."""
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = stem or f"{report.manifest.get('name', 'experiment')}-{stamp}"
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in base)
    json_path = report_dir / f"{safe}.json"
    md_path = report_dir / f"{safe}.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_experiment_markdown(report), encoding="utf-8")
    return json_path, md_path


def render_experiment_markdown(report: ExperimentReport) -> str:
    lines: list[str] = [
        f"# Experiment: {report.manifest.get('name', 'unnamed')}",
        "",
        f"- Schema: `{report.experiment_schema_version}`",
        f"- Measurement kind: **{report.measurement_kind}**",
        f"- Timestamp: `{report.timestamp}`",
        f"- Hardware fingerprint: `{report.hardware_fingerprint}`",
        f"- Prompt dataset: `{report.manifest.get('prompt_dataset')}`",
        f"- Comparable: **{'yes' if report.compatibility.get('comparable') else 'no'}**",
        "",
        "## Interpretation",
        "",
        report.interpretation,
        "",
        "## Compatibility",
        "",
    ]
    blocking = report.compatibility.get("blocking_differences") or []
    caution = report.compatibility.get("non_blocking_differences") or []
    if blocking:
        lines.append("Blocking differences:")
        lines.extend(f"- {item}" for item in blocking)
    else:
        lines.append("No blocking configuration differences detected.")
    if caution:
        lines.append("")
        lines.append("Cautions:")
        lines.extend(f"- {item}" for item in caution)

    def _table(phase: str) -> None:
        rows = report.comparison.get(phase) or []
        lines.extend(["", f"## {phase.title()}-phase summary", ""])
        if not rows:
            lines.append("_No rows._")
            return
        lines.append(
            "| Arm | Runtime | Status | p50 lat (s) | p95 lat (s) | mean lat (s) | "
            "agg TPS | TTFT p50 (s) | early EOS | incomplete trials |"
        )
        lines.append(
            "|-----|---------|--------|-------------|-------------|--------------|"
            "---------|--------------|-----------|--------------------|"
        )
        for row in rows:
            cells = [
                str(row.get("arm_id")),
                str(row.get("runtime_name")),
                str(row.get("status")),
                _fmt(row.get("latency_p50_seconds")),
                _fmt(row.get("latency_p95_seconds")),
                _fmt(row.get("latency_mean_seconds")),
                _fmt(row.get("throughput_aggregate_median_tps")),
                _fmt(row.get("ttft_p50_seconds")),
                str(row.get("early_eos_count")),
                str(row.get("incomplete_trial_count")),
            ]
            lines.append("| " + " | ".join(cells) + " |")

    _table("cold")
    _table("warm")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Cold phase: `warmup_requests=0`, `trials=1` (first-batch measurement).",
            "- Warm phase: configured warmup + trial count from the manifest.",
            "- Historical files under `results/*.json` are never modified by this exporter.",
            "",
        ]
    )
    if report.measurement_kind == "synthetic":
        lines.append(
            "**This report is synthetic/fixture data.** It exercises the experiment "
            "pipeline only and is not evidence of runtime performance."
        )
        lines.append("")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
