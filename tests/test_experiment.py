"""Deterministic comparative-experiment tests (synthetic fixtures only)."""

from __future__ import annotations

import json
from pathlib import Path

from local_inference_platform.benchmarking.client import CompletionOutcome
from local_inference_platform.benchmarking.experiment import (
    ExperimentArm,
    ExperimentManifest,
    ExperimentReport,
    analyze_compatibility,
    build_comparison,
    export_experiment_report,
    render_experiment_markdown,
    run_experiment,
    synthetic_request_fn,
)

FIXTURE_MANIFEST = Path(__file__).resolve().parent / "fixtures" / "experiment_manifest.v1.json"


def test_manifest_round_trip():
    manifest = ExperimentManifest.load(FIXTURE_MANIFEST)
    assert manifest.name == "fixture-vllm-vs-llama"
    assert len(manifest.arms) == 2
    assert manifest.prompt_dataset == "synthetic-default"
    assert manifest.arms[0].quantization == "4bit"


def test_incompatible_quantization_blocks_comparison():
    manifest = ExperimentManifest(
        name="bad",
        prompt_dataset="synthetic-default",
        concurrency=1,
        warmup_count=0,
        trial_count=1,
        prompt_chars=32,
        output_tokens=8,
        temperature=0.0,
        seed=1,
        stream=False,
        arms=[
            ExperimentArm(
                runtime_name="vllm-metal",
                base_url="http://127.0.0.1:8000",
                model="same-model",
                quantization="4bit",
            ),
            ExperimentArm(
                runtime_name="llama.cpp",
                base_url="http://127.0.0.1:8080",
                model="same-model",
                quantization="Q4_K_M",
            ),
        ],
    )
    arm_results = [
        {"arm_id": "vllm-metal", "warm": {"status": "passed", "config": {}}},
        {"arm_id": "llama.cpp", "warm": {"status": "passed", "config": {}}},
    ]
    compat = analyze_compatibility(manifest, arm_results)
    assert compat["comparable"] is False
    assert any("quantization" in item for item in compat["blocking_differences"])
    comparison, interpretation = build_comparison(compat, arm_results, measurement_kind="synthetic")
    assert comparison["status"] == "not_comparable"
    assert "not comparable" in interpretation.lower()
    assert "faster" not in interpretation.lower() or "do not claim" in interpretation.lower()


def test_synthetic_experiment_run_and_markdown(tmp_path: Path):
    manifest = ExperimentManifest.load(FIXTURE_MANIFEST)
    report = run_experiment(
        manifest,
        results_dir=tmp_path / "raw",
        report_dir=tmp_path / "reports",
        measurement_kind="synthetic",
        export_raw=False,
        request_fn=synthetic_request_fn,
    )
    assert report.measurement_kind == "synthetic"
    assert report.compatibility["comparable"] is True
    assert "synthetic" in report.interpretation.lower()
    assert "not" in report.interpretation.lower() and "faster" in report.interpretation.lower()

    for arm in report.arms:
        for phase in ("cold", "warm"):
            payload = arm[phase]
            assert payload["status"] == "passed"
            assert payload["experiment_phase"] == phase
            assert payload["summary"]["request_count"] >= 1
            provenance = payload["metric_provenance"]
            assert provenance["latency_p50_seconds"] == "synthetic"
            assert any("SYNTHETIC" in warning for warning in payload["warnings"])

    json_path, md_path = export_experiment_report(report, tmp_path / "reports", stem="fixture")
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["experiment_schema_version"] == "1.0"
    assert saved["measurement_kind"] == "synthetic"
    markdown = md_path.read_text(encoding="utf-8")
    assert "Measurement kind: **synthetic**" in markdown
    assert "Cold-phase summary" in markdown
    assert "Warm-phase summary" in markdown
    assert "not evidence of runtime performance" in markdown.lower()


def test_early_eos_and_incomplete_surface_in_summary(tmp_path: Path):
    def flaky_fn(config, prompt, request_id):
        _ = prompt
        short = CompletionOutcome(
            latency_seconds=0.2,
            ttft_seconds=None,
            output_token_count=1,
            prompt_token_count=4,
            finish_reason="stop",
            early_eos=True,
        )
        return short

    manifest = ExperimentManifest(
        name="eos-fixture",
        prompt_dataset="synthetic-default",
        concurrency=1,
        warmup_count=0,
        trial_count=1,
        prompt_chars=32,
        output_tokens=16,
        temperature=0.0,
        seed=7,
        stream=False,
        ignore_eos=False,
        min_tokens=16,
        arms=[
            ExperimentArm(
                arm_id="a",
                runtime_name="vllm-metal",
                base_url="http://127.0.0.1:8000",
                model="m",
                quantization="4bit",
                model_revision="r1",
            ),
            ExperimentArm(
                arm_id="b",
                runtime_name="llama.cpp",
                base_url="http://127.0.0.1:8080",
                model="m",
                quantization="4bit",
                model_revision="r1",
            ),
        ],
    )
    report = run_experiment(
        manifest,
        results_dir=tmp_path / "raw",
        measurement_kind="synthetic",
        export_raw=False,
        request_fn=flaky_fn,
    )
    warm = report.arms[0]["warm"]
    assert warm["summary"]["early_eos_count"] >= 1
    assert any(req.get("early_eos") for trial in warm["trials"] for req in trial["requests"])


def test_render_markdown_refuses_speed_claim_when_incompatible():
    compat = {
        "comparable": False,
        "blocking_differences": ["quantization differs"],
        "non_blocking_differences": [],
    }
    comparison, text = build_comparison(compat, [], measurement_kind="measured")
    assert comparison["status"] == "not_comparable"
    assert "Do not claim one runtime is faster" in text
    report = ExperimentReport(
        experiment_schema_version="1.0",
        measurement_kind="measured",
        timestamp="t",
        manifest={"name": "x", "prompt_dataset": "d"},
        hardware_fingerprint="abc",
        platform={},
        arms=[],
        compatibility=compat,
        comparison=comparison,
        interpretation=text,
    )
    md = render_experiment_markdown(report)
    assert "Comparable: **no**" in md
