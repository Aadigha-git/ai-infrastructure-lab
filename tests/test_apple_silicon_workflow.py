"""Static checks for Apple Silicon workflow failure semantics (no PyYAML dep)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "apple-silicon-integration.yml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def test_workflow_is_gated_and_self_hosted():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "workflow_dispatch:" in text
    assert "ENABLE_APPLE_SILICON_INTEGRATION" in text
    assert "runs-on: [self-hosted, macOS, ARM64, apple-silicon-metal]" in text
    assert "needs.configure.outputs.run_metal == 'true'" in text
    assert "needs.configure.outputs.run_metal != 'true'" in text


def test_cleanup_always_runs_and_does_not_swallow_failure():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "Stop inference server (always)" in text
    # Cleanup step must use if: always() and must not mask failures with || true.
    cleanup_idx = text.index("Stop inference server (always)")
    upload_idx = text.index("Upload Metal integration artifacts")
    cleanup_block = text[cleanup_idx:upload_idx]
    assert "if: always()" in cleanup_block
    assert "|| true" not in cleanup_block
    assert "Cleanup stop failed" in cleanup_block
    assert "Not a clean deployment" in cleanup_block


def test_preflight_precedes_deploy_and_deploy_precedes_smoke_and_bench():
    text = WORKFLOW.read_text(encoding="utf-8")
    preflight = text.index("Fail-closed preflight (runner, config, vLLM-Metal version)")
    deploy = text.index("Deploy inference server (readiness)")
    smoke = text.index("OpenAI-compatible smoke test")
    bench = text.index("Short bounded benchmark")
    cleanup = text.index("Stop inference server (always)")
    summary = text.index("Write integration summary")
    upload = text.index("Upload Metal integration artifacts")
    assert preflight < deploy < smoke < bench < cleanup < summary < upload


def test_artifacts_upload_on_failure():
    text = WORKFLOW.read_text(encoding="utf-8")
    upload_idx = text.index("Upload Metal integration artifacts")
    block = text[upload_idx : upload_idx + 400]
    assert "if: always()" in block
    assert "reports/" in block
    assert "logs/" in block
    assert "results/benchmarks/" in block


def test_metal_conclusion_distinguishes_not_run_failed_passed():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "Conclude Metal validation result" in text
    conclusion_idx = text.index("Conclude Metal validation result")
    block = text[conclusion_idx:]
    assert "if: always()" in block
    assert "apple-silicon-metal" in block
    assert "metal-not-enabled" in block
    assert 'outcome="not_run"' in block
    assert 'outcome="passed"' in block
    assert 'outcome="failed"' in block
    assert "metal_validation=not_run" in block
    assert "Live Apple Silicon Metal integration passed." in block
    # not_run and failed must fail the conclusion job.
    assert "A disabled or skipped integration is not a successful Metal validation." in block


def test_linux_ci_independent_of_apple_silicon():
    text = CI_WORKFLOW.read_text(encoding="utf-8")
    assert "apple-silicon" not in text
    assert "ENABLE_APPLE_SILICON" not in text
    assert "metal-conclusion" not in text
