"""Unit tests for Apple Silicon preflight (no real vLLM required)."""

from __future__ import annotations

import json
from pathlib import Path

import scripts.apple_silicon_preflight as preflight


def test_preflight_fails_closed_without_metal_ready(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_INFERENCE_PROFILE", "test")
    monkeypatch.setenv("LOCAL_INFERENCE_RUNTIME", "vllm-metal")
    monkeypatch.delenv("LOCAL_INFERENCE_METAL_READY", raising=False)
    monkeypatch.setattr(preflight, "REPORT_PATH", tmp_path / "reports" / "preflight.json")
    monkeypatch.setattr(preflight.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(preflight.platform, "machine", lambda: "arm64")

    import local_inference_platform.security as security

    monkeypatch.setattr(security, "discover_installed_vllm_version", lambda **k: "vllm 0.0.0-test")

    rc = preflight.main()
    assert rc == 1
    report = json.loads((tmp_path / "reports" / "preflight.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["metal_validation"] == "not_started"
    assert any(
        item["check"] == "metal_ready_flag" and item["status"] == "failed"
        for item in report["findings"]
    )


def test_preflight_requires_vllm_version(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_INFERENCE_PROFILE", "test")
    monkeypatch.setenv("LOCAL_INFERENCE_RUNTIME", "vllm-metal")
    monkeypatch.setenv("LOCAL_INFERENCE_METAL_READY", "1")
    monkeypatch.setattr(preflight, "REPORT_PATH", tmp_path / "reports" / "preflight.json")
    monkeypatch.setattr(preflight.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(preflight.platform, "machine", lambda: "arm64")

    import local_inference_platform.security as security

    monkeypatch.setattr(security, "discover_installed_vllm_version", lambda **k: None)

    rc = preflight.main()
    assert rc == 1
    report = json.loads((tmp_path / "reports" / "preflight.json").read_text(encoding="utf-8"))
    assert any(
        item["check"] == "vllm_metal_version" and item["status"] == "failed"
        for item in report["findings"]
    )


def test_preflight_rejects_non_darwin(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_INFERENCE_PROFILE", "test")
    monkeypatch.setenv("LOCAL_INFERENCE_RUNTIME", "vllm-metal")
    monkeypatch.setenv("LOCAL_INFERENCE_METAL_READY", "1")
    monkeypatch.setattr(preflight, "REPORT_PATH", tmp_path / "reports" / "preflight.json")
    monkeypatch.setattr(preflight.platform, "system", lambda: "Linux")
    monkeypatch.setattr(preflight.platform, "machine", lambda: "x86_64")

    import local_inference_platform.security as security

    monkeypatch.setattr(security, "discover_installed_vllm_version", lambda **k: "vllm 0.0.0-test")

    rc = preflight.main()
    assert rc == 1
    report = json.loads((tmp_path / "reports" / "preflight.json").read_text(encoding="utf-8"))
    assert report["metal_validation"] == "not_started"
    assert any(
        item["check"] == "apple_silicon_host" and item["status"] == "failed"
        for item in report["findings"]
    )


def test_preflight_passes_when_ready(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_INFERENCE_PROFILE", "test")
    monkeypatch.setenv("LOCAL_INFERENCE_RUNTIME", "vllm-metal")
    monkeypatch.setenv("LOCAL_INFERENCE_METAL_READY", "1")
    monkeypatch.setattr(preflight, "REPORT_PATH", tmp_path / "reports" / "preflight.json")
    monkeypatch.setattr(preflight.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(preflight.platform, "machine", lambda: "arm64")

    import local_inference_platform.security as security

    monkeypatch.setattr(security, "discover_installed_vllm_version", lambda **k: "vllm 0.9.0-metal")

    rc = preflight.main()
    assert rc == 0
    report = json.loads((tmp_path / "reports" / "preflight.json").read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["metal_validation"] == "preflight_ok"
    assert report["metal_validation"] != "passed"
