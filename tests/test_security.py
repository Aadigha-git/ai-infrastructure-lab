"""Unit and integration coverage for operational security hardening."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from local_inference_platform.cli import cmd_stop
from local_inference_platform.config import load_config
from local_inference_platform.deployment import DeploymentConfig, DeploymentController
from local_inference_platform.observability.collector import MetricsCollector, ObservabilityConfig
from local_inference_platform.release import (
    normalize_release_tag,
    validate_release_tag_matches_version,
)
from local_inference_platform.security import (
    is_loopback_host,
    rotate_log_file,
    validate_bind_host,
    validate_http_url,
    validate_managed_path,
    validate_model_id,
    warn_nonlocal_bind,
)
from tests.fakes import FakeRuntimeAdapter


def test_default_bind_is_loopback_only():
    config = load_config(profile="development", env={})
    assert is_loopback_host(config.host)
    assert config.allow_nonlocal_bind is False


def test_nonlocal_bind_requires_explicit_opt_in():
    with pytest.raises(ValueError, match="ALLOW_NONLOCAL_BIND"):
        load_config(
            profile="development",
            env={"LOCAL_INFERENCE_HOST": "0.0.0.0"},
        )

    with pytest.raises(ValueError, match="Refusing to bind"):
        validate_bind_host("192.168.1.10", allow_nonlocal=False)

    config = load_config(
        profile="development",
        env={
            "LOCAL_INFERENCE_HOST": "0.0.0.0",
            "LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND": "1",
        },
    )
    assert config.host == "0.0.0.0"
    assert config.allow_nonlocal_bind is True


def test_nonlocal_bind_prints_warning(capsys):
    warn_nonlocal_bind("0.0.0.0")
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "0.0.0.0" in err
    assert "LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND" in err


def test_model_url_and_path_validation():
    validate_model_id("org/model-name.4bit")
    with pytest.raises(ValueError, match="flag-like"):
        validate_model_id("--help")
    with pytest.raises(ValueError, match="unsupported characters"):
        validate_model_id("model;rm -rf /")

    validate_http_url("http://127.0.0.1:8000/v1")
    with pytest.raises(ValueError, match="credentials"):
        validate_http_url("http://user:pass@example.com/", field="base_url")
    with pytest.raises(ValueError, match="http"):
        validate_http_url("ftp://example.com", field="base_url")

    validate_managed_path(Path("logs/server.log"), field="log_path")
    with pytest.raises(ValueError, match=r"\.\."):
        validate_managed_path(Path("logs/../etc/passwd"), field="log_path")


def test_log_rotation_keeps_bounded_backups(tmp_path: Path):
    log_path = tmp_path / "server.log"
    log_path.write_bytes(b"x" * 100)
    rotate_log_file(log_path, max_bytes=50, backup_count=2)
    assert not log_path.exists()
    assert (tmp_path / "server.log.1").exists()

    # Second rotation moves .1 → .2 and current → .1
    log_path.write_bytes(b"y" * 100)
    rotate_log_file(log_path, max_bytes=50, backup_count=2)
    assert (tmp_path / "server.log.1").read_bytes() == b"y" * 100
    assert (tmp_path / "server.log.2").read_bytes() == b"x" * 100

    # Oversized with backup_count=2 drops oldest on next rotate
    log_path.write_bytes(b"z" * 100)
    rotate_log_file(log_path, max_bytes=50, backup_count=2)
    assert (tmp_path / "server.log.1").read_bytes() == b"z" * 100
    assert (tmp_path / "server.log.2").read_bytes() == b"y" * 100
    assert not (tmp_path / "server.log.3").exists()


def test_corrupt_metrics_history_does_not_block_collector_or_stop(tmp_path: Path, monkeypatch):
    obs = tmp_path / "obs"
    obs.mkdir()
    history = obs / "history.jsonl"
    history.write_bytes(b'\xff\xfe not-json\n{"kind": "lifecycle", "broken": true\n')

    collector = MetricsCollector(ObservabilityConfig(log_dir=obs, history_limit=10))
    assert collector.snapshot(include_runtime=False).application["counts"]["lifecycle_events"] == 0

    adapter = FakeRuntimeAdapter(log_path=tmp_path / "fake.log")
    adapter._running = True
    broken = MagicMock()
    broken.record_lifecycle.side_effect = RuntimeError("observer boom")
    controller = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=1.0),
        observer=broken,
    )
    result = controller.stop()
    assert result.status == "stopped"
    assert not adapter.is_running()

    # CLI stop must succeed even when observer construction fails.
    platform = load_config(
        profile="test",
        env={
            "LOCAL_INFERENCE_OBSERVABILITY_DIR": str(obs),
            "LOCAL_INFERENCE_PID_PATH": str(tmp_path / "missing.pid"),
            "LOCAL_INFERENCE_LOG_PATH": str(tmp_path / "missing.log"),
        },
    )

    def _boom(_platform):
        raise OSError("cannot open history")

    monkeypatch.setattr("local_inference_platform.cli._create_observer", _boom)
    monkeypatch.setattr(
        "local_inference_platform.cli._create_adapter",
        lambda _p: FakeRuntimeAdapter(log_path=tmp_path / "cli.log"),
    )
    monkeypatch.setattr("local_inference_platform.cli._load_platform_config", lambda: platform)
    monkeypatch.setattr("local_inference_platform.cli._emit", lambda *a, **k: None)
    assert cmd_stop(as_json=True) == 0


def test_deploy_records_runtime_version():
    adapter = FakeRuntimeAdapter()
    result = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=1.0, poll_interval_seconds=0.01),
    ).deploy()
    assert result.status == "ready"
    assert result.runtime_version == "fake-runtime-0.0.0"


def test_release_tag_must_match_package_version():
    assert normalize_release_tag("refs/tags/v0.1.0") == "0.1.0"
    assert normalize_release_tag("v1.2.3") == "1.2.3"
    assert normalize_release_tag("1.2.3") == "1.2.3"

    skipped = validate_release_tag_matches_version("0.1.0", env={})
    assert skipped.status == "skipped"
    assert skipped.ok

    passed = validate_release_tag_matches_version(
        "0.1.0",
        env={"GITHUB_REF": "refs/tags/v0.1.0"},
    )
    assert passed.status == "passed"

    failed = validate_release_tag_matches_version(
        "0.1.0",
        tag="v9.9.9",
    )
    assert failed.status == "failed"
    assert not failed.ok
    assert "does not match" in failed.message


def test_deploy_metadata_includes_runtime_version_in_lifecycle(tmp_path: Path):
    obs = tmp_path / "obs"
    collector = MetricsCollector(ObservabilityConfig(log_dir=obs, history_limit=5))
    adapter = FakeRuntimeAdapter()
    result = DeploymentController(
        adapter,
        DeploymentConfig(readiness_timeout_seconds=1.0, poll_interval_seconds=0.01),
        observer=collector,
    ).deploy()
    assert result.runtime_version == "fake-runtime-0.0.0"
    history = (obs / "history.jsonl").read_text(encoding="utf-8")
    assert "fake-runtime-0.0.0" in history
    assert "runtime_version" in history
    # Ensure we did not dump env secrets into history payloads.
    assert "API_KEY" not in history
    assert "SECRET" not in history
