from pathlib import Path

import pytest

from local_inference_platform.adapters.factory import create_runtime_adapter
from local_inference_platform.adapters.vllm_metal import VllmMetalConfig
from local_inference_platform.benchmarking.config import BenchmarkConfig
from local_inference_platform.config import PlatformConfig, load_config, resolve_profile
from local_inference_platform.deployment import DeploymentConfig
from local_inference_platform.runtime import RuntimeConfig


def test_development_defaults():
    config = load_config(profile="development", env={})

    assert config.profile == "development"
    assert config.model == "mlx-community/Qwen2.5-3B-Instruct-4bit"
    assert config.host == "127.0.0.1"
    assert config.port == 8000
    assert config.concurrency == 4
    assert config.timeout_seconds == 2.0
    assert config.readiness_timeout_seconds == 120.0
    assert config.log_path == Path("logs/inference-server.log")
    assert config.bench_trials == 3
    assert config.base_url == "http://127.0.0.1:8000"


def test_profile_selection_changes_defaults():
    test_config = load_config(profile="test", env={})
    bench_config = load_config(profile="benchmark", env={})

    assert test_config.timeout_seconds == 0.5
    assert test_config.bench_warmup == 0
    assert test_config.poll_interval_seconds == 0.01

    assert bench_config.bench_concurrency == 4
    assert bench_config.bench_timeout_seconds == 600.0
    assert bench_config.readiness_timeout_seconds == 180.0


def test_env_overrides_profile_defaults():
    config = load_config(
        profile="development",
        env={
            "LOCAL_INFERENCE_MODEL": "custom-model",
            "LOCAL_INFERENCE_HOST": "0.0.0.0",
            "LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND": "1",
            "LOCAL_INFERENCE_PORT": "9001",
            "LOCAL_INFERENCE_MAX_NUM_SEQS": "8",
            "LOCAL_INFERENCE_TIMEOUT_SECONDS": "3.5",
            "LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS": "30",
            "LOCAL_INFERENCE_LOG_PATH": "logs/custom.log",
            "LOCAL_INFERENCE_BENCH_CONCURRENCY": "2",
            "LOCAL_INFERENCE_BENCH_TRIALS": "5",
            "LOCAL_INFERENCE_BASE_URL": "http://proxy.local:8080/",
        },
    )

    assert config.model == "custom-model"
    assert config.host == "0.0.0.0"
    assert config.port == 9001
    assert config.concurrency == 8
    assert config.timeout_seconds == 3.5
    assert config.readiness_timeout_seconds == 30.0
    assert config.log_path == Path("logs/custom.log")
    assert config.bench_concurrency == 2
    assert config.bench_trials == 5
    assert config.base_url == "http://proxy.local:8080"


def test_invalid_port_and_types():
    with pytest.raises(ValueError, match="PORT"):
        load_config(profile="development", env={"LOCAL_INFERENCE_PORT": "not-an-int"})

    with pytest.raises(ValueError, match="port must be between"):
        load_config(profile="development", env={"LOCAL_INFERENCE_PORT": "70000"})

    with pytest.raises(ValueError, match="TIMEOUT_SECONDS"):
        load_config(
            profile="development",
            env={"LOCAL_INFERENCE_TIMEOUT_SECONDS": "nope"},
        )

    with pytest.raises(ValueError, match="finite"):
        load_config(
            profile="development",
            env={"LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS": "nan"},
        )

    with pytest.raises(ValueError, match="flag-like"):
        load_config(
            profile="development",
            env={"LOCAL_INFERENCE_MODEL": "--trust-remote-code"},
        )

    with pytest.raises(ValueError, match="http"):
        load_config(
            profile="development",
            env={"LOCAL_INFERENCE_BASE_URL": "file:///etc/passwd"},
        )


def test_dotenv_fills_missing_env_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "LOCAL_INFERENCE_MODEL=from-dotenv\nLOCAL_INFERENCE_PORT=9001\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LOCAL_INFERENCE_MODEL", raising=False)
    monkeypatch.setenv("LOCAL_INFERENCE_PORT", "8000")
    monkeypatch.setenv("LOCAL_INFERENCE_PROFILE", "development")
    config = load_config()
    assert config.model == "from-dotenv"
    assert config.port == 8000


def test_missing_or_empty_required_values():
    with pytest.raises(ValueError, match="MODEL must be a non-empty string"):
        load_config(profile="development", env={"LOCAL_INFERENCE_MODEL": "  "})

    with pytest.raises(ValueError, match="HOST must be a non-empty string"):
        load_config(profile="development", env={"LOCAL_INFERENCE_HOST": ""})


def test_unknown_profile():
    with pytest.raises(ValueError, match="Unknown profile"):
        resolve_profile("staging")

    with pytest.raises(ValueError, match="Unknown profile"):
        load_config(profile="staging", env={})


def test_platform_config_is_immutable():
    config = load_config(profile="test", env={})
    with pytest.raises(Exception):
        config.model = "mutated"  # type: ignore[misc]


def test_subsystems_consume_same_platform_config():
    platform = load_config(
        profile="benchmark",
        env={
            "LOCAL_INFERENCE_MODEL": "shared-model",
            "LOCAL_INFERENCE_HOST": "127.0.0.1",
            "LOCAL_INFERENCE_PORT": "8000",
            "LOCAL_INFERENCE_MAX_NUM_SEQS": "4",
            "LOCAL_INFERENCE_TIMEOUT_SECONDS": "9",
            "LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS": "33",
            "LOCAL_INFERENCE_POLL_INTERVAL_SECONDS": "1.5",
            "LOCAL_INFERENCE_BENCH_CONCURRENCY": "4",
        },
    )

    runtime = RuntimeConfig.from_platform(platform)
    deployment = DeploymentConfig.from_platform(platform)
    vllm = VllmMetalConfig.from_platform(platform)
    bench = BenchmarkConfig.from_platform(platform)
    adapter = create_runtime_adapter(platform)

    assert runtime.expected_model == "shared-model"
    assert runtime.base_url == "http://127.0.0.1:8000"
    assert runtime.timeout_seconds == 9.0
    assert deployment.readiness_timeout_seconds == 33.0
    assert deployment.poll_interval_seconds == 1.5
    assert vllm.model == "shared-model"
    assert vllm.max_num_seqs == 4
    assert vllm.timeout_seconds == 9.0
    assert bench.model == "shared-model"
    assert bench.concurrency == 4
    assert adapter.name == "vllm-metal"


def test_load_config_uses_profile_env(monkeypatch):
    monkeypatch.setenv("LOCAL_INFERENCE_PROFILE", "test")
    monkeypatch.delenv("LOCAL_INFERENCE_TIMEOUT_SECONDS", raising=False)
    config = load_config()
    assert isinstance(config, PlatformConfig)
    assert config.profile == "test"
    assert config.timeout_seconds == 0.5
