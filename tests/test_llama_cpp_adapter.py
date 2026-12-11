"""Unit tests for llama.cpp adapter (no real llama-server or weight download)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from local_inference_platform.adapters.llama_cpp import LlamaCppAdapter, LlamaCppConfig
from local_inference_platform.config import load_config


def test_default_command_shape():
    config = LlamaCppConfig(
        model="weights/model.gguf",
        model_alias="demo",
        host="127.0.0.1",
        port=8080,
        ctx_size=2048,
        parallel_slots=2,
        server_bin="llama-server",
    )
    assert config.command == [
        "llama-server",
        "-m",
        "weights/model.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "-c",
        "2048",
        "-np",
        "2",
        "-a",
        "demo",
    ]
    assert config.expected_model_id == "demo"
    assert config.to_runtime_config().expected_model == "demo"


def test_expected_model_defaults_to_basename():
    config = LlamaCppConfig(model="/tmp/models/qwen.gguf", command=["llama-server", "-m", "x"])
    assert config.expected_model_id == "qwen.gguf"


def test_validate_rejects_bad_ctx_and_paths():
    with pytest.raises(ValueError, match="ctx_size"):
        LlamaCppConfig(model="m.gguf", ctx_size=0, command=["llama-server"]).validate()
    with pytest.raises(ValueError, match=r"\.\."):
        LlamaCppConfig(
            model="weights/../secret.gguf",
            command=["llama-server"],
        ).validate()
    with pytest.raises(ValueError, match="flag-like"):
        LlamaCppConfig(model="-m", command=["llama-server"]).validate()


def test_from_platform_maps_llama_fields():
    platform = load_config(
        profile="test",
        env={
            "LOCAL_INFERENCE_RUNTIME": "llama.cpp",
            "LOCAL_INFERENCE_MODEL": "models/unit.gguf",
            "LOCAL_INFERENCE_MODEL_ALIAS": "unit",
            "LOCAL_INFERENCE_CTX_SIZE": "1024",
            "LOCAL_INFERENCE_MAX_NUM_SEQS": "3",
            "LOCAL_INFERENCE_LLAMA_SERVER": "/opt/llama-server",
            "LOCAL_INFERENCE_HOST": "127.0.0.1",
            "LOCAL_INFERENCE_PORT": "8099",
        },
    )
    config = LlamaCppConfig.from_platform(platform)
    assert config.model == "models/unit.gguf"
    assert config.model_alias == "unit"
    assert config.ctx_size == 1024
    assert config.parallel_slots == 3
    assert config.server_bin == "/opt/llama-server"
    assert config.port == 8099
    assert "-np" in config.command and "3" in config.command


@patch("local_inference_platform.adapters.managed_process.psutil.Process")
@patch.object(LlamaCppAdapter, "_port_in_use", return_value=False)
@patch("local_inference_platform.adapters.managed_process.subprocess.Popen")
def test_start_uses_configured_command(mock_popen, _port, mock_process_cls, tmp_path: Path):
    process = mock_popen.return_value
    process.pid = 4242
    process.poll.return_value = None
    mock_process_cls.return_value.create_time.return_value = 11.0

    log_path = tmp_path / "server.log"
    pid_path = tmp_path / "server.pid"
    command = ["llama-server", "-m", "models/x.gguf", "--port", "9"]
    adapter = LlamaCppAdapter(
        LlamaCppConfig(
            model="models/x.gguf",
            log_path=log_path,
            pid_path=pid_path,
            command=command,
        )
    )
    assert adapter.start() == 4242
    assert mock_popen.call_args.args[0] == command
    assert json.loads(pid_path.read_text(encoding="utf-8"))["pid"] == 4242
