import pytest

from local_inference_platform.adapters.factory import create_runtime_adapter
from local_inference_platform.adapters.llama_cpp import LlamaCppAdapter
from local_inference_platform.adapters.vllm_metal import VllmMetalAdapter
from local_inference_platform.config import load_config


def test_create_runtime_adapter_defaults_to_vllm(monkeypatch):
    monkeypatch.delenv("LOCAL_INFERENCE_RUNTIME", raising=False)
    monkeypatch.setenv("LOCAL_INFERENCE_PROFILE", "development")
    adapter = create_runtime_adapter()
    assert isinstance(adapter, VllmMetalAdapter)
    assert adapter.name == "vllm-metal"


def test_create_runtime_adapter_llama_cpp(monkeypatch):
    monkeypatch.setenv("LOCAL_INFERENCE_PROFILE", "test")
    platform = load_config(
        profile="test",
        env={
            "LOCAL_INFERENCE_RUNTIME": "llama-cpp",
            "LOCAL_INFERENCE_MODEL": "models/demo.gguf",
        },
    )
    adapter = create_runtime_adapter(platform)
    assert isinstance(adapter, LlamaCppAdapter)
    assert adapter.name == "llama.cpp"


def test_create_runtime_adapter_rejects_unknown(monkeypatch):
    monkeypatch.setenv("LOCAL_INFERENCE_RUNTIME", "mlx")
    with pytest.raises(ValueError, match="Unsupported runtime 'mlx'"):
        create_runtime_adapter()
