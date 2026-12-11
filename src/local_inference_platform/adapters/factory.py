from __future__ import annotations

from local_inference_platform.adapters.base import RuntimeAdapter
from local_inference_platform.adapters.llama_cpp import LlamaCppAdapter, LlamaCppConfig
from local_inference_platform.adapters.vllm_metal import VllmMetalAdapter, VllmMetalConfig
from local_inference_platform.config import LLAMA_CPP_RUNTIMES, PlatformConfig, load_config

SUPPORTED_RUNTIMES = ("vllm-metal", "llama.cpp")


def normalize_runtime_name(name: str) -> str:
    value = name.strip().lower()
    if value in LLAMA_CPP_RUNTIMES:
        return "llama.cpp"
    return value


def create_runtime_adapter(
    config: PlatformConfig | None = None,
    runtime: str | None = None,
) -> RuntimeAdapter:
    platform = config or load_config()
    name = normalize_runtime_name(runtime or platform.runtime)
    if name == "vllm-metal":
        return VllmMetalAdapter(VllmMetalConfig.from_platform(platform))
    if name == "llama.cpp":
        return LlamaCppAdapter(LlamaCppConfig.from_platform(platform))
    supported = ", ".join(SUPPORTED_RUNTIMES)
    raise ValueError(f"Unsupported runtime '{name}'. Supported: {supported}")
