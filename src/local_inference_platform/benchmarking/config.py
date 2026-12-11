from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from local_inference_platform.config import PlatformConfig

DEFAULT_PROMPT_UNIT = (
    "Transformer inference uses prefill to process input tokens and construct "
    "key-value representations. Autoregressive decoding then generates output "
    "tokens sequentially while reusing the KV cache. "
)

CachePrefixState = Literal["unverified", "enabled", "disabled"]

# Current platform runner export schema. Historical files may still say "1.0".
SCHEMA_VERSION = "1.1"


@dataclass
class BenchmarkConfig:
    base_url: str = "http://127.0.0.1:8000"
    model: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
    concurrency: int = 1
    trials: int = 3
    warmup_requests: int = 1
    prompt_chars: int = 512
    output_tokens: int = 64
    timeout_seconds: float = 120.0
    seed: int = 42
    temperature: float = 0.0
    stream: bool = True
    results_dir: Path = field(default_factory=lambda: Path("results") / "benchmarks")
    runtime_name: str = "vllm-metal"
    # Reproducibility / comparability controls
    prompt_diversity: bool = True
    ignore_eos: bool = True
    min_tokens: int | None = None
    model_revision: str | None = None
    runtime_args: list[str] = field(default_factory=list)
    # Never claim prefix cache disabled unless an operator verified it.
    prefix_cache_state: CachePrefixState = "unverified"

    def __post_init__(self) -> None:
        if isinstance(self.results_dir, str):
            self.results_dir = Path(self.results_dir)
        self.base_url = self.base_url.rstrip("/")
        if self.min_tokens is None and self.ignore_eos:
            self.min_tokens = self.output_tokens

    def validate(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.trials < 1:
            raise ValueError("trials must be >= 1")
        if self.warmup_requests < 0:
            raise ValueError("warmup_requests must be >= 0")
        if self.prompt_chars < 1:
            raise ValueError("prompt_chars must be >= 1")
        if self.output_tokens < 1:
            raise ValueError("output_tokens must be >= 1")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.min_tokens is not None and self.min_tokens < 1:
            raise ValueError("min_tokens must be >= 1 when set")
        if self.min_tokens is not None and self.min_tokens > self.output_tokens:
            raise ValueError("min_tokens cannot exceed output_tokens")
        if self.prefix_cache_state not in {"unverified", "enabled", "disabled"}:
            raise ValueError("prefix_cache_state must be unverified|enabled|disabled")

    def build_prompt(self, *, trial: int = 0, request_index: int = 0) -> str:
        """Deterministic prompt; varies by trial/request when prompt_diversity is on."""
        if self.prompt_diversity:
            digest = hashlib.sha256(
                f"{self.seed}:{trial}:{request_index}:{self.prompt_chars}".encode()
            ).hexdigest()[:12]
            marker = (
                f"Benchmark seed={self.seed} trial={trial} req={request_index} "
                f"div={digest} chars={self.prompt_chars}\n"
            )
            offset = int(digest[:8], 16) % max(len(DEFAULT_PROMPT_UNIT), 1)
            unit = DEFAULT_PROMPT_UNIT[offset:] + DEFAULT_PROMPT_UNIT[:offset]
        else:
            marker = f"Benchmark seed={self.seed} chars={self.prompt_chars}\n"
            unit = DEFAULT_PROMPT_UNIT

        body = unit
        while len(marker) + len(body) < self.prompt_chars:
            body += unit
        return (marker + body)[: self.prompt_chars]

    def cache_policy(self) -> dict[str, Any]:
        return {
            "prefix_cache": self.prefix_cache_state,
            "prompt_diversity": self.prompt_diversity,
            "note": (
                "Prefix caching was not verified against the runtime; "
                "do not assume it is disabled unless prefix_cache is 'disabled'."
                if self.prefix_cache_state == "unverified"
                else f"Prefix cache state recorded as '{self.prefix_cache_state}'."
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["results_dir"] = str(self.results_dir)
        payload["cache_policy"] = self.cache_policy()
        payload["schema_version"] = SCHEMA_VERSION
        return payload

    @classmethod
    def from_platform(cls, config: PlatformConfig) -> BenchmarkConfig:
        return cls(
            base_url=config.base_url,
            model=config.api_model_id,
            concurrency=config.bench_concurrency,
            trials=config.bench_trials,
            warmup_requests=config.bench_warmup,
            prompt_chars=config.bench_prompt_chars,
            output_tokens=config.bench_output_tokens,
            timeout_seconds=config.bench_timeout_seconds,
            seed=config.bench_seed,
            temperature=config.bench_temperature,
            stream=config.bench_stream,
            results_dir=config.bench_results_dir,
            runtime_name=config.runtime,
        )

    @classmethod
    def from_env(cls) -> BenchmarkConfig:
        from local_inference_platform.config import load_config

        return cls.from_platform(load_config())
