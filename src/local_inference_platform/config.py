from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from local_inference_platform.security import (
    allow_nonlocal_bind as _allow_nonlocal_bind_flag,
)
from local_inference_platform.security import (
    is_loopback_host,
    validate_bind_host,
    validate_http_url,
    validate_managed_path,
    validate_model_file_path,
    validate_model_id,
    warn_nonlocal_bind,
)

ProfileName = Literal["development", "test", "benchmark"]
PROFILES: tuple[ProfileName, ...] = ("development", "test", "benchmark")

DEFAULT_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_RUNTIME = "vllm-metal"
DEFAULT_CTX_SIZE = 4096
DEFAULT_LLAMA_SERVER = "llama-server"
LLAMA_CPP_RUNTIMES = frozenset({"llama.cpp", "llamacpp", "llama-cpp"})


def _profile_defaults(profile: ProfileName) -> dict[str, object]:
    shared = {
        "runtime": DEFAULT_RUNTIME,
        "model": DEFAULT_MODEL,
        "host": DEFAULT_HOST,
        "port": DEFAULT_PORT,
        "log_path": Path("logs") / "inference-server.log",
        "pid_path": Path("logs") / "inference-server.pid",
        "observability_dir": Path("logs") / "observability",
        "bench_results_dir": Path("results") / "benchmarks",
        "bench_seed": 42,
        "bench_temperature": 0.0,
        "bench_stream": True,
        "shutdown_timeout_seconds": 10.0,
        "force_kill_timeout_seconds": 5.0,
        "metrics_history_limit": 100,
        "runtime_metrics_path": "/metrics",
        "max_p50_latency_ratio": 1.20,
        "max_p95_latency_ratio": 1.25,
        "min_throughput_ratio": 0.80,
        "log_max_bytes": 10_485_760,
        "log_backup_count": 3,
        "ctx_size": DEFAULT_CTX_SIZE,
        "llama_server_bin": DEFAULT_LLAMA_SERVER,
        "model_alias": None,
    }
    if profile == "development":
        return {
            **shared,
            "concurrency": 4,
            "timeout_seconds": 2.0,
            "readiness_timeout_seconds": 120.0,
            "poll_interval_seconds": 2.0,
            "bench_concurrency": 1,
            "bench_trials": 3,
            "bench_warmup": 1,
            "bench_prompt_chars": 512,
            "bench_output_tokens": 64,
            "bench_timeout_seconds": 120.0,
            "quick_benchmark_runs": 3,
        }
    if profile == "test":
        return {
            **shared,
            "concurrency": 1,
            "timeout_seconds": 0.5,
            "readiness_timeout_seconds": 2.0,
            "poll_interval_seconds": 0.01,
            "shutdown_timeout_seconds": 1.0,
            "force_kill_timeout_seconds": 0.5,
            "log_path": Path("logs") / "test" / "inference-server.log",
            "pid_path": Path("logs") / "test" / "inference-server.pid",
            "observability_dir": Path("logs") / "test" / "observability",
            "bench_concurrency": 1,
            "bench_trials": 1,
            "bench_warmup": 0,
            "bench_prompt_chars": 32,
            "bench_output_tokens": 8,
            "bench_timeout_seconds": 5.0,
            "bench_stream": False,
            "quick_benchmark_runs": 1,
            "metrics_history_limit": 20,
        }
    # benchmark
    return {
        **shared,
        "concurrency": 4,
        "timeout_seconds": 30.0,
        "readiness_timeout_seconds": 180.0,
        "poll_interval_seconds": 2.0,
        "bench_concurrency": 4,
        "bench_trials": 3,
        "bench_warmup": 1,
        "bench_prompt_chars": 512,
        "bench_output_tokens": 128,
        "bench_timeout_seconds": 600.0,
        "quick_benchmark_runs": 5,
    }


@dataclass(frozen=True)
class PlatformConfig:
    """Immutable validated platform configuration shared by adapters and orchestration."""

    profile: ProfileName
    runtime: str
    model: str
    host: str
    port: int
    concurrency: int
    timeout_seconds: float
    readiness_timeout_seconds: float
    poll_interval_seconds: float
    shutdown_timeout_seconds: float
    force_kill_timeout_seconds: float
    log_path: Path
    pid_path: Path
    observability_dir: Path
    runtime_metrics_path: str
    metrics_history_limit: int
    bench_concurrency: int
    bench_trials: int
    bench_warmup: int
    bench_prompt_chars: int
    bench_output_tokens: int
    bench_timeout_seconds: float
    bench_seed: int
    bench_temperature: float
    bench_stream: bool
    bench_results_dir: Path
    quick_benchmark_runs: int
    max_p50_latency_ratio: float
    max_p95_latency_ratio: float
    min_throughput_ratio: float
    base_url_override: str | None = None
    allow_nonlocal_bind: bool = False
    log_max_bytes: int = 10_485_760
    log_backup_count: int = 3
    ctx_size: int = DEFAULT_CTX_SIZE
    llama_server_bin: str = DEFAULT_LLAMA_SERVER
    model_alias: str | None = None

    @property
    def base_url(self) -> str:
        if self.base_url_override:
            return self.base_url_override.rstrip("/")
        return f"http://{self.host}:{self.port}"

    @property
    def is_llama_cpp(self) -> bool:
        return self.runtime.strip().lower() in LLAMA_CPP_RUNTIMES

    @property
    def api_model_id(self) -> str:
        """Model id used in OpenAI-compatible HTTP requests."""
        if self.is_llama_cpp:
            if self.model_alias:
                return self.model_alias
            return Path(self.model).name
        return self.model

    def validate(self) -> None:
        if self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        if not self.runtime.strip():
            raise ValueError("runtime must be a non-empty string")
        if self.is_llama_cpp:
            validate_model_file_path(self.model)
            if self.model_alias is not None:
                validate_model_id(self.model_alias)
        else:
            validate_model_id(self.model)
        validate_bind_host(self.host, allow_nonlocal=self.allow_nonlocal_bind)
        if not 1 <= self.port <= 65535:
            raise ValueError(f"port must be between 1 and 65535, got {self.port}")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.ctx_size < 1:
            raise ValueError("ctx_size must be >= 1")
        if not self.llama_server_bin.strip():
            raise ValueError("llama_server_bin must be a non-empty string")
        if self.llama_server_bin.lstrip().startswith("-"):
            raise ValueError("llama_server_bin must not start with '-'")
        for name in (
            "timeout_seconds",
            "readiness_timeout_seconds",
            "poll_interval_seconds",
            "shutdown_timeout_seconds",
            "force_kill_timeout_seconds",
            "bench_timeout_seconds",
            "max_p50_latency_ratio",
            "max_p95_latency_ratio",
            "min_throughput_ratio",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if self.readiness_timeout_seconds <= 0:
            raise ValueError("readiness_timeout_seconds must be > 0")
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be > 0")
        if self.shutdown_timeout_seconds <= 0:
            raise ValueError("shutdown_timeout_seconds must be > 0")
        if self.force_kill_timeout_seconds <= 0:
            raise ValueError("force_kill_timeout_seconds must be > 0")
        if self.metrics_history_limit < 1:
            raise ValueError("metrics_history_limit must be >= 1")
        if not self.runtime_metrics_path.startswith("/"):
            raise ValueError("runtime_metrics_path must start with '/'")
        if self.bench_concurrency < 1:
            raise ValueError("bench_concurrency must be >= 1")
        if self.bench_trials < 1:
            raise ValueError("bench_trials must be >= 1")
        if self.bench_warmup < 0:
            raise ValueError("bench_warmup must be >= 0")
        if self.bench_prompt_chars < 1:
            raise ValueError("bench_prompt_chars must be >= 1")
        if self.bench_output_tokens < 1:
            raise ValueError("bench_output_tokens must be >= 1")
        if self.bench_timeout_seconds <= 0:
            raise ValueError("bench_timeout_seconds must be > 0")
        if not math.isfinite(self.bench_temperature) or self.bench_temperature < 0:
            raise ValueError("bench_temperature must be a finite number >= 0")
        if self.quick_benchmark_runs < 1:
            raise ValueError("quick_benchmark_runs must be >= 1")
        if self.max_p50_latency_ratio < 1.0:
            raise ValueError("max_p50_latency_ratio must be >= 1.0")
        if self.max_p95_latency_ratio < 1.0:
            raise ValueError("max_p95_latency_ratio must be >= 1.0")
        if not 0 < self.min_throughput_ratio <= 1.0:
            raise ValueError("min_throughput_ratio must be in (0, 1]")
        if self.log_max_bytes < 0:
            raise ValueError("log_max_bytes must be >= 0")
        if self.log_backup_count < 0:
            raise ValueError("log_backup_count must be >= 0")
        validate_managed_path(self.log_path, field="log_path")
        validate_managed_path(self.pid_path, field="pid_path")
        validate_managed_path(self.observability_dir, field="observability_dir")
        validate_managed_path(self.bench_results_dir, field="bench_results_dir")
        if self.base_url_override is not None:
            if not self.base_url_override.strip():
                raise ValueError("base_url_override must be a non-empty string when set")
            validate_http_url(self.base_url_override, field="base_url_override")


def resolve_profile(name: str | None) -> ProfileName:
    selected = (name or "development").strip().lower()
    if selected not in PROFILES:
        raise ValueError(f"Unknown profile '{selected}'. Supported profiles: {', '.join(PROFILES)}")
    return selected  # type: ignore[return-value]


def _parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        values[key] = value
    return values


def load_config(
    profile: str | None = None,
    env: Mapping[str, str] | None = None,
) -> PlatformConfig:
    if env is not None:
        source: Mapping[str, str] = env
    else:
        merged = dict(os.environ)
        dotenv_path = Path.cwd() / ".env"
        if dotenv_path.is_file():
            for key, value in _parse_dotenv(dotenv_path).items():
                merged.setdefault(key, value)
        source = merged
    selected = resolve_profile(
        profile if profile is not None else source.get("LOCAL_INFERENCE_PROFILE")
    )
    values = dict(_profile_defaults(selected))
    allow_nonlocal = _allow_nonlocal_bind_flag(dict(source))

    try:
        if "LOCAL_INFERENCE_RUNTIME" in source:
            values["runtime"] = _require_str(source, "LOCAL_INFERENCE_RUNTIME")
        if "LOCAL_INFERENCE_MODEL" in source:
            values["model"] = _require_str(source, "LOCAL_INFERENCE_MODEL")
        if "LOCAL_INFERENCE_HOST" in source:
            values["host"] = _require_str(source, "LOCAL_INFERENCE_HOST")
        if "LOCAL_INFERENCE_PORT" in source:
            values["port"] = _require_int(source, "LOCAL_INFERENCE_PORT")
        if "LOCAL_INFERENCE_MAX_NUM_SEQS" in source:
            values["concurrency"] = _require_int(source, "LOCAL_INFERENCE_MAX_NUM_SEQS")
        if "LOCAL_INFERENCE_TIMEOUT_SECONDS" in source:
            values["timeout_seconds"] = _require_float(source, "LOCAL_INFERENCE_TIMEOUT_SECONDS")
        if "LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS" in source:
            values["readiness_timeout_seconds"] = _require_float(
                source, "LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS"
            )
        if "LOCAL_INFERENCE_POLL_INTERVAL_SECONDS" in source:
            values["poll_interval_seconds"] = _require_float(
                source, "LOCAL_INFERENCE_POLL_INTERVAL_SECONDS"
            )
        if "LOCAL_INFERENCE_SHUTDOWN_TIMEOUT_SECONDS" in source:
            values["shutdown_timeout_seconds"] = _require_float(
                source, "LOCAL_INFERENCE_SHUTDOWN_TIMEOUT_SECONDS"
            )
        if "LOCAL_INFERENCE_FORCE_KILL_TIMEOUT_SECONDS" in source:
            values["force_kill_timeout_seconds"] = _require_float(
                source, "LOCAL_INFERENCE_FORCE_KILL_TIMEOUT_SECONDS"
            )
        if "LOCAL_INFERENCE_LOG_PATH" in source:
            values["log_path"] = Path(_require_str(source, "LOCAL_INFERENCE_LOG_PATH"))
        if "LOCAL_INFERENCE_PID_PATH" in source:
            values["pid_path"] = Path(_require_str(source, "LOCAL_INFERENCE_PID_PATH"))
        if "LOCAL_INFERENCE_OBSERVABILITY_DIR" in source:
            values["observability_dir"] = Path(
                _require_str(source, "LOCAL_INFERENCE_OBSERVABILITY_DIR")
            )
        if "LOCAL_INFERENCE_RUNTIME_METRICS_PATH" in source:
            values["runtime_metrics_path"] = _require_str(
                source, "LOCAL_INFERENCE_RUNTIME_METRICS_PATH"
            )
        if "LOCAL_INFERENCE_METRICS_HISTORY_LIMIT" in source:
            values["metrics_history_limit"] = _require_int(
                source, "LOCAL_INFERENCE_METRICS_HISTORY_LIMIT"
            )
        if "LOCAL_INFERENCE_BENCH_CONCURRENCY" in source:
            values["bench_concurrency"] = _require_int(source, "LOCAL_INFERENCE_BENCH_CONCURRENCY")
        if "LOCAL_INFERENCE_BENCH_TRIALS" in source:
            values["bench_trials"] = _require_int(source, "LOCAL_INFERENCE_BENCH_TRIALS")
        if "LOCAL_INFERENCE_BENCH_WARMUP" in source:
            values["bench_warmup"] = _require_int(source, "LOCAL_INFERENCE_BENCH_WARMUP")
        if "LOCAL_INFERENCE_BENCH_PROMPT_CHARS" in source:
            values["bench_prompt_chars"] = _require_int(
                source, "LOCAL_INFERENCE_BENCH_PROMPT_CHARS"
            )
        if "LOCAL_INFERENCE_BENCH_OUTPUT_TOKENS" in source:
            values["bench_output_tokens"] = _require_int(
                source, "LOCAL_INFERENCE_BENCH_OUTPUT_TOKENS"
            )
        if "LOCAL_INFERENCE_BENCH_TIMEOUT_SECONDS" in source:
            values["bench_timeout_seconds"] = _require_float(
                source, "LOCAL_INFERENCE_BENCH_TIMEOUT_SECONDS"
            )
        if "LOCAL_INFERENCE_BENCH_SEED" in source:
            values["bench_seed"] = _require_int(source, "LOCAL_INFERENCE_BENCH_SEED")
        if "LOCAL_INFERENCE_BENCH_TEMPERATURE" in source:
            values["bench_temperature"] = _require_float(
                source, "LOCAL_INFERENCE_BENCH_TEMPERATURE"
            )
        if "LOCAL_INFERENCE_BENCH_STREAM" in source:
            values["bench_stream"] = _require_bool(source, "LOCAL_INFERENCE_BENCH_STREAM")
        if "LOCAL_INFERENCE_BENCH_RESULTS_DIR" in source:
            values["bench_results_dir"] = Path(
                _require_str(source, "LOCAL_INFERENCE_BENCH_RESULTS_DIR")
            )
        if "LOCAL_INFERENCE_BENCHMARK_RUNS" in source:
            values["quick_benchmark_runs"] = _require_int(source, "LOCAL_INFERENCE_BENCHMARK_RUNS")
        if "LOCAL_INFERENCE_BENCH_MAX_P50_RATIO" in source:
            values["max_p50_latency_ratio"] = _require_float(
                source, "LOCAL_INFERENCE_BENCH_MAX_P50_RATIO"
            )
        if "LOCAL_INFERENCE_BENCH_MAX_P95_RATIO" in source:
            values["max_p95_latency_ratio"] = _require_float(
                source, "LOCAL_INFERENCE_BENCH_MAX_P95_RATIO"
            )
        if "LOCAL_INFERENCE_BENCH_MIN_THROUGHPUT_RATIO" in source:
            values["min_throughput_ratio"] = _require_float(
                source, "LOCAL_INFERENCE_BENCH_MIN_THROUGHPUT_RATIO"
            )

        base_url_override = None
        if "LOCAL_INFERENCE_BASE_URL" in source:
            base_url_override = _require_str(source, "LOCAL_INFERENCE_BASE_URL").rstrip("/")
        if "LOCAL_INFERENCE_LOG_MAX_BYTES" in source:
            values["log_max_bytes"] = _require_int(source, "LOCAL_INFERENCE_LOG_MAX_BYTES")
        if "LOCAL_INFERENCE_LOG_BACKUP_COUNT" in source:
            values["log_backup_count"] = _require_int(source, "LOCAL_INFERENCE_LOG_BACKUP_COUNT")
        if "LOCAL_INFERENCE_CTX_SIZE" in source:
            values["ctx_size"] = _require_int(source, "LOCAL_INFERENCE_CTX_SIZE")
        if "LOCAL_INFERENCE_LLAMA_SERVER" in source:
            values["llama_server_bin"] = _require_str(source, "LOCAL_INFERENCE_LLAMA_SERVER")
        if "LOCAL_INFERENCE_MODEL_ALIAS" in source:
            values["model_alias"] = _require_str(source, "LOCAL_INFERENCE_MODEL_ALIAS")
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Invalid configuration value: {exc}") from exc

    model_alias_value = values.get("model_alias")
    model_alias = None if model_alias_value is None else str(model_alias_value).strip() or None

    config = PlatformConfig(
        profile=selected,
        runtime=str(values["runtime"]),
        model=str(values["model"]),
        host=str(values["host"]),
        port=int(values["port"]),  # type: ignore[arg-type]
        concurrency=int(values["concurrency"]),  # type: ignore[arg-type]
        timeout_seconds=float(values["timeout_seconds"]),  # type: ignore[arg-type]
        readiness_timeout_seconds=float(values["readiness_timeout_seconds"]),  # type: ignore[arg-type]
        poll_interval_seconds=float(values["poll_interval_seconds"]),  # type: ignore[arg-type]
        shutdown_timeout_seconds=float(values["shutdown_timeout_seconds"]),  # type: ignore[arg-type]
        force_kill_timeout_seconds=float(values["force_kill_timeout_seconds"]),  # type: ignore[arg-type]
        log_path=Path(values["log_path"]),  # type: ignore[arg-type]
        pid_path=Path(values["pid_path"]),  # type: ignore[arg-type]
        observability_dir=Path(values["observability_dir"]),  # type: ignore[arg-type]
        runtime_metrics_path=str(values["runtime_metrics_path"]),
        metrics_history_limit=int(values["metrics_history_limit"]),  # type: ignore[arg-type]
        bench_concurrency=int(values["bench_concurrency"]),  # type: ignore[arg-type]
        bench_trials=int(values["bench_trials"]),  # type: ignore[arg-type]
        bench_warmup=int(values["bench_warmup"]),  # type: ignore[arg-type]
        bench_prompt_chars=int(values["bench_prompt_chars"]),  # type: ignore[arg-type]
        bench_output_tokens=int(values["bench_output_tokens"]),  # type: ignore[arg-type]
        bench_timeout_seconds=float(values["bench_timeout_seconds"]),  # type: ignore[arg-type]
        bench_seed=int(values["bench_seed"]),  # type: ignore[arg-type]
        bench_temperature=float(values["bench_temperature"]),  # type: ignore[arg-type]
        bench_stream=bool(values["bench_stream"]),
        bench_results_dir=Path(values["bench_results_dir"]),  # type: ignore[arg-type]
        quick_benchmark_runs=int(values["quick_benchmark_runs"]),  # type: ignore[arg-type]
        max_p50_latency_ratio=float(values["max_p50_latency_ratio"]),  # type: ignore[arg-type]
        max_p95_latency_ratio=float(values["max_p95_latency_ratio"]),  # type: ignore[arg-type]
        min_throughput_ratio=float(values["min_throughput_ratio"]),  # type: ignore[arg-type]
        base_url_override=base_url_override,
        allow_nonlocal_bind=allow_nonlocal,
        log_max_bytes=int(values["log_max_bytes"]),  # type: ignore[arg-type]
        log_backup_count=int(values["log_backup_count"]),  # type: ignore[arg-type]
        ctx_size=int(values["ctx_size"]),  # type: ignore[arg-type]
        llama_server_bin=str(values["llama_server_bin"]),
        model_alias=model_alias,
    )
    config.validate()
    if config.allow_nonlocal_bind and not is_loopback_host(config.host):
        warn_nonlocal_bind(config.host)
    return config


def _require_str(source: Mapping[str, str], key: str) -> str:
    if key not in source:
        raise ValueError(f"Missing required configuration value: {key}")
    value = source[key]
    if value is None or not str(value).strip():
        raise ValueError(f"{key} must be a non-empty string")
    return str(value).strip()


def _require_int(source: Mapping[str, str], key: str) -> int:
    raw = _require_str(source, key)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from exc


def _require_float(source: Mapping[str, str], key: str) -> float:
    raw = _require_str(source, key)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number, got {raw!r}")
    return value


def _require_bool(source: Mapping[str, str], key: str) -> bool:
    raw = _require_str(source, key).lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{key} must be a boolean, got {raw!r}")
