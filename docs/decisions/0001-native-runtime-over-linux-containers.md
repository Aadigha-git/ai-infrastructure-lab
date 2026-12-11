# ADR 0001: Native runtime management over Linux containers

## Status

Accepted

## Context

The primary inference target is vLLM with Metal/MLX on Apple Silicon. Operators
need reliable start/stop, PID/log ownership, and OpenAI-compatible health/smoke
checks on the same Mac that owns the GPU.

## Decision

Manage the inference server as a **native host subprocess** (`vllm serve …`)
with PID file + log file, not as a Linux container workload.

## Consequences

- Direct Metal access remains available to the runtime the vendor supports on macOS.
- Linux CI validates the orchestration package without Metal or a live server.
- Container GPU passthrough for Apple Silicon is out of scope.
- Operators must install/configure vLLM-Metal on the host themselves.
