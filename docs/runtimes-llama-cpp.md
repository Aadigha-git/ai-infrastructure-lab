# llama.cpp runtime adapter

The `llama.cpp` adapter launches a native [`llama-server`](https://github.com/ggerganov/llama.cpp)
process and talks to its OpenAI-compatible HTTP API. Process ownership, PID
identity (`pid` + `create_time`), exclusive flock, log rotation, and
process-group shutdown are shared with vLLM-Metal via `ManagedProcessAdapter`.
`DeploymentController` stays engine-agnostic.

## Select the runtime

```bash
export LOCAL_INFERENCE_RUNTIME=llama.cpp
# aliases also accepted: llamacpp, llama-cpp
export LOCAL_INFERENCE_MODEL=/absolute/or/relative/path/to/model.gguf
export LOCAL_INFERENCE_HOST=127.0.0.1
export LOCAL_INFERENCE_PORT=8080
export LOCAL_INFERENCE_CTX_SIZE=4096
export LOCAL_INFERENCE_MAX_NUM_SEQS=4          # mapped to llama-server -np
export LOCAL_INFERENCE_LLAMA_SERVER=llama-server
# Optional OpenAI model id (passed as -a); defaults to the GGUF file name
# export LOCAL_INFERENCE_MODEL_ALIAS=my-model
```

Default launch shape:

```text
llama-server -m <model> --host <host> --port <port> -c <ctx> -np <parallel> -a <alias>
```

## OpenAI compatibility (and differences)

| Area | Behavior |
|------|----------|
| `/health` | Used for readiness (same as vLLM-Metal) |
| `/v1/models` | Model id is the `-a` alias (or GGUF basename). Set `LOCAL_INFERENCE_MODEL` / alias so health identity matches |
| `/v1/chat/completions` | Used for smoke tests and benchmarks when the server build enables the OpenAI HTTP API |
| Streaming / tools / JSON schema | Depend on the installed `llama-server` build; not all vLLM features exist |
| Metrics | `/metrics` may be missing or use different series than vLLM; the platform never fabricates GPU gauges |
| Model source | Local GGUF path (not a Hugging Face repo id). File existence is not required for config unit tests; live runs need a real file |

Keep the bind address on loopback unless you opt into
`LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND=1`.

## Automated tests (no llama.cpp install)

```bash
LOCAL_INFERENCE_PROFILE=test uv run pytest \
  tests/test_llama_cpp_adapter.py \
  tests/test_llama_process_integration.py \
  tests/test_adapter_contract.py
```

These use `tests/support/llama_stub.py` as a stand-in executable.

## Live integration on macOS

Prerequisites:

1. Build or install `llama-server` and put it on `PATH` (or set
   `LOCAL_INFERENCE_LLAMA_SERVER` to the binary).
2. Download a GGUF model to a local path (outside this repo is fine).
3. Python 3.12 + `uv sync` in this repository.

```bash
# Example — adjust paths for your machine
export LOCAL_INFERENCE_PROFILE=development
export LOCAL_INFERENCE_RUNTIME=llama.cpp
export LOCAL_INFERENCE_MODEL="$HOME/models/Qwen2.5-3B-Instruct-Q4_K_M.gguf"
export LOCAL_INFERENCE_MODEL_ALIAS=qwen2.5-3b
export LOCAL_INFERENCE_HOST=127.0.0.1
export LOCAL_INFERENCE_PORT=8080
export LOCAL_INFERENCE_CTX_SIZE=4096
export LOCAL_INFERENCE_MAX_NUM_SEQS=2
export LOCAL_INFERENCE_READINESS_TIMEOUT_SECONDS=180

uv run python -m local_inference_platform --json deploy
uv run python -m local_inference_platform status
uv run python -m local_inference_platform smoke-test
uv run python -m local_inference_platform stop
```

Full ready + smoke + cleanup:

```bash
uv run python -m local_inference_platform --json release validate-deployment \
  --output reports/llama-cpp-deployment-validation.json
```

If deploy times out, inspect `LOCAL_INFERENCE_LOG_PATH` (default
`logs/inference-server.log`) and confirm `llama-server -m …` works outside the
platform. Linux CI does **not** run this live path.
