import json
import statistics
import time
import uuid
from pathlib import Path

import requests

BASE_URL = "http://127.0.0.1:8000"
MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"

PROMPT_LENGTHS = [128, 512, 1024, 2048, 3072]
OUTPUT_TOKENS = 128
TRIALS = 3

TOKENIZE_URL = f"{BASE_URL}/tokenize"
COMPLETIONS_URL = f"{BASE_URL}/v1/chat/completions"


def tokenize(text):
    response = requests.post(
        TOKENIZE_URL,
        json={"model": MODEL, "prompt": text},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()

    # vLLM's tokenize endpoint returns token IDs.
    return data["count"], data["tokens"]


def build_prompt(target_tokens):
    # Create a repeatable prompt with a unique marker.
    # The marker reduces the chance of a full prefix-cache hit.
    marker = uuid.uuid4().hex

    unit = (
        "Transformer inference uses prefill to process "
        "input tokens and construct key-value representations. "
        "Autoregressive decoding then generates output tokens "
        "sequentially while reusing the KV cache. "
    )

    text = f"Benchmark marker: {marker}\n"

    # Grow the prompt until we reach the target token count.
    while True:
        count, _ = tokenize(text)

        if count >= target_tokens:
            break

        text += unit

    # Keep the prompt near the target size.
    # We intentionally retain the final actual token count.
    return text, count


def stream_request(prompt):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": OUTPUT_TOKENS,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    start = time.perf_counter()
    response = requests.post(
        COMPLETIONS_URL,
        json=payload,
        stream=True,
        timeout=600,
    )
    response.raise_for_status()

    first_token_time = None
    token_times = []
    usage = None
    finish_reason = None

    for line in response.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue

        content = line[6:]

        if content == "[DONE]":
            break

        event = json.loads(content)

        if event.get("usage"):
            usage = event["usage"]

        choices = event.get("choices", [])
        if not choices:
            continue

        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

        delta = choice.get("delta", {})
        token_text = delta.get("content")

        if token_text:
            now = time.perf_counter()
            token_times.append(now)

            if first_token_time is None:
                first_token_time = now

    response.close()
    end = time.perf_counter()

    if first_token_time is None:
        raise RuntimeError("No generated content received.")

    ttft = first_token_time - start

    intervals = [token_times[i] - token_times[i - 1] for i in range(1, len(token_times))]

    mean_itl = statistics.mean(intervals) if intervals else None

    generated_tokens = usage["completion_tokens"] if usage else None

    prompt_tokens = usage["prompt_tokens"] if usage else None

    token_times[-1] - first_token_time if len(token_times) > 1 else None

    decode_tps = (
        generated_tokens / (end - first_token_time)
        if generated_tokens and end > first_token_time
        else None
    )

    return {
        "ttft_seconds": ttft,
        "mean_itl_ms": mean_itl * 1000 if mean_itl else None,
        "decode_tps_client_approx": decode_tps,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "stream_chunks": len(token_times),
        "total_latency_seconds": end - start,
        "finish_reason": finish_reason,
    }


def main():
    results = []

    print("Model:", MODEL)
    print("Output token limit:", OUTPUT_TOKENS)
    print("Trials per prompt length:", TRIALS)

    for target in PROMPT_LENGTHS:
        print(f"\n===== TARGET: {target} TOKENS =====")

        for trial in range(1, TRIALS + 1):
            prompt, estimated_tokens = build_prompt(target)

            print("Actual tokenizer count:", estimated_tokens)

            result = stream_request(prompt)

            row = {
                "target_prompt_tokens": target,
                "trial": trial,
                **result,
            }

            results.append(row)
            print(json.dumps(row, indent=2))

            # Small pause between requests.
            time.sleep(2)

    summary = []

    for target in PROMPT_LENGTHS:
        rows = [r for r in results if r["target_prompt_tokens"] == target]

        summary.append(
            {
                "target_prompt_tokens": target,
                "actual_prompt_tokens_median": statistics.median(
                    r["prompt_tokens"] for r in rows if r["prompt_tokens"] is not None
                ),
                "ttft_median_seconds": statistics.median(r["ttft_seconds"] for r in rows),
                "itl_median_ms": statistics.median(
                    r["mean_itl_ms"] for r in rows if r["mean_itl_ms"] is not None
                ),
                "decode_tps_median": statistics.median(
                    r["decode_tps_client_approx"]
                    for r in rows
                    if r["decode_tps_client_approx"] is not None
                ),
            }
        )

    output = Path("results")
    output.mkdir(exist_ok=True)

    with open(output / "vllm_prefill_decode.json", "w") as f:
        json.dump(
            {
                "runtime": "vLLM-Metal",
                "model": MODEL,
                "output_token_limit": OUTPUT_TOKENS,
                "trials": TRIALS,
                "results": results,
                "summary": summary,
            },
            f,
            indent=2,
        )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
