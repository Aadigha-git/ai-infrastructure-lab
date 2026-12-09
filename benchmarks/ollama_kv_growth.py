import csv
import json
import subprocess
import threading
import time
import uuid
from pathlib import Path

import psutil
import requests

MODEL = "qwen2.5:3b"
URL = "http://localhost:11434/api/generate"

CONTEXTS = [1024, 2048, 4096, 8192]

TARGET_FRACTION = 0.70
OUTPUT_TOKENS = 64

GB = 1024**3

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

# Repeated synthetic workload.
# Its purpose is to create longer sequences,
# not to test language quality.

BLOCK = """
Transformer inference uses learned model weights
to process hidden states through attention and
feed-forward layers. Attention computes queries,
keys, and values. The key-value cache stores
previously computed keys and values so they can
be reused during autoregressive decoding.
"""


def generate(prompt, context, output_tokens):

    prompt = f"Benchmark nonce: {uuid.uuid4().hex}\n\n" + prompt

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": output_tokens,
            "num_ctx": context,
        },
    }

    response = requests.post(
        URL,
        json=payload,
        timeout=600,
    )

    response.raise_for_status()

    return response.json()


def build_prompt(context):

    target = int(context * TARGET_FRACTION)

    repetitions = 1
    best_prompt = None
    best_count = 0

    # Calibrate the prompt with Ollama's own tokenizer
    # by observing prompt_eval_count.

    for attempt in range(10):
        prompt = "\n\n".join([BLOCK] * repetitions)

        result = generate(
            prompt,
            context,
            1,
        )

        count = result["prompt_eval_count"]

        print(f"Calibration {attempt + 1}: {count} tokens / target {target}")

        if count <= target and count > best_count:
            best_prompt = prompt
            best_count = count

        tolerance = max(16, int(target * 0.04))

        if count <= target and target - count <= tolerance:
            return prompt, count

        if count == 0:
            raise RuntimeError("Invalid token count")

        new_repetitions = max(
            1,
            round(repetitions * target / count),
        )

        if new_repetitions == repetitions:
            if count < target:
                new_repetitions += 1
            else:
                new_repetitions = max(
                    1,
                    repetitions - 1,
                )

        repetitions = new_repetitions

    if best_prompt is None:
        raise RuntimeError(f"Could not fit prompt into context {context}")

    return best_prompt, best_count


def memory_snapshot():

    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()

    return {
        "available_gb": memory.available / GB,
        "swap_used_gb": swap.used / GB,
    }


def monitor_memory(stop_event, samples):

    while not stop_event.is_set():
        samples.append(memory_snapshot())

        stop_event.wait(0.1)


def ollama_status():

    result = subprocess.run(
        ["ollama", "ps"],
        capture_output=True,
        text=True,
        check=False,
    )

    return result.stdout.strip()


def run_experiment(context):

    print("\n" + "=" * 50)
    print(f"CONTEXT: {context}")
    print("=" * 50)

    subprocess.run(
        ["ollama", "stop", MODEL],
        capture_output=True,
        text=True,
        check=False,
    )

    time.sleep(2)

    baseline = memory_snapshot()

    samples = []
    stop_event = threading.Event()

    monitor = threading.Thread(
        target=monitor_memory,
        args=(stop_event, samples),
        daemon=True,
    )

    monitor.start()

    try:
        prompt, calibrated_count = build_prompt(context)

        print(f"\nVerified input tokens: {calibrated_count}")

        result = generate(
            prompt,
            context,
            OUTPUT_TOKENS,
        )

    finally:
        stop_event.set()
        monitor.join()

    prompt_tokens = result["prompt_eval_count"]
    generated_tokens = result["eval_count"]

    prompt_seconds = result["prompt_eval_duration"] / 1e9

    generation_seconds = result["eval_duration"] / 1e9

    # Separate cached and uncached prompt tokens.

    cached_tokens = result.get("prompt_eval_cached_count")

    uncached_tokens = prompt_tokens - cached_tokens if cached_tokens is not None else None

    prompt_tps = (
        uncached_tokens / prompt_seconds
        if uncached_tokens is not None and prompt_seconds > 0
        else None
    )

    available_drop = max(
        0,
        baseline["available_gb"] - min(s["available_gb"] for s in samples),
    )

    swap_increase = max(
        0,
        max(s["swap_used_gb"] for s in samples) - baseline["swap_used_gb"],
    )

    row = {
        "context": context,
        "target_prompt_tokens": int(context * TARGET_FRACTION),
        "actual_prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_tokens,
        "uncached_prompt_tokens": uncached_tokens,
        "generated_tokens": generated_tokens,
        "prompt_tps": prompt_tps,
        "generation_tps": (generated_tokens / generation_seconds if generation_seconds else 0),
        "available_memory_drop_gb": available_drop,
        "swap_increase_gb": swap_increase,
        "memory_samples": len(samples),
        "ollama_status": ollama_status(),
    }

    print("\nRESULT:")

    for key, value in row.items():
        print(f"{key}: {value}")

    return row


def main():

    results = []

    for context in CONTEXTS:
        result = run_experiment(context)

        results.append(result)

        # Stop early if memory pressure becomes problematic.
        snapshot = memory_snapshot()

        print("\nAvailable system memory:", round(snapshot["available_gb"], 2), "GB")

        print("Swap used:", round(snapshot["swap_used_gb"], 3), "GB")

    with open(
        OUTPUT_DIR / "kv_growth.json",
        "w",
    ) as file:
        json.dump(results, file, indent=2)

    csv_results = [
        {key: value for key, value in row.items() if key != "ollama_status"} for row in results
    ]

    with open(
        OUTPUT_DIR / "kv_growth.csv",
        "w",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=csv_results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(csv_results)

    print("\nExperiment completed.")
    print("Saved results/kv_growth.json")
    print("Saved results/kv_growth.csv")


if __name__ == "__main__":
    main()
